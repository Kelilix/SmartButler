"""TTS 输出适配器 — AnswerRouter ↔ VoiceAdapter 桥接。

## 问题背景

AnswerRouter 通过 `OutputAdapter.push(ButlerReply)` 推送回复,
但当前 VoiceAdapter 只有 `speak(text)` 方法,没有实现 `OutputAdapter` 接口。

## 解决方案

`TTSOutputAdapter` 包装 `VoiceAdapter`,实现 `OutputAdapter` 接口:

```
AnswerRouter.route()
    │
    ├─► OutputAdapter.push(reply)
    │       │
    │       ▼
    │   TTSOutputAdapter.push(reply)
    │       │
    │       ▼
    │   VoiceAdapter.speak(reply.content)
    │       │
    │       ▼
    │   TTS.speak() → AudioPlayer.play()
    │
    └─► RouteResult
```

## 设计原则

1. **依赖注入**:TTS 和 AudioPlayer 通过构造函数注入,支持 Fake 实现单测。
2. **BaseTTS 接口**:内部可替换 edge-tts / piper,不改变 `OutputAdapter` 调用方。
3. **播放策略**:
   - 语音期间忽略新指令(防止打断)
   - 播放完成后自动释放锁

## 依赖

- `BaseTTS`:edge-tts / piper
- `BaseAudioPlayer`:pygame / 厂商 SDK
- `VoiceAdapter.speak()` 已实现音频流输出

Author: SmartButler Team
Date: 2026-10-15
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from smartbutler.server.adapters import ButlerReply, OutputAdapter
from smartbutler.utils import get_logger
from smartbutler.voice.tts.base import BaseTTS, TTSVoice

if TYPE_CHECKING:
    from smartbutler.voice.generation import GenerationTracker
    from smartbutler.voice.player.base import BaseAudioPlayer

logger = get_logger(__name__)


class TTSOutputAdapter(OutputAdapter):
    """TTS 输出适配器 — 实现 OutputAdapter 接口,内部调用 TTS + AudioPlayer。

    Usage:

        # 生产:真实 TTS + Player
        tts = EdgeTTSImpl()
        player = PygameAudioPlayer()
        adapter = TTSOutputAdapter(tts=tts, player=player, voice=ZH_DEFAULT_VOICE)

        # 单测:Fake
        adapter = TTSOutputAdapter(tts=FakeTTS(), player=FakeAudioPlayer())

        # AnswerRouter 注入
        router = StrategyChainAnswerRouter(
            registry=DeviceRegistry([adapter]),
            strategies=[...],
        )
    """

    def __init__(
        self,
        tts: BaseTTS,
        player: BaseAudioPlayer | None = None,
        voice: TTSVoice | None = None,
        device_id: str = "tts_output",
        block_while_speaking: bool = True,
        generation_tracker: GenerationTracker | None = None,
        blocking: bool = True,
        play_lock_timeout: float = 30.0,
    ) -> None:
        """构造 TTSOutputAdapter。

        Args:
            tts: TTS 实例(BaseTTS 实现)。
            player: 音频播放器(BaseAudioPlayer 实现),None=只生成音频不播放。
            voice: 默认音色,None=用 TTS 默认音色。
            device_id: 设备 ID(OutputAdapter 接口需要)。
            block_while_speaking: 是否在播放时阻塞后续 push。
                True=语音期间忽略新指令;False=立即处理新指令(可能打断)。
            generation_tracker: 🆕 2026-11-10 用户输入代次追踪器(L2 打断用)。
                **必须与 VoiceAdapter / EventBus 用同一个实例**。
                播报前用它判断"这条回复是否已过时"。
                None → 不做 L2 检查(行为与改造前一致)。
            blocking: 🆕 2026-11-11 是否**阻塞等待播放完成**。
                True(默认)=``push()`` 等到音频播完才返回(老语义)。
                False=``push()`` 投递后立即返回,播放跑在后台任务里。

                ⚠️ 为什么要这个开关:
                ``AnswerRouter.route()`` 会 ``await adapter.push()``,
                而 EventBus 消费循环是串行的 —— 阻塞式播放会让
                **整个事件总线卡在播放上**(10~14 秒),后续事件全部积压,
                表现为"管家依次回复了之前的几个问题"+"回复很慢"。

                生产语音场景应该用 ``False``。
            play_lock_timeout: 🆕 2026-11-11 非阻塞模式下等待播放锁的超时(秒)。
                超时则放弃这条回复(它通常已经不是最新的了)。
                None → 用默认值 30 秒。
        """
        self._tts = tts
        self._player = player
        self._voice = voice or TTSVoice(id="zh-CN-XiaoxiaoNeural", lang="zh-CN")
        self._device_id = device_id
        self._block_while_speaking = block_while_speaking
        self._generation_tracker = generation_tracker
        self._blocking = blocking
        self._play_lock_timeout = (
            play_lock_timeout if play_lock_timeout is not None else 30.0
        )

        # 播放锁:防止同时播放多段音频
        self._speaking_lock = asyncio.Lock()
        self._is_speaking = False

        # 🆕 2026-11-11:后台播放任务集合(非阻塞模式)。
        # 保留引用避免被 GC —— 后台任务没人 await,只靠 event loop 弱引用。
        self._background_tasks: set[asyncio.Task] = set()

        # 🆕 2026-11-11 (L3 fix):播放代次仲裁。
        #
        # ## 要解决的问题
        # 用户短时间连说 A/B/C/D,回复排队。打断 D 后,管家却播了 B。
        #
        # ## 根因
        # 旧逻辑用「锁是否被持有」判断能不能播:
        #     if self._speaking_lock.locked(): return   ← 新回复被直接丢弃!
        #
        # 但"锁被持有"只说明"**有人在播**",不代表"**播的是哪一代**"。
        # 场景:
        #     B 正在播(锁 held) → 用户说 D → D 到达 → 锁还 held → D 被丢弃 ❌
        #     → 打断后没人播 D,用户听到的是 B 的残骸
        #
        # ## 新逻辑:用代次比较代替锁检查
        #     新代次 > 当前播放代次 → 打断当前,播新的
        #     新代次 < 当前播放代次 → 丢弃(旧的不该再播)
        #
        # 这样"D 打断 B"就变成"新代次 D > B → 打断 B → 播 D" ✅
        #
        #: 当前正在播放的回复代次(0 = 没在播)
        self._playing_generation = 0
        #: 已被打断作废的代次水位线(<= 它的回复一律不播)
        self._playback_watermark = 0

    @property
    def device_id(self) -> str:
        """OutputAdapter 接口:设备 ID。"""
        return self._device_id

    def _is_reply_stale(self, reply: ButlerReply) -> bool:
        """判断这条回复是否已过时(L2)。

        场景:LLM 算了 10 秒,期间用户又说了新话 → 这条回复对应的
        已经不是用户当前的诉求了,播出来只会让人困惑("我不想听这个")。

        Args:
            reply: 待播报的回复(``metadata["generation"]`` 带代次号)。

        Returns:
            True = 已过时,不该播。
        """
        tracker = self._generation_tracker
        if tracker is None:
            return False
        generation = reply.generation
        if generation <= 0:
            # 没有代次信息(非语音事件 / 老路径)→ 不做判断
            return False
        return tracker.is_stale(generation)

    async def push(self, reply: ButlerReply) -> None:
        """推送 TTS 语音。

        Args:
            reply: ButlerReply,content 字段是要 TTS 的文本。

        Raises:
            TTSOutputError: TTS 或播放异常。
        """
        if not reply.content or not reply.content.strip():
            logger.debug("TTSOutputAdapter received empty content, skipping")
            return

        # 🆕 2026-11-10 (L2):播报前检查这条回复是否已过时。
        #
        # 场景:LLM 算了 10 秒,期间用户又说了新话 → 这条回复已经不对题了,
        # 播出来只会让人困惑("我不想听这个")。
        #
        # 放在 TTS 生成**之前** —— 过期回复连音频都不生成,省时省钱。
        if self._is_reply_stale(reply):
            tracker = self._generation_tracker
            if tracker is not None:
                tracker.note_dropped_speech()
            logger.info(
                "TTSOutputAdapter 跳过过期回复",
                generation=reply.generation,
                latest_seq=(
                    self._generation_tracker.latest_seq()
                    if self._generation_tracker is not None
                    else 0
                ),
                content=reply.content[:50],
            )
            return

        # 🆕 2026-11-11 (L3 fix):播放代次仲裁 —— 替代原来的"锁检查"。
        #
        # ## 为什么要换掉"锁检查"
        # 旧逻辑:
        #     if self._speaking_lock.locked(): return
        # "锁被持有"只说明"有人在播",不知道"播的是哪一代"。
        # 打断后新回复到达,锁还没释放 → **新回复被直接丢弃** ❌
        # 这就是"打断后管家播的是 B 而不是 D"的根因。
        #
        # ## 新逻辑
        #     新代次 > 当前播放代次 → 打断当前,播新的
        #     新代次 < 当前播放代次 → 丢弃(旧的已经不该播了)
        #
        # 无代次信息时(非语音路径)退化为原来的锁语义。
        generation = reply.generation
        if generation > 0:
            if generation <= self._playback_watermark:
                # 已被更新的回复打断过 → 这条是旧的,丢弃
                logger.info(
                    "TTSOutputAdapter 丢弃被打断的旧回复",
                    generation=generation,
                    watermark=self._playback_watermark,
                    content=reply.content[:50],
                )
                return

            # ⚠️ 用 ``_playing_generation`` 判断"有没有在播",**不用** ``_is_speaking``。
            #
            # 原因(非阻塞模式):``_is_speaking`` 由后台任务在**真正开始播**时才置位。
            # 而 ``push()`` 里做仲裁时,后台任务可能还没跑起来 →
            # ``_is_speaking`` 还是 False → 仲裁会误判"没人在播" → 漏打断。
            #
            # ``_playing_generation`` 在 ``push()`` 里就同步设置了(见下),
            # 语义是"当前占用播放位的是哪一代" —— 0 = 没人占。
            if self._playing_generation > 0 and generation <= self._playing_generation:
                # 正在播的更新 → 这条更旧,丢弃
                logger.info(
                    "TTSOutputAdapter 丢弃过期回复(正在播更新的)",
                    generation=generation,
                    playing_generation=self._playing_generation,
                    content=reply.content[:50],
                )
                return

            if self._playing_generation > 0 and generation > self._playing_generation:
                # 打断当前,播新的
                logger.info(
                    "TTSOutputAdapter 打断当前播报",
                    playing_generation=self._playing_generation,
                    new_generation=generation,
                )
                # 推进水位线:当前播的这条被作废
                self._playback_watermark = self._playing_generation
                if self._player is not None:
                    self._player.interrupt()

            # ⚠️ 同步占用播放位(不等后台任务)。
            #
            # 这一行必须在**投递时**执行,不能等后台任务开始播 ——
            # 否则连续两条回复会在后台任务启动前都通过仲裁,
            # 造成"两条同时播"。
            self._playing_generation = generation
        elif self._block_while_speaking and self._speaking_lock.locked():
            # 无代次信息 → 退化为原语义:播放中忽略新指令
            logger.debug("TTSOutputAdapter waiting for previous speech to finish")
            return
        elif not self._block_while_speaking and self._speaking_lock.locked():
            # 无代次信息 + 非阻塞模式 → 打断当前
            logger.debug("TTSOutputAdapter interrupting current speech")
            if self._player is not None:
                self._player.interrupt()

        # 🆕 2026-11-11 (L4):非阻塞投递模式。
        #
        # ## 要解决的问题
        # ``AnswerRouter.route()`` 会 ``await adapter.push()``,
        # 而 ``push()`` 会一直等到**音频播完**(10~14 秒)才返回。
        # 而 EventBus 的消费循环是**串行 await** 的 →
        # **播放期间整个事件总线被卡住**,后续事件全部积压。
        #
        # 用户看到的现象(2026-11-11 实测日志):
        #     15:32:29  "后天是星期几" 的 LLM 算完 → 开始播
        #     15:32:32  用户问"大后天是星期几" → 进队列,但没人处理
        #     15:32:40  前一条播完 → 才开始处理"大后天"
        #     15:32:56  又播完一条
        # → 管家依次回复了两个答案,而且每个都慢了十几秒。
        #
        # ## 解决方式
        # 播放放到**后台任务**里跑,``push()`` 立即返回。
        # EventBus 消费循环不再被播放阻塞 → 新事件能立刻被处理。
        #
        # ## 为什么安全
        # 代次仲裁已经在**上面同步完成**了:
        #   - 这条要不要播(过期就丢弃)—— 已判定
        #   - 要不要打断当前 —— 已判定并已调 ``player.interrupt()``
        # 后台任务只负责"把已经决定要播的内容播出去"。
        # 后到的更新回复会再次打断它(代次仲裁),不会串台。
        if not self._blocking:
            self._spawn_background_play(reply, generation)
            return

        await self._play_reply(reply, generation)

    def _spawn_background_play(self, reply: ButlerReply, generation: int) -> None:
        """把播放丢到后台任务(非阻塞模式用)。

        Args:
            reply: 要播的回复。
            generation: 该回复的代次号(0 = 无代次)。
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:  # pragma: no cover - 不在事件循环里
            return

        async def _runner() -> None:
            try:
                # ⚠️ 加超时保护。
                #
                # 正常路径:前一条被打断 → 立刻释放锁 → 这里马上拿到。
                # 异常路径:前一条的播放没响应 interrupt(比如 player 实现有问题)
                # → 一直等锁 → 这条回复永远播不出来。
                #
                # 超时后直接放弃这条(它已经不是最新的了),不阻塞后续。
                try:
                    await asyncio.wait_for(
                        self._play_reply(reply, generation),
                        timeout=self._play_lock_timeout,
                    )
                except TimeoutError:
                    logger.warning(
                        "TTSOutputAdapter 等待播放锁超时,放弃这条回复",
                        generation=generation,
                        content=reply.content[:50],
                    )
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "TTSOutputAdapter background play error",
                    error=str(exc),
                    content=reply.content[:50],
                    exc_info=True,
                )

        task = loop.create_task(_runner())
        # 保留引用,避免被 GC(后台任务不 await 就没人持有)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def _play_reply(self, reply: ButlerReply, generation: int) -> None:
        """真正播一条回复(持播放锁)。

        Args:
            reply: 要播的回复。
            generation: 该回复的代次号(0 = 无代次)。
        """
        async with self._speaking_lock:
            self._is_speaking = True
            try:
                logger.debug(
                    "TTSOutputAdapter speaking",
                    content=reply.content[:50],
                    user_id=reply.user_id,
                )

                # 1. TTS 生成音频流
                audio_stream = self._tts.speak(reply.content, voice=self._voice)

                # 2. 播放音频流
                if self._player:
                    # 🆕 2026-11-01 (Phase 7.6.1): 用 play_gated 而不是裸 play。
                    #
                    # 这是 **Agent 正常回复的播放路径**(走 AnswerRouter →
                    # TTSOutputAdapter → player)。如果不加门控,管家说话时
                    # 麦克风会把管家自己的声音录进声纹。
                    await self._player.play_gated(audio_stream)
                else:
                    # 没有播放器:只生成音频流(测试用)
                    async for _ in audio_stream:
                        pass

                logger.debug("TTSOutputAdapter finished speaking")
            except Exception as e:
                # 注意:这里必须用 structlog 的 kwargs 写法。
                # 若用 stdlib logging.getLogger,`error=` 会被当成 Logger._log() 的
                # 非法参数抛 TypeError,反而把下面这行真正的原始异常给掩盖掉。
                logger.error(
                    "TTSOutputAdapter error",
                    error=str(e),
                    content=reply.content[:50],
                    exc_info=True,
                )
                raise TTSOutputError(f"TTS output failed: {e}") from e
            finally:
                self._is_speaking = False
                # 🆕 2026-11-11:只有"当前播的还是我"时才清空。
                #
                # 如果我在播的时候被更新的回复打断了,``_playing_generation``
                # 已经被对方改成新代次了 → 这里不能清,否则会把新代次擦掉,
                # 导致后来的旧回复又可能被放行。
                if generation <= 0 or generation == self._playing_generation:
                    self._playing_generation = 0

    async def supports(self, reply: ButlerReply) -> bool:
        """OutputAdapter 接口:本适配器支持文本转语音。"""
        return True

    async def close(self) -> None:
        """释放资源。"""
        # 🆕 2026-11-11:先停掉后台播放任务,再关 TTS/player。
        #
        # 顺序很重要:后台任务还在跑的话,``player.close()`` 会
        # 把它正在用的声卡关掉 → 报错。
        if self._background_tasks:
            for task in list(self._background_tasks):
                task.cancel()
            # 等它们真的结束(忽略 CancelledError)
            await asyncio.gather(
                *self._background_tasks,
                return_exceptions=True,
            )
            self._background_tasks.clear()

        if self._tts:
            await self._tts.close()
        if self._player:
            await self._player.close()


class TTSOutputError(Exception):
    """TTS 输出异常。"""
    pass


__all__ = ["TTSOutputAdapter", "TTSOutputError"]
