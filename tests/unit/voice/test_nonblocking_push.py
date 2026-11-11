"""TTSOutputAdapter 非阻塞投递模式的测试。

## 要解决的问题(2026-11-11)

用户连续问两个问题("后天是星期几"、"大后天是星期几"),管家**依次回了两个答案**,
而且每个回复都慢了 10~14 秒。

### 根因

``AnswerRouter.route()`` 会 ``await adapter.push()``,
而 ``push()`` 阻塞式播放会一直等到**音频播完**才返回。
EventBus 的消费循环是**串行 await** 的 →

    15:32:29  "后天" 的 LLM 算完 → route() → await push() → 开始播
    15:32:32  用户问"大后天" → 事件进队列,但消费循环被播放卡住
    15:32:40  "后天" 播完 → push() 返回 → 才开始处理"大后天"
    15:32:56  "大后天" 播完

→ 依次回了两个答案,而且都慢了十几秒。

### 修复

非阻塞模式:播放跑在后台任务,``push()`` 投递后立即返回。
"""

from __future__ import annotations

import asyncio

import pytest

from smartbutler.server.adapters import ButlerReply
from smartbutler.voice.adapter.tts_output_adapter import TTSOutputAdapter


class SlowTTS:
    """假 TTS:每个 chunk 之间 sleep,模拟真实 TTS 的耗时。"""

    def __init__(self, chunks: int = 50, delay: float = 0.05) -> None:
        self.chunks = chunks
        self.delay = delay
        self.calls: list[str] = []

    async def speak(self, text: str, voice=None):
        self.calls.append(text)
        for _ in range(self.chunks):
            await asyncio.sleep(self.delay)
            yield b"AUDIO"

    async def close(self) -> None:
        pass


class SlowPlayer:
    """假播放器:play 耗时,记录被打断次数。"""

    def __init__(self, play_time: float = 1.0) -> None:
        self.play_time = play_time
        self.interrupt_count = 0
        self.played: list[str] = []
        self._interrupted = False
        self._current = ""

    async def play(self, stream) -> None:
        async for _ in stream:
            if self._interrupted:
                break
            await asyncio.sleep(self.play_time)
        self.played.append(self._current)

    async def play_gated(self, stream) -> None:
        self._current = getattr(stream, "_sb_text", "")
        await self.play(stream)

    def interrupt(self) -> None:
        self.interrupt_count += 1
        self._interrupted = True

    async def close(self) -> None:
        pass


def _reply(text: str, generation: int) -> ButlerReply:
    return ButlerReply(
        content=text,
        user_id="u1",
        source="proactive",
        metadata={"generation": generation},
    )


class TestNonBlockingPush:
    """非阻塞投递。"""

    @pytest.mark.asyncio
    async def test_push_returns_immediately(self) -> None:
        """⚠️ 核心回归:push() 不等播放完成就返回。"""
        player = SlowPlayer(play_time=2.0)
        tts = SlowTTS(chunks=50, delay=0.05)
        adapter = TTSOutputAdapter(tts=tts, player=player, blocking=False)

        loop = asyncio.get_running_loop()
        t0 = loop.time()
        await adapter.push(_reply("测试", 1))
        elapsed = loop.time() - t0

        assert elapsed < 0.5, (
            f"push() 阻塞了 {elapsed:.2f}s —— 播放不该阻塞投递"
        )

        await adapter.close()

    @pytest.mark.asyncio
    async def test_second_push_not_blocked_by_first_playback(self) -> None:
        """⚠️ 核心回归:第一条还在播时,第二条 push() 也能立即返回。"""
        player = SlowPlayer(play_time=2.0)
        tts = SlowTTS(chunks=50, delay=0.05)
        adapter = TTSOutputAdapter(tts=tts, player=player, blocking=False)

        await adapter.push(_reply("第一条", 1))
        await asyncio.sleep(0.1)  # 让第一条开始播

        loop = asyncio.get_running_loop()
        t0 = loop.time()
        await adapter.push(_reply("第二条", 2))
        elapsed = loop.time() - t0

        assert elapsed < 0.5, (
            f"第二条 push() 阻塞了 {elapsed:.2f}s —— 播放不该阻塞投递"
        )

        await adapter.close()

    @pytest.mark.asyncio
    async def test_newer_generation_interrupts_older_in_background(self) -> None:
        """新代次打断后台正在播的旧代次。"""
        player = SlowPlayer(play_time=2.0)
        tts = SlowTTS(chunks=50, delay=0.05)
        adapter = TTSOutputAdapter(tts=tts, player=player, blocking=False)

        await adapter.push(_reply("旧", 100))
        await asyncio.sleep(0.15)
        await adapter.push(_reply("新", 200))
        await asyncio.sleep(0.15)

        assert player.interrupt_count >= 1, "新代次应打断正在播的旧代次"

        await adapter.close()

    @pytest.mark.asyncio
    async def test_older_generation_dropped_in_background(self) -> None:
        """旧代次在非阻塞模式下也要被丢弃。"""
        player = SlowPlayer(play_time=2.0)
        tts = SlowTTS(chunks=50, delay=0.05)
        adapter = TTSOutputAdapter(tts=tts, player=player, blocking=False)

        await adapter.push(_reply("新", 200))
        await asyncio.sleep(0.05)
        # 旧代次 → 应被丢弃(不进 TTS)
        await adapter.push(_reply("旧", 100))
        await asyncio.sleep(0.15)

        assert "旧" not in tts.calls, f"旧代次不该生成 TTS,实际: {tts.calls}"

        await adapter.close()

    @pytest.mark.asyncio
    async def test_stale_reply_dropped_before_tts(self) -> None:
        """过期回复连 TTS 都不生成。"""
        player = SlowPlayer()
        tts = SlowTTS(chunks=1, delay=0.0)
        adapter = TTSOutputAdapter(tts=tts, player=player, blocking=False)

        await adapter.push(_reply("新的", 200))
        await asyncio.sleep(0.05)
        await adapter.push(_reply("旧的", 100))
        await asyncio.sleep(0.1)

        assert tts.calls == ["新的"], f"只有最新该播,实际: {tts.calls}"

        await adapter.close()

    @pytest.mark.asyncio
    async def test_close_cancels_background_tasks(self) -> None:
        """close() 要取消后台任务,不能留悬挂任务。"""
        player = SlowPlayer(play_time=5.0)
        tts = SlowTTS(chunks=200, delay=0.05)
        adapter = TTSOutputAdapter(tts=tts, player=player, blocking=False)

        await adapter.push(_reply("测试", 1))
        await asyncio.sleep(0.1)

        await adapter.close()

        assert not adapter._background_tasks, "close() 后不该有残留后台任务"


class TestBlockingModeUnchanged:
    """阻塞模式行为不变(向后兼容)。"""

    @pytest.mark.asyncio
    async def test_blocking_mode_waits_for_playback(self) -> None:
        """默认 blocking=True → push() 等播放完成。"""
        player = SlowPlayer(play_time=0.3)
        tts = SlowTTS(chunks=2, delay=0.0)
        adapter = TTSOutputAdapter(tts=tts, player=player, blocking=True)

        loop = asyncio.get_running_loop()
        t0 = loop.time()
        await adapter.push(_reply("测试", 1))
        elapsed = loop.time() - t0

        assert elapsed >= 0.3, f"阻塞模式应等待播放完成,实际 {elapsed:.2f}s"

    @pytest.mark.asyncio
    async def test_blocking_mode_default(self) -> None:
        """默认就是阻塞模式。"""
        adapter = TTSOutputAdapter(tts=SlowTTS(), player=SlowPlayer())
        assert adapter._blocking is True
