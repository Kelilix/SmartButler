"""VoiceService — 语音服务启动入口。

整合 ButlerServer + VoiceAdapter + EventBus,提供完整的语音交互服务。

Usage:
    # 开发模式(使用 Fake 组件)
    python -m smartbutler.scripts.voice_service

    # 生产模式(真实硬件)
    python -m smartbutler.scripts.voice_service --no-fake

    # 指定设备
    python -m smartbutler.scripts.voice_service --device-id speaker_01

Architecture:
```
VoiceService
├── ButlerServer
│   ├── ButlerOrchestrator
│   ├── InMemoryEventBus
│   ├── DefaultEventTrigger
│   ├── AnswerRouter (策略链)
│   └── TTSOutputAdapter → VoiceAdapter.speak()
│
└── VoiceAdapter
    ├── MicCapture (sounddevice)
    ├── SileroVAD (torch)
    ├── FunASR (funasr)
    ├── ResemblyzerEmbedder (声纹识别)
    └── wake_word_detector

Events Flow:
    [麦克风] → VoiceAdapter → VoiceEvent → EventBus → EventTrigger
                                                            ↓
                                                    ButlerOrchestrator
                                                            ↓
                                                     AnswerRouter
                                                            ↓
                                                    TTSOutputAdapter
                                                            ↓
                                                    VoiceAdapter.speak()
                                                            ↓
                                                        [音箱播放]
```

Author: SmartButler Team
Date: 2026-10-15
"""

from __future__ import annotations

import asyncio
import logging
import signal
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from smartbutler.config.logging import load_logging_settings
from smartbutler.config.voice import load_voice_settings
from smartbutler.utils import configure_logging

if TYPE_CHECKING:
    pass

# 配置日志。
# 用 configure_logging() 而非 logging.basicConfig():前者会把 structlog 与 stdlib
# 两条管线接到同一个 ProcessorFormatter 上,避免同一次运行出现两种日志格式。
configure_logging(load_logging_settings())
logger = logging.getLogger(__name__)


@dataclass
class VoiceServiceConfig:
    """语音服务配置。

    所有阈值字段的默认值都从 ``.env`` / 环境变量读取(前缀 ``SMARTBUTLER_VOICE_``),
    命令行参数会覆盖 env 值(优先级: CLI > env > dataclass 默认)。

    例如 ``.env`` 里写::

        SMARTBUTLER_VOICE_VAD_THRESHOLD=0.005
        SMARTBUTLER_VOICE_SILENCE_TIMEOUT_MS=2000
        SMARTBUTLER_VOICE_MAX_SEGMENT_DURATION_MS=15000

    启动时直接生效, 不需要改代码。
    """

    # 设备信息
    device_id: str = "speaker_01"
    user_id: str = "gaotianyu"

    # 组件模式
    use_fakes: bool = True  # 开发模式

    # TTS 配置
    tts_impl: Literal["edge", "piper"] = "edge"
    tts_voice_id: str = "zh-CN-XiaoxiaoNeural"  # EdgeTTS 中文女声

    # 声纹配置
    embedder_impl: Literal["resemblyzer", "ecapa"] = "resemblyzer"

    # 唤醒词配置
    wake_word: str = "hey_butler"
    wake_energy_threshold: float = 0.0  # 0=任何声音都触发

    # 音频参数(默认值由 env 注入, 见 __post_init__)
    sample_rate: int = 16000
    silence_timeout_ms: int = 1500
    max_segment_duration_ms: int = 30000
    vad_threshold: float = 0.02
    #: 🆕 2026-11-10:L1/L2 代次过期宽松窗口(秒)。0=严格模式。
    stale_window_seconds: float = 0.0
    #: 🆕 2026-11-19:播放锁等待超时(秒)。兜底用,正常走抢占不会等到它。
    play_lock_timeout_seconds: float = 30.0

    def __post_init__(self) -> None:
        """从 .env / 环境变量读取默认值(只在 dataclass 默认值时生效)。

        命令行参数解析后会显式覆盖这些字段, 所以 CLI 优先级最高。
        """
        settings = load_voice_settings()
        # 只在 dataclass 默认值时填入, 避免覆盖 CLI/显式传入的值。
        # ⚠️ 这几个哨兵值必须和上面 dataclass 字段默认值严格一致,
        # 否则会出现"显式传了值却被 env 覆盖"的诡异行为。
        _default_vad = 0.02
        _default_silence = 1500
        _default_max_segment = 30000
        _default_stale_window = 0.0
        _default_play_lock_timeout = 30.0
        if self.vad_threshold == _default_vad:
            self.vad_threshold = settings.vad_threshold
        if self.silence_timeout_ms == _default_silence:
            self.silence_timeout_ms = settings.silence_timeout_ms
        if self.max_segment_duration_ms == _default_max_segment:
            self.max_segment_duration_ms = settings.max_segment_duration_ms
        if self.stale_window_seconds == _default_stale_window:
            self.stale_window_seconds = settings.stale_window_seconds
        if self.play_lock_timeout_seconds == _default_play_lock_timeout:
            self.play_lock_timeout_seconds = settings.play_lock_timeout_seconds


async def create_voice_service(config: VoiceServiceConfig):
    """创建语音服务。"""
    from smartbutler.emotion.personality.bootstrap import build_orchestrator
    from smartbutler.events.routing import (
        DeviceRegistry,
        SimplePresenceService,
        build_default_chain_answer_router,
    )
    from smartbutler.server.bus import InMemoryEventBus
    from smartbutler.server.runtime import ButlerServer
    from smartbutler.voice.adapter.config import VoiceAdapterConfig
    from smartbutler.voice.adapter.tts_output_adapter import TTSOutputAdapter
    from smartbutler.voice.adapter.voice_adapter import VoiceAdapter
    from smartbutler.voice.generation import GenerationTracker
    from smartbutler.voice.tts.base import TTSVoice

    logger.info("=" * 60)
    logger.info("SmartButler Voice Service 启动中...")
    logger.info(f"  设备ID: {config.device_id}")
    logger.info(f"  用户ID: {config.user_id}")
    logger.info(f"  开发模式: {config.use_fakes}")
    logger.info(f"  TTS: {config.tts_impl}")
    logger.info(f"  声纹: {config.embedder_impl}")
    logger.info("=" * 60)

    # 1. 创建语音组件
    logger.info("[1/5] 初始化语音组件...")

    capture, vad, asr, tts, player, embedder, wake_word = _create_voice_components(config)

    # 2. 创建 TTS 音色配置
    tts_voice = TTSVoice(
        id=config.tts_voice_id,
        lang="zh-CN",
        gender="female",
    )

    # 3. 构造 VoiceAdapterConfig
    voice_config = VoiceAdapterConfig(
        device_id=config.device_id,
        user_id=config.user_id,
        capture=capture,
        vad=vad,
        asr=asr,
        tts=tts,
        player=player,
        embedder=embedder,
        wake_word_detector=wake_word,
        tts_voice=tts_voice,
        sample_rate=config.sample_rate,
        silence_timeout_ms=config.silence_timeout_ms,
        max_segment_duration_ms=config.max_segment_duration_ms,
    )

    # 4. 创建 EventBus
    logger.info("[2/5] 初始化事件总线...")
    # 🆕 2026-11-10:代次追踪器(L1/L2 打断)。
    #
    # **必须与 VoiceAdapter 共用同一个实例** —— VoiceAdapter 负责分配代次,
    # EventBus / ButlerServer 负责判断是否过期。
    #
    # stale_window_seconds: 宽松过期窗口(秒)。
    #   0   = 严格模式(任何新输入都让旧回复作废)
    #   >0  = 只有"最近该窗口内的新输入"才作废旧回复
    #         (避免用户 30 秒前随口一句"嗯"就把等了 10s 的回复丢掉)
    generation_tracker = GenerationTracker(
        stale_window_seconds=config.stale_window_seconds,
    )
    logger.info(
        "代次追踪器: stale_window=%.1fs (%s)",
        config.stale_window_seconds,
        "严格模式" if config.stale_window_seconds <= 0 else "宽松模式",
    )

    event_bus = InMemoryEventBus(generation_tracker=generation_tracker)

    # 5. 创建 VoiceAdapter
    logger.info("[3/5] 初始化 VoiceAdapter...")

    # 🆕 Phase 7.6: 初始化 SQLite 声纹注册表（持久化）
    from pathlib import Path

    from smartbutler.events.routing.speaker_registry_sqlite import (
        SQLiteSpeakerRegistry,
    )

    speaker_registry: SQLiteSpeakerRegistry | None = None
    if embedder is not None:
        try:
            speaker_registry = SQLiteSpeakerRegistry(
                embedder=embedder,
                db_path=Path("data/speakers.db"),
            )
            await speaker_registry.start()
            registered_count = len(await speaker_registry.list_members())
            logger.info(
                "  ✓ SQLiteSpeakerRegistry (已加载 %d 个家庭成员声纹)", registered_count
            )
        except Exception as e:
            logger.error("  ✗ SQLiteSpeakerRegistry 初始化失败: %s", e)
            speaker_registry = None

    voice_adapter = VoiceAdapter(
        config=voice_config,
        event_bus=event_bus,
        speaker_registry=speaker_registry,  # 🆕 Phase 7.6: 接入声纹识别
        generation_tracker=generation_tracker,  # 🆕 2026-11-10: L1/L2 打断
    )

    # 🆕 Phase 7.6: 把 voice_adapter 和 speaker_registry 注入到 enroll_speaker Tool
    # 让 LLM 调 Tool 时能触发现实麦克风采集和声纹持久化
    try:
        from smartbutler.capabilities.tools.voice import (
            set_speaker_registry,
            set_voice_adapter,
        )

        set_voice_adapter(voice_adapter)
        if speaker_registry is not None:
            set_speaker_registry(speaker_registry)
        logger.info("  ✓ enroll_speaker Tool 已就绪")
    except Exception as e:
        logger.warning("  ⚠ enroll_speaker Tool 注入失败: %s", e)

    # 🆕 2026-11-01: 声纹自动注册(用户决策:"按A,自动注册")。
    #
    # 链路:
    #   采集够 3 句 → VoiceAdapter._fire_enrollment_complete
    #              → 本回调 → VoiceprintEnrollmentService
    #              → find_best_match 判"更新 or 新建" → 落库
    #
    # 关键:这一步在**后台**完成,不阻塞 LLM —— LLM 那轮对话早就返回了。
    #
    # 🆕 Phase 9: 注册成功后顺便把这个人**绑定到记忆图节点**。
    # 用可变容器延迟取 memory_system —— 回调定义在记忆系统装配**之前**,
    # 但实际执行时(采集完成)记忆系统早已就绪。
    graph_binding_holder: dict[str, object] = {}
    if speaker_registry is not None and embedder is not None:
        try:
            from smartbutler.capabilities.tools.voice.enroll_speaker import (
                take_pending_context,
            )
            from smartbutler.events.routing.voiceprint_enrollment import (
                VoiceprintEnrollmentService,
            )

            enrollment_service = VoiceprintEnrollmentService(
                registry=speaker_registry,
                embedder=embedder,
            )

            async def _on_enrollment_complete(
                segments: list[tuple[np.ndarray, int]],
            ) -> None:
                """采集完成 → 自动注册/更新声纹(后台)→ TTS 播报结果。

                🆕 2026-11-01 (Phase 7.6.1): 注册完成后**播报一次**结果。

                用户决策:"采集期间不需要逐句播报,采集开始前一次播报,
                采集后播报记住了" —— 所以这里播报最终结果即可。

                注意:这段 TTS 在采集模式**之外**播放,所以不会被录进声纹;
                而且 player 的回声门控会保护后续的正常对话。
                """
                ctx = take_pending_context()
                result = await enrollment_service.enroll_from_segments(
                    segments,
                    display_name=ctx.get("display_name"),
                    known_user_id=ctx.get("user_id"),
                )
                logger.info(
                    "🆔 声纹自动注册完成: status=%s user_id=%s display_name=%s similarity=%.4f",
                    result.status,
                    result.user_id,
                    result.display_name,
                    result.similarity,
                )

                # 🔊 播报结果(用户反馈闭环)
                name = result.display_name or ctx.get("display_name") or "你"
                if result.status in ("registered", "updated"):
                    if result.sample_count and result.sample_count < 3:
                        await voice_adapter.speak(
                            f"记住了，{name}。不过你说得有点少，"
                            f"以后多说说会更准。"
                        )
                    else:
                        await voice_adapter.speak(f"记住了，{name}。以后我能听出是你了。")
                else:
                    await voice_adapter.speak(
                        "抱歉，没听清，方便再说一次吗？"
                    )

                # 🆕 Phase 9: 绑定到记忆图节点。
                #
                # ⚠️ **同名消歧在这里做不了** —— 采集完成时用户已经不在
                # 对话里了,没法问"是不是这个人"。所以这里只做**安全路径**:
                # 图里没有同名节点 → 直接建节点(声纹锚定)。
                # 图里有同名节点 → 跳过,留给对话中的 `resolve_person`
                # tool 走两步确认流程(那里有用户在场)。
                await _bind_voice_to_graph(
                    graph_binding_holder.get("binding"),
                    user_id=result.user_id,
                    display_name=result.display_name or name,
                )

            voice_adapter.set_enrollment_callback(_on_enrollment_complete)
            logger.info("  ✓ 声纹自动注册已启用")
        except Exception as e:
            logger.warning("  ⚠ 声纹自动注册初始化失败: %s", e)

    # 6. 创建 TTSOutputAdapter (实现 OutputAdapter 接口)
    logger.info("[4/5] 初始化 TTS 输出适配器...")
    tts_output_adapter = TTSOutputAdapter(
        tts=tts,
        player=player,
        voice=tts_voice,
        device_id=config.device_id,
        # 🆕 2026-11-10:同一个 tracker → 播报前能判断回复是否已过时(L2)
        generation_tracker=generation_tracker,
        # 🆕 2026-11-11 (L4):非阻塞投递。
        #
        # 为什么必须非阻塞:
        #   AnswerRouter.route() 会 await adapter.push(),
        #   而 push() 阻塞式播放会一直等到**音频播完**(10~14 秒)。
        #   EventBus 消费循环是串行的 → 播放期间整个事件总线被卡住。
        #
        #   实测现象(2026-11-11):
        #     用户问"后天是星期几" → 管家开始播
        #     用户问"大后天是星期几" → 进队列,但没人处理
        #     前一条播完 → 才开始处理后一条 → 管家依次回了两个答案
        #
        # 非阻塞后:播放跑在后台,事件处理不再被卡住。
        # 代次仲裁保证只有最新的会被播出。
        blocking=False,
        # 🆕 2026-11-19:播放锁超时兜底走配置(默认 30s,正常走抢占不会等到它)。
        play_lock_timeout=config.play_lock_timeout_seconds,
    )

    # 7. 创建 DeviceRegistry + AnswerRouter
    logger.info("[5/5] 初始化路由...")
    device_registry = DeviceRegistry([tts_output_adapter])
    presence_service = SimplePresenceService()
    answer_router = build_default_chain_answer_router(
        registry=device_registry,
        presence_service=presence_service,
    )

    # 8. 创建 ButlerOrchestrator (需要 LLM)
    logger.info("创建管家大脑...")
    llm = None
    llm_settings = None
    try:
        from smartbutler.capabilities.llm.factory import create_llm
        from smartbutler.config.llm import load_llm_settings

        llm_settings = load_llm_settings()
        llm = create_llm(llm_settings)
        # 🆕 2026-11-09: 走 build_orchestrator —— 自动注入 Personality。
        #
        # ⚠️ 之前这里直接 `ButlerOrchestrator(llm=llm, llm_settings=llm_settings)`,
        #    **没传 personality** → `self._personality is None` →
        #    `personality_block` 渲染成空串 → `ButlerPromptBuilder` 回落
        #    到内置的通用 `_BUTLER_PERSONA`("你是 SmartButler 管家…")。
        # 结果:用户配置的"英国贵族管家(杰贝兹)"人设**完全没生效**。
        orchestrator = build_orchestrator(llm=llm, llm_settings=llm_settings)
        logger.info("  LLM: %s / %s", llm_settings.provider, llm_settings.model)
    except Exception as e:
        logger.warning("LLM 初始化失败: %s", e)
        logger.warning("  将使用模拟 Orchestrator")
        orchestrator = _create_mock_orchestrator()

    # 8.5 🆕 2026-11-02: 装配记忆系统
    #
    # 之前记忆系统的所有组件(短库/长库/task 索引/调度器/自动抽取/升格)
    # **从来没有被创建过** —— 它们各自有单测,但线上进程里没有实例,
    # 所以长期记忆不写不读、短期 task 摘要也不注入 prompt。
    #
    # 现在统一在这里装配。失败不阻断启动(记忆挂了管家还能聊天)。
    memory_system = await _build_memory_system(llm, speaker_registry)
    if memory_system is not None:
        # 🆕 Phase 9: 把图的声纹绑定器交给声纹采集回调。
        # 采集完成时 → 绑定到图节点(见 ``_bind_voice_to_graph``)。
        graph_binding_holder["binding"] = getattr(memory_system, "graph_binding", None)
        attach = getattr(orchestrator, "attach_memory_system", None)
        if callable(attach):
            attach(memory_system)
            memory_system.start()
            logger.info("  ✓ 记忆系统已就绪")
        else:
            logger.warning("  ⚠ orchestrator 不支持 attach_memory_system,跳过注入")
    else:
        logger.warning("  ⚠ 记忆系统装配失败,本次运行无记忆能力")

    # 9. 创建 ButlerServer
    # 🐛 修复:必须把同一个 event_bus 传给 server,否则 voice_adapter 发布的事件
    #    server 收不到(各自有不同的 InMemoryEventBus 实例)
    from smartbutler.server.runtime import ServerConfig

    server_config = ServerConfig(
        event_bus=event_bus,  # 关键:用上面 voice_adapter 用的同一个 bus
        enable_event_bus=True,
        auto_subscribe_proactive=True,
    )
    server = ButlerServer(
        orchestrator=orchestrator,
        config=server_config,
    )
    server.set_answer_router(answer_router)

    # 🆕 2026-11-12:开启流式播报。
    #
    # ## 收益
    # 实测(2026-11-11):LLM 整段返回 ~2100ms,首 token ~300~500ms。
    # 流式让第一句话能早 ~1.5 秒开始播。
    #
    # ## 不会让 LLM 并行
    # 还是同一个请求、同一轮对话、严格串行 —— 只是把
    # "等全部 token 再播"换成"边收边用"。上下文不会丢。
    #
    # ## 回退
    # 任何一环不支持流式 → 自动回退到普通流程。
    server.enable_streaming(True)

    return voice_adapter, server, event_bus, speaker_registry


async def _bind_voice_to_graph(
    binding: object,
    *,
    user_id: str,
    display_name: str,
) -> None:
    """🆕 Phase 9: 声纹注册成功后绑定到记忆图节点。

    🆕 Phase 9 C: 优先认领同名无声纹节点(对话里先建的"妈妈"等名字锚点),
    保住已有边;只有同名都已绑声纹时才建区分节点。
    对话中的同名消歧仍走 ``resolve_person`` tool(那里用户在场可问)。

    失败只记日志 —— 图是增强层,不该让声纹注册流程失败。

    Args:
        binding: :class:`VoiceBinding` 实例;None = 图未启用。
        user_id: 声纹 user_id。
        display_name: 名字。
    """
    if binding is None or not user_id:
        return
    try:
        outcome = await binding.bind(  # type: ignore[attr-defined]
            user_id=user_id,
            display_name=display_name,
            confirm=False,  # ⚠️ 不询问 → 同名时建区分节点
        )
        logger.info(
            "🗺 声纹已绑定到记忆图: status=%s node_id=%s",
            outcome.status,
            outcome.node_id,
        )
    except Exception as e:  # noqa: BLE001
        logger.warning("⚠ 声纹绑定到图失败: %s", e)


async def _build_memory_system(llm: object, speaker_registry: object) -> object | None:
    """装配记忆系统(2026-11-02)。

    失败返回 ``None`` —— 记忆是增强能力,不该让语音服务起不来。

    Args:
        llm: LLM 实例(给 judge / 评分 / 摘要用);None → 降级到规则模式。
        speaker_registry: 声纹注册表(用于把 user_id 解析成显示名)。

    Returns:
        :class:`~smartbutler.emotion.memory.wiring.MemorySystem` 或 None。
    """
    try:
        from smartbutler.config.memory import load_memory_settings
        from smartbutler.emotion.memory.wiring import build_memory_system

        settings = load_memory_settings()

        # 显示名解析器:user_id → "高天禹"/"妈妈"
        # 声纹库的 get() 是 async,而召回渲染是同步的 —— 这里预取一份
        # 快照存进 dict,渲染时查表。
        name_map = await _load_speaker_names(speaker_registry)

        def _resolve(user_id: str) -> str:
            return name_map.get(user_id, user_id)

        system = await build_memory_system(
            settings,
            llm=llm,
            name_resolver=_resolve,
            # 🆕 2026-12-03:把声纹档案库传进去,激活 PersonResolver 的
            # **路径 A(声纹档案命中)**。
            #
            # 效果:对话里提到"张伟"时,若张伟已录声纹,解析到
            # ``person:spk_xxx``(复用他的节点和边),而不是按名字
            # 新建一个 ``person:name:<hash("张伟")>`` 和他分裂。
            speaker_registry=speaker_registry,
        )
        return system
    except Exception as e:  # noqa: BLE001
        logger.warning("记忆系统装配失败: %s", e)
        return None


async def _load_speaker_names(speaker_registry: object) -> dict[str, str]:
    """预取声纹库里的 user_id → display_name 映射。

    Args:
        speaker_registry: 声纹注册表(可能为 None)。

    Returns:
        ``{user_id: display_name}``;取不到返回空 dict。
    """
    if speaker_registry is None:
        return {}
    try:
        members = await speaker_registry.list_members()  # type: ignore[attr-defined]
    except Exception as e:  # noqa: BLE001
        logger.debug("声纹成员读取失败(忽略): %s", e)
        return {}
    out: dict[str, str] = {}
    for m in members or []:
        uid = getattr(m, "user_id", "") or ""
        name = getattr(m, "display_name", "") or ""
        if uid and name:
            out[uid] = name
    return out


def _create_voice_components(config: VoiceServiceConfig):
    """创建语音组件。"""
    if config.use_fakes:
        return _create_fake_components(config)
    else:
        return _create_real_components(config)


def _create_fake_components(config: VoiceServiceConfig):
    """创建 Fake 组件(开发模式)。"""

    from smartbutler.voice.asr.funasr import FakeASR
    from smartbutler.voice.capture.mic_capture import FakeMicCapture
    from smartbutler.voice.player.pygame_player import FakeAudioPlayer
    from smartbutler.voice.speaker.resemblyzer import FakeSpeakerEmbedder
    from smartbutler.voice.tts.edge_tts import FakeTTS
    from smartbutler.voice.vad.silero import FakeVAD
    from smartbutler.voice.wake_word.simple import SimpleWakeWordDetector

    logger.info("  使用 Fake 组件(开发模式)")

    capture = FakeMicCapture([
        # 模拟 1 秒音频
    ])
    vad = FakeVAD(is_speech_values=[True, True, False, False])
    asr = FakeASR(text="测试命令", confidence=0.95)
    tts = FakeTTS(chunk=b"FAKE_AUDIO_DATA")
    player = FakeAudioPlayer()
    embedder = FakeSpeakerEmbedder()
    wake_word = SimpleWakeWordDetector(
        keyword=config.wake_word,
        energy_threshold=config.wake_energy_threshold,
    )

    return capture, vad, asr, tts, player, embedder, wake_word


def _create_real_components(config: VoiceServiceConfig):
    """创建真实组件(生产模式)。"""
    from smartbutler.voice.asr.funasr import FunASR
    from smartbutler.voice.capture.mic_capture import MicCapture
    from smartbutler.voice.speaker.ecapa import EcapaTdnnEmbedder
    from smartbutler.voice.speaker.resemblyzer import ResemblyzerEmbedder
    from smartbutler.voice.tts.edge_tts import EdgeTTSImpl
    from smartbutler.voice.vad.silero import SileroVAD
    from smartbutler.voice.wake_word.simple import SimpleWakeWordDetector

    logger.info("  使用真实组件(生产模式)")

    # 音频采集
    try:
        # 透传 --device 参数(让用户能指定 KPods SE 等)
        mic_device = getattr(config, "mic_device", None)
        # 默认开启自动增益(对耳机麦克风/小音量麦克风很有用)
        capture = MicCapture(device_index=mic_device, auto_gain=True, gain_target_rms=0.1)
        if mic_device is not None:
            logger.info("  ✓ MicCapture (sounddevice, device=%d, auto_gain=ON)", mic_device)
        else:
            logger.info("  ✓ MicCapture (sounddevice, default, auto_gain=ON)")
    except Exception as e:
        logger.error("  ✗ MicCapture 失败: %s", e)
        capture = None

    # VAD(用 --vad-threshold 调灵敏度;默认 0.02,实测兼顾检出率与静默判定)
    try:
        vad_threshold = getattr(config, "vad_threshold", 0.02)
        vad = SileroVAD(threshold=vad_threshold)
        # ⚠️ 必须用 %.4f:%.2f 会把 0.005 四舍五入成 "0.01",
        # 与顶部 "VAD threshold: 0.0050" 自相矛盾,导致误判实际生效值。
        logger.info("  ✓ SileroVAD (torch, threshold=%.4f)", vad_threshold)
    except Exception as e:
        logger.error("  ✗ SileroVAD 失败: %s", e)
        vad = None

    # ASR
    try:
        asr = FunASR()
        logger.info("  ✓ FunASR")
    except Exception as e:
        logger.error("  ✗ FunASR 失败: %s", e)
        asr = None

    # TTS
    if config.tts_impl == "edge":
        try:
            tts = EdgeTTSImpl()
            logger.info("  ✓ EdgeTTS")
        except Exception as e:
            logger.error("  ✗ EdgeTTS 失败: %s", e)
            tts = None
    else:
        logger.warning("  Piper TTS 需要模型文件,请手动配置")
        tts = None

    # 播放器:优先 pygame,失败降级到 winsound(Windows 标准库,零依赖)
    player = _create_player()

    # 声纹识别
    if config.embedder_impl == "resemblyzer":
        try:
            embedder = ResemblyzerEmbedder()
            logger.info("  ✓ ResemblyzerEmbedder")
        except Exception as e:
            logger.error("  ✗ ResemblyzerEmbedder 失败: %s", e)
            embedder = None
    else:
        try:
            embedder = EcapaTdnnEmbedder()
            logger.info("  ✓ EcapaTdnnEmbedder")
        except Exception as e:
            logger.error("  ✗ EcapaTdnnEmbedder 失败: %s", e)
            embedder = None

    # 唤醒词
    wake_word = SimpleWakeWordDetector(
        keyword=config.wake_word,
        energy_threshold=config.wake_energy_threshold,
    )
    logger.info("  ✓ SimpleWakeWordDetector (任何声音都触发)")

    return capture, vad, asr, tts, player, embedder, wake_word


def _create_player():
    """智能创建播放器。

    选型顺序(按「能否打断」优先级):

    1. **waveOut**(Windows):✅ **支持打断** —— ``waveOutReset`` 能立即停声,
       是实现 barge-in(用户插嘴→管家立刻闭嘴)的唯一选择。
    2. **winsound**(Windows):标准库零依赖,但 ``PlaySound`` 同步阻塞且
       **无法中途打断** —— 只作为 waveOut 不可用时的降级。
    3. **pygame**(全平台):``Sound.stop()`` 能打断,但 Python 3.14 上
       没有预编译 wheel(最高 cp313),装不上。

    🆕 2026-11-11 (L3):waveOut 提升为首选。
    """
    # 1) Windows:优先 waveOut(唯一支持打断的)
    if sys.platform == "win32":
        try:
            from smartbutler.voice.player.waveout_player import WaveOutAudioPlayer

            player = WaveOutAudioPlayer()
            logger.info("  ✓ WaveOutAudioPlayer (支持打断,winmm.dll)")
            return player
        except Exception as e:
            logger.warning("  ⚠ WaveOutAudioPlayer 不可用: %s", e)

        # waveOut 失败 → 降级 winsound(不支持打断)
        try:
            from smartbutler.voice.player.winsound_player import WinsoundAudioPlayer

            player = WinsoundAudioPlayer()
            logger.info("  ✓ WinsoundAudioPlayer (Windows 标准库,不支持打断)")
            return player
        except Exception as e:
            logger.warning("  ⚠ WinsoundAudioPlayer 不可用: %s", e)

        # Windows 上都失败,再试 pygame
        try:
            from smartbutler.voice.player.pygame_player import PygameAudioPlayer

            player = PygameAudioPlayer()
            logger.info("  ✓ PygameAudioPlayer (pygame)")
            return player
        except Exception as e:
            logger.warning("  ⚠ PygameAudioPlayer 不可用: %s", e)

    # 2) 非 Windows:只能用 pygame
    else:
        try:
            from smartbutler.voice.player.pygame_player import PygameAudioPlayer

            player = PygameAudioPlayer()
            logger.info("  ✓ PygameAudioPlayer (pygame)")
            return player
        except Exception as e:
            logger.warning("  ⚠ PygameAudioPlayer 不可用: %s", e)

    # 3) 都失败了
    logger.error("  ✗ 所有播放器都不可用!")
    logger.error("    建议: Windows 用 waveOut(标准库);其他平台 pip install pygame")
    return None


def _create_mock_orchestrator():
    """创建模拟 Orchestrator(无 LLM 时使用)。"""

    class MockOrchestrator:
        async def ainvoke(self, text, **kwargs):
            return f"[模拟回复] 你说的是: {text}"

        async def proactive_tick(self, event, **kwargs):
            class Result:
                acted = True
                message = f"[模拟主动] 事件: {event.topic}"
            return Result()

    return MockOrchestrator()


async def run_voice_service(config: VoiceServiceConfig):
    """运行语音服务。"""
    voice_adapter, server, event_bus, speaker_registry = await create_voice_service(config)

    # 启动 Server
    await server.start()
    logger.info("ButlerServer 已启动")

    # 启动 VoiceAdapter
    await voice_adapter.start()
    logger.info("VoiceAdapter 已启动")

    logger.info("")
    logger.info("=" * 60)
    logger.info("SmartButler Voice Service 运行中!")
    logger.info("=" * 60)
    logger.info("")
    logger.info("按 Ctrl+C 停止服务")
    logger.info("")

    # 运行主循环
    running = True

    def signal_handler():
        nonlocal running
        running = False

    # 设置信号处理
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, signal_handler)
        except NotImplementedError:
            # Windows 不支持 add_signal_handler
            pass

    try:
        # 启动 VoiceAdapter 主循环
        voice_task = asyncio.create_task(voice_adapter.run())

        # 保持运行
        while running:
            await asyncio.sleep(1)

    except asyncio.CancelledError:
        logger.info("服务被取消")
    finally:
        logger.info("正在停止服务...")

        # 停止 VoiceAdapter
        voice_task.cancel()
        try:
            await voice_task
        except asyncio.CancelledError:
            pass

        await voice_adapter.stop()

        # 🆕 Phase 7.6: 关闭 SQLite 声纹注册表
        if speaker_registry is not None:
            try:
                await speaker_registry.stop()
                logger.info("  ✓ SQLiteSpeakerRegistry 已关闭")
            except Exception as e:
                logger.warning("  ⚠ SQLiteSpeakerRegistry 关闭失败: %s", e)

        # 停止 Server
        await server.stop()

        logger.info("服务已停止")


def main():
    """命令行入口。"""
    import argparse

    parser = argparse.ArgumentParser(description="SmartButler Voice Service")
    parser.add_argument("--device-id", default="speaker_01", help="设备 ID")
    parser.add_argument("--user-id", default="gaotianyu", help="用户 ID")
    parser.add_argument(
        "--no-fake",
        action="store_true",
        help="使用真实硬件(而非 Fake 组件)",
    )
    parser.add_argument(
        "--tts",
        choices=["edge", "piper"],
        default="edge",
        help="TTS 实现",
    )
    parser.add_argument(
        "--embedder",
        choices=["resemblyzer", "ecapa"],
        default="resemblyzer",
        help="声纹识别实现",
    )
    parser.add_argument("--wake-word", default="hey_butler", help="唤醒词")
    parser.add_argument(
        "--energy-threshold",
        type=float,
        default=0.0,
        help="唤醒能量阈值(0-1, 0=任何声音都触发)",
    )
    parser.add_argument(
        "--vad-threshold",
        type=float,
        default=None,  # None → 用 .env / dataclass 默认值
        help=(
            "VAD 语音概率阈值(0-1, 默认从 .env SMARTBUTLER_VOICE_VAD_THRESHOLD 读取, "
            "默认 0.02)。越低越敏感。"
            "⚠️ 不要低于 0.01:会把静音误判成语音,导致永远等不到静默、碎片回复。"
        ),
    )
    parser.add_argument(
        "--silence-timeout-ms",
        type=int,
        default=None,
        help=(
            "静音超时(毫秒)。连续静音超过此时长 → flush buffer 送 ASR。"
            "默认从 .env SMARTBUTLER_VOICE_SILENCE_TIMEOUT_MS 读取(1500)。"
        ),
    )
    parser.add_argument(
        "--max-segment-ms",
        type=int,
        default=None,
        help=(
            "单段最大时长(毫秒)。即使用户不停说话, 超过此时长也强制 flush。"
            "默认从 .env SMARTBUTLER_VOICE_MAX_SEGMENT_DURATION_MS 读取(30000)。"
            "⚠️ 这是硬切:调小会把长句拆成两半,产生碎片回复。"
        ),
    )
    parser.add_argument(
        "--stale-window-seconds",
        type=float,
        default=None,
        help=(
            "代次过期宽松窗口(秒),0=严格模式。"
            "默认从 .env SMARTBUTLER_VOICE_STALE_WINDOW_SECONDS 读取(0)。"
            "严格模式:用户说了任何新话,旧回复都不播。"
            "宽松模式(>0):只有'最近该窗口内'说了新话才打断旧回复 —— "
            "避免用户随口一句'嗯'让等了 10 秒的回复白白作废。"
        ),
    )
    parser.add_argument(
        "--device",
        type=int,
        default=None,
        help="音频输入设备 ID(默认=系统默认。用 --list-devices 查看可用设备)",
    )
    parser.add_argument(
        "--play-lock-timeout-seconds",
        type=float,
        default=None,
        help=(
            "播放锁等待超时(秒)。默认从 .env SMARTBUTLER_VOICE_PLAY_LOCK_TIMEOUT_SECONDS 读取(30)。"
            "正常走抢占不会等到它,只是 player 卡死时的兜底。"
        ),
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="列出所有音频输入/输出设备后退出",
    )

    args = parser.parse_args()

    # 列出设备后退出
    if args.list_devices:
        from smartbutler.scripts.mic_test import list_devices as _list_devices
        asyncio.run(_list_devices())
        return

    config = VoiceServiceConfig(
        device_id=args.device_id,
        user_id=args.user_id,
        use_fakes=not args.no_fake,
        tts_impl=args.tts,
        embedder_impl=args.embedder,
        wake_word=args.wake_word,
        wake_energy_threshold=args.energy_threshold,
    )

    # CLI 参数优先级最高: 用 None 判断"用户没传"才覆盖
    if args.vad_threshold is not None:
        config.vad_threshold = args.vad_threshold  # type: ignore[attr-defined]
    if args.silence_timeout_ms is not None:
        config.silence_timeout_ms = args.silence_timeout_ms  # type: ignore[attr-defined]
    if args.max_segment_ms is not None:
        config.max_segment_duration_ms = args.max_segment_ms  # type: ignore[attr-defined]
    if args.stale_window_seconds is not None:
        config.stale_window_seconds = args.stale_window_seconds  # type: ignore[attr-defined]
    if args.play_lock_timeout_seconds is not None:
        config.play_lock_timeout_seconds = args.play_lock_timeout_seconds  # type: ignore[attr-defined]

    config.mic_device = args.device  # type: ignore[attr-defined]

    # 打印生效配置(让用户看到 .env 是否真的起作用了)
    logger.info(
        "  VAD threshold:    %s",
        f"{config.vad_threshold:.4f} (env=SMARTBUTLER_VOICE_VAD_THRESHOLD)",
    )
    logger.info(
        "  Silence timeout:  %sms (env=SMARTBUTLER_VOICE_SILENCE_TIMEOUT_MS)",
        config.silence_timeout_ms,
    )
    logger.info(
        "  Max segment:      %sms (env=SMARTBUTLER_VOICE_MAX_SEGMENT_DURATION_MS)",
        config.max_segment_duration_ms,
    )
    logger.info(
        "  Stale window:     %s (env=SMARTBUTLER_VOICE_STALE_WINDOW_SECONDS)",
        (
            "严格模式(任何新输入都丢弃旧回复)"
            if config.stale_window_seconds <= 0
            else f"{config.stale_window_seconds:.1f}s 宽松模式"
        ),
    )
    logger.info(
        "  Play lock timeout: %.1fs (env=SMARTBUTLER_VOICE_PLAY_LOCK_TIMEOUT_SECONDS)",
        config.play_lock_timeout_seconds,
    )

    # 🆕 2026-11-11:延迟提示。
    #
    # 用户反馈"回复慢",实测延迟构成(2026-11-11 日志):
    #     VAD 静音等待  1500ms  ← 最大的一块,可通过 env 调
    #     声纹识别       160ms
    #     记忆召回       180ms  ← 已并行化
    #     LLM 首轮      ~2100ms
    #
    # 静音等待是唯一"纯浪费"的一段 —— 用户说完后必须干等。
    # 900ms 对中文连续说话足够(句间停顿通常 300~500ms)。
    if config.silence_timeout_ms > 900:
        logger.info(
            "  💡 延迟提示:     静音等待 %sms 是当前最大延迟源,"
            " 调到 900 可省 %sms (env=SMARTBUTLER_VOICE_SILENCE_TIMEOUT_MS)",
            config.silence_timeout_ms,
            config.silence_timeout_ms - 900,
        )

    asyncio.run(run_voice_service(config))


if __name__ == "__main__":
    main()
