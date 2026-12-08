"""ButlerServer — 总线层主类（Phase 7.1）。

## 职责

把 ButlerOrchestrator + EventBus + InputAdapter/OutputAdapter 装到一起,
对外只暴露 4 个高层入口:

| 方法 | 用途 |
|---|---|
| ``start()`` | 启动 EventBus consumer + 注入 adapter sink + 启动 scheduler |
| ``stop()`` | 优雅关闭 |
| ``submit_reactive(sub)`` | Reactive 入口(用户主动说话)|
| ``submit_proactive(sub)`` | Proactive 入口(事件触发主动循环)|

## 关键不变性

1. ``submit_reactive`` 必须是 async(因为里头调 orchestrator.ainvoke)
2. 多个 OutputAdapter 并联广播(任一抛异常不影响其他)
3. EventBus 抛异常 → 降级 silent(不能挂 server)
4. Proactive 触发 ProactiveResult.silent → 不下发到 OutputAdapter(沉默优先)

## Phase 7.1 范围(简化)

- EventBus 用 ``InMemoryEventBus``
- Proactive 通道先只挂"占位"consumer(接到事件就 publish 给 EventBus,
  便于后续 EventTrigger 接管)
- Reactive 通道直接走 orchestrator.ainvoke
- 没有真实 EventTrigger 也不影响 dev_chat 用
"""
from __future__ import annotations

import asyncio
import inspect
from datetime import UTC, datetime
from typing import Any

import structlog

from smartbutler.events.core.event import BaseEvent, EventPriority, EventSource
from smartbutler.events.core.event_bus import EventBus
from smartbutler.events.core.normalizer import EventNormalizer
from smartbutler.events.core.reply_metadata import event_metadata as _event_metadata
from smartbutler.events.core.trigger import EventTrigger
from smartbutler.events.routing.answer_router import AnswerRouter
from smartbutler.server.adapters import (
    ButlerReply,
    InputAdapter,
    OutputAdapter,
    ProactiveSubmission,
    ReactiveSubmission,
)
from smartbutler.server.bus import InMemoryEventBus
from smartbutler.thinking.loop.orchestrator import ButlerOrchestrator

_logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


class ServerConfig:
    """Server 运行配置(Phase 7.1 + 7.4 扩展)。"""

    __slots__ = (
        "event_bus",
        "enable_event_bus",
        "auto_subscribe_proactive",
        # 🆕 7.4:Normalizer + Trigger
        "normalizer",
        "trigger",
        "enable_normalizer",
        "enable_trigger",
        "normalizer_window_sec",
        "trigger_max_per_minute",
    )

    def __init__(
        self,
        *,
        event_bus: EventBus | None = None,
        enable_event_bus: bool = True,
        auto_subscribe_proactive: bool = True,
        # 🆕 7.4 字段
        normalizer: EventNormalizer | None = None,
        trigger: EventTrigger | None = None,
        enable_normalizer: bool = True,
        enable_trigger: bool = True,
        normalizer_window_sec: float = 5.0,
        trigger_max_per_minute: int = 20,
    ) -> None:
        """
        Args:
            event_bus: 注入的事件总线(默认 InMemoryEventBus)。
            enable_event_bus: 是否启用 EventBus(关掉时 Server 只走直接入口)。
            auto_subscribe_proactive: start() 时是否自动注册 Proactive 消费者
                (把 EventBus 上的事件转给 ProactiveLoop)。
            normalizer: 🆕 7.4 注入的 EventNormalizer(默认 None → DedupNormalizer())。
            trigger: 🆕 7.4 注入的 EventTrigger(默认 None → DefaultEventTrigger(orchestrator=...))。
                ⚠️ 必须在 ButlerServer.__init__ 之后用 server.set_trigger(...) 注入,
                因为 trigger 依赖 orchestrator,启动时构造比较复杂。
            enable_normalizer: 🆕 7.4 是否启用 Normalizer(关掉时直接走 ProactiveLoop 老逻辑)。
            enable_trigger: 🆕 7.4 是否启用 Trigger(关掉时走老 _on_bus_event 旁路)。
            normalizer_window_sec: 🆕 7.4 DedupNormalizer 默认窗口(秒)。
            trigger_max_per_minute: 🆕 7.4 DefaultEventTrigger 默认限速(条/分钟)。
        """
        self.event_bus = event_bus
        self.enable_event_bus = enable_event_bus
        self.auto_subscribe_proactive = auto_subscribe_proactive
        self.normalizer = normalizer
        self.trigger = trigger
        self.enable_normalizer = enable_normalizer
        self.enable_trigger = enable_trigger
        self.normalizer_window_sec = normalizer_window_sec
        self.trigger_max_per_minute = trigger_max_per_minute


# ---------------------------------------------------------------------------
# ButlerServer
# ---------------------------------------------------------------------------


class ButlerServer:
    """总线层主类。

    用法::

        orch = ButlerOrchestrator(llm=...)
        server = ButlerServer(orchestrator=orch)
        await server.start()
        # 1) 直接入口
        reply = await server.submit_reactive(
            ReactiveSubmission(user_input="你好", user_id="u1")
        )
        # 2) 事件入口
        await server.submit_proactive(
            ProactiveSubmission(topic="device.door.opened", user_id="u1")
        )
        await server.stop()
    """

    def __init__(
        self,
        *,
        orchestrator: ButlerOrchestrator,
        config: ServerConfig | None = None,
        input_adapter: InputAdapter | None = None,
        output_adapters: list[OutputAdapter] | None = None,
    ) -> None:
        """
        Args:
            orchestrator: 已构造的 ButlerOrchestrator(可带 memory / short_term)。
            config: Server 配置(None → 默认开 EventBus + 自动订阅 Proactive)。
            input_adapter: 可选,挂一个输入适配器(repl / HA / 智能音箱)。
            output_adapters: 可选,挂多个输出适配器(广播语义)。
        """
        self._orchestrator = orchestrator
        self._config = config or ServerConfig()
        self._event_bus: EventBus = self._config.event_bus or InMemoryEventBus()
        self._input_adapter: InputAdapter | None = input_adapter
        self._output_adapters: list[OutputAdapter] = list(output_adapters or [])

        # 🆕 7.4:Normalizer + Trigger
        # 延迟注入(因为 trigger 需要 orchestrator)
        self._normalizer: EventNormalizer | None = None
        self._trigger: EventTrigger | None = None

        # 🆕 7.5:AnswerRouter(Proactive 链路用,Reactive 链路不经过)
        # 延迟注入(可选;None → 走老逻辑,广播全部 OutputAdapter)
        self._answer_router: AnswerRouter | None = None

        # 🆕 2026-11-12:是否启用流式播报。
        #
        # True  → Reactive(VOICE)路径走 ``astream_tokens`` → 边生成边播。
        #         收益:首 token(~300ms)就能开始 TTS,不用等整段(~2100ms)。
        # False → 保持老的"整段算完再播"(默认,保证向后兼容)。
        #
        # ⚠️ 流式**不会**让 LLM 并行 —— 还是同一个请求、同一轮对话,
        #    只是把"等全部 token"换成"边收边用"。
        self._stream_enabled = False

        # 内部状态
        self._started = False
        self._stopped = True
        # ProactiveLoop 缓存:按 user_id 复用
        self._proactive_loops: dict[str, Any] = {}

    # ----------------- 高层入口 -----------------

    async def start(self) -> None:
        """启动 server(EventBus + 注入 adapter sink + 自动订阅 Proactive)。"""
        if self._started:
            return  # 幂等
        self._started = True
        self._stopped = False

        # 1) EventBus
        if self._config.enable_event_bus:
            await self._event_bus.start()
            if self._config.auto_subscribe_proactive:
                await self._event_bus.subscribe(
                    "*",
                    self._on_bus_event,
                    consumer_group="butler-server-proactive",
                )

        # 🆕 7.4:Normalizer / Trigger 默认构造
        if self._config.enable_normalizer and self._normalizer is None:
            from smartbutler.events.core.normalizer_dedup import DedupNormalizer
            self._normalizer = DedupNormalizer(
                window_sec=self._config.normalizer_window_sec,
            )
            _logger.info(
                "butler_server.normalizer_initialized",
                type=type(self._normalizer).__name__,
                window_sec=self._config.normalizer_window_sec,
            )
        if self._config.enable_trigger and self._trigger is None:
            from smartbutler.events.core.trigger_default import DefaultEventTrigger
            self._trigger = DefaultEventTrigger(
                orchestrator=self._orchestrator,
                max_per_minute=self._config.trigger_max_per_minute,
            )
            _logger.info(
                "butler_server.trigger_initialized",
                type=type(self._trigger).__name__,
                max_per_minute=self._config.trigger_max_per_minute,
            )

        if self._config.enable_event_bus:
            _logger.info(
                "butler_server.started",
                event_bus=type(self._event_bus).__name__,
                output_count=len(self._output_adapters),
                has_input=self._input_adapter is not None,
                has_normalizer=self._normalizer is not None,
                has_trigger=self._trigger is not None,
                has_answer_router=self._answer_router is not None,  # 🆕 7.5
            )
        else:
            _logger.info(
                "butler_server.started event_bus_disabled",
                output_count=len(self._output_adapters),
                has_input=self._input_adapter is not None,
                has_answer_router=self._answer_router is not None,  # 🆕 7.5
            )

        # 2) Input adapter
        if self._input_adapter is not None:
            self._input_adapter.set_sink(
                submit_reactive=self.submit_reactive,
                submit_proactive=self._on_proactive_from_adapter,
            )
            await self._input_adapter.start()

    async def stop(self) -> None:
        """优雅关闭。"""
        # 🆕 2026-11-02: 记忆系统的关停**不依赖 _started** ——
        # 记忆系统可能已装配并启动了后台调度器,但 server 还没 start
        # (或 start 失败)。调度器跑着不关 = 进程退出时残留后台任务。
        await self._stop_memory_system()

        if not self._started:
            return  # 幂等
        if self._stopped:
            return
        self._stopped = True
        if self._input_adapter is not None:
            await self._input_adapter.stop()
        if self._config.enable_event_bus:
            await self._event_bus.stop()
        self._started = False
        _logger.info("butler_server.stopped")

    async def _stop_memory_system(self) -> None:
        """停掉记忆系统(task judge 后台调度器)。失败只 warn。"""
        memory_system = getattr(self._orchestrator, "memory_system", None)
        if memory_system is None:
            return
        try:
            await memory_system.stop()
        except Exception as e:  # noqa: BLE001
            _logger.warning("butler_server.memory_stop_failed err=%s", e)

    async def submit_reactive(self, sub: ReactiveSubmission) -> ButlerReply:
        """Reactive 入口 — 用户主动说话 / 智能音箱识别 / REPL 输入。

        走 ``ButlerOrchestrator.ainvoke``,失败降级到错误答复(不挂 server)。
        """
        try:
            from datetime import datetime

            spoken_at = sub.spoken_at or datetime.now(UTC)
            text = await self._orchestrator.ainvoke(
                sub.user_input,
                user_id=sub.user_id,
                session_id=sub.session_id,
                parent_agent=sub.parent_agent,
                spoken_at=spoken_at,
            )
            reply = ButlerReply(
                content=text,
                user_id=sub.user_id,
                session_id=sub.session_id,
                source="reactive",
                metadata=dict(sub.metadata),
            )
        except Exception as exc:  # noqa: BLE001
            _logger.error(
                "butler_server.submit_reactive.error",
                error=str(exc),
                exc_type=type(exc).__name__,
                user_id=sub.user_id,
            )
            reply = ButlerReply(
                content=f"[error] {exc}",
                user_id=sub.user_id,
                session_id=sub.session_id,
                source="reactive",
            )
        await self._dispatch_reply(reply)
        return reply

    async def submit_proactive(self, sub: ProactiveSubmission) -> None:
        """Proactive 入口 — 外部设备 / 定时器 / 智能音箱唤醒。

        内部行为:
        1. 把 ProactiveSubmission 包成 BaseEvent,publish 到 EventBus
        2. 已订阅的 consumer(默认就是 server 自己)会调
           :meth:`ButlerOrchestrator.proactive_tick`
        3. 产出的 ProactiveResult 走 OutputAdapter(silent 就不下发)
        """
        try:
            event = self._to_base_event(sub)
        except Exception as exc:  # noqa: BLE001
            _logger.error(
                "butler_server.submit_proactive.to_event_error",
                error=str(exc),
                exc_type=type(exc).__name__,
            )
            return
        if not self._config.enable_event_bus:
            # 关闭 bus 时,直走 ProactiveLoop
            await self._on_bus_event(event)
            return
        try:
            await self._event_bus.publish(event, topic=event.topic)
        except Exception as exc:  # noqa: BLE001
            _logger.error(
                "butler_server.submit_proactive.publish_error",
                error=str(exc),
                exc_type=type(exc).__name__,
            )

    # ----------------- 适配器挂载 -----------------

    def add_output(self, adapter: OutputAdapter) -> None:
        """运行时挂一个输出适配器(广播语义)。"""
        self._output_adapters.append(adapter)

    def set_input(self, adapter: InputAdapter) -> None:
        """运行时换输入适配器(下次 start 生效;若已 start,需要 stop+start 才会拉新 sink)。"""
        self._input_adapter = adapter

    # 🆕 7.4:Normalizer / Trigger 注入方法
    def set_normalizer(self, normalizer: EventNormalizer) -> None:
        """运行时注入 Normalizer(必须在 start() 前调用)。"""
        if self._started:
            _logger.warning("butler_server.set_normalizer after_start ignored")
            return
        self._normalizer = normalizer

    def set_trigger(self, trigger: EventTrigger) -> None:
        """运行时注入 EventTrigger(必须在 start() 前调用)。"""
        if self._started:
            _logger.warning("butler_server.set_trigger after_start ignored")
            return
        self._trigger = trigger

    # 🆕 7.5:AnswerRouter 注入
    def set_answer_router(self, router: AnswerRouter) -> None:
        """运行时注入 AnswerRouter(必须在 start() 前调用)。

        注入后,Proactive 链路(``_on_bus_event`` 拿到的 answer)会先走
        ``AnswerRouter.route()`` 选目标设备;Reactive 链路(``submit_reactive``)不走。

        不注入(默认)→ Proactive 链路保持老逻辑,广播全部 OutputAdapter。
        """
        if self._started:
            _logger.warning("butler_server.set_answer_router after_start ignored")
            return
        self._answer_router = router

    def set_presence_service(
        self, presence_service: PresenceService  # noqa: F821
    ) -> None:
        """运行时注入 PresenceService(给 AnswerRouter 用,7.5 D3)。

        注入只是记录到 server;真正的使用方是 AnswerRouter(由用户
        在构造 AnswerRouter 时注入 PresenceService,这里只是占位
        防止忘记连接)。

        不强制要求注入 —— 不注入时 AnswerRouter 仍可工作(用自己注入的)。
        """
        # 故意不持有,只打日志 + 占位(PresenceService 的真实注入点
        # 在用户构造 ConsoleAnswerRouter 时就完成)
        _logger.info(
            "butler_server.set_presence_service",
            type=type(presence_service).__name__,
            note="presence_service is owned by AnswerRouter, server is just observer",
        )

    def enable_streaming(self, enabled: bool = True) -> None:
        """🆕 2026-11-12:开关流式播报。

        ## 开启后发生什么

        Reactive(VOICE)路径变成:
            ``Trigger.handle_stream()``
            → ``orchestrator.astream_tokens()``(token 级流)
            → 按句切分
            → ``adapter.push_stream()`` → 边生成边播

        ## 收益

        实测(2026-11-11):LLM 整段返回 ~2100ms,首 token ~300~500ms。
        流式让**第一句话**能早 ~1.5 秒开始播。

        ## 不会发生什么

        - ❌ **LLM 不会并行** —— 还是同一个请求、同一轮对话、严格串行。
        - ❌ 上下文不会丢 —— 和普通路径走的是同一个 graph、同一套 checkpointer。
        - ❌ Proactive 路径不变 —— 管家主动说话仍然整段算完再播。

        ## 回退

        任何一环不支持流式(没有 ``astream_tokens`` / adapter 没有
        ``push_stream`` / 选路失败)→ 自动回退到普通流程。

        Args:
            enabled: True=开启,False=关闭。
        """
        self._stream_enabled = enabled
        _logger.info(
            "butler_server.streaming_toggled",
            enabled=enabled,
        )

    # ----------------- 内部 -----------------

    def _to_base_event(self, sub: ProactiveSubmission) -> BaseEvent:
        """ProactiveSubmission → BaseEvent。"""
        try:
            source = EventSource(sub.source)
        except ValueError:
            source = EventSource.DEVICE
        try:
            priority = EventPriority(sub.priority)
        except ValueError:
            priority = EventPriority.NORMAL
        return BaseEvent(
            event_id=f"evt_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S_%f')}_{sub.user_id}",
            source=source,
            topic=sub.topic,
            user_id=sub.user_id,
            timestamp=datetime.now(UTC),
            priority=priority,
            device_id=sub.device_id,
            payload=dict(sub.payload),
        )

    async def _on_proactive_from_adapter(
        self, sub: ProactiveSubmission
    ) -> None:
        """InputAdapter → Proactive 桥接(纯走 submit_proactive)。"""
        await self.submit_proactive(sub)

    async def _on_bus_event(self, event: BaseEvent) -> None:
        """EventBus consumer 默认 handler:🆕 7.4 Normalizer+Trigger / 7.5 AnswerRouter。

        流程:
        1. 归一化(Normalizer)→ None = 丢弃
        2. 限速(Trigger.should_handle)→ False = 丢弃
        3. 处理(Trigger.handle)→ 拿到 answer 文本
        4. 老逻辑(无 Trigger)→ 直接调 proactive_tick(沿用 §0.2 老路径)
        5. 答案空校验
        6. AnswerRouter 选路(7.5,有则走,无则老逻辑 broadcast 全部)
        """
        # 1) Normalizer
        if self._normalizer is not None:
            try:
                normalized = await self._normalizer.normalize(event)
            except Exception as exc:  # noqa: BLE001
                _logger.error(
                    "butler_server.normalizer_error",
                    event_id=event.event_id,
                    error=str(exc),
                    exc_type=type(exc).__name__,
                )
                return  # 归一化失败 = 丢弃(防爆管)
            if normalized is None:
                return  # Normalizer 判定丢弃(dedup)
            event = normalized  # 后续用 normalized
        # 2) Trigger.should_handle(限速)
        if self._trigger is not None:
            try:
                if not await self._trigger.should_handle(event):
                    return  # 限速,丢弃
            except Exception as exc:  # noqa: BLE001
                _logger.error(
                    "butler_server.trigger.should_handle_error",
                    event_id=event.event_id,
                    error=str(exc),
                    exc_type=type(exc).__name__,
                )
                return  # 限速检查失败 = 丢弃

        # 🆕 2026-11-12:流式路径 —— 必须在 Trigger.handle() **之前**分流。
        #
        # ## 为什么要在前面
        # ``Trigger.handle()`` 会调 ``orchestrator.ainvoke()`` 把答案**整个算完**
        # 才返回。等到这里再想流式,答案早算完了 → 没有收益。
        #
        # ## 怎么回退
        # ``handle_stream()`` 返回 None(不支持流式 / Proactive 路径 / 出错)
        # → 继续走下面的普通流程。零破坏。
        if self._stream_enabled:
            try:
                handled = await self._handle_stream(event)
                if handled:
                    return
            except Exception as exc:  # noqa: BLE001
                _logger.error(
                    "butler_server.stream_error",
                    event_id=event.event_id,
                    error=str(exc),
                    exc_type=type(exc).__name__,
                )
                # 流式失败 → 回退到普通流程(继续往下走)

        # 3) Trigger.handle(路由 + 调循环 + 兜底)
        if self._trigger is not None:
            try:
                answer = await self._trigger.handle(event)
            except Exception as exc:  # noqa: BLE001
                # Trigger 内部不抛(不变量),但兜底兜底
                _logger.error(
                    "butler_server.trigger.handle_error",
                    event_id=event.event_id,
                    error=str(exc),
                    exc_type=type(exc).__name__,
                )
                return
        else:
            # 4) 老逻辑:无 Trigger → 直接调 proactive_tick(沿用 §0.2 老路径)
            try:
                result = await self._orchestrator.proactive_tick(
                    event, user_id=event.user_id
                )
            except Exception as exc:  # noqa: BLE001
                _logger.error(
                    "butler_server.bus_event.tick_error",
                    event_id=event.event_id,
                    topic=event.topic,
                    error=str(exc),
                    exc_type=type(exc).__name__,
                )
                return
            # silent → 不下发
            if not getattr(result, "acted", False):
                return
            message = getattr(result, "message", None) or ""
            if not message.strip():
                return
            answer = message
        # 5) 答案空校验(无论走 AnswerRouter 还是老逻辑都跳)
        if not answer or not answer.strip():
            return

        # 6) 🆕 7.5:AnswerRouter 选路(Proactive 链路用,Reactive 不走)
        #    注入 → 走 AnswerRouter.route();不注入 → 老逻辑 broadcast 全部
        if self._answer_router is not None:
            try:
                result = await self._answer_router.route(
                    event, answer, priority=event.priority
                )
            except Exception as exc:  # noqa: BLE001
                _logger.error(
                    "butler_server.answer_router.route_error",
                    event_id=event.event_id,
                    error=str(exc),
                    exc_type=type(exc).__name__,
                )
                return  # AnswerRouter 失败 = 不下发(防爆管)
            # route() 内部已 await push,这里直接结束
            if not result.acted:
                _logger.debug(
                    "butler_server.answer_router.not_acted",
                    event_id=event.event_id,
                    reason=result.silence_reason,
                )
            return

        # 6) 老逻辑:无 AnswerRouter → 走 _dispatch_reply broadcast 全部
        # 🆕 Phase 8:source 按事件源动态选(VOICE → "reactive",其他 → "proactive"),
        #    下游 AnswerRouter / 客户端可据此区分。
        reply_source = "reactive" if event.source == EventSource.VOICE else "proactive"
        reply = ButlerReply(
            content=answer,
            user_id=event.user_id,
            session_id=f"{reply_source}-{event.event_id}",
            source=reply_source,
            related_event_id=event.event_id,
            # 🆕 2026-11-10:带上输入代次(L2 打断用)
            metadata=_event_metadata(event),
        )
        await self._dispatch_reply(reply)

    async def _handle_stream(self, event: BaseEvent) -> bool:
        """🆕 2026-11-12:流式处理一条事件。

        流程:
            Trigger.handle_stream() → 句子流
            → AnswerRouter 选设备(select_adapter)
            → adapter.push_stream(句子流) → 边生成边播

        ## 为什么不先 ``push()`` 再播

        流式的内容是**边生成边播**的,没法先拼一整段。所以:
        1. 先用 ``select_adapter()`` 选好目标设备(和普通 route 同一套策略链)
        2. 再把句子流灌进 adapter

        ## 返回值

            True = 已用流式处理完毕(调用方不要再走普通流程)
            False = 不支持流式 / 没选到设备 → 调用方回退到普通流程

        Args:
            event: 归一化后的事件。

        Returns:
            True = 流式处理完成。
        """
        trigger = self._trigger
        if trigger is None:
            return False

        # 1) 要句子流
        stream = await trigger.handle_stream(event)
        if stream is None:
            return False

        # 2) 选目标设备
        adapter = None
        if self._answer_router is not None:
            selector = getattr(self._answer_router, "select_adapter", None)
            if selector is None:
                # router 不支持选路 → 流式不可用
                # (但句子流已经开了,得消费掉否则 LLM 协程悬挂)
                await _drain(stream)
                return False
            adapter = await selector(event, "", priority=event.priority)
        else:
            # 没有 AnswerRouter → 用第一个 OutputAdapter
            adapter = self._output_adapters[0] if self._output_adapters else None

        if adapter is None:
            _logger.info(
                "butler_server.stream.no_target",
                event_id=event.event_id,
            )
            await _drain(stream)
            return False

        # 3) adapter 要支持 push_stream
        push_stream = getattr(adapter, "push_stream", None)
        if push_stream is None:
            _logger.info(
                "butler_server.stream.adapter_unsupported",
                event_id=event.event_id,
                adapter=type(adapter).__name__,
            )
            await _drain(stream)
            return False

        # 4) 灌进去(播)
        #
        # ⚠️ **必须非阻塞**(2026-11-12)
        #
        # 这一步跑在 EventBus 的**串行 await** 消费循环里。
        # 如果这里 await 整条流 → 播完(10~14 秒)才返回 →
        # **2026-11-11 那个老问题又回来了**:播放期间整个事件总线被卡住,
        # 用户后续说的话全部积压 → 管家依次回了两条。
        #
        # 非阻塞之后:
        # - 句子流交给 adapter 的后台任务
        # - 事件循环立刻释放 → 新事件马上能进
        # - 代次仲裁在 adapter 内部完成,过期内容会被丢弃
        generation = _event_generation(event)
        try:
            # ⚠️ 兼容旧签名:第三方 adapter 的 push_stream 可能没有
            # ``non_blocking`` 参数 → 探测后再决定怎么调。
            if _supports_non_blocking(push_stream):
                await push_stream(stream, generation=generation, non_blocking=True)
            else:
                _logger.info(
                    "butler_server.stream.legacy_signature",
                    event_id=event.event_id,
                    adapter=type(adapter).__name__,
                )
                await push_stream(stream, generation=generation)
        except Exception as exc:  # noqa: BLE001
            _logger.error(
                "butler_server.stream.push_error",
                event_id=event.event_id,
                error=str(exc),
                exc_type=type(exc).__name__,
            )
            return False

        _logger.info(
            "butler_server.stream.done",
            event_id=event.event_id,
            generation=generation,
        )
        return True

    async def _dispatch_reply(self, reply: ButlerReply) -> None:
        """广播给所有 OutputAdapter,任一失败不影响其他。"""
        if not self._output_adapters:
            return
        await asyncio.gather(
            *(self._safe_push(ad, reply) for ad in self._output_adapters),
            return_exceptions=True,
        )

    async def _safe_push(
        self, adapter: OutputAdapter, reply: ButlerReply
    ) -> None:
        try:
            await adapter.push(reply)
        except Exception as exc:  # noqa: BLE001
            _logger.error(
                "butler_server.output_adapter.push_error",
                adapter=type(adapter).__name__,
                error=str(exc),
                exc_type=type(exc).__name__,
            )


# ---------------------------------------------------------------------------
# 工厂方法
# ---------------------------------------------------------------------------


def build_default_server(
    *,
    orchestrator: ButlerOrchestrator,
    output_adapters: list[OutputAdapter] | None = None,
    input_adapter: InputAdapter | None = None,
) -> ButlerServer:
    """便捷工厂:默认 InMemoryEventBus + 给定 adapters。

    单测 / dev_chat 用。
    """
    cfg = ServerConfig(
        event_bus=InMemoryEventBus(),
        enable_event_bus=True,
        auto_subscribe_proactive=True,
    )
    return ButlerServer(
        orchestrator=orchestrator,
        config=cfg,
        input_adapter=input_adapter,
        output_adapters=output_adapters,
    )


__all__ = [
    "ButlerServer",
    "ServerConfig",
    "build_default_server",
]


# ---------------------------------------------------------------------------
# 模块级辅助函数
# ---------------------------------------------------------------------------


def _event_generation(event: BaseEvent) -> int:
    """取事件的输入代次号(0 = 无代次)。

    Args:
        event: 事件。

    Returns:
        代次号;非语音事件返回 0。
    """
    return int(getattr(event, "generation", 0) or 0)


async def _drain(stream: object) -> None:
    """消费掉一个流但不产出任何东西。

    ## 为什么需要

    流式路径放弃时(比如没选到设备),上游的 LLM 流协程还挂着。
    不消费掉的话那个协程永远不结束 → 资源泄漏 + LLM 请求白花。

    Args:
        stream: 异步迭代器(或任何有 ``__aiter__`` 的对象)。
    """
    aiter_ = getattr(stream, "__aiter__", None)
    if aiter_ is None:
        return
    try:
        async for _ in aiter_():
            pass
    except Exception:  # noqa: BLE001
        pass


def _supports_non_blocking(push_stream: object) -> bool:
    """判断 ``push_stream`` 是否支持 ``non_blocking`` 参数。

    ## 为什么需要

    第三方 adapter 可能是旧签名(只有 ``generation``)。
    直接传 ``non_blocking=True`` 会 TypeError → 流式路径整个挂掉。
    所以先探测再决定怎么调。

    Args:
        push_stream: adapter 的 ``push_stream`` 可调用对象。

    Returns:
        True = 支持 ``non_blocking``。
    """
    try:
        signature = inspect.signature(push_stream)
    except (TypeError, ValueError):
        # 签名探测不了(C extension / builtin)→ 保守当作不支持
        return False

    for param in signature.parameters.values():
        if param.name == "non_blocking":
            return True
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            # 有 **kwargs → 一定接受
            return True
    return False
