"""ButlerServer 流式播报分支的测试(2026-11-12)。

## 要验证什么

1. 开启流式 → Reactive 路径走 ``handle_stream`` → ``push_stream``
2. 关闭流式 → 保持老的"整段算完再 push"
3. 不支持流式 → **自动回退**,不报错
4. **LLM 不会并行** —— 流式路径仍然只有一次 LLM 调用
"""

from __future__ import annotations

import asyncio

import pytest

from smartbutler.server.adapters import ButlerReply, OutputAdapter
from smartbutler.server.runtime import ButlerServer, ServerConfig


class _StreamingAdapter(OutputAdapter):
    """支持 push_stream 的 adapter。"""

    def __init__(self) -> None:
        self.pushed: list[str] = []
        self.streamed: list[list[str]] = []
        self.stream_calls = 0
        self.non_blocking_flags: list[bool] = []

    @property
    def device_id(self) -> str:
        return "test_device"

    async def push(self, reply: ButlerReply) -> None:
        self.pushed.append(reply.content)

    async def push_stream(
        self,
        sentences,
        *,
        generation: int = 0,
        non_blocking: bool = False,
    ) -> None:
        self.stream_calls += 1
        self.non_blocking_flags.append(non_blocking)
        collected = []
        async for s in sentences:
            collected.append(s)
        self.streamed.append(collected)


class _PlainAdapter(OutputAdapter):
    """不支持 push_stream 的 adapter(只有 push)。"""

    def __init__(self) -> None:
        self.pushed: list[str] = []

    @property
    def device_id(self) -> str:
        return "plain_device"

    async def push(self, reply: ButlerReply) -> None:
        self.pushed.append(reply.content)


class _FakeTrigger:
    """可控的 trigger。"""

    def __init__(self, *, stream: list[str] | None, answer: str = "整段答案") -> None:
        self._stream = stream
        self._answer = answer
        self.handle_calls = 0
        self.stream_calls = 0

    async def should_handle(self, event) -> bool:
        return True

    async def handle(self, event) -> str | None:
        self.handle_calls += 1
        return self._answer

    async def handle_stream(self, event):
        self.stream_calls += 1
        if self._stream is None:
            return None
        sentences = self._stream

        async def gen():
            for s in sentences:
                yield s

        return gen()


class _FakeOrchestrator:
    """占位 orchestrator。"""

    async def proactive_tick(self, event, *, user_id=None):
        raise AssertionError("不该走到 proactive_tick")


def _make_event():
    """造一个 VoiceEvent(command 类)。"""
    from datetime import datetime

    from smartbutler.events.core.event import EventPriority, EventSource
    from smartbutler.events.protocol.voice_event import VoiceAction, VoiceEvent

    return VoiceEvent(
        topic="voice.command",
        timestamp=datetime.now(),
        action=VoiceAction.COMMAND,
        user_id="u1",
        device_id="speaker_01",
        asr_text="今天星期几",
        source=EventSource.VOICE,
        priority=EventPriority.NORMAL,
        generation=42,
    )


class TestServerStreaming:
    """ButlerServer 流式分支。"""

    @pytest.mark.asyncio
    async def test_streaming_path_used_when_enabled(self) -> None:
        """开启流式 → 走 push_stream,不走 push。"""
        adapter = _StreamingAdapter()
        trigger = _FakeTrigger(stream=["第一句。", "第二句。"])
        server = ButlerServer(
            orchestrator=_FakeOrchestrator(),  # type: ignore[arg-type]
            config=ServerConfig(enable_event_bus=False),
        )
        server._trigger = trigger  # type: ignore[assignment]
        server._output_adapters = [adapter]
        server.enable_streaming(True)

        await server._on_bus_event(_make_event())

        assert adapter.stream_calls == 1, "应走流式"
        assert adapter.pushed == [], "不该再走普通 push"
        assert adapter.streamed == [["第一句。", "第二句。"]]

    @pytest.mark.asyncio
    async def test_normal_path_when_streaming_disabled(self) -> None:
        """关闭流式 → 保持老的整段 push。"""
        adapter = _StreamingAdapter()
        trigger = _FakeTrigger(stream=["流式句子。"], answer="整段答案")
        server = ButlerServer(
            orchestrator=_FakeOrchestrator(),  # type: ignore[arg-type]
            config=ServerConfig(enable_event_bus=False),
        )
        server._trigger = trigger  # type: ignore[assignment]
        server._output_adapters = [adapter]
        server.enable_streaming(False)

        await server._on_bus_event(_make_event())

        assert adapter.stream_calls == 0, "不该走流式"
        assert adapter.pushed == ["整段答案"], "该走普通 push"

    @pytest.mark.asyncio
    async def test_fallback_when_stream_unsupported(self) -> None:
        """⚠️ 核心:trigger 不支持流式 → 自动回退到普通流程。"""
        adapter = _StreamingAdapter()
        trigger = _FakeTrigger(stream=None, answer="回退答案")
        server = ButlerServer(
            orchestrator=_FakeOrchestrator(),  # type: ignore[arg-type]
            config=ServerConfig(enable_event_bus=False),
        )
        server._trigger = trigger  # type: ignore[assignment]
        server._output_adapters = [adapter]
        server.enable_streaming(True)

        await server._on_bus_event(_make_event())

        assert trigger.handle_calls == 1, "应回退到 handle()"
        assert adapter.pushed == ["回退答案"]
        assert adapter.stream_calls == 0

    @pytest.mark.asyncio
    async def test_fallback_when_adapter_has_no_push_stream(self) -> None:
        """⚠️ 核心:adapter 不支持 push_stream → 自动回退。

        这时句子流已经被创建了,必须**消费掉**否则 LLM 协程悬挂。
        """
        adapter = _PlainAdapter()
        trigger = _FakeTrigger(stream=["不该播。"], answer="回退答案")
        server = ButlerServer(
            orchestrator=_FakeOrchestrator(),  # type: ignore[arg-type]
            config=ServerConfig(enable_event_bus=False),
        )
        server._trigger = trigger  # type: ignore[assignment]
        server._output_adapters = [adapter]
        server.enable_streaming(True)

        await server._on_bus_event(_make_event())

        assert adapter.pushed == ["回退答案"], "该回退到 push"
        assert "不该播。" not in adapter.pushed

    @pytest.mark.asyncio
    async def test_stream_consumes_sentences_on_fallback(self) -> None:
        """⚠️ 核心:回退时句子流必须被消费掉(否则上游协程悬挂)。"""
        consumed: list[str] = []

        class _TrackingTrigger(_FakeTrigger):
            async def handle_stream(self, event):
                async def gen():
                    for s in ["甲。", "乙。"]:
                        consumed.append(s)
                        yield s

                return gen()

        adapter = _PlainAdapter()
        server = ButlerServer(
            orchestrator=_FakeOrchestrator(),  # type: ignore[arg-type]
            config=ServerConfig(enable_event_bus=False),
        )
        server._trigger = _TrackingTrigger(stream=None, answer="回退答案")  # type: ignore[assignment]
        server._output_adapters = [adapter]
        server.enable_streaming(True)

        await server._on_bus_event(_make_event())

        assert consumed == ["甲。", "乙。"], "句子流必须被消费掉"

    @pytest.mark.asyncio
    async def test_llm_not_parallel_single_call(self) -> None:
        """⚠️ 核心:流式路径只有一次 LLM 调用,不并行。"""
        adapter = _StreamingAdapter()
        trigger = _FakeTrigger(stream=["一。", "二。", "三。"])
        server = ButlerServer(
            orchestrator=_FakeOrchestrator(),  # type: ignore[arg-type]
            config=ServerConfig(enable_event_bus=False),
        )
        server._trigger = trigger  # type: ignore[assignment]
        server._output_adapters = [adapter]
        server.enable_streaming(True)

        await server._on_bus_event(_make_event())

        # 流式路径下 handle() 不该被调用(那才是完整 LLM 调用)
        assert trigger.handle_calls == 0, "流式路径不应再跑一遍完整 LLM"
        assert trigger.stream_calls == 1, "流式只跑一次"

    @pytest.mark.asyncio
    async def test_non_blocking_requested(self) -> None:
        """⚠️ 核心:必须请求非阻塞,否则事件总线会被播放卡住。"""
        adapter = _StreamingAdapter()
        trigger = _FakeTrigger(stream=["一。"])
        server = ButlerServer(
            orchestrator=_FakeOrchestrator(),  # type: ignore[arg-type]
            config=ServerConfig(enable_event_bus=False),
        )
        server._trigger = trigger  # type: ignore[assignment]
        server._output_adapters = [adapter]
        server.enable_streaming(True)

        await server._on_bus_event(_make_event())

        assert adapter.non_blocking_flags == [True], (
            f"必须请求非阻塞,实际 {adapter.non_blocking_flags}"
        )

    @pytest.mark.asyncio
    async def test_legacy_signature_fallback(self) -> None:
        """⚠️ 核心:adapter 是旧签名(无 non_blocking)→ 不能崩。"""

        class _LegacyAdapter(OutputAdapter):
            def __init__(self) -> None:
                self.pushed: list[str] = []
                self.stream_calls = 0

            @property
            def device_id(self) -> str:
                return "legacy_device"

            async def push(self, reply: ButlerReply) -> None:
                self.pushed.append(reply.content)

            async def push_stream(self, sentences, *, generation: int = 0) -> None:
                # 旧签名:没有 non_blocking
                self.stream_calls += 1
                async for _ in sentences:
                    pass

        adapter = _LegacyAdapter()
        trigger = _FakeTrigger(stream=["一。"])
        server = ButlerServer(
            orchestrator=_FakeOrchestrator(),  # type: ignore[arg-type]
            config=ServerConfig(enable_event_bus=False),
        )
        server._trigger = trigger  # type: ignore[assignment]
        server._output_adapters = [adapter]
        server.enable_streaming(True)

        await server._on_bus_event(_make_event())

        assert adapter.stream_calls == 1, "旧签名也要能流式播"

    @pytest.mark.asyncio
    async def test_event_bus_not_blocked_by_playback(self) -> None:
        """⚠️⚠️ 核心:播 10 秒不能把事件总线卡住。

        这是 2026-11-11 那个 bug 的直接回归测试:
        播放期间后续事件全部积压 → 管家依次回了两条。
        """

        class _SlowAdapter(OutputAdapter):
            """模拟慢速 TTS(每句 1 秒),non_blocking 时丢后台。"""

            def __init__(self) -> None:
                self.started = asyncio.Event()
                self.finished = False
                self._tasks: list[asyncio.Task] = []

            @property
            def device_id(self) -> str:
                return "slow_device"

            async def push(self, reply: ButlerReply) -> None:
                pass

            async def push_stream(
                self,
                sentences,
                *,
                generation: int = 0,
                non_blocking: bool = False,
            ) -> None:
                async def _runner():
                    self.started.set()
                    async for _ in sentences:
                        await asyncio.sleep(1.0)
                    self.finished = True

                if non_blocking:
                    task = asyncio.get_running_loop().create_task(_runner())
                    self._tasks.append(task)
                    return
                await _runner()

        adapter = _SlowAdapter()
        trigger = _FakeTrigger(stream=["一。", "二。"])
        server = ButlerServer(
            orchestrator=_FakeOrchestrator(),  # type: ignore[arg-type]
            config=ServerConfig(enable_event_bus=False),
        )
        server._trigger = trigger  # type: ignore[assignment]
        server._output_adapters = [adapter]
        server.enable_streaming(True)

        # 第一条事件 → 开始播(不等播完)
        await asyncio.wait_for(server._on_bus_event(_make_event()), timeout=0.5)
        await asyncio.wait_for(adapter.started.wait(), timeout=0.5)

        # 第二条事件 → 必须能立刻处理(不被第一条卡住)
        start = asyncio.get_running_loop().time()
        await asyncio.wait_for(server._on_bus_event(_make_event()), timeout=0.5)
        elapsed = asyncio.get_running_loop().time() - start

        assert elapsed < 0.3, f"第二条事件等了 {elapsed:.2f}s,说明总线被卡住了"
        assert not adapter.finished, "播放应该还在进行中"

        # 清理后台任务
        for task in adapter._tasks:
            task.cancel()
        await asyncio.gather(*adapter._tasks, return_exceptions=True)
