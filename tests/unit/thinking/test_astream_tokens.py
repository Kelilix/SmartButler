"""``ButlerOrchestrator.astream_tokens`` 的测试(2026-11-12)。

## 为什么重要

流式播报的地基在这里:
- 必须拿到 **token 级**流(不是整段 message)
- 必须**过滤掉 ToolMessage**(否则会把工具返回值念出来)
- 必须**不并行**(LLM 只调一次)

## 实现细节

LangGraph 的 ``astream(stream_mode="messages")`` 产出 ``(message_chunk, metadata)`` 元组。
``message_chunk`` 里:
- AIMessage 的 content = 文本 token
- ToolMessage = 工具返回值 → **必须过滤**

## 测试策略

跟现有 orchestrator 测试一样:替换 ``_compiled`` 为 fake compiled graph,
只验证**流解析逻辑**(不碰真实 LLM 适配层)。
"""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from smartbutler.thinking.loop.graph import ButlerGraphBuilder
from smartbutler.thinking.loop.orchestrator import ButlerOrchestrator


class _FakeBaseLLM:
    """占位 LLM(只满足构造签名)。"""

    def chat(self, *args: Any, **kwargs: Any):  # noqa: ANN401
        raise NotImplementedError


class _FakeSettings:
    """占位 settings。"""

    provider = "openai"
    openai_api_key = "sk-test"
    openai_base_url = "https://example.invalid/v1"
    model = "fake-model"
    temperature = 0.7
    max_tokens = None


class _FakeStreamingGraph:
    """fake compiled graph:``astream`` 产出 (message, metadata) 元组。"""

    def __init__(self, chunks: list[Any]) -> None:
        self._chunks = list(chunks)
        self.astream_calls = 0
        self.invocations: list[dict[str, Any]] = []

    async def ainvoke(self, state: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
        raise NotImplementedError("流式测试不该走 ainvoke")

    async def astream(
        self,
        state: dict[str, Any],
        config: dict[str, Any] | None = None,
        stream_mode: str = "values",
    ):
        self.astream_calls += 1
        self.invocations.append(
            {"state": state, "config": config, "stream_mode": stream_mode}
        )
        for chunk in self._chunks:
            yield chunk


def _make_orchestrator(chunks: list[Any]) -> tuple[ButlerOrchestrator, _FakeStreamingGraph]:
    """构造 orchestrator + fake streaming graph。"""
    compiled = _FakeStreamingGraph(chunks)
    orch = ButlerOrchestrator(
        llm=_FakeBaseLLM(),  # type: ignore[arg-type]
        llm_settings=_FakeSettings(),  # type: ignore[arg-type]
        graph_builder=ButlerGraphBuilder(),
    )
    orch._compiled = compiled  # type: ignore[attr-defined]
    return orch, compiled


def _msg_chunk(content: str) -> tuple[Any, dict[str, Any]]:
    """构造一个 LangGraph messages 模式的 chunk。"""
    return (AIMessage(content=content), {"langgraph_node": "decide"})


class TestAstreamTokens:
    """token 级流。"""

    @pytest.mark.asyncio
    async def test_yields_token_content(self) -> None:
        """逐 token 产出。"""
        orch, _ = _make_orchestrator(
            [_msg_chunk("今天"), _msg_chunk("是"), _msg_chunk("星期"), _msg_chunk("三。")]
        )

        out = [t async for t in orch.astream_tokens("今天星期几")]

        assert "".join(out) == "今天是星期三。"
        assert len(out) == 4, "应该是多个 token,不是一整段"

    @pytest.mark.asyncio
    async def test_uses_messages_stream_mode(self) -> None:
        """⚠️ 核心:必须用 messages 模式(不是 values)。"""
        orch, compiled = _make_orchestrator([_msg_chunk("答")])

        async for _ in orch.astream_tokens("问题"):
            pass

        assert compiled.astream_calls == 1, "只应跑一次 graph"
        assert compiled.invocations[0]["stream_mode"] == "messages", (
            f"stream_mode 必须是 messages,实际 {compiled.invocations[0]['stream_mode']}"
        )

    @pytest.mark.asyncio
    async def test_single_graph_run(self) -> None:
        """⚠️ 核心:流式也只跑一次 graph(不并行)。"""
        orch, compiled = _make_orchestrator([_msg_chunk("答"), _msg_chunk("案。")])

        out = [t async for t in orch.astream_tokens("问题")]

        assert "".join(out) == "答案。"
        assert compiled.astream_calls == 1, f"graph 被跑了 {compiled.astream_calls} 次"

    @pytest.mark.asyncio
    async def test_empty_input_yields_nothing(self) -> None:
        """空输入不产出。"""
        orch, compiled = _make_orchestrator([_msg_chunk("x")])
        out = [t async for t in orch.astream_tokens("   ")]
        assert out == []
        assert compiled.astream_calls == 0, "空输入不该跑 graph"

    @pytest.mark.asyncio
    async def test_tool_messages_filtered_out(self) -> None:
        """⚠️ 核心:ToolMessage 不能流出来(会被念出来)。"""
        orch, _ = _make_orchestrator(
            [
                (
                    ToolMessage(
                        content='{"time": "2026-11-12T00:00:00+08:00"}',
                        tool_call_id="call_1",
                    ),
                    {"langgraph_node": "tools"},
                ),
                _msg_chunk("现在是"),
                _msg_chunk("星期三。"),
            ]
        )

        out = [t async for t in orch.astream_tokens("今天星期几")]

        joined = "".join(out)
        assert "2026-11-12" not in joined, f"工具返回值不该流出来:{joined}"
        assert "现在是星期三。" in joined

    @pytest.mark.asyncio
    async def test_multimodal_content_blocks(self) -> None:
        """多模态 content(list 形式)也能取出文本。"""
        orch, _ = _make_orchestrator(
            [
                (
                    AIMessage(content=[{"type": "text", "text": "多模态"}]),
                    {"langgraph_node": "decide"},
                ),
                _msg_chunk("块。"),
            ]
        )

        out = [t async for t in orch.astream_tokens("问题")]
        assert "".join(out) == "多模态块。"

    @pytest.mark.asyncio
    async def test_non_tuple_chunk_tolerated(self) -> None:
        """不是元组的 chunk 也要能处理(防御性)。"""
        orch, _ = _make_orchestrator([AIMessage(content="裸消息")])

        out = [t async for t in orch.astream_tokens("问题")]
        assert "".join(out) == "裸消息"
