"""🆕 2026-12-03:人物图测试的**共享夹具**。

## 为什么有这个文件

之前 8 个 ``test_graph_*.py`` 文件各自复制了一份 ``_FakeLLM`` /
``_FakeMsg`` / ``_FakeTaskIndex`` / ``_FakeRegistry`` —— 同样的类抄了
七八遍,改一处要改七八处。

现在统一放这里,各测试文件直接 import。

## 提供的夹具

| 名字 | 用途 |
|---|---|
| ``FakeLLM`` | mock LLM,按顺序返回预设的 JSON 串(可模拟 DeepSeek) |
| ``FakeMsg`` | 一条 task 消息(role / content / user_id) |
| ``FakeTaskIndex`` | mock task_index,提供 ``iter_task_messages`` |
| ``FakeProfile`` / ``FakeRegistry`` | mock 声纹档案库 |
| ``graph_store`` | 隔离的 ``GraphStore``(tmp_path) |
| ``graph_writer`` | 配好 resolver 的 ``GraphWriter`` |
| ``make_extraction_result`` | 构造 ``ExtractionResult`` |

用法::

    from tests.unit.emotion.memory.graph_fixtures import (
        FakeLLM, FakeTaskIndex, graph_store,
    )
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from smartbutler.emotion.memory.graph.extractor import ExtractionResult
from smartbutler.emotion.memory.graph.models import GraphEdgeCandidate
from smartbutler.emotion.memory.graph.resolver import PersonResolver
from smartbutler.emotion.memory.graph.store import GraphStore
from smartbutler.emotion.memory.graph.writer import GraphWriter


# ---------------------------------------------------------------------------
# mock LLM
# ---------------------------------------------------------------------------


class FakeLLM:
    """mock LLM。

    ``responses`` 可以是:
    - 一个字符串 → 每次都返回它
    - 一个列表 → 按顺序返回,取完重复最后一个
    - 字符串列表 → 同上,元素是 JSON 串

    每个 ``chat()`` 的入参会记到 ``calls``,方便断言 prompt 内容。
    """

    def __init__(
        self,
        content: str | list[str] | None = None,
        *,
        responses: list[dict[str, Any]] | None = None,
        raise_exc: bool = False,
    ) -> None:
        self.content = content or '{"nodes": [], "edges": []}'
        self._responses = responses
        self._raise_exc = raise_exc
        self.calls: list[list[Any]] = []
        self._idx = 0

    async def chat(self, messages: list[Any], **kw: Any) -> Any:
        self.calls.append(messages)
        if self._raise_exc:
            raise RuntimeError("mock llm failure")
        payload = self._next_payload()
        return _Resp(payload)

    def _next_payload(self) -> str:
        if self._responses:
            item = self._responses[min(self._idx, len(self._responses) - 1)]
            self._idx += 1
            return json.dumps(item, ensure_ascii=False)
        if isinstance(self.content, list):
            item = self.content[min(self._idx, len(self.content) - 1)]
            self._idx += 1
            return item
        return self.content

    @property
    def last_prompt(self) -> str:
        """最后一次调用的 prompt 文本(给"输入里有没有 X"这类断言用)。"""
        if not self.calls:
            return ""
        msgs = self.calls[-1]
        parts = []
        for m in msgs:
            content = getattr(m, "content", None)
            if content is None and isinstance(m, dict):
                content = m.get("content")
            parts.append(str(content or ""))
        return "\n".join(parts)


class _Resp:
    """模拟 LLM 响应对象。"""

    def __init__(self, content: str) -> None:
        self.content = content


# ---------------------------------------------------------------------------
# mock task 消息 / task_index
# ---------------------------------------------------------------------------


class FakeMsg:
    """一条 task 消息。"""

    def __init__(
        self,
        role: str,
        content: str,
        user_id: str = "",
        *,
        message_id: str = "",
        spoken_at: str = "2026-12-03T10:00:00+00:00",
    ) -> None:
        self.role = role
        self.content = content
        self.user_id = user_id
        self.message_id = message_id or f"m-{role}-{abs(hash(content)) % 10**6}"
        self.spoken_at = spoken_at


class FakeTaskIndex:
    """mock ``TaskIndex`` —— 只提供图抽取用到的 ``iter_task_messages``。"""

    def __init__(self, msgs: list[FakeMsg] | None = None) -> None:
        self._msgs = msgs or []

    def iter_task_messages(self, task_id: str) -> list[FakeMsg]:
        return self._msgs


# ---------------------------------------------------------------------------
# mock 声纹档案库
# ---------------------------------------------------------------------------


class FakeProfile:
    """mock 声纹档案。"""

    def __init__(self, user_id: str, display_name: str) -> None:
        self.user_id = user_id
        self.display_name = display_name


class FakeRegistry:
    """mock ``SpeakerRegistry`` —— 只需 ``get_by_display_name``。"""

    def __init__(self, profiles: dict[str, FakeProfile] | None = None) -> None:
        self._profiles = profiles or {}

    async def get_by_display_name(self, name: str) -> FakeProfile | None:
        return self._profiles.get(name.strip())


class FakeEmbedder:
    """mock embedder —— 按文本返回预设向量(测语义判重用)。"""

    def __init__(self, mapping: dict[str, list[float]] | None = None) -> None:
        self._mapping = mapping or {}

    async def embed(self, text: str) -> list[float]:
        return self._mapping.get(text, [0.0, 1.0])


# ---------------------------------------------------------------------------
# 构造器
# ---------------------------------------------------------------------------


def make_extraction_result(
    edges: list[tuple[str, str, str, str]],
    nodes: list[str] | None = None,
) -> ExtractionResult:
    """构造抽取结果。``edges`` 是 (source, relation, target, fact) 列表。"""
    res = ExtractionResult()
    res.nodes = nodes or []
    for src, rel, tgt, fact in edges:
        res.edges.append(
            GraphEdgeCandidate(source=src, relation_type=rel, target=tgt, fact=fact)
        )
    return res


def make_llm_payload(
    edges: list[dict[str, str]],
    nodes: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """构造 LLM 抽取响应体。

    Args:
        edges: ``[{"source":..,"relation_type":..,"target":..,"fact":..}, ...]``
        nodes: ``[{"name":..,"type":"Person"}, ...]``;None = 从 edges 端点自动推。
    """
    if nodes is None:
        names: list[str] = []
        for e in edges:
            for key in ("source", "target"):
                nm = e.get(key, "")
                if nm and nm not in names:
                    names.append(nm)
        nodes = [{"name": n, "type": "Person"} for n in names]
    return {"nodes": nodes, "edges": edges}


# ---------------------------------------------------------------------------
# pytest 夹具
# ---------------------------------------------------------------------------


@pytest.fixture
def graph_store(tmp_path: Path) -> GraphStore:
    """隔离的图库。"""
    return GraphStore(tmp_path / "graph.db")


@pytest.fixture
def graph_resolver(graph_store: GraphStore) -> PersonResolver:
    """不带声纹库的 resolver。"""
    return PersonResolver(store=graph_store)


@pytest.fixture
def graph_writer(
    graph_store: GraphStore, graph_resolver: PersonResolver
) -> GraphWriter:
    """配好 resolver 的 writer。"""
    return GraphWriter(store=graph_store, resolver=graph_resolver)


__all__ = [
    "FakeEmbedder",
    "FakeLLM",
    "FakeMsg",
    "FakeProfile",
    "FakeRegistry",
    "FakeTaskIndex",
    "graph_resolver",
    "graph_store",
    "graph_writer",
    "make_extraction_result",
    "make_llm_payload",
]
