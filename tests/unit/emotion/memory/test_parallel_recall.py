"""记忆召回并行化的测试(2026-11-11 延迟优化)。

## 背景

实测日志显示每次回复前的记忆准备:

    15:32:19.113  facade.format_for_prompt start
    15:32:19.115  short_term_view.build_window done   (2ms)
    15:32:19.115  facade.recall start
    15:32:19.284  embedding HTTP 200                (169ms)
    15:32:19.287  facade.recall done

短期窗口(SQLite)和长期召回(Qdrant + embedding API)**互不依赖**,
串行等于白等 → 并行化。
"""

from __future__ import annotations

import asyncio

import pytest

from smartbutler.emotion.memory.facade import MemoryContext, MemoryFacade


class _SlowRetriever:
    """假召回器:固定耗时。

    ⚠️ ``speaker`` 参数是 2026-12-05 加的(说话人亲和度加权)——
    这里必须收下,否则 facade 调它会 TypeError,整个召回链静默失败
    (``facade.long_recall_failed``)→ 测试断言"长期召回仍应执行"就挂。
    """

    def __init__(self, delay: float = 0.2) -> None:
        self.delay = delay
        self.calls = 0

    async def recall(
        self, query, k=5, min_importance=0.0, tag=None, min_score=0.0,
        speaker: str = "",
    ):
        self.calls += 1
        await asyncio.sleep(self.delay)
        return []


class _SlowShortTerm:
    """假短期视图:固定耗时。"""

    def __init__(self, delay: float = 0.1) -> None:
        self.delay = delay
        self.calls = 0

    async def build_window(self, **kwargs):
        self.calls += 1
        await asyncio.sleep(self.delay)
        return None


class _StubEmbedder:
    async def embed(self, texts, **kwargs):
        return [[0.0] * 8]

    async def close(self):
        pass


class _StubHooks:
    """空 hooks(recall 命中时才用到,这里 recall 返回空)。"""

    def trigger(self, *args, **kwargs) -> None:
        pass


class _StubLongTerm:
    async def close(self):
        pass


def _make_facade(retriever, short_term) -> MemoryFacade:
    facade = MemoryFacade(
        retriever=retriever,
        hooks=_StubHooks(),
        long_term=_StubLongTerm(),
        embedder=_StubEmbedder(),
    )
    # _ensure_short_term_view 直接返回这个属性
    facade._short_term_view = short_term
    return facade


class TestParallelRecall:
    """短期窗口 + 长期召回并行。"""

    @pytest.mark.asyncio
    async def test_short_and_long_run_in_parallel(self) -> None:
        """⚠️ 核心:总耗时 ≈ max(短, 长),不是 sum。"""
        retriever = _SlowRetriever(delay=0.20)
        short_term = _SlowShortTerm(delay=0.10)
        facade = _make_facade(retriever, short_term)

        ctx = MemoryContext(user_id="u1", source="u1", session_id="default")

        loop = asyncio.get_running_loop()
        t0 = loop.time()
        await facade.format_for_prompt("测试问题", ctx=ctx)
        elapsed = loop.time() - t0

        # 串行 = 0.10 + 0.20 = 0.30s;并行 ≈ 0.20s
        assert elapsed < 0.28, (
            f"耗时 {elapsed:.3f}s —— 看起来还是串行(应为 ~0.20s)"
        )

    @pytest.mark.asyncio
    async def test_both_sides_called(self) -> None:
        """并行不能丢任何一边。"""
        retriever = _SlowRetriever(delay=0.01)
        short_term = _SlowShortTerm(delay=0.01)
        facade = _make_facade(retriever, short_term)

        ctx = MemoryContext(user_id="u1", source="u1", session_id="default")
        await facade.format_for_prompt("测试问题", ctx=ctx)

        assert retriever.calls == 1, "长期召回应被调用"
        assert short_term.calls == 1, "短期窗口应被调用"

    @pytest.mark.asyncio
    async def test_long_recall_failure_does_not_break_short_block(self) -> None:
        """长期召回挂掉,短期窗口仍要返回(降级不崩)。"""
        class _BoomRetriever:
            async def recall(self, *args, **kwargs):
                raise RuntimeError("向量库炸了")

        short_term = _SlowShortTerm(delay=0.01)
        facade = _make_facade(_BoomRetriever(), short_term)

        ctx = MemoryContext(user_id="u1", source="u1", session_id="default")
        # 不应抛异常
        result = await facade.format_for_prompt("测试问题", ctx=ctx)
        assert isinstance(result, str)

    @pytest.mark.asyncio
    async def test_short_block_failure_does_not_break_long_recall(self) -> None:
        """短期窗口挂掉,长期召回仍要正常返回。"""
        class _BoomShortTerm:
            async def build_window(self, **kwargs):
                raise RuntimeError("短期库炸了")

        retriever = _SlowRetriever(delay=0.01)
        facade = _make_facade(retriever, _BoomShortTerm())

        ctx = MemoryContext(user_id="u1", source="u1", session_id="default")
        result = await facade.format_for_prompt("测试问题", ctx=ctx)
        assert isinstance(result, str)
        assert retriever.calls == 1, "长期召回仍应执行"
