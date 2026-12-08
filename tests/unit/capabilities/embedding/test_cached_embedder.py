"""🆕 Embedding 缓存单元测试。

为什么需要:
embedding 是**串行阻塞在 LLM 之前**的 HTTP 往返(~300-800ms)。
缓存错了会导致:
- 记忆召回用错向量 → 召回结果不对(严重)
- 缓存击穿 → 延迟优化白做

Author: SmartButler Team
Date: 2026-12-05
"""

from __future__ import annotations

import pytest

from smartbutler.capabilities.embedding.base import EmbedderError
from smartbutler.capabilities.embedding.cached import CachedEmbedder


class _CountingEmbedder:
    """记录调用次数的假 embedder。"""

    def __init__(self) -> None:
        self.calls = 0
        self.texts: list[str] = []

    @property
    def dimension(self) -> int:
        return 4

    async def embed(self, text: str) -> list[float]:
        self.calls += 1
        self.texts.append(text)
        # 确定性向量:用文本长度和字符码
        return [float(len(text)), float(sum(map(ord, text)) % 100), 0.0, 1.0]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [await self.embed(t) for t in texts]


class _FailingEmbedder:
    async def embed(self, text: str) -> list[float]:
        raise EmbedderError("boom")

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        raise EmbedderError("boom")

    @property
    def dimension(self) -> int:
        return 4


class TestCacheHit:
    @pytest.mark.asyncio
    async def test_second_call_hits_cache(self) -> None:
        inner = _CountingEmbedder()
        emb = CachedEmbedder(inner)

        v1 = await emb.embed("我明天几点出发")
        v2 = await emb.embed("我明天几点出发")

        assert inner.calls == 1, "重复 query 不该再打一次 HTTP"
        assert v1 == v2

    @pytest.mark.asyncio
    async def test_different_text_does_not_hit(self) -> None:
        inner = _CountingEmbedder()
        emb = CachedEmbedder(inner)

        await emb.embed("问题一")
        await emb.embed("问题二")

        assert inner.calls == 2

    @pytest.mark.asyncio
    async def test_whitespace_trimmed_key(self) -> None:
        """"  abc  " 和 "abc" 应该是同一个 key。"""
        inner = _CountingEmbedder()
        emb = CachedEmbedder(inner)

        await emb.embed("  abc  ")
        await emb.embed("abc")

        assert inner.calls == 1


class TestCacheDisabled:
    @pytest.mark.asyncio
    async def test_max_entries_zero_disables_cache(self) -> None:
        inner = _CountingEmbedder()
        emb = CachedEmbedder(inner, max_entries=0)

        await emb.embed("x")
        await emb.embed("x")

        assert inner.calls == 2

    @pytest.mark.asyncio
    async def test_negative_max_entries_disables_cache(self) -> None:
        inner = _CountingEmbedder()
        emb = CachedEmbedder(inner, max_entries=-1)

        await emb.embed("x")
        await emb.embed("x")

        assert inner.calls == 2


class TestLRU:
    @pytest.mark.asyncio
    async def test_evicts_oldest_when_full(self) -> None:
        inner = _CountingEmbedder()
        emb = CachedEmbedder(inner, max_entries=2)

        await emb.embed("a")   # cache: a
        await emb.embed("b")   # cache: a, b
        await emb.embed("c")   # cache: b, c  (a 被淘汰)

        assert emb.stats()["size"] == 2

        # a 被淘汰了 → 再问要重新打 HTTP
        before = inner.calls
        await emb.embed("a")
        assert inner.calls == before + 1

    @pytest.mark.asyncio
    async def test_recently_used_is_not_evicted(self) -> None:
        inner = _CountingEmbedder()
        emb = CachedEmbedder(inner, max_entries=2)

        await emb.embed("a")   # a
        await emb.embed("b")   # a, b
        await emb.embed("a")   # 命中 a → a 移到队尾 (b, a)
        await emb.embed("c")   # 淘汰 b → (a, c)

        before = inner.calls
        await emb.embed("a")   # 还该命中
        assert inner.calls == before, "a 是最近用的,不该被淘汰"


class TestFailure:
    @pytest.mark.asyncio
    async def test_failure_is_not_cached(self) -> None:
        """失败不缓存 —— 否则会把异常状态永久冻住。"""
        emb = CachedEmbedder(_FailingEmbedder())

        with pytest.raises(EmbedderError):
            await emb.embed("x")
        with pytest.raises(EmbedderError):
            await emb.embed("x")

        assert emb.stats()["misses"] == 2

    @pytest.mark.asyncio
    async def test_empty_input_raises(self) -> None:
        emb = CachedEmbedder(_CountingEmbedder())
        with pytest.raises(EmbedderError):
            await emb.embed("   ")


class TestStats:
    @pytest.mark.asyncio
    async def test_hit_rate(self) -> None:
        inner = _CountingEmbedder()
        emb = CachedEmbedder(inner)

        await emb.embed("a")
        await emb.embed("a")
        await emb.embed("b")

        s = emb.stats()
        assert s["hits"] == 1
        assert s["misses"] == 2
        assert s["hit_rate"] == pytest.approx(1 / 3)

    @pytest.mark.asyncio
    async def test_clear_resets(self) -> None:
        inner = _CountingEmbedder()
        emb = CachedEmbedder(inner)

        await emb.embed("a")
        emb.clear()

        assert emb.stats()["size"] == 0
        await emb.embed("a")
        assert inner.calls == 2


class TestBatch:
    @pytest.mark.asyncio
    async def test_batch_uses_cache(self) -> None:
        inner = _CountingEmbedder()
        emb = CachedEmbedder(inner)

        await emb.embed_batch(["a", "b", "c"])
        assert inner.calls == 3

        await emb.embed_batch(["a", "b", "c"])
        assert inner.calls == 3, "批量也要命中缓存"

    @pytest.mark.asyncio
    async def test_empty_batch(self) -> None:
        emb = CachedEmbedder(_CountingEmbedder())
        assert await emb.embed_batch([]) == []


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
