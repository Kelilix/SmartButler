"""🆕 Embedding 缓存 —— 消除重复 query 的 embedding HTTP 往返。

## 为什么需要

**每次回复前的记忆召回都要 embed 一次 query** —— 一次 HTTP 往返
(实测 ~300-800ms)。而语音场景里 query 高度重复:

- 用户追问同一件事("我明天几点出发" 问两次)
- 管家轮询 / 定时任务用固定 query
- 短时间内重试(网络抖动重发)

**而且这个调用是纯阻塞的** —— 它发生在 LLM 之前,不能被"藏在"
LLM 的等待时间里。

## 收益

| 场景 | 之前 | 之后 |
|------|------|------|
| 首次问某个 query | ~500ms | ~500ms(不变) |
| 重复问同一 query | ~500ms | **~0ms** |

## 设计取舍

- **只缓存成功的 embedding** —— 失败不缓存(避免缓存一个异常状态)
- **LRU 淘汰** —— 内存有界,默认 256 条
- **进程内缓存** —— 不落盘。embedding 是纯函数(同文本同向量),
  落盘收益不大,徒增复杂度
- **线程安全** —— asyncio 单线程,但 ``run_in_executor`` 里可能并发,
  用 ``threading.Lock`` 保护 dict 操作

⚠️ **注意**:如果 embedding 模型换了(改了 model / base_url),
缓存里的旧向量语义就不对了。``clear()`` 可以在换模型时调用。

Author: SmartButler Team
Date: 2026-12-05
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any

from smartbutler.capabilities.embedding.base import Embedder, EmbedderError
from smartbutler.utils.logging import get_logger

logger = get_logger(__name__)

#: 默认缓存条数。256 条 × 1024 维 float ≈ 8MB,内存无压力。
DEFAULT_MAX_ENTRIES = 256


class CachedEmbedder:
    """给任意 Embedder 套一层 LRU 缓存。

    用法::

        embedder = CachedEmbedder(QwenEmbedder(settings))

    它实现 ``Embedder`` 协议,所以可以替换任何位置的 embedder。
    """

    def __init__(
        self,
        inner: Embedder,
        *,
        max_entries: int = DEFAULT_MAX_ENTRIES,
    ) -> None:
        """Args:
            inner: 真实 embedder(缓存未命中时调它)。
            max_entries: LRU 上限。<=0 → 不缓存(直传)。
        """
        self._inner = inner
        self._max_entries = max(0, max_entries)
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self._lock = threading.Lock()
        # 统计 —— 用于诊断"缓存命中率"
        self._hits = 0
        self._misses = 0

    @property
    def dimension(self) -> int:
        return self._inner.dimension

    def clear(self) -> None:
        """清空缓存。换 embedding 模型后应该调用。"""
        with self._lock:
            self._cache.clear()
            self._hits = 0
            self._misses = 0
        logger.info("embedding_cache.cleared")

    def stats(self) -> dict[str, Any]:
        """缓存统计(诊断用)。"""
        with self._lock:
            total = self._hits + self._misses
            return {
                "size": len(self._cache),
                "max_entries": self._max_entries,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": (self._hits / total) if total else 0.0,
            }

    async def embed(self, text: str) -> list[float]:
        """带缓存的单文本嵌入。"""
        if not text or not text.strip():
            raise EmbedderError("embed() 输入不能为空")
        if self._max_entries <= 0:
            return await self._inner.embed(text)

        key = text.strip()
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                self._hits += 1
                return list(cached)
            self._misses += 1

        # 缓存未命中 → 真调(放在锁外,避免阻塞其他协程)
        vector = await self._inner.embed(text)

        with self._lock:
            self._cache[key] = list(vector)
            self._cache.move_to_end(key)
            # LRU 淘汰
            while len(self._cache) > self._max_entries:
                self._cache.popitem(last=False)

        return vector

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """批量嵌入(逐条走缓存 —— 简单且够用)。

        ⚠️ 没走 ``inner.embed_batch`` —— 因为要按条命中缓存。
        批量场景(记忆写入时)条目数少,逐条 HTTP 的开销可接受。
        """
        if not texts:
            return []
        return [await self.embed(t) for t in texts]


__all__ = ["CachedEmbedder", "DEFAULT_MAX_ENTRIES"]
