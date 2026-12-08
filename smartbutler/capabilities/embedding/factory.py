"""Embedder 工厂(Phase 6.2 P0)。

按 env 选实现:
- ``provider=qwen`` + 配 api_key → ``QwenEmbedder``
- 否则 → ``StubEmbedder``(降级)

🆕 2026-12-05:外面套一层 :class:`CachedEmbedder` —— 消除重复 query 的
embedding HTTP 往返(实测每次 ~300-800ms,且是**串行阻塞**在 LLM 之前的)。

调用方拿到的总是 ``Embedder`` Protocol 实例,无感知。
"""

from __future__ import annotations

from smartbutler.capabilities.embedding.base import Embedder, EmbedderError
from smartbutler.capabilities.embedding.cached import (
    DEFAULT_MAX_ENTRIES,
    CachedEmbedder,
)
from smartbutler.capabilities.embedding.config import (
    EmbeddingSettings,
    load_embedding_settings,
)
from smartbutler.capabilities.embedding.qwen import QwenEmbedder
from smartbutler.capabilities.embedding.stub import StubEmbedder
from smartbutler.utils.logging import get_logger

logger = get_logger(__name__)


def build_default_embedder(
    settings: EmbeddingSettings | None = None,
    *,
    cache: bool = True,
    cache_max_entries: int = DEFAULT_MAX_ENTRIES,
) -> Embedder:
    """按 env 选实现,失败自动降级到 StubEmbedder。

    Args:
        settings: 传入时优先用;不传则从 .env 读。
        cache: 是否套 embedding 缓存(默认 True)。

            ⚠️ 关掉缓存会让**每次**记忆召回都多一次 HTTP 往返
            (~300-800ms),而这个调用串行阻塞在 LLM 之前 —— 用户直接感知到。
            除非在测"缓存命中路径"本身,否则别关。
        cache_max_entries: LRU 缓存条数上限。

    Returns:
        ``Embedder`` Protocol 实例(CachedEmbedder 包裹 QwenEmbedder / StubEmbedder)。
    """
    s = settings or load_embedding_settings()
    if s.provider == "stub":
        logger.info("embedder.factory.stub", dimension=s.dimension)
        inner: Embedder = StubEmbedder(dimension=s.dimension)
    else:
        # provider=qwen (默认)
        try:
            inner = QwenEmbedder(s)
        except EmbedderError as e:
            logger.warning(
                "embedder.factory.qwen_init_failed,降级到 StubEmbedder",
                error=str(e),
            )
            inner = StubEmbedder(dimension=s.dimension)
        else:
            logger.info(
                "embedder.factory.qwen",
                model=s.model,
                dimension=s.dimension,
            )

    if not cache:
        return inner
    return CachedEmbedder(inner, max_entries=cache_max_entries)


__all__ = ["build_default_embedder"]
