"""🆕 运行时上下文(contextvars)—— 让工具知道"现在是谁在说话"。

对外只暴露 :mod:`smartbutler.context.speaker_context`。
"""

from __future__ import annotations

from smartbutler.context.speaker_context import (
    get_current_speaker,
    has_current_speaker,
    reset_current_speaker,
    set_current_speaker,
)

__all__ = [
    "get_current_speaker",
    "has_current_speaker",
    "reset_current_speaker",
    "set_current_speaker",
]
