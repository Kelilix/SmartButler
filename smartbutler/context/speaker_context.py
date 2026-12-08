"""🆕 当前说话人上下文(contextvars)—— 让工具知道"现在是谁在说话"。

## 为什么需要

有些工具需要知道**当前对话的说话人**,但工具签名是 LLM 填参的。

实测踩到的真实缺陷(2026-12-05,多人场景黄金用例):

    男主人说:"我同事张伟是后端工程师"
      → LLM 调 resolve_person(display_name="张伟", relation_type="IS_COLLEAGUE_OF",
                               speaker="u_female")   ← **传错了**

结果图里多出一条边:

    张伟 --IS_COLLEAGUE_OF--> 李女士   (fact: 张伟是我的同事)

这条边是**假的** —— 张伟是男主人的同事,不是女主人的。
后果:女主人问"我同事是谁",管家答"您的同事是张伟" —— 串台。

## 为什么不能让 LLM 自己填

`speaker` 参数是**客观事实**(声纹识别出来的 user_id),不是模型可以推断的东西。

模型填错的概率不低:
- 多轮对话里它会"就近取"上一个出现过的 user_id
- 它可能把记忆里别人的 user_id 当成当前的
- prompt 里如果只给 user_id 不给显示名,它更难判断谁是谁

**凡是客观事实,就不该交给 LLM 推断。**

## 怎么用

```python
# 业务侧(orchestrator):每轮设置
token = set_current_speaker(user_id)
try:
    ...
finally:
    reset_current_speaker(token)

# 工具侧:读
speaker = get_current_speaker()   # 没有上下文时返回 ""
```

⚠️ **为什么用 contextvars 而不是普通全局变量**:
asyncio 里多个请求会并发跑,普通全局变量会互相串。
contextvars 是**每个协程上下文独立**的 —— A 用户的对话不会看到 B 用户的说话人。

Author: SmartButler Team
Date: 2026-12-05
"""

from __future__ import annotations

from contextvars import ContextVar, Token

#: 当前说话人的 user_id。空串 = 没有上下文(非对话场景)。
_current_speaker: ContextVar[str] = ContextVar("smartbutler_current_speaker", default="")

#: 🆕 2026-12-06:当前这句话的原文。空串 = 没有上下文。
#:
#: 为什么需要:
#: 工具要能判断"这次调用是不是被一句**问话**触发的"。
#:
#: 实测真实缺陷(黄金用例 person_identification):
#:     用户问:"我认识的人里有个叫陈磊的吗"
#:     → LLM 调 resolve_person(display_name="陈磊", relation_type="KNOWS")
#:     → 图里多了一个**用户从没提过**的人(节点"陈磊" + 边"陈磊 --KNOWS--> 我")
#:
#: 用户只是**问**,不是**说** —— 问句不产生事实。
#: 光靠 prompt 约束 LLM 不可靠(它会"顺手"把问句里提到的人登记进去),
#: 所以代码侧要有一道硬门槛。
_current_utterance: ContextVar[str] = ContextVar(
    "smartbutler_current_utterance", default=""
)


def set_current_speaker(user_id: str) -> Token[str]:
    """设置当前说话人。

    Args:
        user_id: 当前说话人的 user_id。

    Returns:
        Token —— 传给 :func:`reset_current_speaker` 恢复。
    """
    return _current_speaker.set(user_id or "")


def reset_current_speaker(token: Token[str]) -> None:
    """恢复上一个说话人(用 try/finally 保证一定还原)。"""
    try:
        _current_speaker.reset(token)
    except ValueError:
        # Token 来自别的 Context —— 忽略(降级:留在当前值)
        pass


def get_current_speaker() -> str:
    """读当前说话人。

    Returns:
        user_id;没有上下文时返回空串。
    """
    return _current_speaker.get()


def has_current_speaker() -> bool:
    """当前是否有说话人上下文。"""
    return bool(_current_speaker.get())


# ---------------------------------------------------------------------------
# 当前话语(utterance)—— 🆕 2026-12-06
# ---------------------------------------------------------------------------


def set_current_utterance(text: str) -> Token[str]:
    """设置当前这句话的原文。

    Args:
        text: 用户这一轮说的话(原文,不做任何加工)。

    Returns:
        Token —— 传给 :func:`reset_current_utterance` 恢复。
    """
    return _current_utterance.set(text or "")


def reset_current_utterance(token: Token[str]) -> None:
    """恢复上一句话(用 try/finally 保证一定还原)。"""
    try:
        _current_utterance.reset(token)
    except ValueError:
        # Token 来自别的 Context —— 忽略(降级)
        pass


def get_current_utterance() -> str:
    """读当前这句话的原文。

    Returns:
        原文;没有上下文时返回空串。
    """
    return _current_utterance.get()


__all__ = [
    "get_current_speaker",
    "get_current_utterance",
    "has_current_speaker",
    "reset_current_speaker",
    "reset_current_utterance",
    "set_current_speaker",
    "set_current_utterance",
]
