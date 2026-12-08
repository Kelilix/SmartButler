"""🆕 2026-12-05: 对话历史**指代改写**(多人串台的根因修复)。

## 缺陷背景

管家用 ``thread_id = session_id`` 做 checkpointer 键 —— 同一场对话里的
**所有人**共用一条 thread。结果每个说话人的 prompt 里都塞着**别人**的
发言,以及管家对**别人**说过的话。

实测(多人黄金用例 ``multi_speaker``)::

    [u_male]   我同事张伟是后端工程师
    [管家]     已记下，女士。张伟先生——**您的同事**，后端工程师
    [u_female] 我同事是谁
    [管家]     **您的同事是张伟先生**   ← 串台

记忆层(图 / 长期 / 短期)**都是干净的** —— 那一层已按 user_id 过滤过。
漏网的是**对话历史**:管家自己那句用第二人称的"您的同事",对女主人来说
读起来完全自洽,prompt 提示压不住。

## 修法: 改写指代,不是隔离内容

⚠️ **项目原则: 全局记忆,不能按人隔离。**

    管家是面向所有用户的单一实体,记忆池是全局的,不按说话人分箱。
    (见 ``MemoryFacade.recall`` 的 2026-10-12 决策)

最初的做法是"按说话人过滤历史"—— 别人的发言整条丢掉。实测确实修好了串台,
**但那是用隔离换的正确性**:女主人问"张伟是谁"时,管家能召回张伟的记忆、
也能查到图里的张伟节点,但**看不到"张伟是谁的同事"** —— 那句话被切掉了。
全局记忆在最后一层被削平。

真正的病根是**指代**,不是"别人的话可见":

    男主人说:"我同事张伟是后端工程师"   ← "我"= 男主人
    管家答 :"张伟先生——**您的同事**"     ← "您"= 提问者(**错!**)

管家用第二人称复述时,把一个**具体的人的私域信息**固化成了
**对任意提问者都成立的断言**。换个提问者,这个断言就变成假的了。

所以修法是把指代换成**具体人名**:

    张先生同事张伟是后端工程师
    已记下，女士。张伟先生——张先生的同事，后端工程师

既看得见全部信息,又不会被误导。

## 不变量

- ⭐ **一条消息都不丢**(全局记忆)
- ⭐ 当前说话人自己的话 + 管家对他/她的话 → **原样不动**
- ⭐ 只改**渲染给 LLM 的视图**,checkpointer 里的原文不动
"""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from smartbutler.thinking.loop.nodes.decide import (
    _message_owner_user_id,
    _message_spoken_to_user_id,
    _rewrite_history_referents,
    reset_user_name_resolver,
    set_user_name_resolver,
)

# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------

NAMES = {"u_male": "张先生", "u_female": "李女士"}


def _human(content: str, user_id: str | None = None) -> HumanMessage:
    kwargs: dict[str, object] = {}
    if user_id is not None:
        kwargs["user_id"] = user_id
    return HumanMessage(content=content, additional_kwargs=kwargs)


def _ai(content: str, spoken_to: str | None = None) -> AIMessage:
    kwargs: dict[str, object] = {}
    if spoken_to is not None:
        kwargs["user_id"] = spoken_to
        kwargs["spoken_to"] = spoken_to
    return AIMessage(content=content, additional_kwargs=kwargs)


def _contents(messages: list) -> list[str]:
    return [m.content for m in messages]


def _rewrite(messages: list, *, current: str = "u_female") -> list:
    """带名字解析器地跑一遍改写。"""
    token = set_user_name_resolver(lambda uid: NAMES.get(uid, uid))
    try:
        return _rewrite_history_referents(messages, current_user_id=current)
    finally:
        reset_user_name_resolver(token)


# ---------------------------------------------------------------------------
# 1. 归属解析
# ---------------------------------------------------------------------------


def test_owner_user_id_reads_user_id_kwarg() -> None:
    """user_id 从 additional_kwargs 读。"""
    assert _message_owner_user_id(_human("hi", "u_male")) == "u_male"


def test_owner_user_id_empty_when_missing() -> None:
    """没有 user_id → 返回 ""(表示"无归属",不是"归属是 unknown")。"""
    assert _message_owner_user_id(_human("hi")) == ""
    assert _message_owner_user_id(HumanMessage(content="hi")) == ""
    assert _message_owner_user_id(ToolMessage(content="{}", tool_call_id="x")) == ""


def test_spoken_to_user_id_reads_kwarg() -> None:
    """spoken_to 从 additional_kwargs 读。"""
    assert _message_spoken_to_user_id(_ai("ok", "u_male")) == "u_male"
    assert _message_spoken_to_user_id(_ai("ok")) == ""


# ---------------------------------------------------------------------------
# 2. 核心不变量 —— 一条都不能丢(全局记忆)
# ---------------------------------------------------------------------------


def test_all_messages_are_preserved() -> None:
    """⭐⭐⭐ 全局记忆:别人的发言**也必须可见**。

    这是本修复的核心约束 —— 不能为了修串台把别人的话切掉。
    """
    msgs = [
        _human("我同事张伟是后端工程师", "u_male"),
        _ai("已记下，女士。张伟先生——您的同事。", "u_male"),
        _human("我同事是谁", "u_female"),
        _ai("您的同事是张伟先生。", "u_female"),
    ]

    out = _rewrite(msgs)

    assert len(out) == len(msgs)


def test_other_speaker_utterance_is_rewritten_not_dropped() -> None:
    """⭐ 别人的"我"→ 那个人的人名。"""
    msgs = [
        _human("我同事张伟是后端工程师", "u_male"),
        _human("我同事是谁", "u_female"),
    ]

    out = _rewrite(msgs)

    assert _contents(out) == [
        "张先生同事张伟是后端工程师",
        "我同事是谁",
    ]


def test_assistant_reply_to_others_is_rewritten_not_dropped() -> None:
    """⭐⭐ 管家对**别人**说的"您的X"→ 那个人的名字。

    这条最关键 —— 光改用户的发言压不住,毒在管家自己写的第二人称。
    """
    msgs = [
        _human("我同事张伟是后端工程师", "u_male"),
        _ai("已记下，女士。张伟先生——您的同事，后端工程师。", "u_male"),
        _human("我同事是谁", "u_female"),
    ]

    out = _rewrite(msgs)

    assert _contents(out) == [
        "张先生同事张伟是后端工程师",
        "已记下，女士。张伟先生——张先生的同事，后端工程师。",
        "我同事是谁",
    ]


def test_current_speakers_own_messages_are_untouched() -> None:
    """⭐ 当前说话人自己的话 + 管家对他/她的话 → 原样不动。"""
    msgs = [
        _human("我老公叫李建国", "u_female"),
        _ai("记住了，太太。您的先生是李建国。", "u_female"),
    ]

    out = _rewrite(msgs, current="u_female")

    assert _contents(out) == [
        "我老公叫李建国",
        "记住了，太太。您的先生是李建国。",
    ]


def test_male_view_sees_female_rewritten() -> None:
    """反过来也成立:男主人看到女主人的"我"被换成她。"""
    msgs = [
        _human("我老公叫李建国", "u_female"),
        _ai("已记下，太太。", "u_female"),
        _human("我同事是谁", "u_male"),
    ]

    out = _rewrite(msgs, current="u_male")

    assert _contents(out) == [
        "李女士老公叫李建国",
        "已记下，太太。",
        "我同事是谁",
    ]


# ---------------------------------------------------------------------------
# 3. 改写细节
# ---------------------------------------------------------------------------


def test_possessive_marker_is_preserved() -> None:
    """"我的"→"张先生的"(带"的"),不是"张先生我的"。"""
    msgs = [_human("我的同事张伟", "u_male")]

    out = _rewrite(msgs)

    assert _contents(out) == ["张先生的同事张伟"]


def test_plural_marker_is_rewritten() -> None:
    """"我们"→"张先生们"不太自然,但至少要换掉"我们"这个词。"""
    msgs = [_human("我们公司有个规矩", "u_male")]

    out = _rewrite(msgs)

    assert "我们" not in _contents(out)[0]


def test_unowned_messages_are_untouched() -> None:
    """没有归属信息的消息(老数据 / 工具消息)→ 不动。

    宁好多给一点上下文,也不能因为缺字段去猜、改用户的原话。
    """
    msgs = [
        _human("没有标记的老消息"),
        ToolMessage(content='{"status":"ok"}', tool_call_id="x"),
        _ai("没有标记的管家回复"),
    ]

    out = _rewrite(msgs)

    assert _contents(out) == [
        "没有标记的老消息",
        '{"status":"ok"}',
        "没有标记的管家回复",
    ]


def test_empty_speaker_skips_rewriting() -> None:
    """不知道当前是谁说话 → 不改写。"""
    msgs = [
        _human("我同事张伟", "u_male"),
        _human("我同事是谁", "u_female"),
    ]

    out = _rewrite_history_referents(msgs, current_user_id="")

    assert out == msgs


def test_original_messages_are_not_mutated() -> None:
    """⭐⭐⭐ 改写只动**渲染视图**,checkpointer 里的原文不能被改。

    原文要留给 task 切分 / 记忆抽取 / 审计 ——
    如果改了,抽取出来的 fact 就会带上别人的名字。
    """
    original_user = "我同事张伟是后端工程师"
    original_ai = "已记下，女士。张伟先生——您的同事。"

    msgs = [
        _human(original_user, "u_male"),
        _ai(original_ai, "u_male"),
    ]

    out = _rewrite(msgs)

    # 原对象没被动过
    assert msgs[0].content == original_user
    assert msgs[1].content == original_ai
    # 改写的是副本
    assert out[0] is not msgs[0]
    assert out[1] is not msgs[1]
    assert out[0].content != original_user


def test_order_is_preserved() -> None:
    """改写后顺序不变(时间线不能乱)。"""
    msgs = [
        _human("第一句", "u_female"),
        _human("我说的", "u_male"),
        _ai("回复一", "u_female"),
        _ai("您的回复", "u_male"),
        _human("第三句", "u_female"),
    ]

    out = _rewrite(msgs)

    assert _contents(out) == [
        "第一句",
        "张先生说的",
        "回复一",
        "张先生的回复",
        "第三句",
    ]


def test_tool_call_chain_is_intact() -> None:
    """⭐ tool 调用链完整保留(工具上下文不能断)。

    改写不涉及丢消息 → 不存在孤儿 tool 消息的协议风险。
    """
    ai_with_tool = AIMessage(
        content="",
        additional_kwargs={"user_id": "u_male", "spoken_to": "u_male"},
        tool_calls=[
            {
                "name": "resolve_person",
                "args": {"display_name": "张伟"},
                "id": "call_abc123",
                "type": "tool_call",
            }
        ],
    )
    tool_reply = ToolMessage(content='{"status": "ok"}', tool_call_id="call_abc123")
    msgs = [
        _human("我同事张伟是后端工程师", "u_male"),
        ai_with_tool,
        tool_reply,
        _human("我同事是谁", "u_female"),
    ]

    out = _rewrite(msgs)

    assert len(out) == 4
    assert any(getattr(m, "tool_call_id", None) == "call_abc123" for m in out)
    # tool_calls 没被改写破坏
    assert out[1].tool_calls[0]["id"] == "call_abc123"


def test_single_user_scenario_is_unchanged() -> None:
    """单用户场景 → 改写前后完全一致(零影响)。"""
    msgs = [
        _human("我明天去上海", "u_main"),
        _ai("好的，已经记下。", "u_main"),
        _ai("还有别的吩咐吗？", "u_main"),
    ]

    out = _rewrite(msgs, current="u_main")

    assert out == msgs


def test_missing_resolver_falls_back_to_user_id() -> None:
    """没有名字解析器 → 回退到 user_id(至少消除了歧义)。"""
    msgs = [_human("我同事张伟", "u_male")]

    out = _rewrite_history_referents(msgs, current_user_id="u_female")

    assert _contents(out) == ["u_male同事张伟"]
