"""🆕 2026-12-05: 召回块的**任务类别**标注(闲聊污染的根因修复)。

## 缺陷背景

黄金用例 ``task_with_chitchat`` 实测::

    [u_main] 明天出差，帮我订票，明早8点的。      → task:booking
    [u_main] 对了今天周几来着                      → task:chitchat
    [u_main] 帮我看看明天的天气                     → task:web_parse

    [u_main] 我明天要办几件事
    [管家]   两件：出差、查看明日天气              ← **闲聊被算成一件正事**

## 根因

召回块里三条 fact 渲染出来**长得一模一样**::

    **【t-911416b00436】**(u_main)
    - **[u_main 说]** 明天出差，帮我订票，明早8点的。

LLM 分不出哪条是"要办的事"、哪条只是随口一问。

## 修法

客观分类**本来就有** —— 每条 fact 的 tag 里带着
``category:booking`` / ``category:chitchat`` / ``category:web_parse``
(任务分类器给的)。把它亮出来,LLM 就能分清。

⚠️ 只**陈述事实**("这条是闲聊,那条是正事"),不下指令
("所以你该答一件")—— 怎么回答仍然由 LLM 判断。
"""

from __future__ import annotations

from typing import Any

from smartbutler.emotion.memory.facade import MemoryFacade


def _make_facade() -> MemoryFacade:
    """造一个只用来渲染的 facade(不碰 retriever/store)。

    ⚠️ ``__new__`` 绕过了 ``__init__``,所以几个属性得手动补上 ——
    渲染路径会用到 ``_name_resolver`` / ``_min_score`` 等。
    """
    f = MemoryFacade.__new__(MemoryFacade)
    f._name_resolver = None   # 显示名解析器:None → 直接显示 user_id
    f._min_score = 0.0
    f._graph_store = None
    return f


def _hit(
    *,
    content: str,
    task_id: str,
    category: str,
    user_id: str = "u_main",
) -> dict[str, Any]:
    return {
        "key": f"mem:{task_id}",
        "content": content,
        "tags": [
            f"task:{task_id}",
            f"user:{user_id}",
            f"category:{category}",
            "status:completed",
        ],
        "score": 0.9,
    }


# ---------------------------------------------------------------------------
# 1. 类别标签渲染
# ---------------------------------------------------------------------------


def test_category_label_is_rendered_in_group_header() -> None:
    """⭐ 组标题里带上任务类别。"""
    f = _make_facade()
    hits = [
        _hit(content="明天出差，帮我订票。", task_id="t1", category="booking"),
    ]

    out = f._render_long_block(hits, speaker="u_main")

    assert "正事·预订" in out


def test_chitchat_category_is_marked_as_not_a_real_task() -> None:
    """⭐ 闲聊要显式标出"不算正事"。"""
    f = _make_facade()
    hits = [
        _hit(content="对了今天周几来着", task_id="t1", category="chitchat"),
    ]

    out = f._render_long_block(hits, speaker="u_main")

    assert "闲聊" in out
    assert "不算正事" in out


def test_web_parse_category_is_marked_as_not_a_real_task() -> None:
    """临时查询(查天气)也要标出"不算正事"。"""
    f = _make_facade()
    hits = [
        _hit(content="帮我看看明天的天气", task_id="t1", category="web_parse"),
    ]

    out = f._render_long_block(hits, speaker="u_main")

    assert "不算正事" in out


def test_each_task_group_gets_its_own_category() -> None:
    """⭐⭐ 三条 fact 分属三类 → 各自标出,LLM 能分辨正事/闲聊。"""
    f = _make_facade()
    hits = [
        _hit(content="明天出差，帮我订票，明早8点的。", task_id="t1", category="booking"),
        _hit(content="对了今天周几来着", task_id="t2", category="chitchat"),
        _hit(content="帮我看看明天的天气", task_id="t3", category="web_parse"),
    ]

    out = f._render_long_block(hits, speaker="u_main")

    assert "正事·预订" in out
    assert "闲聊" in out
    assert "临时查询" in out


# ---------------------------------------------------------------------------
# 2. 向后兼容
# ---------------------------------------------------------------------------


def test_hit_without_category_still_renders() -> None:
    """没有 category tag(老数据)→ 正常渲染,不崩。"""
    f = _make_facade()
    hits = [{
        "key": "mem:x",
        "content": "我住在上海",
        "tags": ["task:t1", "user:u_main"],
        "score": 0.9,
    }]

    out = f._render_long_block(hits, speaker="u_main")

    assert "住在上海" in out
    # 没有类别时不该出现悬空分隔符("**(u_main) — ")
    assert "**(u_main) —" not in out


def test_unknown_category_falls_back_to_raw_value() -> None:
    """未知类别 → 原样显示(不吞信息)。"""
    f = _make_facade()
    hits = [
        _hit(content="某件事", task_id="t1", category="some_new_kind"),
    ]

    out = f._render_long_block(hits, speaker="u_main")

    assert "some_new_kind" in out


def test_hit_category_helper_returns_empty_when_absent() -> None:
    """没有 category tag → 返回 ""。"""
    f = _make_facade()

    assert f._hit_category([{"tags": ["user:u_main"]}]) == ""
    assert f._hit_category([{"tags": []}]) == ""
    assert f._hit_category([]) == ""
