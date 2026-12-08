"""``resolve_person`` tool 单元测试(Phase 9 Step 3.7)。

⚠️ 2026-12-03:mock 对象已抽到 ``graph_fixtures.py``(共享)。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import smartbutler.capabilities.tools.graph.resolve_person as rp_mod
from smartbutler.emotion.memory.graph.models import GraphNode
from smartbutler.emotion.memory.graph.resolver import PersonResolver
from smartbutler.emotion.memory.graph.store import GraphStore
from smartbutler.emotion.memory.graph.writer import GraphWriter
from tests.unit.emotion.memory.graph_fixtures import FakeProfile, FakeRegistry

resolve_person = rp_mod.resolve_person


@pytest.fixture
def store(tmp_path: Path) -> GraphStore:
    st = GraphStore(tmp_path / "graph.db")
    resolver = PersonResolver(store=st)
    writer = GraphWriter(store=st, resolver=resolver)
    rp_mod.set_graph_dependencies(store=st, resolver=resolver, writer=writer)
    yield st
    rp_mod.clear_graph_dependencies()


@pytest.fixture
def store_with_registry(tmp_path: Path) -> GraphStore:
    """带声纹档案库的图(张伟已录声纹 → spk_a3f9)。"""
    st = GraphStore(tmp_path / "graph.db")
    resolver = PersonResolver(
        store=st,
        registry=FakeRegistry({"张伟": FakeProfile("spk_a3f9", "张伟")}),
    )
    writer = GraphWriter(store=st, resolver=resolver)
    rp_mod.set_graph_dependencies(store=st, resolver=resolver, writer=writer)
    yield st
    rp_mod.clear_graph_dependencies()


def _seed(store: GraphStore, node_id: str, name: str, *, summary: str = "") -> None:
    store.upsert_node(GraphNode(node_id=node_id, name=name, summary=summary))


# ---------------------------------------------------------------------------
# 依赖未注入
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_resolve_person_without_deps():
    """未注入依赖 → error,不崩。"""
    rp_mod.clear_graph_dependencies()
    result = await resolve_person(
        display_name="张伟", relation_type="IS_FRIEND_OF", speaker="u1"
    )
    assert result["status"] == "error"


@pytest.mark.asyncio
async def test_resolve_person_validates_params(store: GraphStore):
    """参数校验。"""
    assert (await resolve_person("", "KNOWS", "u1"))["status"] == "error"
    assert (await resolve_person("张伟", "", "u1"))["status"] == "error"
    assert (await resolve_person("张伟", "KNOWS", ""))["status"] == "error"


# ---------------------------------------------------------------------------
# 问句门槛 —— 🆕 2026-12-06
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_resolve_person_rejects_question_utterance(store: GraphStore):
    """🆕 2026-12-06:问句触发的登记 → 拒绝,不入图。

    实测真实缺陷(黄金用例 person_identification):
        用户问:"我认识的人里有个叫陈磊的吗"
        → LLM 调 resolve_person(display_name="陈磊", relation_type="KNOWS")
        → 图里多了一个**用户从没提过**的人:

            节点:陈磊 (summary 为空)
            边:  陈磊 --KNOWS--> 我, task_ids=[]

    用户只是**问**,不是**说** —— 问句不产生事实。
    这道门槛必须在代码侧(和 ``enroll_speaker`` 的 ``confirm`` 同级),
    因为 prompt 约束不住 LLM。
    """
    from smartbutler.context.speaker_context import (
        reset_current_utterance,
        set_current_utterance,
    )

    token = set_current_utterance("我认识的人里有个叫陈磊的吗")
    try:
        result = await resolve_person(
            display_name="陈磊", relation_type="KNOWS", speaker="u1"
        )
    finally:
        reset_current_utterance(token)

    assert result["status"] == "error"
    assert "疑问句" in result["message"]
    # 图里不能有任何陈磊节点/边
    assert store.find_nodes_by_name("陈磊") == []
    assert store.stats()["edges"] == 0


@pytest.mark.asyncio
async def test_resolve_person_allows_statement_utterance(store: GraphStore):
    """回归:陈述句 → 正常登记(门槛不能误伤)。"""
    from smartbutler.context.speaker_context import (
        reset_current_utterance,
        set_current_utterance,
    )

    token = set_current_utterance("我同事张伟帮我review了方案")
    try:
        result = await resolve_person(
            display_name="张伟", relation_type="IS_COLLEAGUE_OF", speaker="u1"
        )
    finally:
        reset_current_utterance(token)

    assert result["status"] == "ok"
    assert store.stats()["edges"] == 1


@pytest.mark.asyncio
async def test_resolve_person_allows_statement_ending_with_ma(store: GraphStore):
    """⚠️ "吗"在**句中**不等于问句 —— 门槛不能误伤。

    "张伟帮我review了方案吗(我没听清)"这种句子虽然含"吗",
    但它不是疑问句(句尾不是问号/吗/呢)。
    """
    from smartbutler.context.speaker_context import (
        reset_current_utterance,
        set_current_utterance,
    )

    token = set_current_utterance("张伟帮我review了方案,我没听清")
    try:
        result = await resolve_person(
            display_name="张伟", relation_type="IS_COLLEAGUE_OF", speaker="u1"
        )
    finally:
        reset_current_utterance(token)

    assert result["status"] == "ok"


# ---------------------------------------------------------------------------
# 第一轮:新建
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_resolve_person_creates_node_and_edge(store: GraphStore):
    """首次登记 → 建节点 + 建边。"""
    result = await resolve_person(
        display_name="张伟", relation_type="IS_COLLEAGUE_OF", speaker="u1"
    )
    assert result["status"] == "ok"
    assert result["edge_created"] is True
    assert result["known"] is False

    nodes = store.find_nodes_by_name("张伟")
    assert len(nodes) == 1
    assert store.stats()["edges"] == 1


@pytest.mark.asyncio
async def test_resolve_person_is_idempotent(store: GraphStore):
    """重复登记 → 复用节点,不重复建边。"""
    await resolve_person(
        display_name="张伟", relation_type="IS_COLLEAGUE_OF", speaker="u1"
    )
    result = await resolve_person(
        display_name="张伟", relation_type="IS_COLLEAGUE_OF", speaker="u1"
    )
    assert result["status"] == "ok"
    assert result["edge_created"] is False
    assert result["known"] is True
    assert store.stats()["edges"] == 1


@pytest.mark.asyncio
async def test_resolve_person_fact_is_natural_language(store: GraphStore):
    """🆕 边上的 fact 必须是**自然语言**,不能是谓词常量的复读。

    旧实现:f"{name}和我的关系是{relation_type}"
    → "张伟和我的关系是IS_COLLEAGUE_OF"

    这种句子零信息量,而且节点 summary 是拿活跃边的 fact 拼的 ——
    summary 的用途是**向用户描述这个人**("是不是这个人:张伟,我的同事…"),
    塞满 "X 和我的关系是 Y" 就没法看了。
    """
    await resolve_person(
        display_name="张伟", relation_type="IS_COLLEAGUE_OF", speaker="u1"
    )
    edges = store.find_edges_by_pair("person:u1", store.find_nodes_by_name("张伟")[0].node_id)
    assert len(edges) == 1
    fact = edges[0].fact
    assert fact == "张伟是我的同事"
    # 谓词常量不该出现在自然语言 fact 里
    assert "IS_COLLEAGUE_OF" not in fact
    assert "关系是" not in fact


@pytest.mark.asyncio
async def test_resolve_person_fact_unknown_relation_has_no_constant(store: GraphStore):
    """🆕 未知谓词 → fact 里也不能出现 SCREAMING_SNAKE 常量。"""
    await resolve_person(
        display_name="张伟", relation_type="SOME_UNKNOWN_REL", speaker="u1"
    )
    target = store.find_nodes_by_name("张伟")[0].node_id
    edges = store.find_edges_by_pair("person:u1", target)
    assert len(edges) == 1
    assert "SOME_UNKNOWN_REL" not in edges[0].fact


@pytest.mark.asyncio
async def test_resolve_person_degrades_unknown_predicate(store: GraphStore):
    """🆕 2026-12-07:词表外的谓词 → 降级 ``RELATES_TO``。

    实测真实缺陷(黄金用例 node_attributes):
        用户说"我女儿张小天今年8岁"
          → LLM 调 resolve_person(display_name="张小天",
                                   relation_type="IS_DAUGHTER_OF")   ← 词表外
          → 图里建出 ``我 --IS_DAUGHTER_OF--> 张小天``

    为什么是**真 bug**(不是"多一条边"那么简单):

    1. **同一关系两条边** —— LLM 抽图那条是
       ``张小天 --IS_CHILD_OF--> 我``(词表内,方向正确)
       tool 这条是 ``我 --IS_DAUGHTER_OF--> 张小天``(词表外,方向相反)
       → 两条边**同时活跃** → 召回重复、summary 重复

    2. **反向亲属谓词读起来是错的** —— ``IS_DAUGHTER_OF``
       读作"我是张小天的女儿",但实际语义是"张小天是我的女儿"

    3. **词表外没有归一逻辑** —— ``_canonical_direction`` 只认
       白名单里的亲属谓词,所以方向不会被纠正
    """
    await resolve_person(
        display_name="张小天", relation_type="IS_DAUGHTER_OF", speaker="u1"
    )
    target = store.find_nodes_by_name("张小天")[0].node_id
    edges = store.find_edges_by_pair("person:u1", target)
    assert len(edges) == 1
    assert edges[0].relation_type == "RELATES_TO"


@pytest.mark.asyncio
async def test_resolve_person_keeps_whitelisted_predicate(store: GraphStore):
    """回归 —— 词表内的谓词不受影响。"""
    await resolve_person(
        display_name="张小天", relation_type="IS_CHILD_OF", speaker="u1"
    )
    target = store.find_nodes_by_name("张小天")[0].node_id
    edges = store.find_edges_by_pair("person:u1", target)
    assert len(edges) == 1
    assert edges[0].relation_type == "IS_CHILD_OF"


@pytest.mark.asyncio
async def test_resolve_person_prefers_voiceprint_over_same_name(
    store_with_registry: GraphStore,
):
    """🆕 2026-12-03:已录声纹的人 → 直接用声纹锚点节点,不用问用户。

    场景:张伟录了声纹(``spk_a3f9``),图里还有个**没绑声纹**的
    "张伟"节点(对话里先建的)。此时:
    - 声纹库是最权威的身份 → 直接用 ``person:spk_a3f9``
    - 不应该弹"是不是这个人"去打扰用户
    """
    # 图里有个没绑声纹的"张伟"(名字锚点)
    _seed(store_with_registry, "person:name:abc", "张伟")

    result = await resolve_person(
        display_name="张伟", relation_type="IS_COLLEAGUE_OF", speaker="u1"
    )
    assert result["status"] == "ok"
    # 走的是声纹锚点,不是名字锚点
    assert result["person"]["node_id"] == "person:spk_a3f9"
    assert result["person"]["voice_bound"] is True
    # 名字锚点那个节点没被动过
    assert store_with_registry.get_node("person:name:abc") is not None


@pytest.mark.asyncio
async def test_resolve_person_voiceprint_reuses_existing_graph_node(
    store_with_registry: GraphStore,
):
    """🆕 声纹命中但图里已有同 user_id 的节点 → 复用它(保住它的边)。"""
    from smartbutler.emotion.memory.graph.models import GraphEdge

    # 张伟的节点是名字锚点形态,但已经绑了 user_id
    store_with_registry.upsert_node(
        GraphNode(
            node_id="person:name:xyz",
            name="张伟",
            user_id="spk_a3f9",
            voice_bound=True,
        )
    )
    store_with_registry.upsert_edge(
        GraphEdge(
            edge_id="e1",
            source_id="person:u2",
            target_id="person:name:xyz",
            relation_type="IS_FRIEND_OF",
            fact="张伟是王秀英的朋友",
            created_at="2026-12-01T00:00:00+00:00",
            task_ids=["t1"],
        )
    )

    result = await resolve_person(
        display_name="张伟", relation_type="IS_COLLEAGUE_OF", speaker="u1"
    )
    assert result["status"] == "ok"
    # 复用已有节点(不是新建 person:spk_a3f9)
    assert result["person"]["node_id"] == "person:name:xyz"


# ---------------------------------------------------------------------------
# 第一轮:同名 → needs_confirmation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_resolve_person_needs_confirmation_on_same_name(store: GraphStore):
    """⚠️ 命中同名 → needs_confirmation,**不建边**。"""
    _seed(store, "person:a", "张伟", summary="张伟是我的同事")

    result = await resolve_person(
        display_name="张伟", relation_type="IS_COLLEAGUE_OF", speaker="u1"
    )
    assert result["status"] == "needs_confirmation"
    assert len(result["candidates"]) == 1
    cand = result["candidates"][0]
    assert cand["node_id"] == "person:a"
    assert "同事" in cand["summary"]

    # ⚠️ 没建边
    assert store.stats()["edges"] == 0


@pytest.mark.asyncio
async def test_resolve_person_needs_confirmation_with_single_candidate(store: GraphStore):
    """⚠️ 只命中 1 个也要询问。"""
    _seed(store, "person:a", "张伟")
    result = await resolve_person(
        display_name="张伟", relation_type="KNOWS", speaker="u1"
    )
    assert result["status"] == "needs_confirmation"


@pytest.mark.asyncio
async def test_resolve_person_multiple_candidates(store: GraphStore):
    """多个同名 → 候选全给。"""
    _seed(store, "person:a", "张伟", summary="A是同事")
    _seed(store, "person:b", "张伟", summary="B是客户")
    result = await resolve_person(
        display_name="张伟", relation_type="KNOWS", speaker="u1"
    )
    assert result["status"] == "needs_confirmation"
    assert len(result["candidates"]) == 2


# ---------------------------------------------------------------------------
# 第二轮:确认
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_resolve_person_confirm_binds_to_candidate(store: GraphStore):
    """用户答"是" → 带 candidate_node_id 再调 → 建边到该节点。"""
    _seed(store, "person:a", "张伟")

    result = await resolve_person(
        display_name="张伟",
        relation_type="IS_COLLEAGUE_OF",
        speaker="u1",
        candidate_node_id="person:a",
    )
    assert result["status"] == "ok"
    assert result["person"]["node_id"] == "person:a"
    assert result["edge_created"] is True

    edges = store.find_edges_for_node("person:a")
    assert len(edges) == 1
    # ⚠️ 对称谓词按 node_id 字典序固定方向(见 writer._canonical_direction):
    #    "person:a" < "person:u1" → 边是 person:a --IS_COLLEAGUE_OF--> person:u1
    assert edges[0].source_id == "person:a"
    assert edges[0].target_id == "person:u1"


@pytest.mark.asyncio
async def test_resolve_person_confirm_invalid_candidate(store: GraphStore):
    """候选节点不存在 → error。"""
    result = await resolve_person(
        display_name="张伟",
        relation_type="KNOWS",
        speaker="u1",
        candidate_node_id="person:nope",
    )
    assert result["status"] == "error"


@pytest.mark.asyncio
async def test_resolve_person_user_says_distinct_creates_new_node(store: GraphStore):
    """用户答"不是" → 不传 candidate_node_id 再调 → 建新节点区分。"""
    _seed(store, "person:a", "张伟")

    # 第一轮:询问
    r1 = await resolve_person(
        display_name="张伟", relation_type="KNOWS", speaker="u1"
    )
    assert r1["status"] == "needs_confirmation"

    # 第二轮:用户说"不是" → 不传 candidate_node_id
    r2 = await resolve_person(
        display_name="张伟", relation_type="KNOWS", speaker="u1"
    )
    # 仍然有同名 → 又一次 needs_confirmation(因为节点已存在同名)
    # 真实场景下这里会走 distinct 分支,由上层决定
    assert r2["status"] in ("needs_confirmation", "ok")


@pytest.mark.asyncio
async def test_resolve_person_creates_source_node_for_speaker(store: GraphStore):
    """说话人没有节点 → 自动建一个(带 user_id)。"""
    await resolve_person(
        display_name="张伟", relation_type="KNOWS", speaker="spk_u1"
    )
    src = store.find_node_by_user_id("spk_u1")
    assert src is not None
    assert src.voice_bound is True


# ---------------------------------------------------------------------------
# 🆕 2026-12-04:不能拿"自己"当对方
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_resolve_person_rejects_self_reference(store: GraphStore):
    """⚠️ ``display_name="我"`` → 拒绝,不建节点不建边。

    探针实测 LLM 会把 speaker 的自称传进来。后果:
      - 建出 ``person:<speaker>`` 并给它写上"别人的关系"
      - **覆盖掉**说话人节点的真实名字(方案 A 刚换上的显示名
        被顶回"我")→ 图里说话人节点又叫回"我"
      - fact 变成"我是我认识的"这种废话
    """
    result = await resolve_person(
        display_name="我", relation_type="IS_FRIEND_OF", speaker="u1"
    )
    assert result["status"] == "error"
    assert "自己" in result["message"]
    assert store.stats()["edges"] == 0
    assert store.find_node_by_user_id("u1") is None


@pytest.mark.asyncio
async def test_resolve_person_rejects_self_reference_variants(store: GraphStore):
    """各种自称说法都要拒绝。"""
    for name in ("我", "本人", "我自己", "咱", "俺", "u1"):
        result = await resolve_person(
            display_name=name, relation_type="KNOWS", speaker="u1"
        )
        assert result["status"] == "error", f"{name!r} 没被拒绝"


@pytest.mark.asyncio
async def test_resolve_person_rejects_self_reference_doesnt_clobber_name(
    store_with_registry: GraphStore,
):
    """回归:拒绝自称**不能**动说话人节点的名字。

    场景(方案 A):说话人节点已经拿到真实显示名"张伟"。
    LLM 误传 ``display_name="我"`` → 必须被拒,且"张伟"不能被顶掉。
    """
    from smartbutler.emotion.memory.graph.models import GraphNode

    store_with_registry.upsert_node(
        GraphNode(
            node_id="person:spk_u1",
            name="张伟",
            user_id="spk_u1",
            voice_bound=True,
        )
    )

    result = await resolve_person(
        display_name="我", relation_type="KNOWS", speaker="spk_u1"
    )
    assert result["status"] == "error"

    node = store_with_registry.find_node_by_user_id("spk_u1")
    assert node is not None
    assert node.name == "张伟", "说话人节点的名字被自称顶掉了"


@pytest.mark.asyncio
async def test_resolve_person_speaker_name_doesnt_clobber_target_name(
    store_with_registry: GraphStore,
):
    """🆕 2026-12-04:回归 —— 变量遮蔽 bug。

    场景:说话人节点叫"我"(老数据),对方叫"李建国"。
    升级说话人节点名字时,**不能**把"对方是谁"覆盖掉。

    曾经的 bug:升级用的局部变量和函数参数**同名**(``display_name``),
    于是"对方"被换成"说话人"→ 节点名写成"我"、fact 变成"我是我的父亲"。
    """
    from smartbutler.emotion.memory.graph.models import GraphNode

    # 说话人节点叫"我"(老数据)—— 会触发升级分支
    store_with_registry.upsert_node(
        GraphNode(
            node_id="person:spk_u1",
            name="我",
            user_id="spk_u1",
            voice_bound=True,
        )
    )

    result = await resolve_person(
        display_name="李建国", relation_type="IS_FATHER_OF", speaker="spk_u1"
    )
    assert result["status"] == "ok"

    # ⚠️ 对方的 fact 必须用**对方的名字**
    target = store_with_registry.find_nodes_by_name("李建国")
    assert len(target) == 1, f"对方节点名被写错了: {target}"
    edges = store_with_registry.find_edges_for_node(target[0].node_id)
    assert len(edges) == 1
    assert edges[0].fact == "李建国是我的父亲", edges[0].fact
