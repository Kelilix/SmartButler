"""🆕 2026-12-03:人物图记忆 —— **端到端流程测试**。

## 覆盖的分支(对应《人物图记忆业务流程》)

| 用例 | 覆盖分支 |
|---|---|
| ``test_branch_known_speaker_full_flow`` | 分支 A:已知声纹 → 说话人节点 → 抽图 → 召回 |
| ``test_branch_stranger_then_enroll`` | 分支 B:陌生人 → 采集声纹 → 认领节点 |
| ``test_branch_mentioned_person_new_node`` | 分支 C③:提到陌生人 → 建无声纹节点 |
| ``test_branch_mentioned_person_same_name`` | 分支 C②:同名 → 消歧确认 |
| ``test_branch_voiceprint_anchor_wins`` | 分支 C①:声纹档案优先于同名 |
| ``test_branch_relation_evolution`` | 分支 D:矛盾消解(同事→朋友) |
| ``test_branch_multi_turn_accumulation`` | 多轮沉淀,节点/边累积 |

## 原则

- **不 mock 掉被测逻辑** —— 真的走 ``GraphExtractor`` → ``GraphWriter``
  → ``GraphStore`` → ``ContradictionResolver`` → ``PersonResolver``。
- **只 mock 外部世界**:LLM 返回值(模拟 DeepSeek)、ASR、embedder、声纹库。
- **不联网、不需要凭证** —— 全部跑得起来。

## mock DeepSeek 的方式

``FakeLLM`` 支持**按顺序返回**不同响应,用来模拟"多轮对话里模型
每次抽出来的东西不一样"::

    llm = FakeLLM(responses=[
        {"nodes": [...], "edges": [...]},   # 第 1 轮抽取
        {"nodes": [...], "edges": [...]},   # 第 2 轮抽取
    ])
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from smartbutler.emotion.memory.facade import MemoryContext, MemoryFacade
from smartbutler.emotion.memory.graph.extractor import GraphExtractor
from smartbutler.emotion.memory.graph.hooks import GraphExtractHook
from smartbutler.emotion.memory.graph.models import GraphNode
from smartbutler.emotion.memory.graph.resolver import PersonResolver
from smartbutler.emotion.memory.graph.store import GraphStore
from smartbutler.emotion.memory.graph.writer import GraphWriter
from tests.unit.emotion.memory.graph_fixtures import (
    FakeLLM,
    FakeMsg,
    FakeProfile,
    FakeRegistry,
    FakeTaskIndex,
    make_llm_payload,
)


# ---------------------------------------------------------------------------
# 夹具
# ---------------------------------------------------------------------------


@pytest.fixture
def store(tmp_path: Path) -> GraphStore:
    return GraphStore(tmp_path / "graph.db")


@pytest.fixture
def resolver(store: GraphStore) -> PersonResolver:
    return PersonResolver(store=store)


@pytest.fixture
def writer(store: GraphStore, resolver: PersonResolver) -> GraphWriter:
    return GraphWriter(store=store, resolver=resolver)


@pytest.fixture
def facade(tmp_path: Path) -> MemoryFacade:
    """带图库绑定的 facade(召回测试用)。"""
    from smartbutler.capabilities.embedding import StubEmbedder
    from smartbutler.emotion.memory.facade import MemoryFacade
    from smartbutler.emotion.memory.hooks import MemoryHooks
    from smartbutler.emotion.memory.importance import ImportanceScorer
    from smartbutler.emotion.memory.long_term import LongTermStore
    from smartbutler.emotion.memory.retrieval import MemoryRetriever
    from smartbutler.storage import QdrantStorage

    q = QdrantStorage(path=tmp_path / "q", collection="t", vector_size=64)
    long_term = LongTermStore(q)
    embedder = StubEmbedder(dimension=64)
    retriever = MemoryRetriever(long_term, embedder, ImportanceScorer())
    return MemoryFacade(retriever, MemoryHooks(), long_term, embedder)


@pytest.fixture(autouse=True)
def _reset_resolve_person_deps():
    """``resolve_person`` 用的是**模块级全局** —— 每个用例前后都要清干净。

    不清的话,上一个用例注入的 store 会漏到下一个用例,
    出现"断言 1 条边,实际 2 条"这种看不懂的失败。
    """
    from smartbutler.capabilities.tools.graph import resolve_person as rp

    yield
    rp.clear_graph_dependencies()


def _edge(source: str, rel: str, target: str, fact: str) -> dict[str, str]:
    return {
        "source": source,
        "relation_type": rel,
        "target": target,
        "fact": fact,
    }


def _nodes(*names: str) -> list[dict[str, str]]:
    return [{"name": n, "type": "Person"} for n in names]


def _find_edge(
    store: GraphStore, source_id: str, relation: str, target_id: str
) -> Any:
    """按 (source, relation, target) 精确找一条边。

    ⚠️ 不能用 ``find_edges_by_pair`` 判方向 —— 它是**无向**的。
    """
    for e in store.list_edges():
        if (
            e.source_id == source_id
            and e.relation_type == relation
            and e.target_id == target_id
        ):
            return e
    return None


def _all_edges(store: GraphStore) -> list[Any]:
    """取全部边(按端点排序,保证断言稳定)。"""
    return sorted(
        store.list_edges(),
        key=lambda e: (e.source_id, e.relation_type, e.target_id),
    )


# ---------------------------------------------------------------------------
# 分支 A:已知声纹的完整链路
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_branch_known_speaker_full_flow(
    store: GraphStore, writer: GraphWriter
):
    """分支 A:声纹认出是谁 → 说话人节点 → 抽图 → 边挂在说话人节点上。

    场景:妈妈(声纹已登记 spk_mama)说"我同事张伟帮我review了方案"。
    期望:
    - 说话人节点 = ``person:spk_mama``(不是名字哈希节点)
    - 张伟建无声纹节点(从没提过,没声纹)
    - 边 = 「妈妈 ——同事→ 张伟」
    """
    # 张伟的档案在声纹库里,但**图里还没有**他的节点
    registry = FakeRegistry({"张伟": FakeProfile("spk_zhang", "张伟")})
    resolver = PersonResolver(store=store, registry=registry)
    writer = GraphWriter(store=store, resolver=resolver)

    llm = FakeLLM(
        json.dumps(
            make_llm_payload(
                edges=[
                    _edge("我", "IS_COLLEAGUE_OF", "张伟", "张伟是我的同事"),
                ],
                nodes=_nodes("我", "张伟"),
            ),
            ensure_ascii=False,
        )
    )
    hook = GraphExtractHook(
        extractor=GraphExtractor(llm=llm),
        writer=writer,
        task_index=FakeTaskIndex(
            [FakeMsg("user", "我同事张伟帮我review了方案", "spk_mama")]
        ),
    )

    await hook._extract_and_write(task_id="t-a1", title="聊同事")

    # 1) 说话人节点 = 声纹锚点
    mama = store.find_node_by_user_id("spk_mama")
    assert mama is not None, "说话人节点没按 user_id 建出来"
    assert mama.node_id == "person:spk_mama"
    assert mama.voice_bound is True

    # 2) 张伟:图里没有 → 走声纹档案 → 声纹锚点节点
    zhang = store.find_node_by_user_id("spk_zhang")
    assert zhang is not None, "张伟(声纹库里有人)没建出声纹锚点节点"
    assert zhang.node_id == "person:spk_zhang"

    # 3) 边:对称谓词 → 按 node_id 字典序
    edges = _all_edges(store)
    assert len(edges) == 1
    e = edges[0]
    assert e.relation_type == "IS_COLLEAGUE_OF"
    assert {e.source_id, e.target_id} == {"person:spk_mama", "person:spk_zhang"}
    assert e.fact == "张伟是我的同事"

    # 4) 没有"我"的**流动节点**(名字哈希节点)
    #
    # ⚠️ 说话人节点的名字就叫"我"(writer 建节点时固定这么写),
    # 所以不能断言 find_nodes_by_name("我") == []。
    # 要断言的是:**没有**多出一个 person:name:<hash> 形态的"我"。
    stray = [
        n
        for n in store.find_nodes_by_name("我")
        if not n.node_id.startswith("person:spk_")
    ]
    assert stray == [], f"建出了多余的'我'流动节点: {stray}"


# ---------------------------------------------------------------------------
# 分支 B:陌生人 → 采集声纹 → 认领节点
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_branch_stranger_then_enroll(store: GraphStore):
    """分支 B:陌生人建无声纹节点 → 后来录声纹 → 认领该节点。

    期望:录完声纹后,原来的无声纹节点**被认领**(node_id 不变,
    已有的边全部保住),而不是另建一个节点。
    """
    from smartbutler.emotion.memory.graph.binding import VoiceBinding

    # 1) 对话里提到"妈妈" → 建无声纹节点
    resolver = PersonResolver(store=store)
    writer = GraphWriter(store=store, resolver=resolver)
    llm = FakeLLM(
        json.dumps(
            make_llm_payload(
                edges=[_edge("我", "IS_MOTHER_OF", "妈妈", "妈妈是我的母亲")],
                nodes=_nodes("我", "妈妈"),
            ),
            ensure_ascii=False,
        )
    )
    hook = GraphExtractHook(
        extractor=GraphExtractor(llm=llm),
        writer=writer,
        task_index=FakeTaskIndex([FakeMsg("user", "我妈妈今天来我家做饭", "spk_me")]),
    )
    await hook._extract_and_write(task_id="t-b1", title="聊妈妈")

    mom = store.find_nodes_by_name("妈妈")
    assert len(mom) == 1
    mom_node = mom[0]
    assert mom_node.user_id is None, "还没录声纹,不该有 user_id"
    assert mom_node.voice_bound is False
    original_node_id = mom_node.node_id

    # 2) 后来录了声纹 → 绑定
    binder = VoiceBinding(store=store, resolver=resolver)
    outcome = await binder.bind(
        user_id="spk_mama",
        display_name="妈妈",
        confirm=False,
    )

    # 3) 认领了原节点,不是新建
    assert outcome.status in ("bound", "created"), outcome.status
    claimed = store.find_node_by_user_id("spk_mama")
    assert claimed is not None, "声纹绑定后按 user_id 查不到节点"
    assert claimed.node_id == original_node_id, (
        "应该认领原来的无声纹节点(node_id 不变),"
        f"实际 {claimed.node_id} != {original_node_id}"
    )
    assert claimed.voice_bound is True

    # 4) 之前挂的边还在
    edges = _all_edges(store)
    assert len(edges) == 1
    assert edges[0].relation_type == "IS_MOTHER_OF"


@pytest.mark.asyncio
async def test_branch_enroll_creates_node_when_absent(store: GraphStore):
    """分支 B 变体:图里**完全没有**这个人 → 直接建声纹锚点节点。

    期望:建出 ``person:spk_new``,user_id + voice_bound 都有。
    """
    from smartbutler.emotion.memory.graph.binding import VoiceBinding

    binder = VoiceBinding(store=store, resolver=PersonResolver(store=store))
    outcome = await binder.bind(
        user_id="spk_new",
        display_name="老李",
        confirm=False,
    )
    assert outcome.status == "created", outcome.status

    node = store.find_node_by_user_id("spk_new")
    assert node is not None
    assert node.node_id == "person:spk_new"
    assert node.user_id == "spk_new"
    assert node.voice_bound is True


@pytest.mark.asyncio
async def test_branch_enroll_same_name_all_bound_creates_distinct(store: GraphStore):
    """分支 B 变体:同名的人**都**有声纹了 → 建区分节点。

    场景:图里"张伟"已经绑了 spk_old,现在 spk_new 也自称"张伟"。
    期望:建出区分节点,不去污染老节点。
    """
    from smartbutler.emotion.memory.graph.binding import VoiceBinding

    store.upsert_node(
        GraphNode(
            node_id="person:spk_old",
            name="张伟",
            user_id="spk_old",
            voice_bound=True,
        )
    )
    binder = VoiceBinding(store=store, resolver=PersonResolver(store=store))
    outcome = await binder.bind(
        user_id="spk_new",
        display_name="张伟",
        confirm=False,
    )
    assert outcome.status == "distinct", outcome.status

    # 老节点没被动
    old = store.find_node_by_user_id("spk_old")
    assert old is not None and old.node_id == "person:spk_old"
    # 新的是区分节点
    new = store.find_node_by_user_id("spk_new")
    assert new is not None
    assert new.node_id != "person:spk_old"


# ---------------------------------------------------------------------------
# 分支 C:对话里提到别人
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_branch_mentioned_person_new_node(store: GraphStore, writer: GraphWriter):
    """分支 C③:提到从没听过的人 → 建**无声纹**节点。

    期望:节点存在但 user_id=None / voice_bound=False
    —— "知道有这么个人,不认识他"。
    """
    llm = FakeLLM(
        json.dumps(
            make_llm_payload(
                edges=[_edge("我", "IS_COLLEAGUE_OF", "李雷", "李雷是我的同事")],
                nodes=_nodes("我", "李雷"),
            ),
            ensure_ascii=False,
        )
    )
    hook = GraphExtractHook(
        extractor=GraphExtractor(llm=llm),
        writer=writer,
        task_index=FakeTaskIndex([FakeMsg("user", "我同事李雷今天请我吃饭", "spk_me")]),
    )
    await hook._extract_and_write(task_id="t-c1", title="聊同事")

    li = store.find_nodes_by_name("李雷")
    assert len(li) == 1
    node = li[0]
    assert node.user_id is None, "没听过他说话,不该有 user_id"
    assert node.voice_bound is False
    # 边挂上了
    assert len(_all_edges(store)) == 1


@pytest.mark.asyncio
async def test_branch_mentioned_person_same_name(store: GraphStore):
    """分支 C②:图里有同名的人 → 返回 needs_confirmation(交给 LLM 问用户)。

    期望:不直接挂边,先要确认。
    """
    from smartbutler.capabilities.tools.graph import resolve_person as rp

    resolver = PersonResolver(store=store)
    rp.set_graph_dependencies(
        store=store,
        resolver=resolver,
        writer=GraphWriter(store=store, resolver=resolver),
    )
    # 图里已有一个"张伟"(跟说话人没关系)
    store.upsert_node(GraphNode(node_id="person:name:zhang1", name="张伟"))

    out = await rp.resolve_person(
        display_name="张伟",
        relation_type="IS_COLLEAGUE_OF",
        speaker="spk_me",
    )
    assert out["status"] == "needs_confirmation", out
    assert len(out["candidates"]) == 1
    # 还没挂边
    assert len(_all_edges(store)) == 0


@pytest.mark.asyncio
async def test_branch_voiceprint_anchor_wins(store: GraphStore):
    """分支 C①:声纹档案命中 → 直接用**声纹锚点**节点,不是同名节点。

    场景:图里有个"张伟"(别人),但声纹库里张伟 = spk_zhang。
    期望:用 ``person:spk_zhang``。
    """
    from smartbutler.capabilities.tools.graph import resolve_person as rp

    store.upsert_node(GraphNode(node_id="person:name:zhang1", name="张伟"))
    registry = FakeRegistry({"张伟": FakeProfile("spk_zhang", "张伟")})
    resolver = PersonResolver(store=store, registry=registry)
    rp.set_graph_dependencies(
        store=store,
        resolver=resolver,
        writer=GraphWriter(store=store, resolver=resolver),
    )

    out = await rp.resolve_person(
        display_name="张伟",
        relation_type="IS_COLLEAGUE_OF",
        speaker="spk_me",
    )
    assert out["status"] == "ok", out
    # node_id 藏在 person 里
    assert out["person"]["node_id"] == "person:spk_zhang", out
    # 边挂在声纹锚点上(对称谓词方向按 node_id 字典序,不固定哪头在前)
    edges = _all_edges(store)
    assert len(edges) == 1, edges
    e = edges[0]
    assert e.relation_type == "IS_COLLEAGUE_OF"
    assert {e.source_id, e.target_id} == {"person:spk_me", "person:spk_zhang"}, e
    # 老的同名节点没被污染
    #
    # ⚠️ 注意:图里现在有**两个**叫"张伟"的节点 ——
    #   - ``person:name:zhang1`` (之前就有的,别人)
    #   - ``person:spk_zhang``  (声纹命中,这次新建的)
    # 这不是 bug:声纹证明这是另一个人。关键是**老节点没被动过**。
    zhang_nodes = store.find_nodes_by_name("张伟")
    assert len(zhang_nodes) == 2, [n.node_id for n in zhang_nodes]
    old_node = store.get_node("person:name:zhang1")
    assert old_node is not None
    assert old_node.user_id is None, "老节点被污染了(不该有 user_id)"
    assert old_node.voice_bound is False, "老节点被污染了(不该有声纹)"


# ---------------------------------------------------------------------------
# 分支 D:后台抽图 —— 矛盾消解 + 多轮沉淀
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_branch_relation_termination_revives_edge(
    store: GraphStore, resolver: PersonResolver
):
    """分支 D:关系**终结**(同谓词 + LLM 判矛盾)→ 旧边失效 → 新事实**复活**它。

    场景:
      第1轮:"赵敏是我同事"        → 建 IS_COLLEAGUE_OF 边(活跃)
      第2轮:"赵敏已经离职了,不再是同事" → 同谓词,LLM 判矛盾

    期望(2026-12-03 修 bug 后的语义):
    - 矛盾消解先把老边标记失效
    - 因为 ``edge_id`` 只由「端点+谓词」决定,新事实命中**同一行**
      → ``upsert_edge`` 必须**复活**它(清掉 ``invalid_at``)
    - 最终:边是**活跃**的,fact 更新为最新的那句

    ⚠️ 修复前:边被标记失效后又只追加了 task_ids → 关系**永远活不过来**
    (既失效、又带着新 fact)。这个用例就是防那个 bug 复发的。
    """
    from smartbutler.emotion.memory.graph.contradiction import ContradictionResolver

    # 矛盾消解需要 LLM 判定 —— mock 成"总是矛盾"
    judge = FakeLLM(
        json.dumps({"contradicts": True, "reason": "关系已终结"})
    )
    writer = GraphWriter(
        store=store,
        resolver=resolver,
        contradiction=ContradictionResolver(store=store, llm=judge),
    )

    # 第1轮:同事
    llm1 = FakeLLM(
        json.dumps(
            make_llm_payload(
                edges=[_edge("我", "IS_COLLEAGUE_OF", "赵敏", "赵敏是我的同事")],
                nodes=_nodes("我", "赵敏"),
            ),
            ensure_ascii=False,
        )
    )
    hook1 = GraphExtractHook(
        extractor=GraphExtractor(llm=llm1),
        writer=writer,
        task_index=FakeTaskIndex([FakeMsg("user", "赵敏是我同事", "spk_me")]),
    )
    await hook1._extract_and_write(task_id="t-d1", title="聊赵敏")

    assert len(store.list_edges()) == 1
    assert store.list_edges()[0].invalid_at is None, "第1轮后边就该是活跃的"

    # 第2轮:离职(同谓词 → 走矛盾判定)
    llm2 = FakeLLM(
        json.dumps(
            make_llm_payload(
                edges=[
                    _edge(
                        "我",
                        "IS_COLLEAGUE_OF",
                        "赵敏",
                        "赵敏已经离职了,不再是同事",
                    )
                ],
                nodes=_nodes("我", "赵敏"),
            ),
            ensure_ascii=False,
        )
    )
    hook2 = GraphExtractHook(
        extractor=GraphExtractor(llm=llm2),
        writer=writer,
        task_index=FakeTaskIndex([FakeMsg("user", "赵敏上个月离职了", "spk_me")]),
    )
    await hook2._extract_and_write(task_id="t-d2", title="聊赵敏")

    edges = store.list_edges()
    # 同谓词 → 同一行(没有产生第二条边)
    assert len(edges) == 1, [e.edge_id for e in edges]

    e = edges[0]
    # ⚠️ 关键断言:矛盾消解 + upsert 之后,这条边必须是**活跃**的
    assert e.invalid_at is None, (
        "边被标记失效后没被复活 —— 关系永远活不过来(2026-12-03 修的 bug)"
    )
    # fact 更新为最新的那句
    assert e.fact == "赵敏已经离职了,不再是同事", e.fact
    # 两轮的溯源都在
    assert set(e.task_ids) == {"t-d1", "t-d2"}, e.task_ids


@pytest.mark.asyncio
async def test_branch_predicate_transition_keeps_both_edges(
    store: GraphStore, resolver: PersonResolver
):
    """分支 D:谓词**转变**(同事→朋友)→ 两条边并存,旧的仍活跃。

    ⚠️ 语义说明:矛盾消解器只对**同谓词**的边做判定
    (``contradiction.py`` 里 ``if e.relation_type != new_edge.relation_type:
    continue``)。谓词变了(同事→朋友)就是**另一条关系**,
    两条边并存是正确行为 —— 不是"矛盾"。

    期望:
    - ``IS_COLLEAGUE_OF`` 和 ``IS_FRIEND_OF`` 两条边都在
    - 都还活跃(没被误判失效)
    """
    from smartbutler.emotion.memory.graph.contradiction import ContradictionResolver

    judge = FakeLLM(json.dumps({"contradicts": True, "reason": "总是矛盾"}))
    writer = GraphWriter(
        store=store,
        resolver=resolver,
        contradiction=ContradictionResolver(store=store, llm=judge),
    )

    llm1 = FakeLLM(
        json.dumps(
            make_llm_payload(
                edges=[_edge("我", "IS_COLLEAGUE_OF", "赵敏", "赵敏是我的同事")],
                nodes=_nodes("我", "赵敏"),
            ),
            ensure_ascii=False,
        )
    )
    hook1 = GraphExtractHook(
        extractor=GraphExtractor(llm=llm1),
        writer=writer,
        task_index=FakeTaskIndex([FakeMsg("user", "赵敏是我同事", "spk_me")]),
    )
    await hook1._extract_and_write(task_id="t-p1", title="聊赵敏")

    llm2 = FakeLLM(
        json.dumps(
            make_llm_payload(
                edges=[_edge("我", "IS_FRIEND_OF", "赵敏", "赵敏现在是我朋友了")],
                nodes=_nodes("我", "赵敏"),
            ),
            ensure_ascii=False,
        )
    )
    hook2 = GraphExtractHook(
        extractor=GraphExtractor(llm=llm2),
        writer=writer,
        task_index=FakeTaskIndex([FakeMsg("user", "赵敏现在是我朋友了", "spk_me")]),
    )
    await hook2._extract_and_write(task_id="t-p2", title="聊赵敏")

    edges = store.list_edges()
    rels = {e.relation_type for e in edges}
    assert rels == {"IS_COLLEAGUE_OF", "IS_FRIEND_OF"}, rels
    # 谓词不同 → 不是矛盾 → 都活跃
    assert all(e.invalid_at is None for e in edges), (
        "谓词不同不该被判矛盾 —— 两条边都该保持活跃"
    )


@pytest.mark.asyncio
async def test_branch_multi_turn_accumulation(store: GraphStore, writer: GraphWriter):
    """多轮沉淀:三轮对话 → 节点/边正确累积,重复关系合并。

    场景:
      第1轮:"我妈妈叫王秀英" → 建王秀英 + 母亲边
      第2轮:"我爸爸叫李建国"   → 建李建国 + 父亲边
      第3轮:"王秀英是我妈,之前说过" → **同一关系** → 合并(不重复建边)
    """
    turns = [
        ("t-e1", "我妈妈叫王秀英", "我", "IS_MOTHER_OF", "王秀英", "王秀英是我的母亲"),
        ("t-e2", "我爸爸叫李建国", "我", "IS_FATHER_OF", "李建国", "李建国是我的父亲"),
        ("t-e3", "王秀英是我妈,这个我之前说过了", "我", "IS_MOTHER_OF", "王秀英", "王秀英是我的母亲"),
    ]
    for task_id, content, src, rel, tgt, fact in turns:
        llm = FakeLLM(
            json.dumps(
                make_llm_payload(
                    edges=[_edge(src, rel, tgt, fact)], nodes=_nodes(src, tgt)
                ),
                ensure_ascii=False,
            )
        )
        hook = GraphExtractHook(
            extractor=GraphExtractor(llm=llm),
            writer=writer,
            task_index=FakeTaskIndex([FakeMsg("user", content, "spk_me")]),
        )
        await hook._extract_and_write(task_id=task_id, title=content)

    # 节点:我 + 王秀英 + 李建国 = 3 个
    assert store.stats()["nodes"] == 3, store.stats()

    # 边:2 条(第3轮是同一关系 → 合并)
    assert store.stats()["edges"] == 2, store.stats()

    # 母亲边的溯源有两个 task
    wang = store.find_nodes_by_name("王秀英")[0]
    mother = _find_edge(store, wang.node_id, "IS_MOTHER_OF", "person:spk_me")
    assert mother is not None
    assert set(mother.task_ids) == {"t-e1", "t-e3"}, mother.task_ids

    # 重复的关系没产生第二条边
    all_mother = [
        e
        for e in _all_edges(store)
        if e.relation_type == "IS_MOTHER_OF"
    ]
    assert len(all_mother) == 1


@pytest.mark.asyncio
async def test_branch_recall_uses_speaker_anchor(
    store: GraphStore, facade: MemoryFacade
):
    """分支:召回 —— 问"我妈是谁",靠**说话人锚定**拉出关系。

    期望:图块里出现「王秀英 —母亲→ 我」。
    """
    facade.bind_graph_store(store)

    # 图里已有关系
    resolver = PersonResolver(store=store)
    writer = GraphWriter(store=store, resolver=resolver)
    llm = FakeLLM(
        json.dumps(
            make_llm_payload(
                edges=[_edge("我", "IS_MOTHER_OF", "王秀英", "王秀英是我的母亲")],
                nodes=_nodes("我", "王秀英"),
            ),
            ensure_ascii=False,
        )
    )
    hook = GraphExtractHook(
        extractor=GraphExtractor(llm=llm),
        writer=writer,
        task_index=FakeTaskIndex([FakeMsg("user", "我妈妈叫王秀英", "spk_me")]),
    )
    await hook._extract_and_write(task_id="t-f1", title="聊妈妈")

    # 召回:说话人是 spk_me
    block = facade._render_graph_block(
        "我妈是谁", ctx=MemoryContext(user_id="spk_me")
    )
    assert "人物关系" in block
    assert "王秀英" in block
    assert "母亲" in block


@pytest.mark.asyncio
async def test_branch_recall_falls_back_to_name_match(
    store: GraphStore, facade: MemoryFacade
):
    """边界:说话人**不在图里** → 靠"名字出现在 query 里"这条路径兜底。

    ⚠️ 说话人节点的名字叫"我" —— 任何含"我"的 query 都会命中它
    (这是**期望**行为:说话人自己的关系就该被召回)。

    所以这里用一个不含"我"、也不含别人名字的 query 来验证:
    说话人不在图里 + query 里没人名 → 召回为空(不瞎猜)。
    """
    facade.bind_graph_store(store)
    resolver = PersonResolver(store=store)
    writer = GraphWriter(store=store, resolver=resolver)
    llm = FakeLLM(
        json.dumps(
            make_llm_payload(
                edges=[_edge("我", "IS_MOTHER_OF", "王秀英", "王秀英是我的母亲")],
                nodes=_nodes("我", "王秀英"),
            ),
            ensure_ascii=False,
        )
    )
    hook = GraphExtractHook(
        extractor=GraphExtractor(llm=llm),
        writer=writer,
        task_index=FakeTaskIndex([FakeMsg("user", "我妈妈叫王秀英", "spk_me")]),
    )
    await hook._extract_and_write(task_id="t-g1", title="聊妈妈")

    # 说话人不认识 + query 里没任何人名 → 空块
    block = facade._render_graph_block(
        "今天天气怎么样", ctx=MemoryContext(user_id="spk_stranger")
    )
    assert block == ""

    # 但说话人自己认识时 → 靠锚定召回
    block2 = facade._render_graph_block(
        "今天天气怎么样", ctx=MemoryContext(user_id="spk_me")
    )
    assert "王秀英" in block2
