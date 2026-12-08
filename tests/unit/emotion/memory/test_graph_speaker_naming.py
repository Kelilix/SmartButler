"""🆕 2026-12-04:说话人节点命名 + 召回串台(方案 A + 方案 C)。

## 背景(多用户场景的 bug)

说话人节点的 ``name`` 原本硬编码成"我"。于是图里可能出现:

    person:spk_zhang     name="我"   user_id=spk_zhang   ← 张伟
    person:spk_mama      name="我"   user_id=spk_mama    ← 妈妈

**几十个都叫"我"的节点**。

召回路径 2 的判据是 ``node.name in query`` —— 节点名出现在 query 里就
命中。于是"我妈怎么样"这种含"我"的问句会**同时命中所有说话人节点**,
把别人的关系串台进来。

## 修复

- **方案 A**:说话人节点用**真实显示名**(声纹档案里登记的名字),
  不再一律叫"我"。查不到才回退成"我"。
- **方案 C**:召回路径 2 **跳过当前说话人自己的节点** —— 路径 2 的
  职责是"补充 query 里提到的**别人**",说话人自己的关系路径 1 已经全给了。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from smartbutler.emotion.memory.graph.models import GraphEdge, GraphNode, make_edge_id
from smartbutler.emotion.memory.graph.resolver import PersonResolver
from smartbutler.emotion.memory.graph.store import GraphStore
from smartbutler.emotion.memory.graph.writer import GraphWriter
from tests.unit.emotion.memory.graph_fixtures import FakeProfile, FakeRegistry


# ---------------------------------------------------------------------------
# fixture
# ---------------------------------------------------------------------------


class _RecordingRegistry(FakeRegistry):
    """记录 ``get()`` 调用次数 —— 用来验证路径 A 真的查了档案。"""

    def __init__(self, profiles: dict[str, FakeProfile]) -> None:
        super().__init__(profiles)
        self.get_calls: list[str] = []

    async def get(self, user_id: str) -> FakeProfile | None:
        self.get_calls.append(user_id)
        for p in self._profiles.values():
            if p.user_id == user_id:
                return p
        return None


@pytest.fixture
def registry() -> _RecordingRegistry:
    """声纹档案库:张伟 + 妈妈,都登记了显示名。"""
    return _RecordingRegistry(
        {
            "张伟": FakeProfile("spk_zhang", "张伟"),
            "妈妈": FakeProfile("spk_mama", "妈妈"),
        }
    )


@pytest.fixture
def store(tmp_path: Path) -> GraphStore:
    return GraphStore(tmp_path / "graph.db")


@pytest.fixture
def writer(store: GraphStore, registry: FakeRegistry) -> GraphWriter:
    resolver = PersonResolver(store=store, registry=registry)
    return GraphWriter(store=store, resolver=resolver)


def _seed_edge(store: GraphStore, src: str, tgt: str, rel: str, fact: str) -> None:
    """手工塞一条边(不经过 LLM 抽取)。"""
    store.upsert_node(GraphNode(node_id=src, name=src))
    store.upsert_node(GraphNode(node_id=tgt, name=tgt))
    store.upsert_edge(
        GraphEdge(
            edge_id=make_edge_id(src, rel, tgt),
            source_id=src,
            target_id=tgt,
            relation_type=rel,
            fact=fact,
        )
    )


# ---------------------------------------------------------------------------
# 方案 A:说话人节点用真实显示名
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_speaker_node_uses_real_display_name(
    writer: GraphWriter, store: GraphStore, registry: _RecordingRegistry
):
    """🆕 方案 A:说话人节点的名字是真实显示名,不是"我"。"""
    await writer.write_task(
        task_id="t-1",
        result=_extraction_result("王秀英", "IS_MOTHER_OF", "王秀英是我的母亲"),
        speaker="spk_zhang",
        valid_at=None,
    )

    node = store.find_node_by_user_id("spk_zhang")
    assert node is not None, "说话人节点没建出来"
    assert node.name == "张伟", f"节点名应该是真实显示名,实际是 {node.name!r}"
    assert node.name != "我"

    # 确实查了声纹档案
    assert "spk_zhang" in registry.get_calls


@pytest.mark.asyncio
async def test_speaker_node_falls_back_to_wo_when_no_registry(
    writer: GraphWriter, store: GraphStore
):
    """查不到显示名 → 回退成"我"(保留旧行为,不写垃圾值)。"""
    # writer 用的 resolver 没接 registry
    writer._resolver._registry = None  # type: ignore[attr-defined]

    await writer.write_task(
        task_id="t-1",
        result=_extraction_result("王秀英", "IS_MOTHER_OF", "王秀英是我的母亲"),
        speaker="spk_zhang",
        valid_at=None,
    )

    node = store.find_node_by_user_id("spk_zhang")
    assert node is not None
    assert node.name == "我", "查不到名字时应该回退成'我'"


@pytest.mark.asyncio
async def test_existing_speaker_node_renamed_from_wo(
    writer: GraphWriter, store: GraphStore
):
    """🆕 老数据兜底:节点名是"我" → 顺手升级成真实显示名。

    场景:升级前的库,说话人节点叫"我"。升级后再次落图时,
    应该把名字改成真实显示名,避免召回串台。
    """
    # 先造一个"老数据"节点
    store.upsert_node(
        GraphNode(
            node_id="person:spk_zhang",
            name="我",
            user_id="spk_zhang",
            voice_bound=True,
        )
    )

    await writer.write_task(
        task_id="t-1",
        result=_extraction_result("王秀英", "IS_MOTHER_OF", "王秀英是我的母亲"),
        speaker="spk_zhang",
        valid_at=None,
    )

    node = store.find_node_by_user_id("spk_zhang")
    assert node is not None
    assert node.name == "张伟", "老节点应该被升级成真实显示名"


# ---------------------------------------------------------------------------
# 方案 C:召回路径 2 跳过说话人自己的节点
# ---------------------------------------------------------------------------


def _make_facade(store: GraphStore):
    """造一个最小可用的 MemoryFacade(只测召回的图边收集)。"""
    from smartbutler.emotion.memory.facade import MemoryFacade

    facade = MemoryFacade.__new__(MemoryFacade)
    facade._graph_store = store
    facade._graph_max_edges = 10
    facade._graph_recall_max_edges = 10
    return facade


def _make_ctx(user_id: str):
    from smartbutler.emotion.memory.facade import MemoryContext

    return MemoryContext(user_id=user_id)


@pytest.mark.asyncio
async def test_recall_path2_skips_speaker_own_node(store: GraphStore):
    """🆕 方案 C:路径 2 不再命中说话人自己的节点。

    场景(多用户串台):
      张伟的节点叫"我"(老数据),妈妈的节点也叫"我"(老数据)
      query = "我妈怎么样"(含"我")

    修复前:两个"我"节点都命中 → 妈妈的关系串台进来
    修复后:说话人自己的节点被排除 → 只有路径 1 的结果
    """
    store.upsert_node(
        GraphNode(
            node_id="person:spk_zhang",
            name="我",
            user_id="spk_zhang",
            voice_bound=True,
        )
    )
    store.upsert_node(
        GraphNode(
            node_id="person:spk_mama",
            name="我",
            user_id="spk_mama",
            voice_bound=True,
        )
    )
    # 张伟 → 母亲
    store.upsert_node(GraphNode(node_id="person:name:wx", name="王秀英"))
    store.upsert_edge(
        GraphEdge(
            edge_id=make_edge_id("person:name:wx", "IS_MOTHER_OF", "person:spk_zhang"),
            source_id="person:name:wx",
            target_id="person:spk_zhang",
            relation_type="IS_MOTHER_OF",
            fact="王秀英是我的母亲",
        )
    )
    # 妈妈 → 儿子
    store.upsert_node(GraphNode(node_id="person:name:zw", name="张伟"))
    store.upsert_edge(
        GraphEdge(
            edge_id=make_edge_id("person:name:zw", "IS_MOTHER_OF", "person:spk_mama"),
            source_id="person:name:zw",
            target_id="person:spk_mama",
            relation_type="IS_MOTHER_OF",
            fact="张伟是我的儿子",
        )
    )

    facade = _make_facade(store)
    edges = facade._collect_graph_edges(
        "我妈怎么样", ctx=_make_ctx("spk_zhang")
    )

    edge_ids = {e.edge_id for e in edges}
    mother_edge = make_edge_id(
        "person:name:wx", "IS_MOTHER_OF", "person:spk_zhang"
    )
    # 张伟自己的边(路径 1 拉的)→ 应该在
    assert mother_edge in edge_ids, "路径 1 应该拉到张伟自己的关系"

    # ⚠️ 关键断言:妈妈的关系**不该**被拉进来
    mama_edge = make_edge_id("person:name:zw", "IS_MOTHER_OF", "person:spk_mama")
    assert mama_edge not in edge_ids, "妈妈的关系串台进来了 —— 方案 C 没生效"


@pytest.mark.asyncio
async def test_recall_path2_keeps_legacy_wo_node_without_user_id(
    store: GraphStore,
):
    """⚠️ 方案 C 的判据是"这条边属于谁",**不是**"节点叫什么"。

    老数据里有个叫"我"的节点,但它**没有 user_id**(只被提到过,
    不是声纹锚定节点)。这种节点必须**保留** ——
    否则"我妈是谁"这种问句再也召回不了母亲的边。

    对比:妈妈那个节点**有 user_id**(spk_mama)且不是当前说话人
    → 属于"别人的说话人节点" → 跳过。
    """
    # 老数据:"我"节点,没有 user_id
    store.upsert_node(GraphNode(node_id="person:me", name="我"))
    store.upsert_node(GraphNode(node_id="person:mom", name="妈妈"))
    store.upsert_edge(
        GraphEdge(
            edge_id=make_edge_id("person:me", "IS_MOTHER_OF", "person:mom"),
            source_id="person:me",
            target_id="person:mom",
            relation_type="IS_MOTHER_OF",
            fact="我妈妈是我的母亲",
        )
    )

    facade = _make_facade(store)
    edges = facade._collect_graph_edges("我妈是谁", ctx=_make_ctx("spk_zhang"))
    edge_ids = {e.edge_id for e in edges}
    assert make_edge_id(
        "person:me", "IS_MOTHER_OF", "person:mom"
    ) in edge_ids, "老数据里没有 user_id 的'我'节点不该被排除"


@pytest.mark.asyncio
async def test_recall_path2_skips_other_users_speaker_node(store: GraphStore):
    """方案 C:别的用户的说话人节点 → 跳过(它的关系跟当前问句无关)。

    场景:妈妈也录了声纹,图里有 ``person:spk_mama``(名字"我")。
    张伟问"我妈怎么样"时,不该把妈妈自己的关系拉进来。
    """
    store.upsert_node(
        GraphNode(
            node_id="person:spk_mama",
            name="我",
            user_id="spk_mama",
            voice_bound=True,
        )
    )
    store.upsert_node(GraphNode(node_id="person:name:zw", name="张伟"))
    store.upsert_edge(
        GraphEdge(
            edge_id=make_edge_id("person:name:zw", "IS_MOTHER_OF", "person:spk_mama"),
            source_id="person:name:zw",
            target_id="person:spk_mama",
            relation_type="IS_MOTHER_OF",
            fact="张伟是我的儿子",
        )
    )

    facade = _make_facade(store)
    edges = facade._collect_graph_edges("我妈怎么样", ctx=_make_ctx("spk_zhang"))
    edge_ids = {e.edge_id for e in edges}
    assert make_edge_id(
        "person:name:zw", "IS_MOTHER_OF", "person:spk_mama"
    ) not in edge_ids, "别的用户的说话人节点不该被命中"


@pytest.mark.asyncio
async def test_recall_path2_still_matches_mentioned_person(store: GraphStore):
    """方案 C 不能误伤:路径 2 仍然要能命中"query 里提到的别人"。"""
    store.upsert_node(
        GraphNode(
            node_id="person:spk_zhang",
            name="张伟",
            user_id="spk_zhang",
            voice_bound=True,
        )
    )
    store.upsert_node(GraphNode(node_id="person:name:lw", name="李雷"))
    store.upsert_node(GraphNode(node_id="person:name:wx", name="王秀英"))

    # 张伟 ——同事→ 李雷
    store.upsert_edge(
        GraphEdge(
            edge_id=make_edge_id("person:spk_zhang", "IS_COLLEAGUE_OF", "person:name:lw"),
            source_id="person:spk_zhang",
            target_id="person:name:lw",
            relation_type="IS_COLLEAGUE_OF",
            fact="李雷是我同事",
        )
    )
    # 王秀英 ——母亲→ 张伟
    store.upsert_edge(
        GraphEdge(
            edge_id=make_edge_id("person:name:wx", "IS_MOTHER_OF", "person:spk_zhang"),
            source_id="person:name:wx",
            target_id="person:spk_zhang",
            relation_type="IS_MOTHER_OF",
            fact="王秀英是我的母亲",
        )
    )

    facade = _make_facade(store)

    # query 提到"李雷" → 李雷的边要被拉出来
    edges = facade._collect_graph_edges(
        "李雷最近怎么样", ctx=_make_ctx("spk_zhang")
    )
    edge_ids = {e.edge_id for e in edges}
    assert make_edge_id(
        "person:spk_zhang", "IS_COLLEAGUE_OF", "person:name:lw"
    ) in edge_ids, "路径 2 应该命中 query 里提到的'李雷'"

    # query 提到"王秀英" → 母亲的边要被拉出来
    edges = facade._collect_graph_edges(
        "王秀英最近怎么样", ctx=_make_ctx("spk_zhang")
    )
    edge_ids = {e.edge_id for e in edges}
    assert make_edge_id(
        "person:name:wx", "IS_MOTHER_OF", "person:spk_zhang"
    ) in edge_ids, "路径 2 应该命中 query 里提到的'王秀英'"


# ---------------------------------------------------------------------------
# 反向亲属谓词修正
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_inverse_child_predicate_is_fixed(
    writer: GraphWriter, store: GraphStore, registry: _RecordingRegistry
):
    """🆕 2026-12-04:"张伟是我儿子" 配 ``IS_MOTHER_OF`` → 修正成 ``IS_CHILD_OF``。

    LLM 偶尔把"张伟是我儿子"抽成 ``我 --IS_MOTHER_OF--> 张伟``。
    按谓词语义读作"张伟是我妈" —— 说反了。

    正确写法:``张伟 --IS_CHILD_OF--> 我``。
    """
    await writer.write_task(
        task_id="t-1",
        result=_extraction_result(
            "张伟", "IS_MOTHER_OF", "张伟是我儿子", speaker_name="妈妈"
        ),
        speaker="spk_mama",
        valid_at=None,
    )

    edges = store.list_edges()
    assert len(edges) == 1
    e = edges[0]
    assert e.relation_type == "IS_CHILD_OF", (
        f"反向亲属谓词没修正,实际是 {e.relation_type}"
    )
    # 方向:孩子 → 说话人
    assert e.source_id == "person:spk_zhang", e.source_id
    assert e.target_id == "person:spk_mama", e.target_id


@pytest.mark.asyncio
async def test_normal_parent_predicate_is_untouched(
    writer: GraphWriter, store: GraphStore
):
    """回归:正常亲属事实**不能**被误改。

    "王秀英是我的母亲" → 保持 ``IS_MOTHER_OF``,方向 王秀英 → 我。
    """
    await writer.write_task(
        task_id="t-1",
        result=_extraction_result(
            "王秀英", "IS_MOTHER_OF", "王秀英是我的母亲", speaker_name="张伟"
        ),
        speaker="spk_zhang",
        valid_at=None,
    )

    edges = store.list_edges()
    assert len(edges) == 1
    e = edges[0]
    assert e.relation_type == "IS_MOTHER_OF", "正常母亲关系不该被改"
    assert e.source_id != "person:spk_zhang", "方向不该翻转"
    assert e.target_id == "person:spk_zhang", e.target_id


@pytest.mark.asyncio
async def test_inverse_child_fix_keeps_fact_intact(
    writer: GraphWriter, store: GraphStore
):
    """修正谓词**不改 fact** —— fact 是原始证据,必须原样保留。"""
    await writer.write_task(
        task_id="t-1",
        result=_extraction_result(
            "张伟", "IS_MOTHER_OF", "张伟是我儿子", speaker_name="妈妈"
        ),
        speaker="spk_mama",
        valid_at=None,
    )

    e = store.list_edges()[0]
    assert e.fact == "张伟是我儿子", "fact 不该被改写"


# ---------------------------------------------------------------------------
# helper
# ---------------------------------------------------------------------------


def _extraction_result(
    other_name: str,
    relation: str,
    fact: str,
    *,
    speaker_name: str = "张伟",
):
    """构造一个只含一条边的抽取结果(source = 说话人)。

    ⚠️ source 用**说话人的真实显示名**(不是"我")—— 解析器按名字
    查节点,只有真实名才能命中 ``person:spk_xxx`` 那个声纹锚点节点。
    """
    from smartbutler.emotion.memory.graph.extractor import ExtractionResult
    from smartbutler.emotion.memory.graph.models import GraphEdgeCandidate

    return ExtractionResult(
        nodes=[
            GraphNode(node_id=speaker_name, name=speaker_name),
            GraphNode(node_id=other_name, name=other_name),
        ],
        edges=[
            GraphEdgeCandidate(
                source=speaker_name,
                target=other_name,
                relation_type=relation,
                fact=fact,
            )
        ],
    )
