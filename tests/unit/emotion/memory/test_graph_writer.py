"""GraphWriter + GraphExtractHook 单元测试(Phase 9 Step 3.4)。"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from smartbutler.emotion.memory.graph.extractor import ExtractionResult
from smartbutler.emotion.memory.graph.hooks import GraphExtractHook
from smartbutler.emotion.memory.graph.models import GraphEdgeCandidate
from smartbutler.emotion.memory.graph.resolver import PersonResolver
from smartbutler.emotion.memory.graph.store import GraphStore
from smartbutler.emotion.memory.graph.writer import GraphWriter
from tests.unit.emotion.memory.graph_fixtures import (
    FakeLLM,
    FakeMsg,
    FakeTaskIndex,
    make_extraction_result as _result,
)


@pytest.fixture
def store(tmp_path: Path) -> GraphStore:
    return GraphStore(tmp_path / "graph.db")


@pytest.fixture
def writer(store: GraphStore) -> GraphWriter:
    return GraphWriter(store=store, resolver=PersonResolver(store=store))


# ---------------------------------------------------------------------------
# 落库
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_write_task_creates_nodes_and_edges(writer: GraphWriter, store: GraphStore):
    """落库:节点 + 边都建好。"""
    res = _result([("我", "IS_FRIEND_OF", "张女士", "张女士是我朋友")])
    nodes, edges = await writer.write_task(task_id="t-1", result=res, speaker="u1")
    assert nodes == 2
    assert edges == 1

    stats = store.stats()
    assert stats["nodes"] == 2
    assert stats["edges"] == 1


@pytest.mark.asyncio
async def test_write_task_is_idempotent(writer: GraphWriter, store: GraphStore):
    """⚠️ 同一 task 重复落库 → 只落一次。"""
    res = _result([("我", "IS_FRIEND_OF", "张女士", "张女士是我朋友")])
    await writer.write_task(task_id="t-1", result=res, speaker="u1")
    nodes, edges = await writer.write_task(task_id="t-1", result=res, speaker="u1")
    assert nodes == 0
    assert edges == 0
    assert store.stats()["edges"] == 1


@pytest.mark.asyncio
async def test_write_task_dedupes_within_batch(writer: GraphWriter, store: GraphStore):
    """⚠️ 批内消解:完全相同的 fact 不写两条边(Graphiti #1872 缺陷)。"""
    res = _result([
        ("我", "IS_FRIEND_OF", "张女士", "张女士是我朋友"),
        ("我", "IS_FRIEND_OF", "张女士", "张女士是我朋友"),
    ])
    _, edges = await writer.write_task(task_id="t-1", result=res, speaker="u1")
    assert edges == 1
    assert store.stats()["edges"] == 1


@pytest.mark.asyncio
async def test_write_task_keeps_different_facts_same_pair(writer: GraphWriter, store: GraphStore):
    """同端点同谓词 → **一条边**,fact 取信息量最大的那句。

    ⚠️ **2026-12-02 语义变更**:原来 fact 不同就是两条边,导致
    "张女士是我朋友" 和 "张女士是我最好的朋友,认识十年了" 并存 ——
    同一个人的同一条关系在图里出现两次,召回重复、summary 重复。
    现在边的身份只看「端点 + 谓词」,fact 变长了就**更新**它。
    """
    res = _result([
        ("我", "IS_FRIEND_OF", "张女士", "张女士是我朋友"),
        ("我", "IS_FRIEND_OF", "张女士", "张女士是我最好的朋友,认识十年了"),
    ])
    _, edges = await writer.write_task(task_id="t-1", result=res, speaker="u1")
    assert edges == 1

    me = store.find_nodes_by_name("我")[0]
    stored = store.find_edges_for_node(me.node_id)
    assert len(stored) == 1
    # 信息量最大的那句胜出
    assert stored[0].fact == "张女士是我最好的朋友,认识十年了"


@pytest.mark.asyncio
async def test_write_task_merges_edge_across_tasks(writer: GraphWriter, store: GraphStore):
    """跨 task 相同边 → 只追加 task_ids,不新增。"""
    res = _result([("我", "IS_FRIEND_OF", "张女士", "张女士是我朋友")])
    await writer.write_task(task_id="t-1", result=res, speaker="u1")
    await writer.write_task(task_id="t-2", result=res, speaker="u1")
    assert store.stats()["edges"] == 1
    me = store.find_nodes_by_name("我")[0]
    edges = store.find_edges_for_node(me.node_id)
    assert set(edges[0].task_ids) == {"t-1", "t-2"}


@pytest.mark.asyncio
async def test_write_task_skips_self_relation(writer: GraphWriter, store: GraphStore):
    """自己跟自己的边不写。"""
    res = _result([("我", "KNOWS", "我", "我认识我")])
    nodes, edges = await writer.write_task(task_id="t-1", result=res, speaker="u1")
    assert edges == 0


@pytest.mark.asyncio
async def test_write_task_refreshes_summary(writer: GraphWriter, store: GraphStore):
    """⚠️ summary 来自真实边 fact 句(用于向用户描述这个人)。"""
    res = _result([
        ("我", "WORKS_WITH", "张伟", "张伟是我的同事,在XX公司工作"),
    ])
    await writer.write_task(task_id="t-1", result=res, speaker="u1")

    nodes = store.find_nodes_by_name("张伟")
    assert len(nodes) == 1
    assert "张伟是我的同事" in nodes[0].summary


@pytest.mark.asyncio
async def test_write_task_summary_excludes_invalidated_edges(writer: GraphWriter, store: GraphStore):
    """失效边不进 summary。"""
    res = _result([("我", "IS_FRIEND_OF", "张女士", "张女士是我朋友")])
    await writer.write_task(task_id="t-1", result=res, speaker="u1")

    node = store.find_nodes_by_name("张女士")[0]
    edges = store.find_edges_for_node(node.node_id)
    store.invalidate_edge(edges[0].edge_id, invalid_at="2026-11-09", expired_at="x")

    # 再写一次触发 summary 重算
    res2 = _result([("我", "WORKS_WITH", "张女士", "张女士现在是我同事")])
    await writer.write_task(task_id="t-2", result=res2, speaker="u1")

    node = store.get_node(node.node_id)
    assert node is not None
    assert "张女士是我朋友" not in node.summary
    assert "张女士现在是我同事" in node.summary


@pytest.mark.asyncio
async def test_write_task_failure_logs_and_does_not_raise(writer: GraphWriter, store: GraphStore):
    """落库异常 → 不抛异常,记 failed 状态。"""
    res = _result([("我", "IS_FRIEND_OF", "张女士", "张女士是我朋友")])

    async def _boom(**kw: Any) -> tuple[int, int]:
        raise RuntimeError("db down")

    writer._write_task_inner = _boom  # type: ignore[method-assign]
    nodes, edges = await writer.write_task(task_id="t-1", result=res, speaker="u1")
    assert (nodes, edges) == (0, 0)
    log = store.get_task_log("t-1")
    assert log is not None
    assert log["status"] == "failed"


@pytest.mark.asyncio
async def test_write_task_empty_task_id(writer: GraphWriter):
    """空 task_id → 直接返回。"""
    res = _result([("我", "IS_FRIEND_OF", "张女士", "张女士是我朋友")])
    assert await writer.write_task(task_id="", result=res, speaker="u1") == (0, 0)


# ---------------------------------------------------------------------------
# Hook
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_hook_extracts_and_writes(tmp_path: Path):
    """hook 端到端:task 消息 → 抽取 → 落库。"""
    store = GraphStore(tmp_path / "graph.db")
    writer = GraphWriter(store=store, resolver=PersonResolver(store=store))
    llm = FakeLLM(json.dumps({
        "nodes": [{"name": "我", "type": "Person"}, {"name": "张女士", "type": "Person"}],
        "edges": [{
            "source": "我", "relation_type": "IS_FRIEND_OF", "target": "张女士",
            "fact": "张女士是我朋友",
        }],
    }))
    from smartbutler.emotion.memory.graph.extractor import GraphExtractor

    hook = GraphExtractHook(
        extractor=GraphExtractor(llm=llm),
        writer=writer,
        task_index=FakeTaskIndex([
            FakeMsg("user", "张女士是我朋友", "spk_u1"),
            FakeMsg("assistant", "好的,记住了"),
        ]),
    )

    await hook._extract_and_write(task_id="t-1", title="闲聊")
    assert store.stats()["edges"] == 1
    assert hook.extracted_count == 1


@pytest.mark.asyncio
async def test_hook_disabled_does_nothing(tmp_path: Path):
    """开关关 → 零副作用。"""
    store = GraphStore(tmp_path / "graph.db")
    writer = GraphWriter(store=store, resolver=PersonResolver(store=store))
    from smartbutler.emotion.memory.graph.extractor import GraphExtractor

    hook = GraphExtractHook(
        extractor=GraphExtractor(llm=FakeLLM('{"nodes": [], "edges": []}')),
        writer=writer,
        task_index=FakeTaskIndex([FakeMsg("user", "张女士是我朋友", "spk_u1")]),
        enabled=False,
    )
    await hook._extract_and_write(task_id="t-1", title="闲聊")
    assert store.stats()["edges"] == 0
    assert hook.skipped_count == 1


@pytest.mark.asyncio
async def test_hook_falls_back_to_title(tmp_path: Path):
    """读不到 task 消息 → 用 title 兜底。"""
    store = GraphStore(tmp_path / "graph.db")
    writer = GraphWriter(store=store, resolver=PersonResolver(store=store))
    llm = FakeLLM(json.dumps({
        "nodes": [{"name": "我", "type": "Person"}, {"name": "张女士", "type": "Person"}],
        "edges": [{
            "source": "我", "relation_type": "IS_FRIEND_OF", "target": "张女士",
            "fact": "张女士是我朋友",
        }],
    }))
    from smartbutler.emotion.memory.graph.extractor import GraphExtractor

    hook = GraphExtractHook(
        extractor=GraphExtractor(llm=llm),
        writer=writer,
        task_index=FakeTaskIndex([]),
    )
    await hook._extract_and_write(task_id="t-1", title="张女士是我朋友")
    assert store.stats()["edges"] == 1


@pytest.mark.asyncio
async def test_hook_survives_task_index_error(tmp_path: Path):
    """task_index 抛异常 → 不崩,计入 failed。"""
    store = GraphStore(tmp_path / "graph.db")
    writer = GraphWriter(store=store, resolver=PersonResolver(store=store))
    from smartbutler.emotion.memory.graph.extractor import GraphExtractor

    class _BrokenIndex:
        def iter_task_messages(self, task_id: str) -> Any:
            raise RuntimeError("db down")

    hook = GraphExtractHook(
        extractor=GraphExtractor(llm=FakeLLM('{"nodes": [], "edges": []}')),
        writer=writer,
        task_index=_BrokenIndex(),
    )
    await hook._extract_and_write(task_id="t-1", title="闲聊")
    # 兜底用 title → 无边可抽,不算 failed
    assert store.stats()["edges"] == 0


# ---------------------------------------------------------------------------
# 🆕 2026-12-03:多人说话 —— 说话人应解析到自己的节点
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_speaker_resolves_to_own_node_by_user_id(
    writer: GraphWriter, store: GraphStore
):
    """说话人 → 按 user_id 找到自己的节点(而不是名字哈希节点)。

    用户的预期:**以说话人的 user_id 找到对应的图节点,以此为主节点。**
    """
    from smartbutler.emotion.memory.graph.models import GraphNode

    # 图里已经有张伟的声纹锚定节点(voiceprint 已登记)
    store.upsert_node(
        GraphNode(
            node_id="person:spk_zhang",
            name="张伟",
            user_id="spk_zhang",
            voice_bound=True,
        )
    )
    res = _result([("spk_zhang", "IS_FRIEND_OF", "李女士", "李女士是张伟的朋友")])
    await writer.write_task(task_id="t-m1", result=res, speaker="spk_zhang")

    # 张伟的节点被复用了(没建出 person:name:<hash(spk_zhang)>)
    assert len(store.find_nodes_by_name("张伟")) == 1
    # 边挂在张伟的节点上
    li = store.find_nodes_by_name("李女士")
    assert len(li) == 1
    edges = store.find_edges_by_pair("person:spk_zhang", li[0].node_id)
    assert len(edges) == 1
    assert edges[0].relation_type == "IS_FRIEND_OF"


@pytest.mark.asyncio
async def test_multi_speaker_each_gets_own_node(store: GraphStore):
    """🆕 多人说话:各自的边挂在各自节点上。

    场景:爸爸(dad)和妈妈(mom)先后说话,各提一个人。
    期望:两个说话人各有自己的节点,边不混。
    """
    resolver = PersonResolver(store=store)
    writer = GraphWriter(store=store, resolver=resolver)

    # 爸爸说话
    await writer.write_task(
        task_id="t-dad",
        result=_result([("dad", "IS_CHILD_OF", "小明", "小明是爸爸的孩子")]),
        speaker="dad",
    )
    # 妈妈说话
    await writer.write_task(
        task_id="t-mom",
        result=_result([("mom", "IS_CHILD_OF", "小红", "小红是妈妈的孩子")]),
        speaker="mom",
    )

    # 两个说话人各有自己的节点
    dad_node = store.find_node_by_user_id("dad")
    mom_node = store.find_node_by_user_id("mom")
    assert dad_node is not None and dad_node.node_id == "person:dad"
    assert mom_node is not None and mom_node.node_id == "person:mom"

    # 小明 --IS_CHILD_OF--> dad
    xiaoming = store.find_nodes_by_name("小明")
    assert len(xiaoming) == 1
    e = store.find_edges_by_pair(xiaoming[0].node_id, "person:dad")
    assert len(e) == 1 and e[0].relation_type == "IS_CHILD_OF"

    # 小红 --IS_CHILD_OF--> mom
    xiaohong = store.find_nodes_by_name("小红")
    assert len(xiaohong) == 1
    e2 = store.find_edges_by_pair(xiaohong[0].node_id, "person:mom")
    assert len(e2) == 1 and e2[0].relation_type == "IS_CHILD_OF"


@pytest.mark.asyncio
async def test_hook_multi_speaker_uses_first_speaker_as_primary(tmp_path: Path):
    """🆕 同一个 task 里多人说话 → 以**第一条**消息的说话人为主节点。

    ⚠️ 这是当前实现的实际语义(见下方的说明):
    ``GraphExtractHook._extract_and_write`` 取 ``facts[0][0]`` 当 speaker,
    所以同一个 task 里第二个说话人的话,边也会挂到第一个说话人节点上。

    单 task 单话题的正常对话里没问题(task 通常由一个人起头);
    但"一家人同时聊天"这种多人混说的场景,边会归到起头的那个人。
    """
    store = GraphStore(tmp_path / "graph.db")
    writer = GraphWriter(store=store, resolver=PersonResolver(store=store))
    llm = FakeLLM(json.dumps({
        "nodes": [
            {"name": "我", "type": "Person"},
            {"name": "小明", "type": "Person"},
        ],
        "edges": [{
            "source": "我", "relation_type": "IS_CHILD_OF", "target": "小明",
            "fact": "小明是我的孩子",
        }],
    }))
    from smartbutler.emotion.memory.graph.extractor import GraphExtractor

    hook = GraphExtractHook(
        extractor=GraphExtractor(llm=llm),
        writer=writer,
        task_index=FakeTaskIndex([
            FakeMsg("user", "小明是我的孩子", "mom"),
            FakeMsg("user", "我们家孩子叫小明", "dad"),
        ]),
    )
    await hook._extract_and_write(task_id="t-multi", title="聊孩子")

    # 当前语义:以第一条(mom)为说话人
    mom = store.find_node_by_user_id("mom")
    assert mom is not None
    xiaoming = store.find_nodes_by_name("小明")
    assert len(xiaoming) == 1
    e = store.find_edges_by_pair(xiaoming[0].node_id, mom.node_id)
    assert len(e) == 1


@pytest.mark.asyncio
async def test_speaker_node_with_name_anchor_still_directions_correctly(
    writer: GraphWriter, store: GraphStore
):
    """🆕 说话人节点是**名字锚点**形态时,亲属边方向也要归一对。

    场景:张伟先在对话里被提到(建了 ``person:name:<hash>``),
    后来才采集声纹 —— ``VoiceBinding.bind_voice`` 把 user_id 绑上去,
    但 **node_id 不变**(保住已有的边)。

    此时说话人节点 id ≠ ``person:spk_zhang``。若按 id 形态比对,
    亲属边方向就归一错了 → 同一个关系在两条通路里两个方向
    → 两条边并存。
    """
    from smartbutler.emotion.memory.graph.models import GraphNode

    # 名字锚点形态,但已绑声纹
    store.upsert_node(
        GraphNode(
            node_id="person:name:zhanghash",
            name="张伟",
            user_id="spk_zhang",
            voice_bound=True,
        )
    )
    # 妈妈节点
    store.upsert_node(GraphNode(node_id="person:name:wang", name="王秀英"))

    # LLM 抽图侧:「我 --IS_MOTHER_OF--> 王秀英」(说话人→别人)
    res = _result([("spk_zhang", "IS_MOTHER_OF", "王秀英", "王秀英是我的母亲")])
    await writer.write_task(task_id="t-n1", result=res, speaker="spk_zhang")

    # 归一后必须**存成**「王秀英 --IS_MOTHER_OF--> 张伟」
    #
    # ⚠️ 不能用 ``find_edges_by_pair`` 判方向 —— 它是**无向**的
    # (对称关系两个方向都要查)。必须看边自己的 source_id/target_id。
    wang = store.find_nodes_by_name("王秀英")[0]
    zhang = "person:name:zhanghash"
    edges = store.find_edges_by_pair(wang.node_id, zhang)
    assert len(edges) == 1, (
        f"母亲边数量不对(应为 1): "
        f"{[(e.source_id, e.relation_type, e.target_id) for e in edges]}"
    )
    edge = edges[0]
    assert edge.relation_type == "IS_MOTHER_OF"
    assert edge.source_id == wang.node_id, (
        f"母亲边方向没归一: 存成了 "
        f"{edge.source_id} --{edge.relation_type}--> {edge.target_id}, "
        "应该是「王秀英 --IS_MOTHER_OF--> 张伟」"
    )
    assert edge.target_id == zhang
