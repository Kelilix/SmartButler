"""🆕 节点属性单元测试(2026-12-07)。

## 为什么属性在节点上而不是边上

- 边 = **两个节点之间的关联关系**("张伟是我的同事")
- 属性 = **节点自己**的性质("张伟 55 岁"/"张伟住在上海")

把属性做成边会立刻坏掉:
- "张伟 55 岁" → ``张伟 --HAS_AGE--> 55`` —— 55 是数字不是 Person,
  端点校验要求两端都是 Person → 整条边被丢弃
- 属性会变("55 岁"→"56 岁"),边没有"这个值过期了"的语义

## 覆盖

1. 抽取:owner 归属、key 白名单、问句丢弃、grounding 校验
2. 存储:合并语义(新的覆盖旧的)、迁移
3. 落库:writer 把属性写到正确的节点
4. 召回:facade 渲染属性块
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from smartbutler.emotion.memory.graph.extractor import (
    GraphExtractor,
    _is_value_question,
    _normalize_attribute_key,
)
from smartbutler.emotion.memory.graph.models import GraphNode, NodeAttribute
from smartbutler.emotion.memory.graph.resolver import PersonResolver
from smartbutler.emotion.memory.graph.store import GraphStore
from smartbutler.emotion.memory.graph.writer import GraphWriter
from tests.unit.emotion.memory.graph_fixtures import FakeLLM


# ---------------------------------------------------------------------------
# 抽取
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_extract_own_age_attribute():
    """说话人自己的年龄 → 属性挂在「我」的节点上。"""
    llm = FakeLLM(json.dumps({
        "nodes": [{"name": "我", "type": "Person"}],
        "edges": [],
        "attributes": [{
            "owner": "我", "key": "age", "value": "55",
            "fact": "我今年55岁", "fact_ref": "1",
        }],
    }))
    ex = GraphExtractor(llm=llm)
    result = await ex.extract(facts=[("u1", "我今年55岁")], speaker="u1")

    # 第一人称被换成 speaker
    assert "u1" in result.attributes
    assert result.attributes["u1"]["age"].value == "55"


@pytest.mark.asyncio
async def test_extract_attribute_owner_is_other_person():
    """⭐ 属性归属 —— 张伟的年龄不能挂到「我」身上。"""
    llm = FakeLLM(json.dumps({
        "nodes": [{"name": "我", "type": "Person"}, {"name": "张伟", "type": "Person"}],
        "edges": [{
            "source": "我", "relation_type": "IS_COLLEAGUE_OF", "target": "张伟",
            "fact": "我同事张伟今年45岁", "fact_ref": "1",
        }],
        "attributes": [{
            "owner": "张伟", "key": "age", "value": "45",
            "fact": "张伟今年45岁", "fact_ref": "1",
        }],
    }))
    ex = GraphExtractor(llm=llm)
    result = await ex.extract(facts=[("u1", "我同事张伟今年45岁")], speaker="u1")

    assert "张伟" in result.attributes
    assert result.attributes["张伟"]["age"].value == "45"
    # 说话人自己的节点上**不该**有 age
    assert "age" not in result.attributes.get("u1", {})


@pytest.mark.asyncio
async def test_extract_drops_attribute_from_question():
    """⚠️ 问句里的属性要丢 —— 用户问"我今年多大"不代表他 55 岁。"""
    llm = FakeLLM(json.dumps({
        "nodes": [{"name": "我", "type": "Person"}],
        "edges": [],
        "attributes": [{
            "owner": "我", "key": "age", "value": "55",
            "fact": "我今年55岁", "fact_ref": "1",
        }],
    }))
    ex = GraphExtractor(llm=llm)
    result = await ex.extract(facts=[("u1", "我今年多大了")], speaker="u1")
    assert result.attributes == {}
    assert result.dropped_invalid_attribute == 1


@pytest.mark.asyncio
async def test_extract_drops_attribute_copied_from_assistant():
    """⚠️ LLM 抄了**助手的回答**当 fact → 丢。

    对话:
        user: 我今年多大了
        assistant: 您今年55岁。

    LLM 抽:owner="我" key="age" value="55" fact="您今年55岁。"
    → 管家会说"您今年55岁",但用户从没说过自己的年龄。
    """
    llm = FakeLLM(json.dumps({
        "nodes": [{"name": "我", "type": "Person"}],
        "edges": [],
        "attributes": [{
            "owner": "我", "key": "age", "value": "55",
            "fact": "您今年55岁。", "fact_ref": "1",
        }],
    }))
    ex = GraphExtractor(llm=llm)
    result = await ex.extract(facts=[("u1", "我今年多大了")], speaker="u1")
    assert result.attributes == {}


@pytest.mark.asyncio
async def test_extract_drops_attribute_with_unknown_key():
    """⚠️ 白名单外的 key 要丢 —— "人挺好的"不是属性(是主观评价)。"""
    llm = FakeLLM(json.dumps({
        "nodes": [{"name": "我", "type": "Person"}, {"name": "张伟", "type": "Person"}],
        "edges": [{
            "source": "我", "relation_type": "IS_COLLEAGUE_OF", "target": "张伟",
            "fact": "我同事张伟人挺好的", "fact_ref": "1",
        }],
        "attributes": [{
            "owner": "张伟", "key": "personality", "value": "人挺好的",
            "fact": "张伟人挺好的", "fact_ref": "1",
        }],
    }))
    ex = GraphExtractor(llm=llm)
    result = await ex.extract(facts=[("u1", "我同事张伟人挺好的")], speaker="u1")
    assert result.attributes == {}
    assert result.dropped_invalid_attribute == 1


@pytest.mark.asyncio
async def test_extract_drops_attribute_with_unknown_owner():
    """owner 不在人物列表里 → 丢(防编造)。"""
    llm = FakeLLM(json.dumps({
        "nodes": [{"name": "我", "type": "Person"}],
        "edges": [],
        "attributes": [{
            "owner": "陈磊", "key": "age", "value": "30",
            "fact": "陈磊30岁", "fact_ref": "1",
        }],
    }))
    ex = GraphExtractor(llm=llm)
    result = await ex.extract(facts=[("u1", "我今年55岁")], speaker="u1")
    assert result.attributes == {}


@pytest.mark.asyncio
async def test_extract_normalizes_attribute_key():
    """key 归一化 —— "Years Old" / "years-old" → "years_old"(不在白名单 → 丢)。"""
    llm = FakeLLM(json.dumps({
        "nodes": [{"name": "我", "type": "Person"}],
        "edges": [],
        "attributes": [{
            "owner": "我", "key": "Age", "value": "55",
            "fact": "我今年55岁", "fact_ref": "1",
        }],
    }))
    ex = GraphExtractor(llm=llm)
    result = await ex.extract(facts=[("u1", "我今年55岁")], speaker="u1")
    assert "age" in result.attributes.get("u1", {})


def test_normalize_attribute_key():
    """key 归一化规则。"""
    assert _normalize_attribute_key("Age") == "age"
    assert _normalize_attribute_key("years old") == "years_old"
    assert _normalize_attribute_key("  job-title ") == "job_title"
    assert _normalize_attribute_key("") == ""
    assert _normalize_attribute_key("!!!") == ""


def test_is_value_question():
    """问值句识别。"""
    assert _is_value_question("我今年多大") is True
    assert _is_value_question("我几岁") is True
    assert _is_value_question("我住哪") is True
    assert _is_value_question("我今年55岁") is False
    assert _is_value_question("我同事张伟人挺好的") is False


# ---------------------------------------------------------------------------
# 存储
# ---------------------------------------------------------------------------


def test_store_upsert_node_with_attributes(tmp_path: Path):
    """属性落库。"""
    store = GraphStore(tmp_path / "g.db")
    store.upsert_node(GraphNode(
        node_id="person:u1",
        name="我",
        attributes={"age": NodeAttribute(value="55", updated_at="2026-12-01T00:00:00+00:00")},
    ))
    node = store.get_node("person:u1")
    assert node is not None
    assert node.attribute_values() == {"age": "55"}


def test_store_newer_attribute_overwrites_older(tmp_path: Path):
    """⭐ 新的覆盖旧的 —— "55岁" → "56岁"。"""
    store = GraphStore(tmp_path / "g.db")
    store.upsert_node(GraphNode(
        node_id="person:u1", name="我",
        attributes={"age": NodeAttribute(value="55", updated_at="2026-12-01T00:00:00+00:00")},
    ))
    store.upsert_node(GraphNode(
        node_id="person:u1", name="我",
        attributes={"age": NodeAttribute(value="56", updated_at="2026-12-07T00:00:00+00:00")},
    ))
    node = store.get_node("person:u1")
    assert node.attribute_values() == {"age": "56"}


def test_store_older_attribute_does_not_overwrite_newer(tmp_path: Path):
    """⚠️ 更旧的属性**不能**覆盖更新的 —— 时态正确性。"""
    store = GraphStore(tmp_path / "g.db")
    store.upsert_node(GraphNode(
        node_id="person:u1", name="我",
        attributes={"age": NodeAttribute(value="56", updated_at="2026-12-07T00:00:00+00:00")},
    ))
    store.upsert_node(GraphNode(
        node_id="person:u1", name="我",
        attributes={"age": NodeAttribute(value="50", updated_at="2025-01-01T00:00:00+00:00")},
    ))
    node = store.get_node("person:u1")
    assert node.attribute_values() == {"age": "56"}


def test_store_attributes_merge_different_keys(tmp_path: Path):
    """不同 key 的属性要**并存**,不能互相覆盖。"""
    store = GraphStore(tmp_path / "g.db")
    store.upsert_node(GraphNode(
        node_id="person:u1", name="我",
        attributes={"age": NodeAttribute(value="55", updated_at="2026-12-01T00:00:00+00:00")},
    ))
    store.upsert_node(GraphNode(
        node_id="person:u1", name="我",
        attributes={"city": NodeAttribute(value="上海", updated_at="2026-12-02T00:00:00+00:00")},
    ))
    node = store.get_node("person:u1")
    assert node.attribute_values() == {"age": "55", "city": "上海"}


def test_store_migration_adds_attributes_column(tmp_path: Path):
    """🆕 老库没有 attributes 列 → 自动补上。"""
    import sqlite3

    db_path = tmp_path / "old.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript("""
        CREATE TABLE graph_entities (
            node_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            aliases TEXT NOT NULL DEFAULT '[]',
            type TEXT NOT NULL DEFAULT 'Person',
            user_id TEXT,
            voice_bound INTEGER NOT NULL DEFAULT 0,
            summary TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
    """)
    conn.execute(
        "INSERT INTO graph_entities VALUES ('person:u1','我','[]','Person','u1',1,'',"
        "'2026-12-01T00:00:00+00:00','2026-12-01T00:00:00+00:00')"
    )
    conn.commit()
    conn.close()

    store = GraphStore(db_path)
    node = store.get_node("person:u1")
    assert node is not None
    assert node.name == "我"
    assert node.attributes == {}


# ---------------------------------------------------------------------------
# 落库(writer)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_writer_persists_attribute_to_correct_node(tmp_path: Path):
    """⭐ 属性要落到**正确的节点**上(和边端点同一套解析)。"""
    store = GraphStore(tmp_path / "g.db")
    writer = GraphWriter(store=store, resolver=PersonResolver(store=store))

    llm = FakeLLM(json.dumps({
        "nodes": [{"name": "我", "type": "Person"}, {"name": "张伟", "type": "Person"}],
        "edges": [{
            "source": "我", "relation_type": "IS_COLLEAGUE_OF", "target": "张伟",
            "fact": "我同事张伟今年45岁", "fact_ref": "1",
        }],
        "attributes": [{
            "owner": "张伟", "key": "age", "value": "45",
            "fact": "张伟今年45岁", "fact_ref": "1",
        }],
    }))
    ex = GraphExtractor(llm=llm)
    result = await ex.extract(facts=[("u1", "我同事张伟今年45岁")], speaker="u1")

    await writer.write_task(
        task_id="t1", result=result, speaker="u1",
        valid_at="2026-12-07T00:00:00+00:00",
    )

    nodes = {n.name: n for n in store.list_nodes()}
    assert "张伟" in nodes
    assert nodes["张伟"].attribute_values() == {"age": "45"}
    # 说话人节点上不该有 age
    assert nodes["我"].attribute_values() == {}


@pytest.mark.asyncio
async def test_writer_attribute_and_edge_share_same_node(tmp_path: Path):
    """属性 owner 和边端点必须指向**同一个** node(不能分裂)。

    ⚠️ 边的方向会被归一(``对方 --谓词--> 说话人``),
    所以张伟是边的 **source**,不是 target —— 属性要跟着张伟走。
    """
    store = GraphStore(tmp_path / "g.db")
    writer = GraphWriter(store=store, resolver=PersonResolver(store=store))

    llm = FakeLLM(json.dumps({
        "nodes": [{"name": "我", "type": "Person"}, {"name": "张伟", "type": "Person"}],
        "edges": [{
            "source": "我", "relation_type": "IS_COLLEAGUE_OF", "target": "张伟",
            "fact": "我同事张伟今年45岁", "fact_ref": "1",
        }],
        "attributes": [{
            "owner": "张伟", "key": "age", "value": "45",
            "fact": "张伟今年45岁", "fact_ref": "1",
        }],
    }))
    ex = GraphExtractor(llm=llm)
    result = await ex.extract(facts=[("u1", "我同事张伟今年45岁")], speaker="u1")
    await writer.write_task(
        task_id="t1", result=result, speaker="u1",
        valid_at="2026-12-07T00:00:00+00:00",
    )

    # 张伟的节点(按名字找)必须带属性
    zw = next(n for n in store.list_nodes() if n.name == "张伟")
    assert zw.attribute_values() == {"age": "45"}

    # 边的**一端**必须是张伟的节点(方向会被归一,不固定是哪端)
    edges = store.list_edges(only_active=True)
    assert len(edges) == 1
    assert zw.node_id in (edges[0].source_id, edges[0].target_id)


# ---------------------------------------------------------------------------
# 召回
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_facade_renders_attribute_block(tmp_path: Path):
    """属性要能被召回渲染 —— 否则存了也白存。"""
    from smartbutler.emotion.memory.facade import MemoryFacade

    store = GraphStore(tmp_path / "g.db")
    store.upsert_node(GraphNode(
        node_id="person:u1", name="我", user_id="u1", voice_bound=True,
        attributes={
            "age": NodeAttribute(value="55", updated_at="2026-12-07T00:00:00+00:00"),
            "city": NodeAttribute(value="上海", updated_at="2026-12-07T00:00:00+00:00"),
        },
    ))

    facade = MemoryFacade.__new__(MemoryFacade)
    facade._graph_store = store
    facade._graph_max_edges = 20

    class _Ctx:
        user_id = "u1"

    block = facade._render_graph_block("我今年多大了", ctx=_Ctx())
    assert "人物属性" in block
    assert "年龄=55" in block
    assert "所在城市=上海" in block


@pytest.mark.asyncio
async def test_facade_attribute_does_not_leak_across_users(tmp_path: Path):
    """⭐⭐ 属性**不能串台** —— 别人的属性不能被渲染出来。

    实测真实缺陷(黄金用例 node_attributes):
        u_main 说"我今年55岁"     → person:u_main 有 age=55
        u_female 问"我今年多大了" → 管家答"您今年五十有五" ❌

    根因:属性渲染时**没有过滤**别的说话人的节点,
    召回边带进来的端点直接渲染了。
    """
    from smartbutler.emotion.memory.facade import MemoryFacade

    store = GraphStore(tmp_path / "g.db")
    # u_main 的节点:带 age=55
    store.upsert_node(GraphNode(
        node_id="person:u_main", name="主人", user_id="u_main", voice_bound=True,
        attributes={
            "age": NodeAttribute(value="55", updated_at="2026-12-07T00:00:00+00:00"),
        },
    ))
    # u_female 的节点:无属性
    store.upsert_node(GraphNode(
        node_id="person:u_female", name="李女士", user_id="u_female", voice_bound=True,
    ))
    # u_main → 张伟 的边(u_female 召回时可能带进来)
    from smartbutler.emotion.memory.graph.models import GraphEdge

    store.upsert_edge(GraphEdge(
        edge_id="e1",
        source_id="person:name:zw",
        target_id="person:u_main",
        relation_type="IS_COLLEAGUE_OF",
        fact="张伟是主人同事",
        speaker="u_main",
        created_at="2026-12-07T00:00:00+00:00",
        task_ids=["t1"],
    ))

    facade = MemoryFacade.__new__(MemoryFacade)
    facade._graph_store = store
    facade._graph_max_edges = 20

    class _Ctx:
        user_id = "u_female"

    # u_female 问"我今年多大了" → 不能出现 55
    block = facade._render_graph_block("我今年多大了", ctx=_Ctx())
    assert "55" not in block, f"属性串台了: {block}"

    # 但 u_main 自己问 → 必须能答出
    class _CtxMain:
        user_id = "u_main"

    block2 = facade._render_graph_block("我今年多大了", ctx=_CtxMain())
    assert "年龄=55" in block2
