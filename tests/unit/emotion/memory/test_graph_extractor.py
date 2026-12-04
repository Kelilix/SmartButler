"""GraphExtractor + PersonResolver 单元测试(Phase 9 Step 3.2 / 3.3)。

⚠️ 2026-12-03:mock 对象已抽到 ``graph_fixtures.py``(共享)。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from smartbutler.emotion.memory.graph.extractor import (
    GraphExtractor,
    _parse_json,
)
from smartbutler.emotion.memory.graph.models import GraphNode
from smartbutler.emotion.memory.graph.resolver import PersonResolver
from smartbutler.emotion.memory.graph.store import GraphStore
from tests.unit.emotion.memory.graph_fixtures import (
    FakeLLM,
    FakeProfile,
    FakeRegistry,
)


# ---------------------------------------------------------------------------
# JSON 解析
# ---------------------------------------------------------------------------


def test_parse_json_plain():
    assert _parse_json('{"a": 1}') == {"a": 1}


def test_parse_json_with_fence():
    assert _parse_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_parse_json_with_surrounding_text():
    raw = '好的,结果如下:\n{"nodes": [], "edges": []}\n希望有用'
    assert _parse_json(raw) == {"nodes": [], "edges": []}


def test_parse_json_invalid_returns_none():
    assert _parse_json("not json") is None
    assert _parse_json("") is None


# ---------------------------------------------------------------------------
# 抽取
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_extract_nodes_and_edges():
    """标准 JSON → 正确解析节点与边。"""
    llm = FakeLLM(json.dumps({
        "nodes": [{"name": "我", "type": "Person"}, {"name": "张女士", "type": "Person"}],
        "edges": [{
            "source": "我", "relation_type": "IS_FRIEND_OF", "target": "张女士",
            "fact": "张女士是我最好的朋友,认识十年了", "fact_ref": "1",
        }],
    }))
    ex = GraphExtractor(llm=llm)
    result = await ex.extract(facts=[("u1", "张女士是我最好的朋友")])
    assert result.nodes == ["我", "张女士"]
    assert len(result.edges) == 1
    e = result.edges[0]
    assert e.source == "我"
    assert e.target == "张女士"
    assert e.relation_type == "IS_FRIEND_OF"
    assert e.fact == "张女士是我最好的朋友,认识十年了"


@pytest.mark.asyncio
async def test_extract_drops_edge_with_invalid_endpoint():
    """⚠️ 端点不在人物列表 → 丢弃(防 LLM 编造端点)。"""
    llm = FakeLLM(json.dumps({
        "nodes": [{"name": "我", "type": "Person"}],
        "edges": [{
            "source": "我", "relation_type": "KNOWS", "target": "编造的人",
            "fact": "我认识编造的人",
        }],
    }))
    ex = GraphExtractor(llm=llm)
    result = await ex.extract(facts=[("u1", "我认识编造的人")])
    assert result.edges == []
    assert result.dropped_invalid_endpoint == 1


@pytest.mark.asyncio
async def test_extract_degrades_unknown_predicate():
    """谓词不在词表 → 降级 RELATES_TO,保留 fact 句。"""
    llm = FakeLLM(json.dumps({
        "nodes": [{"name": "A", "type": "Person"}, {"name": "B", "type": "Person"}],
        "edges": [{
            "source": "A", "relation_type": "SOME_UNKNOWN_REL", "target": "B",
            "fact": "A和B有某种关系",
        }],
    }))
    ex = GraphExtractor(llm=llm)
    result = await ex.extract(facts=[("u1", "A和B有某种关系")])
    assert len(result.edges) == 1
    assert result.edges[0].relation_type == "RELATES_TO"
    assert result.edges[0].fact == "A和B有某种关系"
    assert result.dropped_unknown_predicate == 1


@pytest.mark.asyncio
async def test_extract_drops_non_person_node():
    """⚠️ LLM 抽出公司/地点 → 节点丢弃,相关边也丢弃。"""
    llm = FakeLLM(json.dumps({
        "nodes": [
            {"name": "我", "type": "Person"},
            {"name": "上海", "type": "Location"},
        ],
        "edges": [{
            "source": "我", "relation_type": "KNOWS", "target": "上海",
            "fact": "我在上海",
        }],
    }))
    ex = GraphExtractor(llm=llm)
    result = await ex.extract(facts=[("u1", "我在上海")])
    assert "上海" not in result.nodes
    assert result.edges == []


@pytest.mark.asyncio
async def test_extract_replaces_first_person_with_speaker():
    """🆕 "我" → 本次说话人(避免建出 person:name:<hash("我")> 流动节点)。"""
    llm = FakeLLM(json.dumps({
        "nodes": [{"name": "我", "type": "Person"}, {"name": "王秀英", "type": "Person"}],
        "edges": [{
            "source": "我", "relation_type": "IS_MOTHER_OF", "target": "王秀英",
            "fact": "我妈妈叫王秀英，在家帮我带孩子。", "fact_ref": "1",
        }],
    }))
    ex = GraphExtractor(llm=llm)
    result = await ex.extract(facts=[("u1", "我妈妈叫王秀英")], speaker="u1")
    assert result.nodes == ["u1", "王秀英"]
    assert len(result.edges) == 1
    assert result.edges[0].source == "u1"
    assert result.edges[0].target == "王秀英"


@pytest.mark.asyncio
async def test_extract_keeps_first_person_without_speaker():
    """没有 speaker(空) → 保留"我",不做替换。"""
    llm = FakeLLM(json.dumps({
        "nodes": [{"name": "我", "type": "Person"}, {"name": "王秀英", "type": "Person"}],
        "edges": [{
            "source": "我", "relation_type": "IS_MOTHER_OF", "target": "王秀英",
            "fact": "我妈妈叫王秀英。",
        }],
    }))
    ex = GraphExtractor(llm=llm)
    result = await ex.extract(facts=[("u1", "我妈妈叫王秀英")])
    assert "我" in result.nodes
    assert result.edges[0].source == "我"


@pytest.mark.asyncio
async def test_extract_does_not_replace_kin_terms():
    """🆕 亲属称谓("我妈")**不是**第一人称 —— 不能被换成本人。

    "我妈"指代**另一个人**;若被换成本人,关系边就自指了。
    """
    llm = FakeLLM(json.dumps({
        "nodes": [{"name": "我", "type": "Person"}, {"name": "我妈", "type": "Person"}],
        "edges": [{
            "source": "我", "relation_type": "IS_MOTHER_OF", "target": "我妈",
            "fact": "我妈叫王秀英。",
        }],
    }))
    ex = GraphExtractor(llm=llm)
    result = await ex.extract(facts=[("u1", "我妈叫王秀英")], speaker="u1")
    assert "我妈" in result.nodes
    assert result.edges[0].target == "我妈"


@pytest.mark.asyncio
async def test_extract_drops_degenerate_fact():
    """🆕 fact 只是把谓词复述成句子 → 丢弃。

    实测 LLM 会输出 "王秀英和我的关系是IS_MOTHER_OF" ——
    这种句子零信息量,存进去会让节点 summary 变成废话。
    """
    llm = FakeLLM(json.dumps({
        "nodes": [{"name": "王秀英", "type": "Person"}],
        "edges": [{
            "source": "王秀英", "relation_type": "IS_MOTHER_OF", "target": "我",
            "fact": "王秀英和我的关系是IS_MOTHER_OF",
        }],
    }))
    ex = GraphExtractor(llm=llm)
    result = await ex.extract(facts=[("u1", "我妈妈叫王秀英")])
    assert result.edges == []


@pytest.mark.asyncio
async def test_extract_drops_generic_name_node():
    """🆕 泛指名词("孩子")不能建节点。

    实测:"我妈妈王秀英在家帮我带孩子" → LLM 抽出节点"孩子"。
    它不是**具体的人**,建出来的节点下次提到"孩子"会被误认成同一个人。
    """
    llm = FakeLLM(json.dumps({
        "nodes": [
            {"name": "王秀英", "type": "Person"},
            {"name": "孩子", "type": "Person"},
        ],
        "edges": [{
            "source": "孩子", "relation_type": "IS_CHILD_OF", "target": "王秀英",
            "fact": "孩子是王秀英带的孩子",
        }],
    }))
    ex = GraphExtractor(llm=llm)
    result = await ex.extract(facts=[("u1", "我妈妈王秀英在家帮我带孩子")])
    assert "孩子" not in result.nodes
    # 端点没了,相关边也一起丢
    assert result.edges == []


@pytest.mark.asyncio
async def test_extract_drops_relation_template_fact():
    """🆕 "…的关系是…" 模板句也丢弃(不含谓词常量时同样退化)。"""
    llm = FakeLLM(json.dumps({
        "nodes": [{"name": "A", "type": "Person"}, {"name": "B", "type": "Person"}],
        "edges": [{
            "source": "A", "relation_type": "KNOWS", "target": "B",
            "fact": "A 和 B 的关系是认识",
        }],
    }))
    ex = GraphExtractor(llm=llm)
    result = await ex.extract(facts=[("u1", "A认识B")])
    assert result.edges == []


@pytest.mark.asyncio
async def test_extract_drops_self_relation():
    """自己跟自己没关系。"""
    llm = FakeLLM(json.dumps({
        "nodes": [{"name": "我", "type": "Person"}],
        "edges": [{
            "source": "我", "relation_type": "KNOWS", "target": "我", "fact": "我认识我",
        }],
    }))
    ex = GraphExtractor(llm=llm)
    result = await ex.extract(facts=[("u1", "我认识我")])
    assert result.edges == []


@pytest.mark.asyncio
async def test_extract_drops_self_referential_fact():
    """🆕 2026-12-04:fact 只说"我"、没提对方 → 丢弃。

    实测 LLM 偶尔给一条正常的边配一句莫名其妙的 fact::

        source="陈磊"  target="我"  relation="KNOWS"
        fact="我是我认识的"

    这句话对这条边零信息量,却是节点 summary 的唯一来源
    (见 ``writer._refresh_summary``)—— 存进去 summary 就成了废话。
    """
    llm = FakeLLM(json.dumps({
        "nodes": [{"name": "我", "type": "Person"}, {"name": "陈磊", "type": "Person"}],
        "edges": [{
            "source": "陈磊", "relation_type": "KNOWS", "target": "我",
            "fact": "我是我认识的",
        }],
    }))
    ex = GraphExtractor(llm=llm)
    result = await ex.extract(
        facts=[("u1", "我大学室友叫陈磊")], speaker="u1",
    )
    assert result.edges == [], "自指 fact 没被丢弃"


@pytest.mark.asyncio
async def test_extract_keeps_fact_mentioning_other_party():
    """回归:fact 里提到对方 → 正常保留。"""
    llm = FakeLLM(json.dumps({
        "nodes": [{"name": "我", "type": "Person"}, {"name": "陈磊", "type": "Person"}],
        "edges": [{
            "source": "陈磊", "relation_type": "KNOWS", "target": "我",
            "fact": "陈磊是我大学室友，好久没联系了",
        }],
    }))
    ex = GraphExtractor(llm=llm)
    result = await ex.extract(
        facts=[("u1", "我大学室友叫陈磊")], speaker="u1",
    )
    assert len(result.edges) == 1
    assert result.edges[0].fact == "陈磊是我大学室友，好久没联系了"


@pytest.mark.asyncio
async def test_extract_keeps_fact_without_first_person():
    """回归:fact 不含第一人称、也没提对方 → **不**丢弃。

    判据要求 fact 里出现第一人称才判自指 —— 纯客观描述
    (如"两人在同一家公司")不该被误伤。
    """
    llm = FakeLLM(json.dumps({
        "nodes": [{"name": "我", "type": "Person"}, {"name": "陈磊", "type": "Person"}],
        "edges": [{
            "source": "陈磊", "relation_type": "WORKS_WITH", "target": "我",
            "fact": "两人在同一家公司",
        }],
    }))
    ex = GraphExtractor(llm=llm)
    result = await ex.extract(
        facts=[("u1", "我和陈磊是同事")], speaker="u1",
    )
    assert len(result.edges) == 1


@pytest.mark.asyncio
async def test_extract_truncates_at_max_edges():
    """边数上限截断。"""
    nodes = [{"name": f"P{i}", "type": "Person"} for i in range(10)]
    edges = [
        {"source": "P0", "relation_type": "KNOWS", "target": f"P{i}",
         "fact": f"P0认识P{i}"}
        for i in range(1, 10)
    ]
    llm = FakeLLM(json.dumps({"nodes": nodes, "edges": edges}))
    ex = GraphExtractor(llm=llm, max_edges=3)
    result = await ex.extract(facts=[("u1", "一堆关系")])
    assert len(result.edges) == 3


@pytest.mark.asyncio
async def test_extract_llm_failure_returns_empty():
    """LLM 报错 → 返回空结果,不抛异常(降级)。"""
    ex = GraphExtractor(llm=FakeLLM(raise_exc=True))
    result = await ex.extract(facts=[("u1", "张女士是我朋友")])
    assert result.is_empty


@pytest.mark.asyncio
async def test_extract_bad_json_returns_empty():
    """JSON 畸形 → 返回空结果,不抛异常。"""
    ex = GraphExtractor(llm=FakeLLM("这不是 JSON"))
    result = await ex.extract(facts=[("u1", "张女士是我朋友")])
    assert result.is_empty


@pytest.mark.asyncio
async def test_extract_without_llm_returns_empty():
    """未注入 LLM → 返回空结果。"""
    ex = GraphExtractor(llm=None)
    result = await ex.extract(facts=[("u1", "张女士是我朋友")])
    assert result.is_empty


@pytest.mark.asyncio
async def test_extract_empty_facts_returns_empty():
    """没有 fact → 不调 LLM。"""
    llm = FakeLLM('{"nodes": [], "edges": []}')
    ex = GraphExtractor(llm=llm)
    result = await ex.extract(facts=[])
    assert result.is_empty
    assert llm.calls == []


@pytest.mark.asyncio
async def test_extract_includes_facts_and_messages_in_prompt():
    """输入 = fact 骨架 + 原始消息(决策① A3)。"""
    llm = FakeLLM('{"nodes": [], "edges": []}')
    ex = GraphExtractor(llm=llm)
    await ex.extract(
        facts=[("spk_a", "张女士是我朋友")],
        messages="[user] 张女士是我朋友\n[assistant] 好的",
    )
    prompt = llm.calls[0][-1].content
    assert "张女士是我朋友" in prompt
    assert "原始对话" in prompt
    assert "spk_a" in prompt


# ---------------------------------------------------------------------------
# 解析
# ---------------------------------------------------------------------------


@pytest.fixture
def store(tmp_path: Path) -> GraphStore:
    return GraphStore(tmp_path / "graph.db")


@pytest.mark.asyncio
async def test_resolve_path_a_voice_anchor(store: GraphStore):
    """路径 A:声纹档案命中 → person:<user_id>。"""
    registry = FakeRegistry({"张女士": FakeProfile("spk_a3f9", "张女士")})
    resolver = PersonResolver(store=store, registry=registry)
    node = await resolver.resolve("张女士")
    assert node is not None
    assert node.node_id == "person:spk_a3f9"
    assert node.user_id == "spk_a3f9"
    assert node.voice_bound is True


@pytest.mark.asyncio
async def test_resolve_path_b_existing_graph_node(store: GraphStore):
    """路径 B:图内已有 → 复用(且不新建)。"""
    store.upsert_node(GraphNode(node_id="person:u1", name="李xx"))
    resolver = PersonResolver(store=store, registry=None)
    node = await resolver.resolve("李xx")
    assert node is not None
    assert node.node_id == "person:u1"


@pytest.mark.asyncio
async def test_resolve_path_c_new_name_anchor(store: GraphStore):
    """路径 C:都没命中 → 名字锚点(不写库)。"""
    resolver = PersonResolver(store=store, registry=None)
    node = await resolver.resolve("新的人")
    assert node is not None
    assert node.node_id.startswith("person:name:")
    assert node.user_id is None
    # 只查不建 —— 库里还没有
    assert store.get_node(node.node_id) is None


@pytest.mark.asyncio
async def test_resolve_prefers_existing_graph_node_over_new_voice_anchor(store: GraphStore):
    """声纹命中时,若图里已有同 user_id 的节点 → 用它(保住已有边)。"""
    store.upsert_node(
        GraphNode(node_id="person:name:abc", name="张女士", user_id="spk_a3f9",
                  voice_bound=True)
    )
    registry = FakeRegistry({"张女士": FakeProfile("spk_a3f9", "张女士")})
    resolver = PersonResolver(store=store, registry=registry)
    node = await resolver.resolve("张女士")
    assert node is not None
    assert node.node_id == "person:name:abc"


@pytest.mark.asyncio
async def test_resolve_registry_failure_degrades(store: GraphStore):
    """声纹库异常 → 降级到路径 B/C,不崩。"""

    class _BrokenRegistry:
        async def get_by_display_name(self, name: str) -> Any:
            raise RuntimeError("db down")

    resolver = PersonResolver(store=store, registry=_BrokenRegistry())
    node = await resolver.resolve("李xx")
    assert node is not None
    assert node.node_id.startswith("person:name:")


@pytest.mark.asyncio
async def test_resolve_empty_name_returns_none(store: GraphStore):
    """空名 → None。"""
    resolver = PersonResolver(store=store, registry=None)
    assert await resolver.resolve("") is None
    assert await resolver.resolve("   ") is None


@pytest.mark.asyncio
async def test_find_candidates(store: GraphStore):
    """候选查找(同名消歧用)。"""
    store.upsert_node(GraphNode(node_id="person:a", name="张伟"))
    store.upsert_node(GraphNode(node_id="person:b", name="张伟"))
    candidates = PersonResolver(store=store).find_candidates("张伟")
    assert len(candidates) == 2


@pytest.mark.asyncio
async def test_make_distinct_node_id(store: GraphStore):
    """同名 → 后缀区分。"""
    resolver = PersonResolver(store=store)
    base = resolver.make_distinct_node_id("张伟", [])
    assert base.startswith("person:name:")
    second = resolver.make_distinct_node_id("张伟", [base])
    assert second == f"{base}#2"
    third = resolver.make_distinct_node_id("张伟", [base, second])
    assert third == f"{base}#3"


def test_is_same_person():
    """同一人判定(保守)。"""
    a = GraphNode(node_id="person:a", name="李xx", user_id="spk_x", voice_bound=True)
    b = GraphNode(node_id="person:b", name="李xx", user_id="spk_x", voice_bound=True)
    c = GraphNode(node_id="person:c", name="李雷")
    assert PersonResolver.is_same_person(a, b) is True
    assert PersonResolver.is_same_person(a, c) is False
