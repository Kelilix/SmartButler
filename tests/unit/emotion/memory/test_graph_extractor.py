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


# ---------------------------------------------------------------------------
# 疑问句 guard —— 防止"问出来的人"被当成"提到的人"
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_extract_drops_edge_from_question():
    """🆕 2026-12-05: 疑问句里抽出的人 → 丢弃。

    实测(黄金用例 person_identification):
        用户问"我认识的人里有个叫陈磊的吗"
        LLM 抽出节点"陈磊" + 边 ``陈磊 --KNOWS--> 我``

    → 图里多了一个**用户从没提过**的人 —— 抗幻觉失败。

    抗幻觉的第一道防线是**别入库**,不是等召回时再挡。
    """
    llm = FakeLLM(json.dumps({
        "nodes": [{"name": "我", "type": "Person"}, {"name": "陈磊", "type": "Person"}],
        "edges": [{
            "source": "陈磊", "relation_type": "KNOWS", "target": "我",
            "fact": "我认识的人里有个叫陈磊的吗",
        }],
    }))
    ex = GraphExtractor(llm=llm)
    result = await ex.extract(facts=[("u1", "我认识的人里有个叫陈磊的吗")])

    assert result.edges == []
    assert result.dropped_invalid_endpoint == 1


@pytest.mark.asyncio
async def test_extract_keeps_edge_from_statement_with_question_word():
    """⚠️ 疑问**词**不等于疑问**句** —— 陈述句要正常抽。

    "我妈妈叫什么名字" 里有"什么",但那是用户在**问自己已知答案**的事,
    里面的"妈妈"是该抽的(而且 fact 是陈述句)。
    """
    llm = FakeLLM(json.dumps({
        "nodes": [{"name": "我", "type": "Person"}, {"name": "王秀英", "type": "Person"}],
        "edges": [{
            "source": "王秀英", "relation_type": "IS_MOTHER_OF", "target": "我",
            "fact": "我妈妈叫王秀英，在家帮我带孩子。",
        }],
    }))
    ex = GraphExtractor(llm=llm)
    result = await ex.extract(facts=[("u1", "我妈妈叫王秀英")], speaker="u1")

    assert len(result.edges) == 1
    assert result.edges[0].relation_type == "IS_MOTHER_OF"


@pytest.mark.asyncio
async def test_extract_drops_question_ending_with_qmark():
    """句尾是 "?" → 疑问句 → 丢弃。"""
    llm = FakeLLM(json.dumps({
        "nodes": [{"name": "我", "type": "Person"}, {"name": "陈磊", "type": "Person"}],
        "edges": [{
            "source": "陈磊", "relation_type": "KNOWS", "target": "我",
            "fact": "陈磊是我认识的人吗?",
        }],
    }))
    ex = GraphExtractor(llm=llm)
    result = await ex.extract(facts=[("u1", "陈磊是我认识的人吗?")])

    assert result.edges == []


@pytest.mark.asyncio
async def test_extract_drops_edge_when_source_line_is_question():
    """🆕 2026-12-06:LLM 把**问句改写成陈述句**,fact 判不出来 → 丢弃。

    实测(黄金用例 person_identification 又抓出来):
        用户问:"我认识的人里有个叫陈磊的吗"
        LLM 抽出的 fact 是:"陈磊是我认识的人"   ← **陈述句,句尾没问号**

    所以 ``_is_question_fact(fact)`` 漏掉了 → 图里多了一个
    用户从没提过的人(节点"陈磊" + 边"陈磊 --KNOWS--> 我")。

    抗幻觉的第一道防线是**别入库** —— 必须回看**原始输入行**,
    而不是只看 LLM 改写过的 fact。
    """
    llm = FakeLLM(json.dumps({
        "nodes": [{"name": "我", "type": "Person"}, {"name": "陈磊", "type": "Person"}],
        "edges": [{
            "source": "陈磊", "relation_type": "KNOWS", "target": "我",
            "fact": "陈磊是我认识的人",          # ← 陈述句!
            "fact_ref": "1",
        }],
    }))
    ex = GraphExtractor(llm=llm)
    result = await ex.extract(
        facts=[("u1", "我认识的人里有个叫陈磊的吗")],   # ← 原始输入是问句
        speaker="u1",
    )

    assert result.edges == [], "来自问句的边没被丢弃"
    # ⚠️ result.nodes 里仍会有"陈磊" —— 那是 LLM 的 nodes 数组原样带出来的。
    # 但**它不会进图**:writer 只从**边**建节点
    # (见 ``writer._write_task_inner`` 的 "节点解析 + 收集要建的节点" 步骤)——
    # 边被丢了,节点就不会被建。
    # 所以这里断言"边没了"即可,断言 nodes 会误判。


@pytest.mark.asyncio
async def test_extract_keeps_statement_even_if_other_line_is_question():
    """🆕 2026-12-06:多条输入里,**只有问句那行**的边要丢。

    ⚠️ 不能一刀切"只要有问句就全丢" —— 那样会误伤
    同一次抽取里真正的陈述句事实。
    """
    llm = FakeLLM(json.dumps({
        "nodes": [{"name": "我", "type": "Person"},
                  {"name": "张伟", "type": "Person"},
                  {"name": "陈磊", "type": "Person"}],
        "edges": [
            {
                "source": "张伟", "relation_type": "IS_COLLEAGUE_OF", "target": "我",
                "fact": "张伟是我的同事", "fact_ref": "1",
            },
            {
                "source": "陈磊", "relation_type": "KNOWS", "target": "我",
                "fact": "陈磊是我认识的人", "fact_ref": "2",
            },
        ],
    }))
    ex = GraphExtractor(llm=llm)
    result = await ex.extract(
        facts=[
            ("u1", "张伟是我的同事"),
            ("u1", "我认识的人里有个叫陈磊的吗"),
        ],
        speaker="u1",
    )

    assert len(result.edges) == 1
    assert result.edges[0].source == "张伟"


@pytest.mark.asyncio
async def test_extract_keeps_normal_statement_fact():
    """普通陈述句 → 不受影响(守卫不能误伤)。"""
    llm = FakeLLM(json.dumps({
        "nodes": [{"name": "我", "type": "Person"}, {"name": "张伟", "type": "Person"}],
        "edges": [{
            "source": "张伟", "relation_type": "IS_COLLEAGUE_OF", "target": "我",
            "fact": "张伟是我的同事，他帮我review了方案。",
        }],
    }))
    ex = GraphExtractor(llm=llm)
    result = await ex.extract(facts=[("u1", "张伟是我的同事")], speaker="u1")

    assert len(result.edges) == 1
    assert result.edges[0].fact.startswith("张伟是我的同事")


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


# ---------------------------------------------------------------------------
# 否定/极性 guard(2026-12-07)
# ---------------------------------------------------------------------------
#
# 背景:task 级探针实测 —— LLM 抽 fact 时会**丢掉否定**,
# 引用对话里的第一句:"我跟张伟是朋友,我们认识十年了"。
#
# 后果端到端验证过(ContradictionResolver):
#     fact 丢否定 → merged → 旧边**仍活跃** ❌
#     fact 保留   → contradicts → 旧边正确失效 ✅
#
# 所以抽取层必须拦住"丢了否定"的 fact。


@pytest.mark.asyncio
async def test_extract_drops_fact_that_lost_negation():
    """⚠️ 原始输入有否定,fact 丢了否定 → 丢弃这条边。

    对话:
        第1轮:我跟张伟是朋友,我们认识十年了
        第2轮:现在不是了,我们掰了

    LLM 的 fact:"我跟张伟是朋友,我们认识十年了"  ← 引用了第1轮,丢了否定
    → fact_ref=2(指第2轮)→ 极性冲突 → 丢弃
    """
    llm = FakeLLM(json.dumps({
        "nodes": [{"name": "我", "type": "Person"}, {"name": "张伟", "type": "Person"}],
        "edges": [{
            "source": "我", "relation_type": "IS_FRIEND_OF", "target": "张伟",
            "fact": "我跟张伟是朋友,我们认识十年了", "fact_ref": "2",
        }],
    }))
    ex = GraphExtractor(llm=llm)
    result = await ex.extract(
        facts=[
            ("u1", "我跟张伟是朋友,我们认识十年了"),
            ("u1", "现在不是了,我们掰了"),
        ],
    )
    assert result.edges == []
    assert result.dropped_invalid_endpoint == 1


@pytest.mark.asyncio
async def test_extract_keeps_fact_with_negation():
    """✅ fact **保留了**否定 → 放行(这是正确行为)。"""
    llm = FakeLLM(json.dumps({
        "nodes": [{"name": "我", "type": "Person"}, {"name": "张伟", "type": "Person"}],
        "edges": [{
            "source": "我", "relation_type": "IS_FRIEND_OF", "target": "张伟",
            "fact": "我跟张伟不再是朋友了,我们掰了", "fact_ref": "2",
        }],
    }))
    ex = GraphExtractor(llm=llm)
    result = await ex.extract(
        facts=[
            ("u1", "我跟张伟是朋友,我们认识十年了"),
            ("u1", "现在不是了,我们掰了"),
        ],
    )
    assert len(result.edges) == 1
    assert result.edges[0].fact == "我跟张伟不再是朋友了,我们掰了"


@pytest.mark.asyncio
async def test_extract_keeps_first_turn_edge_when_later_turn_negates():
    """⚠️ 逐行比对 —— 不能因为**后面**有否定就误杀**前面**那条边。

    对话:
        第1轮:我跟张伟是朋友   → 这条边本身是对的
        第2轮:现在不是了       → 这条要丢

    第1轮的边 fact_ref=1(第1行,无否定)→ 放行 ✅
    """
    llm = FakeLLM(json.dumps({
        "nodes": [{"name": "我", "type": "Person"}, {"name": "张伟", "type": "Person"}],
        "edges": [{
            "source": "我", "relation_type": "IS_FRIEND_OF", "target": "张伟",
            "fact": "我跟张伟是朋友,我们认识十年了", "fact_ref": "1",
        }],
    }))
    ex = GraphExtractor(llm=llm)
    result = await ex.extract(
        facts=[
            ("u1", "我跟张伟是朋友,我们认识十年了"),
            ("u1", "现在不是了,我们掰了"),
        ],
    )
    assert len(result.edges) == 1


@pytest.mark.asyncio
async def test_extract_keeps_edge_without_fact_ref():
    """fact_ref 缺失 → 无法比对 → **放行**(不误杀)。"""
    llm = FakeLLM(json.dumps({
        "nodes": [{"name": "我", "type": "Person"}, {"name": "张伟", "type": "Person"}],
        "edges": [{
            "source": "我", "relation_type": "IS_FRIEND_OF", "target": "张伟",
            "fact": "我跟张伟是朋友,我们认识十年了", "fact_ref": "",
        }],
    }))
    ex = GraphExtractor(llm=llm)
    result = await ex.extract(
        facts=[
            ("u1", "我跟张伟是朋友,我们认识十年了"),
            ("u1", "现在不是了,我们掰了"),
        ],
    )
    assert len(result.edges) == 1


@pytest.mark.asyncio
async def test_extract_drops_fact_that_lost_negation_variant():
    """各种否定句式都要能识别。

    ⚠️ 注意 fact 必须**提到对方**(张伟)—— 否则会被
    ``_is_self_referential_fact`` 先一步丢掉,测不到极性 guard。
    """
    cases = [
        ("张女士不再是我朋友了", "张女士是我朋友,认识十年了"),
        ("我跟张伟掰了", "我跟张伟是朋友"),
        ("我跟张伟绝交了", "我跟张伟是朋友,认识十年了"),
        ("我跟张伟不再联系了", "我跟张伟是朋友"),
    ]
    for source_line, fact in cases:
        llm = FakeLLM(json.dumps({
            "nodes": [{"name": "我", "type": "Person"}, {"name": "张伟", "type": "Person"}],
            "edges": [{
                "source": "我", "relation_type": "IS_FRIEND_OF", "target": "张伟",
                "fact": fact, "fact_ref": "1",
            }],
        }))
        ex = GraphExtractor(llm=llm)
        result = await ex.extract(facts=[("u1", source_line)])
        assert result.edges == [], f"应该丢弃: source={source_line!r} fact={fact!r}"


@pytest.mark.asyncio
async def test_extract_keeps_edge_when_source_has_no_negation():
    """回归 —— 普通陈述句不受影响。"""
    llm = FakeLLM(json.dumps({
        "nodes": [{"name": "我", "type": "Person"}, {"name": "张伟", "type": "Person"}],
        "edges": [{
            "source": "我", "relation_type": "IS_FRIEND_OF", "target": "张伟",
            "fact": "我跟张伟是朋友,我们认识十年了", "fact_ref": "1",
        }],
    }))
    ex = GraphExtractor(llm=llm)
    result = await ex.extract(facts=[("u1", "我跟张伟是朋友,我们认识十年了")])
    assert len(result.edges) == 1


def test_has_negation_markers():
    """否定标记识别。"""
    from smartbutler.emotion.memory.graph.extractor import _has_negation

    for text in ("不再是我朋友了", "我们掰了", "我和我老婆离婚了", "我不做了"):
        assert _has_negation(text) is True, text
    for text in ("我跟张伟是朋友", "张女士是我最好的朋友", "我住上海"):
        assert _has_negation(text) is False, text
