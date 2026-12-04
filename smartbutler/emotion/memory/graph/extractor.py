"""🆕 Phase 9:LLM 抽取 —— 一次调用产出人物节点 + 人物关系边。

对齐 Graphiti 的 ``extract_nodes_and_edges`` combined prompt(节点+边合并成
**1 次 LLM 调用**,省一次往返)。

**代码 vs LLM 的分工**(design §3.2):

> **LLM 提议,代码裁决并落库。**

代码硬约束三件事(LLM 不可绕过):

1. **端点必须存在** —— 边的 source/target 必须命中本次抽出的人物列表,
   否则丢弃(防 LLM 编造端点)
2. **谓词必须过白名单** —— 不在词表 → 降级为 ``RELATES_TO``,保留 fact 句
3. **端点必须是 Person** —— 本期唯一类型,任何非 Person 端点 → **整条边丢弃**

降级原则:图是**增强层**,任何环节失败都不能影响主对话流程。
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import re
from dataclasses import dataclass, field
from typing import Any

from smartbutler.emotion.memory.graph.models import (
    DEFAULT_EDGE_TYPE,
    NODE_TYPE_PERSON,
    GraphEdgeCandidate,
    all_edge_types,
)
from smartbutler.utils.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# 第一人称代词 → 说话人
# ---------------------------------------------------------------------------
#
# 🆕 为什么需要这个映射(2026-12-02 探针实测):
#
# LLM 抽图时,节点名经常用"我"表示说话人:
#
#   {"nodes": [{"name": "我"}, {"name": "王秀英"}],
#    "edges": [{"source": "我", "relation_type": "IS_MOTHER_OF",
#               "target": "王秀英", ...}]}
#
# 而"我"是个**会流动的名字** —— 今天是你,明天可能是别人。若直接落库:
# - 建出 ``person:name:<hash("我")>`` 这种垃圾节点
# - 每次换一个说话人,就多一个这样的节点(同一个"我"分裂成 N 个)
#
# 正确做法:把第一人称代词**在落库前**换成本次对话真实说话人的 user_id,
# 让它走 ``person:<user_id>`` 这条硬锚定路径(和声纹绑定是同一个节点)。
#
# 覆盖范围刻意保守 —— 只认"明确指代说话人"的第一人称,
# 不碰"我妈""我自己家的"这类亲属称谓(那是**另一个人**)。
_FIRST_PERSON_NAMES = frozenset({
    "我", "本人", "我自己", "咱", "咱自己", "俺", "俺自己",
})


def _is_first_person(name: str) -> bool:
    """判断节点名是否指代说话人本人。

    注意:亲属称谓("我妈""我父亲")**不是**第一人称 —— 它们指代别人,
    LLM 应该抽成独立节点 + 关系边,不能被换成本人。
    """
    return name.strip() in _FIRST_PERSON_NAMES


#: 泛指名词 —— 不是**具体的人**,不能建节点
#:
#: 🆕 2026-12-02 探针实测:"我妈妈王秀英在家帮我带孩子" →
#: LLM 抽出节点"孩子" + 边"孩子 IS_CHILD_OF 我"。
#: "孩子"是个泛指,建出来的节点下次提到"孩子"会被误认成同一个人。
_GENERIC_NAMES = frozenset({
    # 孩子
    "孩子", "小孩", "孩子他", "孩子们", "子女", "后代",
    # 家人
    "家人", "家里人", "亲属", "亲戚",
    # 同事/朋友
    "同事", "朋友", "好友", "同学", "同学同事",
    # 长辈/平辈
    "长辈", "晚辈", "前辈", "后辈", "亲人",
    # 泛指的人
    "别人", "他人", "某人", "那个人", "这个人", "大家", "各位",
    # 未识别
    "未知", "未知的人", "陌生人", "有人",
})


def _is_generic_name(name: str) -> bool:
    """判断节点名是不是"泛指名词"(不是具体的人)。

    泛指名词建出来的节点是**有害**的:用户下次说"我同事"会被解析到
    这个泛指节点上,和真实的人混在一起。
    """
    n = name.strip()
    if not n:
        return True
    if n in _GENERIC_NAMES:
        return True
    # "我同事" / "我的同事" 这类带指示词的也算泛指
    stripped = n.lstrip("我的").strip()
    return stripped in _GENERIC_NAMES


# fact 句里出现"和…的关系是"这种模板 → 说明 LLM 在复述谓词,不是叙事。
_DEGENERATE_FACT_PATTERNS = (
    re.compile(r"关系是"),
    re.compile(r"关系为"),
)


def _is_degenerate_fact(fact: str, relation: str) -> bool:
    """判断 fact 句是不是"把谓词复述成句子"的退化产物。

    实测(2026-12-02 探针)LLM 会输出::

        "王秀英和我的关系是IS_MOTHER_OF"

    这种句子对图**零信息量**:它只是把 ``relation_type`` 拼成了中文,
    没有任何原始对话里的细节。而节点 summary 是拿活跃边的 fact 拼的 ——
    存进去会让 summary 变成"王秀英和我的关系是IS_MOTHER_OF; ..."这种废话,
    而 summary 的用途是**向用户描述这个人**("是不是这个人:张伟,我的同事…")。

    判据(任一命中即退化):
    1. 句中直接出现谓词常量本身(``IS_MOTHER_OF`` 这类 SCREAMING_SNAKE)
    2. 句中出现"关系是/关系为"这类模板短语
    """
    if not fact:
        return False
    # 谓词常量直接出现在句子里
    if relation and relation in fact:
        return True
    # "X 和 Y 的关系是 Z" 模板
    return any(p.search(fact) for p in _DEGENERATE_FACT_PATTERNS)


def _is_self_referential_fact(
    fact: str,
    source: str,
    target: str,
    speaker: str,
) -> bool:
    """判断 fact 是不是"自指"的废话。

    🆕 2026-12-04 探针实测:LLM 偶尔给一条**完全正常**的边配一句
    莫名其妙的 fact::

        source="陈磊"  target="我"  relation="KNOWS"
        fact="我是我认识的"

    这句话里**没有陈磊**,只有"我"和"我" —— 对这条边零信息量,
    却是节点 summary 的唯一来源(见 ``writer._refresh_summary``),
    存进去会让 summary 变成"我是我认识的"这种废话。

    判据:fact 里**既没有 source 的名字、也没有 target 的名字**
    (第一人称说法"我"/说话人 user_id 视作同一端点),且 fact 里
    出现了第一人称 —— 说明 LLM 没把这条边的主体写进 fact。

    Args:
        fact: 事实句。
        source: 边的一端(节点名)。
        target: 边的另一端(节点名)。
        speaker: 说话人 user_id。

    Returns:
        True = 自指废话,应该丢弃。
    """
    if not fact:
        return False

    # 第一人称的各种说法(算作"说话人"这一端)
    first_person = {"我", "本人", "我自己", speaker} - {""}
    src_is_speaker = source in first_person
    tgt_is_speaker = target in first_person

    # 只有一端是说话人时才有"自指"这个概念
    if src_is_speaker == tgt_is_speaker:
        return False

    # 另一端(非说话人)的名字必须出现在 fact 里 —— 否则 fact 没提这人
    other = target if src_is_speaker else source
    if other and other in fact:
        return False

    # fact 里出现了第一人称 → 说明它至少想表达"我和某人"的关系,
    # 但没提到那个某人 → 自指废话。
    if any(fp in fact for fp in first_person):
        logger.info(
            "graph_extractor.drop_self_referential_fact fact=%s other=%s",
            fact[:60], other,
        )
        return True
    return False


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

_EXTRACT_PROMPT = """你是人物关系抽取器。从对话中抽取**人**和**人际关系**。

## 硬规则(必须严格遵守)

1. ALWAYS extract the speaker as a Person entity.
2. **只抽人**。不要抽公司、地点、物品、事件、概念作为实体。
3. 亲属称谓(妈妈/爸爸/奶奶/外公/婆婆等)也是 Person 实体,
   亲属关系表达为**边**,不要把"我妈"当成一个抽象标签。
4. DO NOT create nodes for relationships or actions.
   (不要为"是朋友"这类关系本身建节点)
5. DO NOT create nodes for temporal information.
   (不要为"明天""去年"这类时间建节点)
6. Each fact must relate **two DISTINCT** Person nodes.
   (不能自己跟自己有关系)
7. ``relation_type`` 必须从下面的词表里选,SCREAMING_SNAKE_CASE 格式:
{predicate_list}
8. 边的两个端点必须**都出现在** nodes 列表里。
9. 每条边标注 ``fact_ref``:它依据的是哪一条输入事实(填事实的序号,1-based)。
10. 涉及非人实体的关系**不要建边**。
    例:"我妈明天去上海" → 只建 `妈妈 IS_MOTHER_OF 我`,
    不要建 `妈妈 TRAVELED_TO 上海`。
11. ``fact`` 必须是**自然语言完整句**,保留原始细节
    (如"张女士是我最好的朋友,认识十年了"而不是"张女士是我朋友")。
    ⚠️ **fact 里必须出现这条边的两个端点**(至少要提到**对方**)。
    反例:``source="陈磊" target="我"`` 却写成 ``"我是我认识的"`` ——
    这句话里根本没提陈磊,等于没说。正确写法:"陈磊是我大学室友"。
12. ⚠️ ``fact`` 里**禁止**出现谓词常量(如 ``IS_MOTHER_OF``)或
    "…的关系是…" 这种模板 —— 那是把字段内容复读了一遍,零信息量。
    写"我妈妈叫王秀英,在家帮我带孩子",不要写"王秀英和我的关系是IS_MOTHER_OF"。
13. ⚠️ **谓词的语义方向**:`X --谓词--> Y` 读作"**X 是 Y 的…**"。
    - ``王秀英 --IS_MOTHER_OF--> 我`` 读作"王秀英是我的母亲" ✅
    - ``我 --IS_MOTHER_OF--> 王秀英`` 读作"我是王秀英的母亲" ❌

    所以**先确定 fact 里"谁是谁的什么"**,再选谓词 + 摆方向。
    举例:
    - "我妈妈叫王秀英" → ``王秀英 --IS_MOTHER_OF--> 我``
    - "张伟是我儿子" → ``张伟 --IS_CHILD_OF--> 我``
      (⚠️ **不是** ``我 --IS_MOTHER_OF--> 张伟`` —— 那样读作
      "我是张伟的母亲",说反了。儿子要用 ``IS_CHILD_OF``)
    - "李雷是我爸爸" → ``李雷 --IS_FATHER_OF--> 我``

    ⚠️ **不要让谓词跟事实拧着**。事实说"我儿子"却挂
    ``IS_MOTHER_OF``,就是在说"我是他的妈妈" —— 方向反了。
    亲属关系的方向固定成 `对方 --谓词--> 我`;
    非亲属关系(同事/朋友)方向随意,系统会自动归一。
14. 说话人自己**用"我"**表示即可,系统会自动替换成真实 user_id,
    不要自己编造 user_id 或显示名当节点名。

## 输出格式

严格 JSON,不要任何解释文字:

{{
  "nodes": [
    {{"name": "我", "type": "Person"}},
    {{"name": "张女士", "type": "Person"}}
  ],
  "edges": [
    {{
      "source": "张女士",
      "relation_type": "IS_FRIEND_OF",
      "target": "我",
      "fact": "张女士是我最好的朋友,认识十年了",
      "fact_ref": "1"
    }}
  ]
}}

## 待抽取内容

{facts_block}
"""


def _build_prompt(facts_block: str) -> str:
    """构造 prompt。

    ⚠️ **不能用 ``.format()``** —— prompt 里有 JSON 示例(含花括号),
    ``.format()`` 会把 ``{{`` 当占位符。用显式 ``.replace()``。
    """
    predicates = "\n".join(f"  - {t}" for t in sorted(all_edge_types()))
    prompt = _EXTRACT_PROMPT.replace("{predicate_list}", predicates)
    return prompt.replace("{facts_block}", facts_block)


# ---------------------------------------------------------------------------
# 结果模型
# ---------------------------------------------------------------------------


@dataclass
class ExtractionResult:
    """一次抽取的结果。"""

    nodes: list[str] = field(default_factory=list)
    edges: list[GraphEdgeCandidate] = field(default_factory=list)
    dropped_invalid_endpoint: int = 0
    dropped_unknown_predicate: int = 0
    dropped_non_person: int = 0

    @property
    def is_empty(self) -> bool:
        return not self.edges and not self.nodes


@dataclass
class GraphExtractor:
    """LLM 人物关系抽取器。

    用法::

        ex = GraphExtractor(llm)
        result = await ex.extract(facts=[("我", "张女士是我朋友")])
    """

    llm: Any | None = None
    max_chars: int = 4000
    timeout_seconds: float = 30.0
    max_tokens: int = 800
    max_edges: int = 20

    @property
    def enabled(self) -> bool:
        """是否启用了 LLM。"""
        return self.llm is not None

    async def extract(
        self,
        facts: list[tuple[str, str]],
        *,
        messages: str = "",
        speaker: str = "",
    ) -> ExtractionResult:
        """抽取人物节点 + 关系边。

        Args:
            facts: ``[(speaker, fact_text), ...]`` —— 骨架(谁说了什么)。
            messages: 原始消息文本(细节)。两者拼接后送 LLM(决策① A3)。
            speaker: **本次对话的说话人 user_id**。用于把 LLM 抽出的
                第一人称节点("我")换成本人 —— 否则会建出 ``person:name:<hash("我")>``
                这种"流动"的垃圾节点(换个人说话就多一个)。空 = 不做替换。
            max_edges 已通过构造参数设定。

        Returns:
            :class:`ExtractionResult`。失败时返回空结果(不抛异常)。
        """
        if self.llm is None or not facts:
            return ExtractionResult()

        facts_block = self._build_facts_block(facts, messages)
        if not facts_block.strip():
            return ExtractionResult()

        prompt = _build_prompt(facts_block)
        raw = await self._call_llm(prompt)
        if raw is None:
            return ExtractionResult()

        parsed = _parse_json(raw)
        if parsed is None:
            logger.warning("graph_extractor.bad_response raw=%s", raw[:200])
            return ExtractionResult()

        result = self._validate(parsed, speaker=speaker)
        if speaker:
            self._replace_first_person(result, speaker)
        return result

    @staticmethod
    def _replace_first_person(result: ExtractionResult, speaker: str) -> None:
        """把第一人称节点名换成本次说话人。

        例:``nodes=[{"我"}, {"王秀英"}]``,speaker=``probe_user``
        → ``nodes=["probe_user", "王秀英"]``,
        边的 source 也跟着从"我"改成"probe_user"。

        这样 ``person:probe_user``(声纹锚点)就是唯一的"我"节点,
        不再出现 ``person:name:<hash("我")>`` 的分身。

        ⚠️ 除了"我"这类第一人称,**节点名恰好等于 speaker 的 user_id**
        也要换 —— 实测 LLM 会直接把 ``probe_user`` 当成节点名吐出来,
        于是建出 ``person:name:<hash("probe_user")>`` 这样一个
        **和真身重名的分身**,关系边全都挂在这个假节点上。
        """
        if not speaker:
            return
        renamed: set[str] = set()
        for node in result.nodes:
            if _is_first_person(node) or node.strip() == speaker.strip():
                renamed.add(node)
        if not renamed:
            return

        result.nodes = [speaker if n in renamed else n for n in result.nodes]
        # ⚠️ GraphEdgeCandidate 是 frozen dataclass —— 不能直接改字段,
        # 得整体换掉。
        result.edges = [
            dataclasses.replace(
                e,
                source=speaker if e.source in renamed else e.source,
                target=speaker if e.target in renamed else e.target,
            )
            for e in result.edges
        ]
        logger.info(
            "graph_extractor.first_person_renamed speaker=%s names=%s",
            speaker, sorted(renamed),
        )

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------

    def _build_facts_block(
        self,
        facts: list[tuple[str, str]],
        messages: str,
    ) -> str:
        """拼输入:fact 骨架 + 原始消息细节。"""
        lines: list[str] = []
        for i, (speaker, text) in enumerate(facts, start=1):
            who = speaker or "unknown"
            lines.append(f"[事实 {i}] 说话人={who}: {text}")
        block = "\n".join(lines)
        if messages:
            block = f"{block}\n\n[原始对话]\n{messages}"
        return block[: self.max_chars]

    async def _call_llm(self, prompt: str) -> str | None:
        """调 LLM,失败返回 None。"""
        try:
            from smartbutler.capabilities.llm.types import Message

            resp = await asyncio.wait_for(
                self.llm.chat(
                    [
                        Message(
                            role="system",
                            content=(
                                "你只做人物关系抽取,输出严格 JSON,不要任何解释文字。"
                            ),
                        ),
                        Message(role="user", content=prompt),
                    ],
                    temperature=0.0,
                    max_tokens=self.max_tokens,
                ),
                timeout=self.timeout_seconds,
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("graph_extractor.llm_failed err=%s", e)
            return None
        return getattr(resp, "content", "") or ""

    def _validate(
        self,
        parsed: dict[str, Any],
        speaker: str = "",
    ) -> ExtractionResult:
        """代码硬校验(LLM 提议 → 代码裁决)。

        Args:
            parsed: LLM 返回的 JSON。
            speaker: 说话人 user_id —— 用于识别"自指"fact
                (见 ``_is_self_referential_fact``)。
        """
        result = ExtractionResult()

        # ---- 节点 ----
        raw_nodes = parsed.get("nodes")
        node_names: set[str] = set()
        if isinstance(raw_nodes, list):
            for item in raw_nodes:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name", "")).strip()
                if not name:
                    continue
                # 🆕 通用词过滤 —— LLM 会把"孩子""同事""家人"这类
                # **泛指名词**当成人名抽出来("我妈王秀英在家帮我带孩子"
                # → 节点"孩子" + 边"孩子 IS_CHILD_OF 我")。
                # 这些不是**具体的人**,建出来的节点没有意义
                # (下次提到"孩子"会误当成同一个人)。
                if _is_generic_name(name):
                    logger.info(
                        "graph_extractor.drop_generic_node name=%s", name,
                    )
                    continue
                # 类型校验:非 Person 的节点直接丢弃(本期只有 Person)
                node_type = str(item.get("type", NODE_TYPE_PERSON)).strip().upper()
                if node_type and node_type != NODE_TYPE_PERSON.upper():
                    logger.info(
                        "graph_extractor.drop_non_person_node name=%s type=%s",
                        name, node_type,
                    )
                    continue
                if name not in node_names:
                    node_names.add(name)
                    result.nodes.append(name)

        # ---- 边 ----
        raw_edges = parsed.get("edges")
        if not isinstance(raw_edges, list):
            return result

        valid_types = all_edge_types()
        seen: set[tuple[str, str, str]] = set()

        for item in raw_edges:
            if not isinstance(item, dict):
                continue
            source = str(item.get("source", "")).strip()
            target = str(item.get("target", "")).strip()
            fact = str(item.get("fact", "")).strip()
            relation = str(item.get("relation_type", "")).strip().upper()

            # 端点必须在本次抽出的人物列表里(防 LLM 编造端点)
            if source not in node_names or target not in node_names:
                result.dropped_invalid_endpoint += 1
                logger.info(
                    "graph_extractor.drop_endpoint src=%s tgt=%s (不在人物列表)",
                    source, target,
                )
                continue

            # 不能自己跟自己有关系
            if source == target:
                result.dropped_invalid_endpoint += 1
                continue

            # 谓词白名单 —— 不在词表降级为 RELATES_TO(保留 fact 句)
            if relation not in valid_types:
                result.dropped_unknown_predicate += 1
                logger.info(
                    "graph_extractor.degrade_predicate %s → %s", relation,
                    DEFAULT_EDGE_TYPE,
                )
                relation = DEFAULT_EDGE_TYPE

            if not fact:
                fact = f"{source} {relation} {target}"
            elif _is_degenerate_fact(fact, relation):
                # LLM 把谓词当句子写出来了("王秀英和我的关系是IS_MOTHER_OF")。
                # 这种 fact 没有任何自然语言信息 —— 存进去会让节点的
                # summary 变成一堆 "X 和 Y 的关系是 Z" 的废话,
                # 而 summary 是用来向用户描述这个人的。
                logger.info(
                    "graph_extractor.drop_degenerate_fact fact=%s", fact[:60],
                )
                result.dropped_invalid_endpoint += 1
                continue
            elif _is_self_referential_fact(fact, source, target, speaker):
                # fact 里只有"我"、没提到对方("我是我认识的")——
                # 对这条边零信息量,却是节点 summary 的唯一来源。
                result.dropped_invalid_endpoint += 1
                continue

            key = (source, relation, target)
            if key in seen:
                continue
            seen.add(key)

            result.edges.append(
                GraphEdgeCandidate(
                    source=source,
                    relation_type=relation,
                    target=target,
                    fact=fact,
                    fact_ref=str(item.get("fact_ref", "")).strip(),
                )
            )

            if len(result.edges) >= self.max_edges:
                logger.warning(
                    "graph_extractor.truncated max_edges=%s", self.max_edges,
                )
                break

        return result


# ---------------------------------------------------------------------------
# 解析
# ---------------------------------------------------------------------------


def _parse_json(raw: str) -> dict[str, Any] | None:
    """从 LLM 输出里抠出 JSON 对象(容错围栏 / 前后解释文字)。"""
    if not raw:
        return None
    text = raw.strip()
    # 剥 markdown 围栏
    text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text).strip()

    # 直接解析
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else None
    except (TypeError, ValueError):
        pass

    # 抠出第一个 {...} 平衡括号块
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    data = json.loads(text[start : i + 1])
                    return data if isinstance(data, dict) else None
                except (TypeError, ValueError):
                    return None
    return None


__all__ = ["ExtractionResult", "GraphExtractor"]
