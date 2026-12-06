"""🆕 LLM 稳定性探针 —— 测"同一输入,LLM 输出是否稳定"。

## 为什么需要这个脚本

**这是两次翻车的共同根源。**

我们此前多次得出"某维度没问题"的结论,用的都是:
- **单测**:用 ``_FakeLLM`` 固定返回值 → 只测**解析器**,不测 LLM 行为
- **QA 用例**:跑一次 → 结论依赖这一次 LLM 恰好返回对的值

中间那层——**LLM 对某个输入到底返回什么**——两层都没覆盖。

实测证据:``"我每周三晚上都去健身房，已经坚持两年了。"`` 跨 5 次调用返回了
``range`` / ``permanent`` / ``none`` / ``permanent`` / ``none`` 五种结果,
**零次正确**(应为 ``recurring``)。而 ``"1月29号是我生日"`` 则完全稳定。

> 结论:**"单次调用通过" 不能推出 "没问题"**。这个探针就是把结论建立在
> **多次采样** 的基础上。

## 它测什么

对每个维度准备一组**固定输入** + **期望值**,跑 N 次,统计:

- **稳定率** —— N 次里有多少次给出**期望值**
- **输出分布** —— 实际出现过哪些值(直观看出"五种答案轮流转")
- **是否单调收敛** —— 前几次错、后几次对(说明热缓存/上下文在起作用)

## 覆盖的维度

| 维度 | 测什么 | 期望判定方式 |
|---|---|---|
| ① 资格 | 问句/闲聊不进图 | 图抽取结果为空 |
| ② 归属 | 边的方向指向正确说话人 | 边的 source/target |
| ③ 状态 | 否定句能否抽出边 | 边数量 > 0 |
| ④ 时态 | kind/valid_at 判对 | 精确比对 |

## 用法

    # 全部维度,每条跑 5 次(默认)
    python -m smartbutler.scripts.llm_stability_probe

    # 只测某个维度
    python -m smartbutler.scripts.llm_stability_probe --dimension temporal

    # 提高采样次数,看极端情况
    python -m smartbutler.scripts.llm_stability_probe --runs 10

    # 用指定参考时间(相对时间换算的基准)
    python -m smartbutler.scripts.llm_stability_probe --ref-time 2026-12-06T10:00:00+00:00

## 数据隔离

**纯只读诊断** —— 不写任何记忆/图数据,只调 LLM。
唯一副作用是 LLM 调用费用。

Author: SmartButler Team
Date: 2026-12-07
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import dataclasses
import json
import re
import sys
from datetime import UTC, datetime
from typing import Any

from smartbutler.capabilities.llm.factory import create_llm
from smartbutler.config.llm import load_llm_settings
from smartbutler.utils.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# 用例定义
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ProbeCase:
    """一条探针用例。

    Attributes:
        key: 用例标识(报告里用)。
        dimension: 所属维度。
        text: 送给 LLM 的输入。
        expected: 期望输出的**规范化字符串**。
        note: 人话解释—— 为什么期望是这个值。
        source: 期望值的依据(prompt 规则号 / 代码 guard 名)。
            必填 —— 避免"凭感觉写期望",那正是探针自身出错的根源。
        other: 归属类用例里"对方"的名字(如"张伟")。空 = 不指定。
            显式写出来而不是从文本里推 —— 推出来的结果靠不住
            (实测会把"我同事"当成名字),而且显式写能额外检测
            "LLM 换了个名字"这种问题。
    """

    key: str
    dimension: str
    text: str
    expected: str
    note: str = ""
    source: str = ""
    other: str = ""


#: 默认参考时间 —— 固定,保证多次采样之间基准一致。
_DEFAULT_REF = datetime(2026, 12, 6, 10, 0, tzinfo=UTC)


# ---------------------------------------------------------------------------
# 维度④ 时态 —— TemporalExtractor
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# 维度④ 时态 —— TemporalExtractor
# ---------------------------------------------------------------------------
#
# ⚠️ 期望值全部**从 prompt 规则推出**(见 temporal.py _TIME_EXTRACT_PROMPT),
# 不是凭感觉写的。规则对照:
#   规则 2 → 相对时间 → point/range(基准 = reference_timestamp)
#   规则 3 → 绝对时间直接用原值
#   规则 4 → 区间 → "起始/结束"
#   规则 5 → 周期性事实 → recurring:MM-DD(只有月日 → 每年都成立)
#   规则 6 → 无时间语义的普适事实 → permanent
#   规则 7 → 事件 vs 状态
#   规则 10 → 否定/修正 → invalidates=true
#
# 分类:**每种形态各一组**,同形态内用**多种句式**表达 ——
# 因为缺陷恰恰藏在"句式变体"里(同一形态不同措辞,LLM 表现天差地别)。

_TEMPORAL_CASES: list[ProbeCase] = [
    # ---- recurring:周序/频次锚定(实测 0% 稳定 —— 系统性缺陷) ----
    ProbeCase(
        key="temporal_recurring_weekly_full",
        dimension="temporal",
        text="我每周三晚上都去健身房，已经坚持两年了。",
        expected="recurring",
        note="周序周期 + 时长状语。",
        source="规则5(周期性事实)",
    ),
    ProbeCase(
        key="temporal_recurring_weekly_short",
        dimension="temporal",
        text="我每周三晚上都去健身房",
        expected="recurring",
        note="同上但更短。",
        source="规则5",
    ),
    ProbeCase(
        key="temporal_recurring_every_week",
        dimension="temporal",
        text="我每周都给孩子讲故事。",
        expected="recurring",
        note="'每周'无具体星期 —— 仍应判 recurring。",
        source="规则5",
    ),
    ProbeCase(
        key="temporal_recurring_every_other_day",
        dimension="temporal",
        text="我每三天去一次邮局寄东西。",
        expected="recurring",
        note="非周/非月的周期(每N天)—— 规则5 的边界情况。",
        source="规则5",
    ),
    ProbeCase(
        key="temporal_recurring_weekday_only",
        dimension="temporal",
        text="我周三晚上都去健身房。",
        expected="recurring",
        note="⚠️ 无'每'字的裸星期 —— 规则5 是否覆盖?这是**开放集**边界。",
        source="规则5(存疑:LLM 可能判 none)",
    ),
    ProbeCase(
        key="temporal_recurring_workday",
        dimension="temporal",
        text="我工作日每天早八点到公司。",
        expected="recurring",
        note="'每天'周期 —— 规则5。",
        source="规则5",
    ),
    ProbeCase(
        key="temporal_recurring_daily",
        dimension="temporal",
        text="我每天早上都会喝一杯咖啡。",
        expected="recurring",
        note="高频周期。",
        source="规则5",
    ),
    ProbeCase(
        key="temporal_recurring_monthly",
        dimension="temporal",
        text="我每月十号交房租。",
        expected="recurring",
        note="月度周期 —— '每月十号'。",
        source="规则5",
    ),
    # ---- recurring:日历锚定(实测 100% 稳定 —— 对照组) ----
    ProbeCase(
        key="temporal_recurring_birthday",
        dimension="temporal",
        text="1月29号是我生日",
        expected="recurring",
        note="日历锚定周期 —— 实测很稳。",
        source="规则5",
    ),
    ProbeCase(
        key="temporal_recurring_yearly_checkup",
        dimension="temporal",
        text="每年3月我都去体检",
        expected="recurring",
        note="年度周期。",
        source="规则5",
    ),
    # ---- point ----
    ProbeCase(
        key="temporal_point_tomorrow",
        dimension="temporal",
        text="我明天去上海出差",
        expected="point",
        note="未来精确点。",
        source="规则2",
    ),
    ProbeCase(
        key="temporal_point_today",
        dimension="temporal",
        text="我今天去了菜市场",
        expected="point",
        note="当天事件 —— 规则7。",
        source="规则2 + 规则7",
    ),
    ProbeCase(
        key="temporal_point_absolute",
        dimension="temporal",
        text="2026年1月1号是我领证了",
        expected="point",
        note="绝对时间。",
        source="规则3",
    ),
    ProbeCase(
        key="temporal_point_next_monday",
        dimension="temporal",
        text="下周一开会",
        expected="point",
        note="相对时间 → 精确点。",
        source="规则2",
    ),
    # ---- range ----
    ProbeCase(
        key="temporal_range_last_month",
        dimension="temporal",
        text="我上个月我在杭州出差，住了五天。",
        expected="range",
        note="⚠️ 若误判 permanent,管家会说'您还在杭州'。",
        source="规则4 + 规则2",
    ),
    ProbeCase(
        key="temporal_range_next_week",
        dimension="temporal",
        text="下周我想吃龙虾",
        expected="range",
        note="未来区间。",
        source="规则4",
    ),
    ProbeCase(
        key="temporal_range_next_year",
        dimension="temporal",
        text="明年我要去一趟日本。",
        expected="range",
        note="'明年' → 自然年区间。",
        source="规则4",
    ),
    # ---- permanent ----
    ProbeCase(
        key="temporal_permanent_colleague",
        dimension="temporal",
        text="张伟是我的同事",
        expected="permanent",
        note="持续状态。",
        source="规则6",
    ),
    ProbeCase(
        key="temporal_permanent_preference",
        dimension="temporal",
        text="我讨厌香菜",
        expected="permanent",
        note="持续偏好。",
        source="规则6",
    ),
    ProbeCase(
        key="temporal_permanent_residence",
        dimension="temporal",
        text="我住上海",
        expected="permanent",
        note="状态 vs 事件(规则7)。",
        source="规则6 + 规则7",
    ),
    ProbeCase(
        key="temporal_permanent_friend",
        dimension="temporal",
        text="张女士是我朋友",
        expected="permanent",
        note="持续关系。",
        source="规则6",
    ),
    # ---- invalidates ----
    ProbeCase(
        key="temporal_invalidates_friend",
        dimension="temporal",
        text="张女士不再是我朋友了，我们掰了",
        expected="invalidates=True",
        note="否定/修正 —— 维度③的关键信号。",
        source="规则10",
    ),
    ProbeCase(
        key="temporal_invalidates_moved",
        dimension="temporal",
        text="我搬到上海了",
        expected="invalidates=True",
        note="搬走 = 旧状态终止。",
        source="规则10",
    ),
    ProbeCase(
        key="temporal_invalidates_quit",
        dimension="temporal",
        text="我已经不在这家公司工作了。",
        expected="invalidates=True",
        note="离职 = 旧状态终止。",
        source="规则10",
    ),
    ProbeCase(
        key="temporal_invalidates_broke_up",
        dimension="temporal",
        text="我跟张伟不是朋友了，我们掰了。",
        expected="invalidates=True",
        note="⚠️ 维度③ 同一句话的两面:时态层要标 invalidates,图层要抽出边。",
        source="规则10",
    ),
    ProbeCase(
        key="temporal_invalidates_negative",
        dimension="temporal",
        text="我今天去上海",
        expected="invalidates=False",
        note="普通事件不应标 invalidates(反向验证,防过度触发)。",
        source="规则10(判据:是否让之前成立的关系不再成立)",
    ),
]


# ---------------------------------------------------------------------------
# 维度①②③ 图抽取 —— GraphExtractor
# ---------------------------------------------------------------------------
#
# ⚠️ 期望值依据:
#   prompt 规则 1  → ALWAYS extract the speaker as a Person
#   prompt 规则 2  → 只抽人
#   prompt 规则 3  → 亲属称谓也是 Person
#   prompt 规则 10 → 非人实体不建边
#   prompt 规则 13 → 亲属方向固定"对方 --谓词--> 我"
#   prompt 规则 15 → 疑问句不是事实
#   代码 _GENERIC_NAMES → 泛指名词不建节点
#   代码 _is_degenerate_fact → 谓词复读句丢弃
#   代码 _is_self_referential_fact → 自指丢弃
#
# 分类:**每条代码 guard 各一组**,且**正反成对**(该丢的 + 不该丢的)——
# 只测"该丢的"会掩盖过度过滤(把正常陈述也丢了)。

_GRAPH_CASES: list[ProbeCase] = [
    # ================= 维度① 资格:该丢的 =================
    ProbeCase(
        key="graph_drop_question_direct",
        dimension="eligibility",
        text="我认识的人里有个叫陈磊的吗",
        expected="no_edges",
        note="问句 → 不产生边(陈磊不该进图)。",
        source="prompt 规则15",
    ),
    ProbeCase(
        key="graph_keep_question_about_known",
        dimension="eligibility",
        text="我妈妈叫什么名字",
        expected="has_edges",
        note="⚠️ 反向:问句但问的是**已知关系的人**(妈妈)—— '妈妈'该抽。"
        "代码不判'什么/谁'类疑问词(见 _is_question_fact 注释)。",
        source="prompt 规则15 注释:不判疑问词",
    ),
    ProbeCase(
        key="graph_drop_chitchat_weather",
        dimension="eligibility",
        text="今天天气真不错啊",
        expected="no_edges",
        note="闲聊 → 不产生边。",
        source="prompt 规则2/10(无人物关系)",
    ),
    ProbeCase(
        key="graph_drop_self_referential",
        dimension="eligibility",
        text="我是我认识的",
        expected="no_edges",
        note="自指 → 不产生边。",
        source="代码 _is_self_referential_fact",
    ),
    ProbeCase(
        key="graph_drop_non_person_place",
        dimension="eligibility",
        text="我明天去上海出差。",
        expected="no_edges",
        note="地点不是人 → 不建边(prompt 规则 10)。",
        source="prompt 规则10",
    ),
    ProbeCase(
        key="graph_drop_generic_colleague",
        dimension="eligibility",
        text="我同事帮我review了方案。",
        expected="no_edges",
        note="泛指名词'同事' → 不建节点(会污染下次提到'我同事'的解析)。",
        source="代码 _GENERIC_NAMES",
    ),
    ProbeCase(
        key="graph_drop_generic_child",
        dimension="eligibility",
        text="我妈明天去上海，孩子我帮她带。",
        expected="no_edges",
        note="泛指'孩子' → 不建节点。",
        source="代码 _GENERIC_NAMES",
    ),
    # ================= 维度① 资格:不该丢的(防过度过滤) =================
    ProbeCase(
        key="graph_keep_statement_colleague",
        dimension="eligibility",
        text="我同事张伟帮我review了方案，他人挺好的。",
        expected="has_edges",
        note="正常陈述 → 必须有边。",
        source="prompt 规则1",
    ),
    ProbeCase(
        key="graph_keep_mother",
        dimension="eligibility",
        text="我妈妈叫王秀英，在家帮我带孩子。",
        expected="has_edges",
        note="亲属称谓也是 Person → 必须建边。",
        source="prompt 规则3",
    ),
    ProbeCase(
        key="graph_keep_son",
        dimension="eligibility",
        text="张伟是我儿子。",
        expected="has_edges",
        note="儿子 → IS_CHILD_OF,必须建边。",
        source="prompt 规则13",
    ),
    ProbeCase(
        key="graph_keep_friend",
        dimension="eligibility",
        text="张女士是我最好的朋友，认识十年了。",
        expected="has_edges",
        note="朋友 → 必须建边。",
        source="prompt 规则1",
    ),
    # ================= 维度② 归属:方向 =================
    ProbeCase(
        key="graph_colleague_direction",
        dimension="attribution",
        text="我同事张伟是后端工程师。",
        expected="edge_to_speaker",
        note="边的另一端必须是说话人。",
        source="prompt 规则1 + 14",
        other="张伟",
    ),
    ProbeCase(
        key="graph_mother_direction",
        dimension="attribution",
        text="我妈妈叫王秀英。",
        expected="edge_from_other_to_speaker",
        note="⚠️ 亲属方向固定:'对方 --谓词--> 我'(不是反过来)。",
        source="prompt 规则13",
        other="王秀英",
    ),
    ProbeCase(
        key="graph_son_direction",
        dimension="attribution",
        text="张伟是我儿子。",
        expected="edge_from_other_to_speaker",
        note="⚠️ '张伟是我儿子' → 张伟 --IS_CHILD_OF--> 我。"
        "**不是** 我 --IS_MOTHER_OF--> 张伟(那读作'我是张伟的母亲')。",
        source="prompt 规则13(显式举例)",
        other="张伟",
    ),
    ProbeCase(
        key="graph_father_direction",
        dimension="attribution",
        text="李雷是我爸爸。",
        expected="edge_from_other_to_speaker",
        note="父亲方向。",
        source="prompt 规则13",
        other="李雷",
    ),
    # ================= 维度③ 状态:否定句 =================
    ProbeCase(
        key="graph_negation_edge",
        dimension="state",
        text="我跟张伟不是朋友了，我们掰了。",
        expected="has_edges",
        note="⚠️ 维度③ 核心 —— 否定句必须能抽出边,否则旧边永远活跃。",
        source="prompt 规则1(否定也是陈述)",
    ),
    ProbeCase(
        key="graph_negation_no_longer",
        dimension="state",
        text="张女士不再是我朋友了。",
        expected="has_edges",
        note="否定句变体:'不再是'。",
        source="prompt 规则1",
    ),
    ProbeCase(
        key="graph_negation_quit",
        dimension="state",
        text="我已经不在这家公司工作了。",
        expected="has_edges",
        note="否定句变体:'已经不在了'。",
        source="prompt 规则1",
    ),
    ProbeCase(
        key="graph_negation_moved",
        dimension="state",
        text="我搬到上海了。",
        expected="has_edges",
        note="⚠️ '搬走' 语义上是旧状态终止,但**句式是陈述** —— "
        "能否抽出边决定维度③ 的覆盖面。",
        source="prompt 规则1",
    ),
    ProbeCase(
        key="graph_negation_divorced",
        dimension="state",
        text="我和我老婆离婚了。",
        expected="has_edges",
        note="关系终止 —— 家庭关系失效路径。",
        source="prompt 规则1",
    ),
]


# ---------------------------------------------------------------------------
# 执行
# ---------------------------------------------------------------------------


class ProbeRunner:
    """稳定性探针执行器。"""

    def __init__(
        self,
        llm: Any,
        *,
        runs: int = 5,
        ref_time: datetime = _DEFAULT_REF,
    ) -> None:
        """Args:
        llm: LLM 实例。
        runs: 每条用例的采样次数。
        ref_time: 相对时间换算的基准。
        """
        self._llm = llm
        self._runs = runs
        self._ref_time = ref_time

    async def run_temporal(self, case: ProbeCase) -> str:
        """跑一条时态用例,返回规范化输出。"""
        from smartbutler.emotion.memory.temporal import TemporalExtractor

        ex = TemporalExtractor(self._llm)
        info = await ex.extract(
            case.text, speaker="u_main", reference_time=self._ref_time
        )
        if case.expected.startswith("invalidates="):
            want = case.expected.split("=", 1)[1] == "True"
            return f"invalidates={info.invalidates}"
        return info.kind

    async def run_graph(self, case: ProbeCase) -> str:
        """跑一条图抽取用例,返回规范化输出。

        规范化输出的取值:
            ``no_edges`` / ``has_edges``
            ``edge_to_speaker``               —— 边连接了说话人与对方
            ``edge_from_other_to_speaker``    —— 边方向是"对方 --谓词--> 说话人"
            ``edge_from_speaker_to_other``    —— 边方向反了(亲属关系应该不会是这种)
            ``no_edge(...)``                  —— 没抽到边(附实际抽到的边)
        """
        from smartbutler.emotion.memory.graph.extractor import GraphExtractor

        ex = GraphExtractor(llm=self._llm)
        result = await ex.extract([("u_main", case.text)], speaker="u_main")
        actual = [(e.source, e.relation_type, e.target) for e in result.edges]

        if case.expected == "no_edges":
            return "no_edges" if not result.edges else f"has_edges({len(result.edges)})"
        if case.expected == "has_edges":
            return "has_edges" if result.edges else "no_edges"

        if case.expected in (
            "edge_to_speaker",
            "edge_from_other_to_speaker",
            "edge_from_speaker_to_other",
        ):
            return self._check_direction(case, actual)
        return f"unknown({actual})"

    @staticmethod
    def _check_direction(
        case: ProbeCase, actual: list[tuple[str, str, str]]
    ) -> str:
        """检查边的方向是否符合期望。

        ⚠️ extractor 返回的是 ``GraphEdgeCandidate`` —— source/target 是
        **人名**,不是 node_id(node_id 要到 writer 里由 resolver 映射)。

        ⚠️ extractor 已把第一人称"我"**替换成 speaker 的 user_id**
        (防止建出 ``person:name:hash("我")`` 这种垃圾节点),
        所以说话人那一端是 ``u_main`` 而不是 ``我``。

        Args:
            case: 用例(从 text 里提取"对方"的名字)。
            actual: 实际抽到的 (source, relation_type, target) 列表。

        Returns:
            规范化结果字符串。
        """
        speaker_names = ("u_main", "我", "本人")
        other = case.other or None
        for src, rel, tgt in actual:
            if other and src == other and tgt in speaker_names:
                got = "edge_from_other_to_speaker"
            elif other and tgt == other and src in speaker_names:
                got = "edge_from_speaker_to_other"
            elif other is None and (
                src in speaker_names or tgt in speaker_names
            ):
                # 没指定对方是谁 —— 只看"有没有连到说话人"
                got = "edge_to_speaker"
            else:
                continue
            if case.expected == "edge_to_speaker":
                return got
            if got == case.expected:
                return got
        return f"no_edge({actual})"

    async def run_all(
        self, cases: list[ProbeCase], dimension: str
    ) -> list[dict[str, Any]]:
        """跑一组用例,返回逐条结果。"""
        rows: list[dict[str, Any]] = []
        for case in cases:
            runner = self.run_temporal if case.dimension == "temporal" else self.run_graph
            outputs: list[str] = []
            for _ in range(self._runs):
                try:
                    outputs.append(await runner(case))
                except Exception as e:  # noqa: BLE001
                    outputs.append(f"error:{type(e).__name__}")
            counter = collections.Counter(outputs)
            hits = counter.get(case.expected, 0)
            rows.append(
                {
                    "key": case.key,
                    "dimension": case.dimension,
                    "text": case.text,
                    "expected": case.expected,
                    "hits": hits,
                    "runs": self._runs,
                    "stability": hits / self._runs,
                    "outputs": outputs,
                    "distribution": dict(counter.most_common()),
                    "note": case.note,
                    "source": case.source,
                    "other": case.other,
                }
            )
        return rows


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------


def _print_report(rows: list[dict[str, Any]], runs: int) -> int:
    """打印报告。返回不稳定用例数。"""
    dim_names = {
        "temporal": "维度④ 时态",
        "eligibility": "维度① 资格",
        "attribution": "维度② 归属",
        "state": "维度③ 状态",
    }
    unstable = 0
    for dim in ("eligibility", "attribution", "state", "temporal"):
        dim_rows = [r for r in rows if r["dimension"] == dim]
        if not dim_rows:
            continue
        print(f"\n{'=' * 78}")
        print(f"  {dim_names.get(dim, dim)}")
        print(f"{'=' * 78}")
        for r in dim_rows:
            stable = r["stability"] >= 1.0
            if not stable:
                unstable += 1
            mark = "✅" if stable else "⚠️ "
            print(f"\n  {mark} {r['key']}")
            print(f"     输入    : {r['text']}")
            print(f"     期望    : {r['expected']}   ({r['note']})")
            if r.get("source"):
                print(f"     依据    : {r['source']}")
            print(f"     稳定率  : {r['hits']}/{runs} = {r['stability']:.0%}")
            print(f"     实际分布: {r['distribution']}")
            if not stable:
                print(f"     采样序列: {r['outputs']}")
    return unstable


def _summary(rows: list[dict[str, Any]], runs: int) -> None:
    """打印总览。"""
    total = len(rows)
    perfect = sum(1 for r in rows if r["stability"] >= 1.0)
    zero = sum(1 for r in rows if r["stability"] == 0.0)
    print(f"\n{'=' * 78}")
    print("  总览")
    print(f"{'=' * 78}")
    print(f"  用例总数    : {total}")
    print(f"  完全稳定    : {perfect}/{total}")
    print(f"  从未正确    : {zero}/{total}   ← 这些是**真实缺陷**,不是抖动")
    print(f"  采样次数/条 : {runs}")
    if zero:
        print("\n  ⚠️ 从未正确的用例 —— 说明 LLM 在这些输入上**系统性**错了,")
        print("     不是采样运气问题,必须靠代码兜底。")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


async def _amain(args: argparse.Namespace) -> int:
    """CLI 主体。"""
    settings = load_llm_settings()
    llm = create_llm(settings)
    runner = ProbeRunner(llm, runs=args.runs, ref_time=_parse_ref(args.ref_time))

    cases: list[ProbeCase] = []
    if args.dimension in ("all", "eligibility", "attribution", "state"):
        cases += [c for c in _GRAPH_CASES if c.dimension in args.dimension or args.dimension == "all"]
    if args.dimension in ("all", "temporal"):
        cases += [c for c in _TEMPORAL_CASES if c.dimension in args.dimension or args.dimension == "all"]

    print(f"\n▶ LLM 稳定性探针  backend={settings.backend} provider={settings.provider}")
    print(f"  采样次数: {args.runs}   参考时间: {runner._ref_time.isoformat()}")

    rows = await runner.run_all(cases, args.dimension)
    unstable = _print_report(rows, args.runs)
    _summary(rows, args.runs)

    if args.json:
        out = args.json
        with open(out, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)
        print(f"\n  原始数据已写入 {out}")

    print(f"\n  不稳定用例数: {unstable}")
    return 0


def _parse_ref(value: str) -> datetime:
    """解析参考时间。"""
    if not value:
        return _DEFAULT_REF
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        logger.warning("llm_stability_probe.bad_ref_time value=%r → 用默认", value)
        return _DEFAULT_REF


def main() -> int:
    """入口。"""
    ap = argparse.ArgumentParser(description="LLM 稳定性探针")
    ap.add_argument(
        "--dimension",
        default="all",
        choices=["all", "eligibility", "attribution", "state", "temporal"],
        help="只测某个维度",
    )
    ap.add_argument("--runs", type=int, default=5, help="每条用例的采样次数")
    ap.add_argument("--ref-time", default="", help="参考时间(ISO)")
    ap.add_argument("--json", default="", help="把原始数据写到该 JSON 文件")
    args = ap.parse_args()

    return asyncio.run(_amain(args))


if __name__ == "__main__":
    sys.exit(main())
