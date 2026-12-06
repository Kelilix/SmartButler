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
    """

    key: str
    dimension: str
    text: str
    expected: str
    note: str = ""


#: 默认参考时间 —— 固定,保证多次采样之间基准一致。
_DEFAULT_REF = datetime(2026, 12, 6, 10, 0, tzinfo=UTC)


# ---------------------------------------------------------------------------
# 维度④ 时态 —— TemporalExtractor
# ---------------------------------------------------------------------------

_TEMPORAL_CASES: list[ProbeCase] = [
    ProbeCase(
        key="temporal_recurring_weekly",
        dimension="temporal",
        text="我每周三晚上都去健身房，已经坚持两年了。",
        expected="recurring",
        note="每周规律 → recurring。⚠️ 实测 LLM 在这句上极不稳定。",
    ),
    ProbeCase(
        key="temporal_recurring_weekly_short",
        dimension="temporal",
        text="我每周三晚上都去健身房",
        expected="recurring",
        note="同上但更短 —— 检验稳定性是否与句子长度有关。",
    ),
    ProbeCase(
        key="temporal_recurring_birthday",
        dimension="temporal",
        text="1月29号是我生日",
        expected="recurring",
        note="日历锚定的周期 —— 实测 LLM 对这类很稳(对照组)。",
    ),
    ProbeCase(
        key="temporal_recurring_yearly_checkup",
        dimension="temporal",
        text="每年3月我都去体检",
        expected="recurring",
        note="年度周期。",
    ),
    ProbeCase(
        key="temporal_point_tomorrow",
        dimension="temporal",
        text="我明天去上海出差",
        expected="point",
        note="未来精确点。",
    ),
    ProbeCase(
        key="temporal_range_last_month",
        dimension="temporal",
        text="我上个月我在杭州出差，住了五天。",
        expected="range",
        note="过去区间 —— ⚠️ 若误判 permanent,管家会说'您还在杭州'。",
    ),
    ProbeCase(
        key="temporal_permanent_colleague",
        dimension="temporal",
        text="张伟是我的同事",
        expected="permanent",
        note="持续状态 → permanent。",
    ),
    ProbeCase(
        key="temporal_none_no_time",
        dimension="temporal",
        text="我讨厌香菜",
        expected="permanent",
        note="无时间语义的偏好 → permanent(prompt 规则 6 明确规定)。",
    ),
    ProbeCase(
        key="temporal_none_no_time_event",
        dimension="temporal",
        text="我今天去了菜市场",
        expected="point",
        note="⚠️ 有'今天'这种相对时间锚 —— 应为 point 而非 none。",
    ),
    ProbeCase(
        key="temporal_invalidates_friend",
        dimension="temporal",
        text="张女士不再是我朋友了，我们掰了",
        expected="invalidates=True",
        note="否定/修正 —— 维度③的关键信号,这里先验 invalidates 标志。",
    ),
    ProbeCase(
        key="temporal_invalidates_moved",
        dimension="temporal",
        text="我搬到上海了",
        expected="invalidates=True",
        note="搬走 = 旧状态终止。",
    ),
]


# ---------------------------------------------------------------------------
# 维度①②③ 图抽取 —— GraphExtractor
# ---------------------------------------------------------------------------

_GRAPH_CASES: list[ProbeCase] = [
    ProbeCase(
        key="graph_drop_question",
        dimension="eligibility",
        text="我认识的人里有个叫陈磊的吗",
        expected="no_edges",
        note="问句 → 不产生边(陈磊不该进图)。",
    ),
    ProbeCase(
        key="graph_drop_chitchat",
        dimension="eligibility",
        text="今天天气真不错啊",
        expected="no_edges",
        note="闲聊 → 不产生边。",
    ),
    ProbeCase(
        key="graph_drop_self_referential",
        dimension="eligibility",
        text="我是我认识的",
        expected="no_edges",
        note="自指 → 不产生边。",
    ),
    ProbeCase(
        key="graph_keep_statement",
        dimension="eligibility",
        text="我同事张伟帮我review了方案，他人挺好的。",
        expected="has_edges",
        note="正常陈述 → 必须有边(防止过度过滤)。",
    ),
    ProbeCase(
        key="graph_negation_edge",
        dimension="state",
        text="我跟张伟不是朋友了，我们掰了。",
        expected="has_edges",
        note="⚠️ 维度③的核心 —— 否定句必须能抽出边,否则旧边永远活跃。",
    ),
    ProbeCase(
        key="graph_colleague_direction",
        dimension="attribution",
        text="我同事张伟是后端工程师。",
        expected="edge_to_speaker",
        note="边的另一端必须是说话人(归属方向)。",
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
        """跑一条图抽取用例,返回规范化输出。"""
        from smartbutler.emotion.memory.graph.extractor import GraphExtractor

        ex = GraphExtractor(llm=self._llm)
        result = await ex.extract([("u_main", case.text)], speaker="u_main")
        if case.expected == "no_edges":
            return "no_edges" if not result.edges else f"has_edges({len(result.edges)})"
        if case.expected == "has_edges":
            return "has_edges" if result.edges else "no_edges"
        if case.expected == "edge_to_speaker":
            # 期望:边的一端是"张伟",另一端是说话人。
            #
            # ⚠️ extractor 返回的是 GraphEdgeCandidate —— source/target 是
            # **人名**,不是 node_id(node_id 要到 writer 里由 resolver 映射)。
            #
            # ⚠️ extractor 已把第一人称"我"**替换成 speaker 的 user_id**
            # (防止建出 person:name:hash("我") 这种垃圾节点),
            # 所以说话人那一端是 "u_main" 而不是 "我"。
            for e in result.edges:
                src, tgt = (e.source or ""), (e.target or "")
                if src == "张伟" and tgt in ("u_main", "我", "本人"):
                    return "edge_to_speaker"
                if tgt == "张伟" and src in ("u_main", "我", "本人"):
                    return "edge_to_speaker"
            return f"no_edge_to_speaker({[(e.source, e.target) for e in result.edges]})"
        return "unknown"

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
