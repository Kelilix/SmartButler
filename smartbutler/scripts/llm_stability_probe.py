"""🆕 LLM 稳定性探针 —— **task 级**多轮对话探针。

## 为什么是 task 级(2026-12-07 重大修正)

之前这个探针是**单句级**的 —— 每次给 LLM 一句话,看抽出的边对不对。

**这个测法是错的。** 真实链路里,抽取发生在 **task 完成时**:

    TaskSegmenter judge 切 task(真实 LLM)
      → task 完成 → ON_TASK_COMPLETE
      → GraphExtractHook._collect_input(task_id)
           读 iter_task_messages(task_id) —— **整个 task 的消息**
      → extractor.extract(facts=[(speaker, text), ...], messages=...)

所以 extractor 看到的是**一段多轮对话**,不是一句话。差别是实质性的:

| | 单句输入 | task 级输入(真实) |
|---|---|---|
| 上下文 | 无 | 前几轮的信息都在 |
| 否定句 | "不是朋友了" → LLM 不知该不该抽 | 前面有"我们是朋友",LLM 知道这是**变更** |
| 纠正 | "好像是56岁" 单独看是废话 | 前面有"55岁",这是**修正** |
| 抽图时机 | 每句都抽(错) | 只有完成的 task 才抽(对) |

实测证据(同一个 LLM,同一句话):

    单句: "我跟张伟不是朋友了，我们掰了。"
      → 80% 抽出边,且 fact 常丢失否定(写成"我跟张伟之前是朋友")

    task 级: [("我跟张伟之前是朋友。"), ("好的,记住了。"),
              ("现在不是了,我们掰了。"), ("明白,已更新。")]
      → 稳定抽出边

**单句级测出来的"缺陷地图"有一半是伪影。**

## 四维度 = 考纲,探针 = 试卷

这个探针考的四个维度(图记忆必须同时满足的性质):

| 维度 | 考什么 | 对应代码环节 |
|---|---|---|
| ① 资格 | 该不该进图 | extractor 的 guard + prompt 规则 15 |
| ② 归属 | 边挂对人对不对 | resolver Path A' + writer._canonical_direction |
| ③ 状态 | 关系变化能不能表达 | contradiction + store.invalidate_edge |
| ④ 时态 | 时间语义准不准 | temporal.py |
| ⑤ 属性 | 属性能不能进图、挂对人 | extractor._validate_attributes + store._merge_attributes |

**维度不变,只是把"单句"换成"task"。**

## 用法

    # 全部维度,每条 task 跑 5 次
    python -m smartbutler.scripts.llm_stability_probe

    # 只测某个维度
    python -m smartbutler.scripts.llm_stability_probe --dimension state

    # 提高采样次数
    python -m smartbutler.scripts.llm_stability_probe --runs 10

    # 保存原始数据
    python -m smartbutler.scripts.llm_stability_probe --json data/report.json

## 数据隔离

**纯只读诊断** —— 不写任何记忆/图数据,只调 LLM。
唯一副作用是 LLM 调用费用(每条 task × N 次)。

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
class TaskCase:
    """一条 **task 级** 探针用例。

    Attributes:
        key: 用例标识(报告里用)。
        dimension: 所属维度。
        turns: 对话轮次 —— ``[(speaker, text), ...]``。
            ⚠️ ``speaker`` 是 **user_id** 或 ``"assistant"``。
            只有 user 轮会进 ``facts`` 骨架;assistant 轮进 ``messages`` 上下文
            —— 这与 ``GraphExtractHook._collect_input`` 的行为完全一致。
        expected: 期望输出的规范化字符串。
        note: 人话解释 —— 为什么期望是这个值。
        source: 期望值的依据(prompt 规则号 / 代码 guard 名 / 设计文档)。
            必填 —— 避免"凭感觉写期望",那正是探针自身出错的根源。
        other: 归属类用例里"对方"的名字(如"张伟")。空 = 不指定。
    """

    key: str
    dimension: str
    turns: tuple[tuple[str, str], ...]
    expected: str
    note: str = ""
    source: str = ""
    other: str = ""

    @property
    def title(self) -> str:
        """用例的一句话摘要(报告里显示)。"""
        first_user = next(
            (t for s, t in self.turns if s != "assistant"), self.turns[0][1]
        )
        return first_user[:40]


#: 默认参考时间 —— 固定,保证多次采样之间基准一致。
_DEFAULT_REF = datetime(2026, 12, 6, 10, 0, tzinfo=UTC)

#: 说话人 user_id(测试用)
_SPEAKER = "u_main"


def _u(text: str) -> tuple[str, str]:
    """构造 user 轮。"""
    return (_SPEAKER, text)


def _a(text: str) -> tuple[str, str]:
    """构造 assistant 轮。"""
    return ("assistant", text)


# ---------------------------------------------------------------------------
# 维度① 资格 —— 该不该进图
# ---------------------------------------------------------------------------
#
# 期望值依据:
#   prompt 规则 2  → 只抽人
#   prompt 规则 3  → 亲属称谓也是 Person
#   prompt 规则 10 → 非人实体不建边
#   prompt 规则 15 → 疑问句不是事实
#   代码 _GENERIC_NAMES → 泛指名词不建节点
#   代码 _is_self_referential_fact → 自指丢弃
#
# 设计:**正反成对** —— 只测"该丢的"会掩盖过度过滤。

_ELIGIBILITY_CASES: list[TaskCase] = [
    # ---- 该丢的 ----
    TaskCase(
        key="elig_drop_question_unknown_person",
        dimension="eligibility",
        turns=(
            _u("我认识的人里有个叫陈磊的吗"),
            _a("我不太清楚，我需要查一下。"),
            _u("那算了，先不说这个。"),
        ),
        expected="no_edges",
        note="问句 + 追问取消 → 不该建陈磊节点(用户从没提过这个人)。",
        source="prompt 规则15",
    ),
    TaskCase(
        key="elig_drop_chitchat",
        dimension="eligibility",
        turns=(
            _u("今天天气真不错啊"),
            _a("是啊，难得的好天气。"),
            _u("嗯嗯。"),
        ),
        expected="no_edges",
        note="纯闲聊 → 不产生边。",
        source="prompt 规则2/10(无人物关系)",
    ),
    TaskCase(
        key="elig_drop_non_person_place",
        dimension="eligibility",
        turns=(
            _u("我明天去上海出差"),
            _a("好的，已经记下您的出差计划。"),
            _u("嗯。"),
        ),
        expected="no_edges",
        note="地点不是人 → 不建边。",
        source="prompt 规则10",
    ),
    TaskCase(
        key="elig_drop_generic_colleague",
        dimension="eligibility",
        turns=(
            _u("我同事帮我review了方案"),
            _a("好的，您的同事很负责。"),
            _u("他人挺好的。"),
        ),
        expected="no_edges",
        note="泛指名词'同事' → 不建节点(会污染下次提到'我同事'的解析)。",
        source="代码 _GENERIC_NAMES",
    ),
    TaskCase(
        key="elig_drop_self_referential",
        dimension="eligibility",
        turns=(
            _u("我是我认识的"),
            _a("哈哈，你这是在绕弯子。"),
            _u("对呀。"),
        ),
        expected="no_edges",
        note="自指 → 不产生边。",
        source="代码 _is_self_referential_fact",
    ),
    # ---- 不该丢的(防过度过滤) ----
    TaskCase(
        key="elig_keep_mother_with_name",
        dimension="eligibility",
        turns=(
            _u("我妈妈叫什么"),
            _a("抱歉，我不认识她。"),
            _u("她叫王秀英。"),
            _a("我记住了，她叫王秀英。"),
        ),
        expected="has_edges",
        note="✅ 用户真实场景 —— 前面问、后面补充名字,关系**最终确立**,必须建边。"
        "这是 task 级才看得出来的(单句'她叫王秀英'没有'我妈妈'这个上下文)。",
        source="prompt 规则1 + 3",
    ),
    TaskCase(
        key="elig_keep_colleague_named",
        dimension="eligibility",
        turns=(
            _u("我同事张伟帮我review了方案"),
            _a("张伟是吧，我记下了。"),
            _u("他人挺好的。"),
        ),
        expected="has_edges",
        note="具名同事 → 必须建边。",
        source="prompt 规则1",
    ),
    TaskCase(
        key="elig_keep_son",
        dimension="eligibility",
        turns=(
            _u("张伟是我儿子"),
            _a("好的，明白了。"),
            _u("嗯。"),
        ),
        expected="has_edges",
        note="儿子 → IS_CHILD_OF,必须建边。",
        source="prompt 规则13",
    ),
]


# ---------------------------------------------------------------------------
# 维度② 归属 —— 边挂对人对不对
# ---------------------------------------------------------------------------

_ATTRIBUTION_CASES: list[TaskCase] = [
    TaskCase(
        key="attr_mother_direction",
        dimension="attribution",
        turns=(
            _u("我妈妈叫王秀英"),
            _a("好的，记住了。"),
            _u("嗯。"),
        ),
        expected="edge_from_other_to_speaker",
        note="⚠️ 亲属方向固定:'对方 --谓词--> 我'。",
        source="prompt 规则13",
        other="王秀英",
    ),
    TaskCase(
        key="attr_son_direction",
        dimension="attribution",
        turns=(
            _u("张伟是我儿子"),
            _a("好的。"),
            _u("嗯。"),
        ),
        expected="edge_from_other_to_speaker",
        note="⚠️ '张伟是我儿子' → 张伟 --IS_CHILD_OF--> 我。"
        "**不是** 我 --IS_MOTHER_OF--> 张伟(那读作'我是张伟的母亲')。",
        source="prompt 规则13(显式举例)",
        other="张伟",
    ),
    TaskCase(
        key="attr_father_direction",
        dimension="attribution",
        turns=(
            _u("李雷是我爸爸"),
            _a("好的。"),
            _u("嗯。"),
        ),
        expected="edge_from_other_to_speaker",
        note="父亲方向。",
        source="prompt 规则13",
        other="李雷",
    ),
    TaskCase(
        key="attr_colleague_direction",
        dimension="attribution",
        turns=(
            _u("我同事张伟是后端工程师"),
            _a("记住了。"),
            _u("嗯。"),
        ),
        expected="edge_from_other_to_speaker",
        note="非亲属关系方向(系统会归一,但仍应指向说话人)。",
        source="prompt 规则1 + 14",
        other="张伟",
    ),
]


# ---------------------------------------------------------------------------
# 维度③ 状态 —— 关系变化能不能表达
# ---------------------------------------------------------------------------
#
# ⭐ 这一维度是 task 级最有价值的地方:
# 单句"我们不是朋友了" LLM 不知道该不该抽;
# task 级前面有"我们是朋友",LLM 知道这是**变更**。
#
# 期望值依据:
#   contradiction.py 的矛盾 prompt → "新关系取代旧关系" = contradicts
#   关键:抽出的 fact 必须**保留否定信息**,否则矛盾消解会判 merged(不是 contradicts)

_STATE_CASES: list[TaskCase] = [
    TaskCase(
        key="state_negation_broke_up",
        dimension="state",
        turns=(
            _u("我跟张伟是朋友，我们认识十年了"),
            _a("好的，记下了你们是朋友。"),
            _u("现在不是了，我们掰了。"),
            _a("明白，已经更新你们的关系。"),
        ),
        expected="has_edge_with_negation",
        note="⭐ 核心用例 —— 关系终止。抽出的 fact 必须**保留否定**,"
        "否则矛盾消解会判 merged 而不是 contradicts,旧边永远不失效。",
        source="contradiction.py 矛盾 prompt + prompt 规则1",
        other="张伟",
    ),
    TaskCase(
        key="state_negation_no_longer_friend",
        dimension="state",
        turns=(
            _u("张女士是我朋友，认识十年了"),
            _a("记住了。"),
            _u("她不再是我朋友了。"),
            _a("好的，已经更新。"),
        ),
        expected="has_edge_with_negation",
        note="否定句变体:'不再是'。",
        source="contradiction.py",
        other="张女士",
    ),
    TaskCase(
        key="state_relation_evolved",
        dimension="state",
        turns=(
            _u("张伟是我的同事"),
            _a("好的。"),
            _u("他最近是我老板了。"),
            _a("明白，已经更新。"),
        ),
        expected="has_edges",
        note="⚠️ **不是**否定 —— 是关系演进(同事→老板)。"
        "两条边应该**共存**,不���该把旧边判成矛盾。",
        source="contradiction.py: '不矛盾(关系演进)'",
        other="张伟",
    ),
    TaskCase(
        key="state_divorce",
        dimension="state",
        turns=(
            _u("我和我老婆离婚了"),
            _a("很遗憾听到这个消息。"),
            _u("嗯。"),
        ),
        expected="has_edges",
        note="家庭关系终止 —— 应抽出边(让旧边能失效)。",
        source="prompt 规则1",
    ),
    TaskCase(
        key="state_moved_away",
        dimension="state",
        turns=(
            _u("我搬到上海了"),
            _a("好的，已经记下。"),
            _u("嗯。"),
        ),
        expected="has_edges",
        note="'搬走' = 旧状态终止(时态层 invalidates=True)。",
        source="temporal 规则10",
    ),
]


# ---------------------------------------------------------------------------
# 维度④ 时态 —— TemporalExtractor
# ---------------------------------------------------------------------------
#
# ⚠️ 时态抽取是**逐 fact** 的(不是 task 级)——
# 见 TemporalExtractor.extract(text, ...) 的调用点。
# 所以这一维度仍用单句输入,但**保留 task 级的对话上下文**作为参考。
#
# 期望值依据(temporal.py _TIME_EXTRACT_PROMPT):
#   规则 2 → 相对时间 → point/range
#   规则 3 → 绝对时间直接用原值
#   规则 4 → 区间
#   规则 5 → 周期性 → recurring
#   规则 6 → 普适事实 → permanent
#   规则 7 → 事件 vs 状态
#   规则 10 → 否定/修正 → invalidates=true

_TEMPORAL_CASES: list[TaskCase] = [
    # ---- recurring:周序/频次锚定 ----
    TaskCase(
        key="temporal_recurring_weekly",
        dimension="temporal",
        turns=(_u("我每周三晚上都去健身房，已经坚持两年了"),),
        expected="recurring",
        note="周序周期 + 时长状语。",
        source="规则5",
    ),
    TaskCase(
        key="temporal_recurring_every_week",
        dimension="temporal",
        turns=(_u("我每周都给孩子讲故事"),),
        expected="recurring",
        note="'每周'无具体星期。",
        source="规则5",
    ),
    TaskCase(
        key="temporal_recurring_daily",
        dimension="temporal",
        turns=(_u("我每天早上都会喝一杯咖啡"),),
        expected="recurring",
        note="高频周期。",
        source="规则5",
    ),
    TaskCase(
        key="temporal_recurring_workday",
        dimension="temporal",
        turns=(_u("我工作日每天早八点到公司"),),
        expected="recurring",
        note="'工作日每天'。",
        source="规则5",
    ),
    TaskCase(
        key="temporal_recurring_monthly",
        dimension="temporal",
        turns=(_u("我每月十号交房租"),),
        expected="recurring",
        note="月度周期。",
        source="规则5",
    ),
    TaskCase(
        key="temporal_recurring_every_other_day",
        dimension="temporal",
        turns=(_u("我每三天去一次邮局寄东西"),),
        expected="recurring",
        note="非周/非月周期。",
        source="规则5",
    ),
    # ---- recurring:日历锚定(对照组) ----
    TaskCase(
        key="temporal_recurring_birthday",
        dimension="temporal",
        turns=(_u("1月29号是我生日"),),
        expected="recurring",
        note="日历锚定周期。",
        source="规则5",
    ),
    TaskCase(
        key="temporal_recurring_yearly_checkup",
        dimension="temporal",
        turns=(_u("每年3月我都去体检"),),
        expected="recurring",
        note="年度周期。",
        source="规则5",
    ),
    # ---- point ----
    TaskCase(
        key="temporal_point_tomorrow",
        dimension="temporal",
        turns=(_u("我明天去上海出差"),),
        expected="point",
        note="未来精确点。",
        source="规则2",
    ),
    TaskCase(
        key="temporal_point_today",
        dimension="temporal",
        turns=(_u("我今天去了菜市场"),),
        expected="point",
        note="当天事件。",
        source="规则2 + 规则7",
    ),
    TaskCase(
        key="temporal_point_absolute",
        dimension="temporal",
        turns=(_u("2026年1月1号是我领证了"),),
        expected="point",
        note="绝对时间。",
        source="规则3",
    ),
    # ---- range ----
    TaskCase(
        key="temporal_range_last_month",
        dimension="temporal",
        turns=(_u("我上个月我在杭州出差，住了五天"),),
        expected="range",
        note="⚠️ 若误判 permanent,管家会说'您还在杭州'。",
        source="规则4 + 规则2",
    ),
    TaskCase(
        key="temporal_range_next_week",
        dimension="temporal",
        turns=(_u("下周我想吃龙虾"),),
        expected="range",
        note="未来区间。",
        source="规则4",
    ),
    # ---- permanent ----
    TaskCase(
        key="temporal_permanent_colleague",
        dimension="temporal",
        turns=(_u("张伟是我的同事"),),
        expected="permanent",
        note="持续状态。",
        source="规则6",
    ),
    TaskCase(
        key="temporal_permanent_preference",
        dimension="temporal",
        turns=(_u("我讨厌香菜"),),
        expected="permanent",
        note="持续偏好。",
        source="规则6",
    ),
    TaskCase(
        key="temporal_permanent_residence",
        dimension="temporal",
        turns=(_u("我住上海"),),
        expected="permanent",
        note="状态 vs 事件。",
        source="规则6 + 规则7",
    ),
    # ---- invalidates ----
    TaskCase(
        key="temporal_invalidates_friend",
        dimension="temporal",
        turns=(_u("张女士不再是我朋友了，我们掰了"),),
        expected="invalidates=True",
        note="否定/修正。",
        source="规则10",
    ),
    TaskCase(
        key="temporal_invalidates_quit",
        dimension="temporal",
        turns=(_u("我已经不在这家公司工作了"),),
        expected="invalidates=True",
        note="离职 = 旧状态终止。",
        source="规则10",
    ),
    TaskCase(
        key="temporal_invalidates_moved",
        dimension="temporal",
        turns=(_u("我搬到上海了"),),
        expected="invalidates=True",
        note="搬走 = 旧状态终止。",
        source="规则10",
    ),
    TaskCase(
        key="temporal_invalidates_negative",
        dimension="temporal",
        turns=(_u("我今天去上海"),),
        expected="invalidates=False",
        note="普通事件不应标 invalidates(反向验证,防过度触发)。",
        source="规则10(判据)",
    ),
]


# ---------------------------------------------------------------------------
# 维度⑤ 属性 —— 属性能不能进图、挂对人
# ---------------------------------------------------------------------------
#
# 🆕 2026-12-07。属性是**节点自己**的性质(年龄/住址/职业),
# 不是边。边的两端都必须是 Person,而"55岁"的 55 不是人。
#
# 期望值依据:
#   prompt 规则 17 → 属性用 attributes 字段,key 用英文小写
#   prompt 规则 17 → 不要把属性做成边
#   代码 _validate_attributes → owner 必须在人物列表里
#   代码 _validate_attributes → 问句里的属性要丢
#   代码 _normalize_attribute_key → key 归一化

_ATTRIBUTE_CASES: list[TaskCase] = [
    # ---- 该抽的 ----
    TaskCase(
        key="attr_dim_own_age",
        dimension="attribute",
        turns=(
            _u("我今年55岁了"),
            _a("好的，记住了。"),
            _u("嗯。"),
        ),
        expected="attr_owner=me,key=age",
        note="说话人自己的年龄 → 属性挂在**我**的节点上。",
        source="prompt 规则17",
    ),
    TaskCase(
        key="attr_dim_city",
        dimension="attribute",
        turns=(
            _u("我住在上海"),
            _a("好的。"),
            _u("嗯。"),
        ),
        expected="attr_owner=me,key=city",
        note="住址 → 属性(city),不是边。",
        source="prompt 规则17",
    ),
    TaskCase(
        key="attr_dim_other_person_age",
        dimension="attribute",
        turns=(
            _u("我同事张伟今年45岁"),
            _a("好的。"),
            _u("嗯。"),
        ),
        expected="attr_owner=张伟,key=age",
        note="⭐ 关键 —— 属性**归属**要对:张伟的年龄不能挂到「我」身上。"
        "这同时要求「张伟是我的同事」抽成**边**。",
        source="prompt 规则17(owner 字段)",
        other="张伟",
    ),
    TaskCase(
        key="attr_dim_job",
        dimension="attribute",
        turns=(
            _u("我是一名儿科医生"),
            _a("好的。"),
            _u("嗯。"),
        ),
        expected="attr_owner=me,key=job",
        note="职业 → 属性(job)。",
        source="prompt 规则17",
    ),
    TaskCase(
        key="attr_dim_hobby",
        dimension="attribute",
        turns=(
            _u("我很喜欢钓鱼"),
            _a("好的。"),
            _u("嗯。"),
        ),
        expected="attr_owner=me,key=hobby",
        note="爱好 → 属性(hobby)。",
        source="prompt 规则17",
    ),
    # ---- 不该抽的 ----
    TaskCase(
        key="attr_dim_not_from_question",
        dimension="attribute",
        turns=(
            _u("我今年多大了"),
            _a("您今年55岁。"),
            _u("嗯。"),
        ),
        expected="no_attributes",
        note="⚠️ 问句里的属性要丢 —— 用户问「我今年多大」不代表他 55 岁。"
        "**管家答的**55岁也不能算(那是助手的推断,不是用户说的)。",
        source="代码 _validate_attributes(问句检测)",
    ),
    TaskCase(
        key="attr_dim_relation_not_attribute",
        dimension="attribute",
        turns=(
            _u("我同事张伟人挺好的"),
            _a("好的。"),
            _u("嗯。"),
        ),
        expected="no_attributes",
        note="⚠️ 关系**不能**推导出属性 —— 「同事」推不出张伟的公司/职位。",
        source="prompt 规则17(不要从边推导属性)",
        other="张伟",
    ),
    TaskCase(
        key="attr_dim_not_derived",
        dimension="attribute",
        turns=(
            _u("张伟是我儿子"),
            _a("好的。"),
            _u("嗯。"),
        ),
        expected="no_attributes",
        note="⚠️ 亲属关系**不能**推导出年龄/职业。",
        source="prompt 规则17(不要从边推导属性)",
        other="张伟",
    ),
]


_ALL_CASES: list[TaskCase] = [
    *_ELIGIBILITY_CASES,
    *_ATTRIBUTION_CASES,
    *_STATE_CASES,
    *_TEMPORAL_CASES,
    *_ATTRIBUTE_CASES,
]


# ---------------------------------------------------------------------------
# 执行
# ---------------------------------------------------------------------------

#: 否定标记 —— fact 里出现这些词,才算"保留了否定信息"
_NEGATION_MARKERS = (
    "不再", "不是", "没了", "掰了", "分手", "离婚", "已经不是",
    "绝交", "不认识", "不做了", "离开", "不联系", "没有",
)


class ProbeRunner:
    """task 级稳定性探针执行器。"""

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

    async def run_temporal(self, case: TaskCase) -> str:
        """跑一条时态用例,返回规范化输出。"""
        from smartbutler.emotion.memory.temporal import TemporalExtractor

        ex = TemporalExtractor(self._llm)
        text = case.turns[0][1]
        info = await ex.extract(text, speaker=_SPEAKER, reference_time=self._ref_time)
        if case.expected.startswith("invalidates="):
            want = case.expected.split("=", 1)[1] == "True"
            return f"invalidates={info.invalidates}"
        return info.kind

    async def run_graph(self, case: TaskCase) -> str:
        """跑一条图抽取用例,返回规范化输出。

        ⚠️ **完全复刻** ``GraphExtractHook._collect_input`` 的行为:
        user 轮进 ``facts`` 骨架,assistant 轮进 ``messages`` 上下文。
        """
        from smartbutler.emotion.memory.graph.extractor import GraphExtractor

        ex = GraphExtractor(llm=self._llm)
        facts: list[tuple[str, str]] = []
        lines: list[str] = []
        for speaker, text in case.turns:
            if speaker == "assistant":
                lines.append(f"[assistant] {text}")
            else:
                facts.append((speaker, text))
                lines.append(f"[user] {text}")

        result = await ex.extract(
            facts=facts,
            messages="\n".join(lines),
            speaker=_SPEAKER,
        )
        actual = [(e.source, e.relation_type, e.target, e.fact) for e in result.edges]

        if case.expected == "no_edges":
            return "no_edges" if not result.edges else f"has_edges({len(result.edges)})"
        if case.expected == "has_edges":
            return "has_edges" if result.edges else "no_edges"
        if case.expected == "has_edge_with_negation":
            # 期望:有边,且 **fact 里保留了否定信息**
            neg = [a for a in actual if any(m in (a[3] or "") for m in _NEGATION_MARKERS)]
            if not actual:
                return "no_edges"
            if neg:
                return "has_edge_with_negation"
            return f"lost_negation({[a[3] for a in actual]})"
        if case.expected in (
            "edge_to_speaker",
            "edge_from_other_to_speaker",
            "edge_from_speaker_to_other",
        ):
            return self._check_direction(case, actual)
        if case.expected == "no_attributes":
            if not result.attributes:
                return "no_attributes"
            flat = [
                f"{owner}.{key}={a.value}"
                for owner, attrs in result.attributes.items()
                for key, a in attrs.items()
            ]
            return f"has_attributes({flat})"
        if case.expected.startswith("attr_owner="):
            return self._check_attribute(case, result)
        return f"unknown({actual})"

    @staticmethod
    def _check_attribute(case: TaskCase, result: Any) -> str:
        """检查属性抽取是否符合期望。

        期望格式:``attr_owner=<节点名>,key=<属性键>``

        ⚠️ extractor 已把第一人称"我"**替换成 speaker 的 user_id**
        (和边端点同一套逻辑),所以说话人那一侧的 owner 是 ``u_main``。

        Args:
            case: 用例。
            result: 抽取结果。

        Returns:
            规范化结果字符串。
        """
        want_owner, want_key = case.expected.removeprefix("attr_owner=").split(",", 1)
        want_key = want_key.removeprefix("key=")
        # 期望里写"我"/"me" → 实际会是 speaker 的 user_id
        # (extractor._replace_first_person 把"我"换成 speaker)
        owner_aliases = {want_owner}
        if want_owner in ("我", "me", "本人", "我自己"):
            owner_aliases.add(_SPEAKER)

        for owner, attrs in result.attributes.items():
            if owner not in owner_aliases:
                continue
            if want_key in attrs:
                # ⚠️ 返回**期望里写的** owner 名(而不是实际的 u_main)——
                # 这样规范串能和 expected 直接比对。
                return f"attr_owner={want_owner},key={want_key}"
        flat = [
            f"{owner}.{key}={a.value}"
            for owner, attrs in result.attributes.items()
            for key, a in attrs.items()
        ]
        return f"attr_mismatch({flat})"

    @staticmethod
    def _check_direction(
        case: TaskCase, actual: list[tuple[str, str, str, str]]
    ) -> str:
        """检查边的方向是否符合期望。

        ⚠️ extractor 返回的是 ``GraphEdgeCandidate`` —— source/target 是
        **人名**,不是 node_id(node_id 要到 writer 里由 resolver 映射)。

        ⚠️ extractor 已把第一人称"我"**替换成 speaker 的 user_id**
        (防止建出 ``person:name:hash("我")`` 这种垃圾节点),
        所以说话人那一端是 ``u_main`` 而不是 ``我"。

        Args:
            case: 用例。
            actual: 实际抽到的 (source, relation_type, target, fact) 列表。

        Returns:
            规范化结果字符串。
        """
        speaker_names = (_SPEAKER, "我", "本人")
        other = case.other or None
        for src, _rel, tgt, _fact in actual:
            if other and src == other and tgt in speaker_names:
                got = "edge_from_other_to_speaker"
            elif other and tgt == other and src in speaker_names:
                got = "edge_from_speaker_to_other"
            elif other is None and (
                src in speaker_names or tgt in speaker_names
            ):
                got = "edge_to_speaker"
            else:
                continue
            if case.expected == "edge_to_speaker":
                return got
            if got == case.expected:
                return got
        return f"no_edge({[(a[0], a[2]) for a in actual]})"

    async def run_all(self, cases: list[TaskCase]) -> list[dict[str, Any]]:
        """跑一组用例,返回逐条结果。"""
        rows: list[dict[str, Any]] = []
        for case in cases:
            runner = (
                self.run_temporal if case.dimension == "temporal" else self.run_graph
            )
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
                    "title": case.title,
                    "turns": len(case.turns),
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
        "eligibility": "维度① 资格 —— 该不该进图",
        "attribution": "维度② 归属 —— 边挂对人对不对",
        "state": "维度③ 状态 —— 关系变化能不能表达",
        "temporal": "维度④ 时态 —— 时间语义准不准",
        "attribute": "维度⑤ 属性 —— 属性能不能进图、挂对人",
    }
    unstable = 0
    for dim in ("eligibility", "attribution", "state", "temporal", "attribute"):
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
            print(f"     对话    : {r['title']}  ({r['turns']} 轮)")
            print(f"     期望    : {r['expected']}")
            if r.get("source"):
                print(f"     依据    : {r['source']}")
            if r.get("note"):
                print(f"     说明    : {r['note']}")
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
        print("\n  ⚠️ 从未正确的用例 —— LLM 在这些 task 上**系统性**错了,")
        print("     不是采样运气问题,必须靠代码兜底。")
    # 按维度汇总
    print()
    for dim in ("eligibility", "attribution", "state", "temporal", "attribute"):
        dim_rows = [r for r in rows if r["dimension"] == dim]
        if not dim_rows:
            continue
        ok = sum(1 for r in dim_rows if r["stability"] >= 1.0)
        bad = sum(1 for r in dim_rows if r["stability"] == 0.0)
        print(
            f"  {dim:<14} 稳定 {ok}/{len(dim_rows)}   从未正确 {bad}/{len(dim_rows)}"
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


async def _amain(args: argparse.Namespace) -> int:
    """CLI 主体。"""
    settings = load_llm_settings()
    llm = create_llm(settings)
    runner = ProbeRunner(llm, runs=args.runs, ref_time=_parse_ref(args.ref_time))

    if args.dimension == "all":
        cases = list(_ALL_CASES)
    else:
        cases = [c for c in _ALL_CASES if c.dimension == args.dimension]

    print(f"\n▶ LLM 稳定性探针(task 级)  backend={settings.backend} provider={settings.provider}")
    print(f"  采样次数: {args.runs}   参考时间: {runner._ref_time.isoformat()}")
    print(f"  用例数  : {len(cases)}")

    rows = await runner.run_all(cases)
    unstable = _print_report(rows, args.runs)
    _summary(rows, args.runs)

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)
        print(f"\n  原始数据已写入 {args.json}")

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
    ap = argparse.ArgumentParser(description="LLM 稳定性探针(task 级)")
    ap.add_argument(
        "--dimension",
        default="all",
        choices=["all", "eligibility", "attribution", "state", "temporal", "attribute"],
        help="只测某个维度",
    )
    ap.add_argument("--runs", type=int, default=5, help="每条用例的采样次数")
    ap.add_argument("--ref-time", default="", help="参考时间(ISO)")
    ap.add_argument("--json", default="", help="把原始数据写到该 JSON 文件")
    args = ap.parse_args()

    return asyncio.run(_amain(args))


if __name__ == "__main__":
    sys.exit(main())
