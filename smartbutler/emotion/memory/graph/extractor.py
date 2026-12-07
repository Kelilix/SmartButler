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
# 疑问句 guard —— 防止"问出来的人"被当成"提到的人"
# ---------------------------------------------------------------------------

#: 中文疑问标记 —— 出现在 fact 里说明这句话是**问**,不是**陈述**
_QUESTION_MARKERS = (
    "吗", "呢", "?", "？",
)

#: 🆕 2026-12-07 —— **问值**句式。
#:
#: 这些是"**用户自己知道答案**"的提问:
#:   "我今年多大" "我几岁" "我住哪" "我叫什么" "我的生日是哪天"
#:
#: ⚠️ 为什么不能靠通用疑问词判("什么/哪个/哪")?
#: 因为"我妈妈叫什么名字"里也有"什么" —— 但那里的"妈妈"是**该抽的**
#: (用户在**问名字**,关系本身是确定的)。
#:
#: 而"我今年多大"里,除了"我"和"年龄"之外**没有任何确定信息** ——
#: 抽出来的 age 是**猜的**(或者是从助手的回答里抄的)。
#:
#: 判据:句尾是"值疑问词"("多大/几岁/哪里/哪个/叫什么/哪年/多少岁"…)
#: 且句子里**没有别的主语** → 纯问值 → 丢。
#:
#: ⚠️ 保守起见只判**句尾**的这些词,不做泛化的疑问词扫描 ——
#: 宁可漏掉一些,也不能把"张伟多大"这种(张伟是确定的人)误杀。
_VALUE_QUESTION_SUFFIXES = (
    "多大", "多大岁", "几岁", "哪里", "哪儿", "叫什么", "叫什么名字",
    "哪年", "什么时候", "多少岁", "多高", "多重", "多长", "几斤",
    "在哪", "是谁", "哪的人", "住哪", "在哪住", "叫什么名",
)


def _is_value_question(text: str) -> bool:
    """判断是不是"**问值**"句(用户自己知道答案的提问)。

    ## 实测(2026-12-07 属性维度探针)

        对话:
            user: 我今年多大了
            assistant: 您今年55岁。

        LLM 有 2/5 的概率抽出属性 ``age=55`` —— 而且有一次
        **直接抄了助手的回答**("您今年55岁。")。

        危害:管家说"您今年55岁"是**幻觉** —— 用户从没说过自己的年龄。
        如果这属性进了图,以后每次问"我多大了"管家都会自信地答 55。

    ## 为什么不靠通用疑问词

        "我妈妈叫什么名字" 也含"什么",但那里的"妈妈"**该抽**
        (用户在问名字,关系是确定的)。
        "我今年多大" 里除了"我"和"年龄"**没有任何确定信息**。

    ## 判据

        句尾是"值疑问词"(多大/几岁/哪里/…)→ 是问值 → 丢弃。

    ⚠️ **只在句尾判** —— 句中的"哪里"("他去哪里了"是陈述)
    不算。
    ⚠️ **不判"是谁"** —— "张伟是谁"里的张伟是确定的人,该抽。
    实际上"是谁"结尾的句子前面必有主语,所以这里只对
    "句尾 + 无其他主语"的场景生效(见调用方)。

    Args:
        text: 待判定的句子。

    Returns:
        True = 这是个问值句。
    """
    if not text:
        return False
    t = text.strip().rstrip("。.!！;；?？")
    if not t:
        return False
    for suffix in _VALUE_QUESTION_SUFFIXES:
        if t.endswith(suffix):
            return True
    return False


def _is_question_fact(fact: str) -> bool:
    """判断 fact 是不是从**疑问句**里抽出来的。

    ## 实测踩到的真实缺陷(2026-12-05 黄金用例 person_identification)

        用户问:"我认识的人里有个叫陈磊的吗"
        LLM 抽出:节点"陈磊" + 边 ``陈磊 --KNOWS--> 我``,
                  fact="陈磊是我认识的人"

    → 图里多了一个**用户从没提过**的人。这比"答不上来"糟糕得多 ——
    抗幻觉的第一道防线是**别入库**。

    ## 判据

    fact 句尾是疑问标记("吗/呢/?"/"？")→ 是问句 → 丢弃。

    ⚠️ **只在句尾判**。"吗"出现在句中("我听说他今天来吗"里的"吗")
    不一定是问句 —— 但那样少见,宁可多丢一条,也不能让编造的人进图。

    ⚠️ **不判"谁/什么/怎么"这类疑问词** —— "我妈妈叫什么名字"里
    有"什么",但那是用户在**提问自己已经知道答案**的事(问名字),
    里面的"妈妈"是该抽的。

    Args:
        fact: 事实句。

    Returns:
        True = 这条 fact 来自疑问句,应该丢弃。
    """
    if not fact:
        return False
    text = fact.strip().rstrip("。.!！;；")
    if not text:
        return False
    last = text[-1]
    if last in ("?", "？"):
        return True
    # "吗" / "呢" —— 前面不能再有标点(否则是句中而非句尾)
    for marker in ("吗", "呢"):
        if text.endswith(marker):
            return True
    # 🆕 2026-12-07 "问值"句("我今年多大")→ 也是问句
    if _is_value_question(text):
        return True
    return False


# ---------------------------------------------------------------------------
# 否定/终止 guard —— 防止 fact 丢掉否定导致旧边永远不失效
# ---------------------------------------------------------------------------
#
# 🆕 2026-12-07 task 级探针实测:
#
# 对话(同一个 task 内):
#     第1轮:我跟张伟是朋友,我们认识十年了
#     第2轮:现在不是了,我们掰了
#
# LLM 抽出的 fact **丢了否定**,引用了第一句:
#     fact="我跟张伟是朋友,我们认识十年了"   ← 没有"不是了"
#     fact="我跟张伟认识十年了"               ← 没有"不是了"
#
# 端到端实测(ContradictionResolver):
#     fact 丢否定 → merged      → 旧边**仍活跃** ❌
#     fact 丢否定 → new         → 旧边**仍活跃** ❌
#     fact 保留   → contradicts → 旧边正确失效 ✅
#
# ⚠️ **矛盾消解器本身 100% 正确** —— 问题完全在**抽取层**:
# 消解器看到的只是"同一关系的不同表述",于是判 merged。
#
# 所以必须在抽取层拦住:**fact 的极性必须和原始输入一致**。

#: 中文否定/关系终止标记 —— 出现即表示"这条关系**不再成立**"
_NEGATION_MARKERS = (
    # 否定副词/动词
    "不再", "不是", "没有", "已不", "算不上", "算不得", "谈不上",
    "并没有", "从没", "没在",
    # 关系终止
    "掰了", "绝交", "分手", "离婚", "断了", "断交", "闹翻", "翻脸",
    "散伙", "分开", "离职", "辞职", "退出了", "不做了", "不联系",
    "不来往", "不往来", "没来往",
    # 关系降级
    "疏远", "冷淡了", "不熟", "不认识了",
)


def _normalize_attribute_key(key: str) -> str:
    """归一化属性键。

    - 转小写
    - 空格/连字符 → 下划线
    - 只保留字母数字下划线
    - 去掉首尾下划线

    空 key(归一化后)返回 ``""`` —— 调用方据此丢弃。

    Args:
        key: 原始 key。

    Returns:
        归一化后的 key。
    """
    if not key:
        return ""
    k = key.strip().lower()
    k = re.sub(r"[\s\-]+", "_", k)
    k = re.sub(r"[^a-z0-9_一-鿿]", "", k)
    return k.strip("_")


#: 🆕 2026-12-07 属性键**白名单**。
#:
#: ⚠️ 为什么不用开放词表?
#:
#: 实测:用户说"我同事张伟**人挺好的**" → LLM 抽出
#: ``personality=人挺好的``。
#:
#: 这类**主观评价**不该是属性:
#: - "人挺好的"是**评价**,不是**事实** —— 今天说挺好的,明天可能说
#:   "这人挺烦的",属性会反复翻转
#: - 它和"关系"重叠 —— "他人挺好的"其实就是"我跟他关系不错"
#:
#: 白名单的好处:
#: 1. **属性集合稳定** → 召回时能精确匹配,不会出现"这个人的属性是啥"
#:    拼出乱七八糟的 key
#: 2. **主观评价有地方去** → 归到边的 fact 里(关系边的自然语言证据)
#: 3. 新增属性类型要**显式**加进白名单 —— 避免 LLM 自由发挥
#:
#: key → 中文名(用于渲染)
ATTRIBUTE_KEY_LABELS: dict[str, str] = {
    "age": "年龄",
    "birthday": "生日",
    "birth_year": "出生年份",
    "gender": "性别",
    "height": "身高",
    "city": "所在城市",
    "address": "住址",
    "hometown": "家乡",
    "job": "职业",
    "company": "公司",
    "title": "职位",
    "education": "学历",
    "school": "毕业院校",
    "phone": "电话",
    "email": "邮箱",
    "hobby": "爱好",
    "dietary": "忌口",
    "allergy": "过敏",
    "health": "健康状况",
    "pet": "宠物",
    "vehicle": "车辆",
    "religion": "宗教",
    "nationality": "国籍",
}


def _is_allowed_attribute_key(key: str) -> bool:
    """判断属性键是否在白名单里。

    Args:
        key: 归一化后的 key。

    Returns:
        True = 允许。
    """
    return key in ATTRIBUTE_KEY_LABELS


def _has_negation(text: str) -> bool:
    """判断文本里有没有否定/关系终止标记。"""
    if not text:
        return False
    return any(m in text for m in _NEGATION_MARKERS)


def _polarity_conflict(fact: str, sources: list[str], fact_ref: str) -> bool:
    """判断 fact 的极性是否和原始输入**冲突**(fact 丢了否定)。

    ## 实测(2026-12-07 task 级探针)

        对话:
            第1轮:我跟张伟是朋友,我们认识十年了
            第2轮:现在不是了,我们掰了

        LLM 抽出的 fact:"我跟张伟是朋友,我们认识十年了"
        → 原始输入**有**否定("不是了"/"掰了"),fact **没有** → 冲突 → 丢

    ## 为什么不能只靠 prompt

    LLM 面对多轮对话时,倾向于"总结"成一条**不带否定**的关系陈述 ——
    因为"朋友"这个关系比"不是朋友"更像一个可存储的事实。
    prompt 里写"必须保留否定"只能提高概率,不能保证。

    ⚠️ **不能只看"原始输入有没有否定"** —— 那样会把
    "第1轮说我跟张伟是朋友,第2轮说我们掰了"里
    **第1轮那条边**也误杀(它本身是对的,只是过时)。

    所以判据是**逐行比对**:
    1. 用 ``fact_ref`` 定位到**这一条边依据的原始输入行**
    2. 该行有否定 → fact 也必须有否定 → 否则冲突
    3. 该行没否定 → 不管

    ## 局限(诚实说明)

    - ``fact_ref`` 缺失/非法 → **无法比对** → 放行(不误杀)
    - LLM 把否定写在了**别的行**(fact_ref 指错) → 漏检
    - 原始输入的否定指的是**别的事**(如"我今天不加班,但我是张伟的同事")
      → 这里会误杀。⚠️ 实际对话里这种很少见,且宁可少一条边。

    Args:
        fact: LLM 写出的 fact。
        sources: 原始输入行列表(与 ``facts`` 同序)。
        fact_ref: LLM 标注的事实序号(1-based)。

    Returns:
        True = fact 丢了否定,极性错误,应该丢弃。
    """
    if not fact or not sources:
        return False
    if not fact_ref:
        return False
    try:
        idx = int(str(fact_ref).strip()) - 1
    except (TypeError, ValueError):
        return False
    if idx < 0 or idx >= len(sources):
        return False

    source_line = sources[idx]
    if not _has_negation(source_line):
        return False
    # 原始输入有否定,fact 也有否定 → 一致,放行
    if _has_negation(fact):
        return False

    logger.info(
        "graph_extractor.drop_polarity_conflict fact=%s src=%s",
        fact[:60], source_line[:60],
    )
    return True


def _fact_not_grounded_in_source(
    fact: str,
    value: str,
    sources: list[str],
    fact_ref: str,
) -> bool:
    """判断 fact 的内容是否**没有依据**在原始输入行里。

    ## 实测(2026-12-07 属性维度探针)

        对话:
            user: 我今年多大了
            assistant: 您今年55岁。

        LLM 有一次直接**抄了助手的回答**当 fact:
            owner="我", key="age", value="55",
            fact="您今年55岁。", fact_ref="1"

        → 危害:管家说"您今年55岁"是**幻觉** —— 用户从没说过自己的年龄。
        属性一旦进图,以后每次问"我多大了"管家都会自信地答 55。

    ## 判据

        fact_ref 指向的原始输入行里,**找不到 fact 的实质内容**
        (或找不到 value)→ fact 是编的/抄别处的 → 丢。

    ⚠️ **只对属性用**,不用在边上 ——
    边的 fact 是自然语言改写,措辞可以变;"我在张伟公司工作" 改成
    "我任职于张伟的公司" 是合法的。属性的 value 是**具体值**,
    必须能在原文里找到(数字/地名/职业名几乎不会变)。

    Args:
        fact: LLM 写出的 fact。
        value: 属性值。
        sources: 原始输入行列表(与 ``facts`` 同序)。
        fact_ref: LLM 标注的事实序号(1-based)。

    Returns:
        True = fact 在原始输入里找不到依据,应该丢弃。
    """
    if not fact or not sources:
        return False
    if not fact_ref:
        return False
    try:
        idx = int(str(fact_ref).strip()) - 1
    except (TypeError, ValueError):
        return False
    if idx < 0 or idx >= len(sources):
        return False

    source_line = sources[idx]
    if not source_line:
        return False

    # value 必须出现在原始输入行里 —— 这是最硬的判据
    # (属性值是具体值,不能凭空出现)
    if value and value not in source_line:
        logger.info(
            "graph_extractor.drop_attribute_value_ungrounded value=%s src=%s",
            value[:30], source_line[:50],
        )
        return True

    # fact 的**关键词**也应该在原始输入行里
    # (防止 fact 整句是抄的助手的回答)
    # ⚠️ 宽松判定:取 fact 里最长的那个连续中文/数字片段
    chunks = _extract_content_chunks(fact)
    if chunks:
        longest = max(chunks, key=len)
        if len(longest) >= 3 and longest not in source_line:
            logger.info(
                "graph_extractor.drop_attribute_fact_ungrounded fact=%s src=%s",
                fact[:40], source_line[:50],
            )
            return True
    return False


def _extract_content_chunks(text: str) -> list[str]:
    """从句子里提取"实义片段"(连续的中文/数字/字母)。

    用来做**宽松的 grounding 检查** —— 不要求字字相同,
    只要求关键片段在原文里出现过。

    Args:
        text: 待处理的句子。

    Returns:
        实义片段列表。
    """
    if not text:
        return []
    # 去掉标点,再按标点位置切
    cleaned = re.sub(r"[\s,，。！？!？、；;：:（）()【】\[\]“”\"'…—\-]+", " ", text)
    chunks: list[str] = []
    for part in cleaned.split():
        if len(part) >= 2:
            chunks.append(part)
    return chunks


def _is_question_source(fact: str, fact_ref: str, sources: list[str]) -> bool:
    """判断这条边是否来自**原始问句**。

    ## 🆕 2026-12-06 实测新缺陷(黄金用例 person_identification 又抓出来)

        用户问:"我认识的人里有个叫陈磊的吗"
        LLM 抽出的 fact 是:"陈磊是我认识的人"   ← **陈述句,句尾没有问号**

        所以 ``_is_question_fact(fact)`` 判不出来 → 陈磊进了图:

            节点:陈磊 (summary 为空)
            边:  陈磊 --KNOWS--> 我, fact="陈磊是我认识的人"

        ⚠️ **LLM 会把问句改写成陈述句** —— 这是它的自然倾向
        (它认为"fact 必须是自然语言完整句",于是把问句"翻译"成了陈述句)。

        所以只看 fact 是不够的,**必须回看原始输入**。

    ## 判据

    1. 用 ``fact_ref`` 找到对应的**原始输入行**
    2. 原始输入行本身是问句 → 这条边要丢

    Args:
        fact: LLM 写出的 fact(可能已被改写成陈述句)。
        fact_ref: LLM 标注的事实序号(1-based)。
        sources: 原始输入行列表(与 ``facts`` 同序)。

    Returns:
        True = 来自原始问句,应该丢弃。
    """
    if not fact_ref:
        return False
    try:
        idx = int(str(fact_ref).strip()) - 1
    except (TypeError, ValueError):
        return False
    if idx < 0 or idx >= len(sources):
        return False
    return _is_question_fact(sources[idx])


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
15. ⚠️ **疑问句不是事实** —— 只抽**陈述句**里的信息,不要抽问句。
    用户问"我认识的人里有个叫陈磊的吗"时,陈磊**没有被提到过**,
    不能建节点、不能建边。
    正确做法:这条输入**不产出任何节点和边**。
16. ⚠️ **fact 必须体现"最新状态",包括否定和终止**。
    对话里关系会变化,而 fact 是**这条边现在的样子** —— 不是历史。
    - 第1轮"我跟张伟是朋友" → 第2轮"现在不是了,我们掰了"
      → fact 必须写"我跟张伟不再是朋友了,我们掰了"
      ❌ 不要写"我跟张伟是朋友,我们认识十年了"(这是**过时**的状态)
    - "张女士不再是我朋友了" → fact 保留"不再"/"掰了"这类否定信息
    - "我已经不在这家公司工作了" → fact 写"我已经不在这家公司工作了"
    ⚠️ **丢了否定 = 这条边是错的** —— 代码会把它判成"极性冲突"丢弃。
    因为旧边必须靠这条 fact 才能失效:若 fact 只说"是朋友",
    消解器会以为只是换了个说法,旧的朋友边就**永远活跃**,
    管家会继续说"张伟是你朋友" —— 而用户明明说了掰了。
17. 🆕 **属性**用 ``attributes`` 字段输出 —— 那是**节点自己**的性质,
    **不是**边。属性有两个端点的东西才做成边。
    - 属性:年龄、身高、生日、住址、职业、爱好、忌口、性格
    - 边(两个人之间):亲属、同事、朋友、上下级
    输出格式::

        "attributes": [
          {"owner": "张伟", "key": "age", "value": "55",
           "fact": "张伟今年55岁", "fact_ref": "1"},
          {"owner": "我", "key": "city", "value": "上海",
           "fact": "我住在上海", "fact_ref": "1"}
        ]

    - ``owner`` 必须是 nodes 里**已存在**的名字(谁有这个属性)
    - ``key`` **必须**从下面这份白名单里选(不要自己造):
      age(年龄) / birthday(生日) / birth_year(出生年份) / gender(性别) /
      height(身高) / city(所在城市) / address(住址) / hometown(家乡) /
      job(职业) / company(公司) / title(职位) / education(学历) /
      school(毕业院校) / phone(电话) / email(邮箱) / hobby(爱好) /
      dietary(忌口) / allergy(过敏) / health(健康状况) / pet(宠物) /
      vehicle(车辆) / religion(宗教) / nationality(国籍)
    - 同一个属性用**同一个** key(别一会儿 age 一会儿 years_old)
    - ``value`` 是**值的原文**(不要自己换算/推算):"55" / "上海" / "医生"
    - 没有属性就输出 ``"attributes": []``
    ⚠️ **不要把属性做成边** —— "张伟55岁" 不是 ``张伟 HAS_AGE 55``
      (55 不是人,端点校验会整条丢掉)。年龄/住址这类一律进 attributes。
    ⚠️ **不要从边里推导属性** —— 用户说"张伟是我同事",不能推出
      "张伟的公司是什么"。只抽**用户明确说过**的属性。
    ⚠️ **不要抽主观评价** —— "他人挺好的""他很靠谱"是**评价**不是事实,
      不属于任何属性(它属于关系边的 fact 句)。白名单里没有的都不抽。
    ⚠️ **只从用户说的话里抽属性,不要从助手的回答里抽** ——
      用户问"我今年多大",助手答"您今年55岁",那 55 岁是**助手的推断**,
      不是用户说的。用户的属性只能来自用户**陈述**的内容。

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
  ],
  "attributes": [
    {{
      "owner": "张女士",
      "key": "age",
      "value": "45",
      "fact": "张女士今年45岁",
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
# 属性候选
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AttributeCandidate:
    """LLM 抽出的属性候选(还没绑定到 node_id)。

    Attributes:
        owner: 属性归属的**节点名**(LLM 用"我"表示说话人)。
        key: 属性键(英文小写,如 ``age``)。
        value: 属性值(字符串原文)。
        fact: 依据的原始语句。
        fact_ref: 依据的输入事实序号(1-based)。
    """

    owner: str
    key: str
    value: str
    fact: str = ""
    fact_ref: str = ""


# ---------------------------------------------------------------------------
# 结果模型
# ---------------------------------------------------------------------------


@dataclass
class ExtractionResult:
    """一次抽取的结果。"""

    nodes: list[str] = field(default_factory=list)
    edges: list[GraphEdgeCandidate] = field(default_factory=list)
    #: 🆕 2026-12-07 节点属性 —— ``{节点名: {key: 属性候选}}``
    attributes: dict[str, dict[str, "AttributeCandidate"]] = field(default_factory=dict)
    dropped_invalid_endpoint: int = 0
    dropped_unknown_predicate: int = 0
    dropped_non_person: int = 0
    dropped_invalid_attribute: int = 0

    @property
    def is_empty(self) -> bool:
        return not self.edges and not self.nodes and not self.attributes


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

        result = self._validate(
            parsed,
            speaker=speaker,
            sources=[text for _, text in facts],
        )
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
        # 🆕 属性同理 —— owner 也可能是"我"
        if result.attributes:
            result.attributes = {
                (speaker if owner in renamed else owner): attrs
                for owner, attrs in result.attributes.items()
            }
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
        sources: list[str] | None = None,
    ) -> ExtractionResult:
        """代码硬校验(LLM 提议 → 代码裁决)。

        Args:
            parsed: LLM 返回的 JSON。
            speaker: 说话人 user_id —— 用于识别"自指"fact
                (见 ``_is_self_referential_fact``)。
            sources: **原始输入行** —— 用于识别"来自问句"的边
                (见 ``_is_question_source``)。LLM 常把问句改写成
                陈述句,只看 fact 判不出来,必须回看原文。
        """
        result = ExtractionResult()
        source_list = list(sources or [])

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
            # 🆕 2026-12-06:fact_ref 指向**原始输入行** ——
            # 用来判断这条边是不是来自用户的问句(LLM 会把问句改写成陈述句)。
            fact_ref = str(item.get("fact_ref", "")).strip()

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
            elif _is_question_fact(fact):
                # 🆕 2026-12-05: 疑问句里抽出来的边要丢。
                #
                # 实测:用户问"我认识的人里有个叫陈磊的吗" →
                # LLM 抽出节点"陈磊" + 边"陈磊 --KNOWS--> 我" →
                # 图里多了一个**用户从没提过**的人。
                #
                # 抗幻觉的第一道防线是**别入库** —— 不是等召回时再挡。
                result.dropped_invalid_endpoint += 1
                logger.info(
                    "graph_extractor.drop_question_fact fact=%s src=%s tgt=%s",
                    fact[:60], source, target,
                )
                continue
            elif _is_question_source(fact, fact_ref, source_list):
                # 🆕 2026-12-06:LLM 把**问句改写成陈述句**,fact 判不出来。
                #
                # 实测:用户问"我认识的人里有个叫陈磊的吗" →
                # LLM 的 fact 写成"陈磊是我认识的人"(陈述句,句尾没问号)
                # → 上面那道 guard 漏掉 → 陈磊还是进了图。
                #
                # 所以要**回看原始输入行**(靠 fact_ref 定位)。
                result.dropped_invalid_endpoint += 1
                logger.info(
                    "graph_extractor.drop_question_source fact=%s ref=%s",
                    fact[:60], fact_ref,
                )
                continue
            elif _polarity_conflict(fact, source_list, fact_ref):
                # 🆕 2026-12-07:fact **丢了否定** → 极性错误。
                #
                # 实测:第1轮"我跟张伟是朋友",第2轮"现在不是了,我们掰了"
                # → LLM 的 fact 引用了第1轮("我跟张伟是朋友,我们认识十年了")
                # → 矛盾消解看到的是"同一关系的不同表述" → 判 merged
                # → **旧边永远活跃** → 用户明明说了掰了,管家还答"是朋友"。
                #
                # ⚠️ 矛盾消解器本身是对的,问题 100% 在这里。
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
                    fact_ref=fact_ref,
                )
            )

            if len(result.edges) >= self.max_edges:
                logger.warning(
                    "graph_extractor.truncated max_edges=%s", self.max_edges,
                )
                break

        # ---- 属性(🆕 2026-12-07) ----
        #
        # 属性是**节点自己**的性质,不是边。所以:
        # - owner 必须在本次抽出的人物列表里(同边的端点校验)
        # - key 归一化(小写、只允许字母数字下划线)
        # - value 非空
        # - 同一 owner+key 重复 → 保留**最后**一个(LLM 一般按对话顺序)
        self._validate_attributes(parsed, result, node_names, source_list)

        return result

    def _validate_attributes(
        self,
        parsed: dict[str, Any],
        result: ExtractionResult,
        node_names: set[str],
        source_list: list[str],
    ) -> None:
        """校验并收集属性。

        Args:
            parsed: LLM 返回的 JSON。
            result: 累积结果(就地写入 ``result.attributes``)。
            node_names: 本次抽出的人物名集合。
            source_list: 原始输入行(用于问句检测)。
        """
        raw_attrs = parsed.get("attributes")
        if not isinstance(raw_attrs, list):
            return

        for item in raw_attrs:
            if not isinstance(item, dict):
                continue
            owner = str(item.get("owner", "")).strip()
            key = str(item.get("key", "")).strip()
            value = str(item.get("value", "")).strip()
            fact = str(item.get("fact", "")).strip()
            fact_ref = str(item.get("fact_ref", "")).strip()

            # owner 必须在人物列表里(防编造)
            if not owner or owner not in node_names:
                result.dropped_invalid_attribute += 1
                logger.info(
                    "graph_extractor.drop_attribute_bad_owner owner=%s", owner[:40],
                )
                continue

            # key 归一化
            norm_key = _normalize_attribute_key(key)
            if not norm_key:
                result.dropped_invalid_attribute += 1
                continue

            # 🆕 白名单校验 —— 挡掉"主观评价"类伪属性
            # (实测:"我同事张伟人挺好的" → personality="人挺好的")
            if not _is_allowed_attribute_key(norm_key):
                result.dropped_invalid_attribute += 1
                logger.info(
                    "graph_extractor.drop_attribute_key_not_allowed key=%s owner=%s",
                    norm_key, owner[:30],
                )
                continue

            if not value:
                result.dropped_invalid_attribute += 1
                continue

            # ⚠️ 从问句里来的属性要丢 —— 和边一个道理。
            # 用户问"我今年多大"不代表他 30 岁。
            if _is_question_fact(fact) or _is_question_source(
                fact, fact_ref, source_list
            ):
                result.dropped_invalid_attribute += 1
                logger.info(
                    "graph_extractor.drop_attribute_from_question owner=%s key=%s",
                    owner[:30], norm_key,
                )
                continue

            # 🆕 2026-12-07:fact 必须**能在原始输入行里找到依据**。
            # 抓的是"LLM 抄了助手的回答"——
            #   user: 我今年多大了
            #   assistant: 您今年55岁。      ← LLM 把这句当 fact
            # → 管家会说"您今年55岁",但用户从没说过自己的年龄。
            if _fact_not_grounded_in_source(fact, value, source_list, fact_ref):
                result.dropped_invalid_attribute += 1
                continue

            bucket = result.attributes.setdefault(owner, {})
            bucket[norm_key] = AttributeCandidate(
                owner=owner,
                key=norm_key,
                value=value,
                fact=fact,
                fact_ref=fact_ref,
            )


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
