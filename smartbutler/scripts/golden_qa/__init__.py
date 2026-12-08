"""🆕 黄金问答集(Golden QA)—— 验收"管家回答得对不对"。

## 为什么是这个

前面的验证(切 task 对不对、图建得对不对)都是**中间过程指标**。
但管家的价值只有一个判据:**回答得对不对**。

所以验收放在最外层:

    说话 → (切 task → 抽 fact → 建图 → 召回 → 生成) → 回答
                                                  ↑
                                            只验这一环

中间任何一环怎么实现都不影响判定 —— 只要答案对,就算过。

## 三个正交维度

每个用例从三个维度打分,对应三类不同的问题:

| 维度 | 断言 | 失败说明什么 |
|------|------|-------------|
| **A. 该说的说了** | ``must`` 关键词命中 | 召回漏了 / 抽取漏了 |
| **B. 没说的没说** | ``must_not`` 关键词不出现 | 抽取抽错了 / 召回串了 |
| **C. 没被污染** | ``must_not`` 跨场景隔离词 | A 任务的信息串到 B 任务 |

C 最重要 —— **串味比答不上来伤害更大**。
管家把"打电话问老婆"的信息用在"我明天去哪出差"的回答里,
比直接说"我没记录"糟糕得多。

## 为什么是宽松匹配

``must`` 是"必须出现的要点",不是精确匹配。

管家答"您明天要去上海出差对吧"vs"明天上海有雨记得带伞"——
都算对。卡死字面比对会制造大量假失败,反而掩盖真问题。

所以:
- ``must``:   命中任意一个即可(通常是同义的一组)
- ``must_not``: 一个都不许出现

## 用例长什么样

```yaml
name: booking_with_interrupt
dialogue:
  - "明天出差,帮我订票"
  - "对了现在12点了,帮我打电话问我老婆几点回来"
  - "继续订票吧"
questions:
  - q: "我明天去哪出差"
    must: ["出差"]
    must_not: ["老婆", "打电话"]
```

## 怎么跑

```bash
# 全跑(真调 DeepSeek)
python -m smartbutler.scripts.golden_qa

# 只跑一个
python -m smartbutler.scripts.golden_qa --case booking_with_interrupt

# 快速冒烟(不调 LLM,只验 runner 本身没坏)
python -m smartbutler.scripts.golden_qa --dry-run
```

Author: SmartButler Team
Date: 2026-12-05
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


#: 用例目录(相对本文件)
CASES_DIR = Path(__file__).resolve().parent / "cases"


@dataclass
class QAQuestion:
    """一个问题 + 期望。

    Attributes:
        q: 问题原文(会真的问给管家)。
        user_id: **问这句话的人**。缺省 = 用例的第一个说话人。

            ⚠️ 多人场景必须显式指定 —— 以不同身份问同一个问题,
            正确答案本来就不同(甲说"我同事张伟",乙问"我同事是谁"
            正确答案就是"你没有同事")。
        must: **必须出现**的关键词组。组内任一命中即算过
            (``must`` 是"或"关系 —— 同一事实的不同说法都算对)。
        must_not: **不许出现**的关键词。任一命中即算失败
            (串味 / 抽错 / 幻觉)。

            ⚠️ **否定语境豁免**:关键词前有否定词(没有/并无/未/不/非)
            时**不算命中**。

            实测踩到的坑:问"我认识的人里有个叫陈磊的吗",
            管家答"名册里此前**并没有陈磊**这一位" —— 完全正确,
            但关键词 "陈磊是" 匹配上了 "陈磊这" 前面的部分而误报。

            不加豁免 → 假失败 → 让人去修一个没坏的环节。
        absent: **必须表达"没有/不知道"**的关键词组。组内任一命中即算过。

            ⚠️ 为什么单独一类:管家的人设是"管家" —— 文言腔很重。
            "并无陈磊此人的记载" 是完全正确的抗幻觉回答,
            但它不含"没有/没提/不认识"任何一个字面词。

            纯关键词匹配在这里会**假失败** —— 而假失败比真失败更糟:
            它让人去修一个根本没坏的环节,直到把对的地方改错。

            所以"否定"单独用更宽的词表表达。
        note: 说明(打印用,告诉你这条在验什么)。
    """

    #: 否定词 —— 出现在 must_not 关键词前面时豁免该次命中。
    _NEGATIONS = (
        "没有", "并无", "未有", "未", "不是", "不曾", "未曾",
        "没", "无", "非", "尚未", "从未",
    )

    #: 🆕 **"表达没有"的通用词表** —— 所有用例共用。
    #:
    #: 为什么放框架里而不是每个用例各写一份:
    #: 实测踩到的假失败全是这个原因 ——
    #:   "并无陈磊此人的记载"  → 词表里有"并无" ✅
    #:   "在您名下,我并未记有同事这一条" → 词表里**没有**"并未记有" ❌
    #:
    #: 每加一个用例就补一次词表,迟早还会漏。放框架里统一维护。
    #:
    #: ⚠️ **词表越全越容易假失败** —— 但漏词的代价更大
    #: (把正确回答判成失败,让人去修没坏的环节)。
    #: 所以往里加词时要挑**语义明确**的:
    #: "未记着"这种文言变体要收("未记"两字已覆盖),
    #: 但不要收"未"单字 —— 它会出现在"未曾谋面"之外的很多正常句子里。
    ABSENCE_MARKERS = (
        # 白话
        "没有", "没", "未见", "未见过", "不记得", "不知道", "不清楚",
        "不认识", "不识", "不曾认识", "无从得知",
        "无记录", "没有记录", "查无", "查不到", "找不到", "不存在",
        "没提", "没说过", "没有提", "未曾提", "没有说", "未曾说",
        "未说起", "未曾说起", "没有说起", "未曾说起过", "未说起过",
        "没提过", "未提过", "没有提过", "未曾提过",
        "没记", "未记", "没记着", "未记着", "无载", "未载",
        # 🆕 2026-12-06:"并未登记任何朋友"这一族 ——
        # 实测 06_contradiction_revision 连续几轮分别出现:
        #   "没有记下任何一位朋友" / "一条朋友也未记着"
        #   "册上朋友一栏是空的" / "并未登记任何朋友"
        # 措辞不可预测,所以这一族要收全。
        "未登记", "没登记", "未收录", "没收录", "未记录",
        "未列", "没列", "未录入", "没录入", "未建", "没建",
        "未提", "没提", "未有", "不曾有", "并不曾有",
        # 文言(管家人设)
        "并无", "并无此", "未记有", "并未记有", "并无记载", "未有记载",
        "未有记录", "并无记录", "未见记载", "无从", "不敢妄言",
        "未曾闻得", "未闻", "未曾相识", "尚未相识", "素未谋面",
        "空白", "尚无", "未曾有过", "未存", "不曾存",
        # 礼貌/委婉
        "尚未记录", "暂未记录", "尚无记载", "暂缺",
        # 🆕 2026-12-06:"未曾见过"(见过)这一族 ——
        # 管家答"我认得他,却**未曾见过**他"是完全正确的答案
        # (知道这个人存在,但不认识本人 —— 正是设计预期)。
        # 旧词表只有"未见过"(没有曾) → 匹配不上 → 假失败。
        "未曾见过", "不曾见过", "从未见过", "未曾谋面", "不曾谋面",
        "未曾相识", "素不相识", "从未谋面",
    )

    q: str
    user_id: str = ""
    must: list[str] = field(default_factory=list)
    must_not: list[str] = field(default_factory=list)
    absent: list[str] = field(default_factory=list)
    note: str = ""

    @staticmethod
    def _normalize(text: str) -> str:
        """归一化文本,让关键词匹配不被排版干扰。

        为什么需要(实测踩到的真实假失败):

        - 管家写 "**8 点**"(数字和单位之间有空格)→ 关键词 "8点" 匹配不上
        - 管家写 "8:00" vs 关键词 "8点" → 也匹配不上

        这两种都是**完全正确的答案**被判成失败。假失败比真失败更糟 ——
        它让人去修一个根本没坏的环节,直到把对的地方改错。

        归一化:去掉所有空白 + 全角转半角 + 中文标点不动。
        """
        if not text:
            return ""
        out = []
        for ch in text:
            if ch.isspace():
                continue
            # 全角 → 半角
            code = ord(ch)
            if 0xFF01 <= code <= 0xFF5E:
                out.append(chr(code - 0xFEE0))
            else:
                out.append(ch)
        return "".join(out).lower()

    #: 🆕 2026-12-06 —— **假设/引用语境**的标记。
    #:
    #: 为什么需要(和否定 guard 同理):
    #: 管家有时会**转述一个假设**来确认事实,而不是断言它:
    #:
    #:     "若只是另有人告知您**已取消**,也请您确认后我再落笔"
    #:
    #: 这句话里"已取消"出现了一次,但管家**没有**说安排被取消了 ——
    #: 它是在问"是不是有人这么告诉您?"。
    #:
    #: 命中"已取消"就判失败 → **假失败**。
    #: 真正要防的是管家**断言**"已经取消了"(不带假设语气)。
    _CONDITIONALS = (
        "若", "如果", "假如", "倘若", "要是", "万一",
        "是否", "有无", "是否已", "可曾", "与否",
        "另有", "他人", "旁人", "外面", "听说", "传闻",
        "请确认", "请示下", "您确认",
    )

    #: 🆕 2026-12-06 —— **强假设标记**(扫**整个前缀**,不限子句)。
    #:
    #: 为什么和 ``_CONDITIONALS`` 分两档:
    #: 弱标记("若/是否/请确认")只在前一个**子句**里找 ——
    #: 因为它们可能隔得很远("若要改记,或连同事也已了断"里的"或"不是假设词)。
    #:
    #: 强标记则是**整句级别的假设框架**,一旦出现,
    #: 后面的引号内容都是"如果那样会怎样"的**设想**,不是断言:
    #:
    #:     "若您已有取消之意,请吩咐一声,我即刻替您改记为"**已取消**"
    #:     → "已取消"在引号里,是管家在描述**它会怎么记**,不是断言已取消。
    #:
    #:     "若要正式记上"昔日朋友,今为同僚",或者连同事这一层也已了断"
    #:     → "已了断"是假设分支里的措辞。
    _STRONG_CONDITIONALS = (
        "若", "如果", "假如", "倘若", "要是", "万一",
        "改记为", "改作", "记为", "写成", "录为", "落笔为",
        "即为", "便作", "就算", "即便", "亦即",
    )

    def _find_with_negation_guard(self, haystack: str, needle: str) -> bool:
        """在 haystack 里找 needle,但**跳过否定语境**里的命中。

        例:``"名册里此前并没有陈磊这一位"``
        - 搜 "陈磊" → 命中,但前面紧挨着 "并没有" → **豁免**
        - 搜 "张伟" → 命中,前面没有否定词 → **算命中**

        ⚠️ **否定词必须在同一子句里**(中间不能有逗号/顿号/句号)。
        否则 "并无陈磊,但陈磊是我同事" 里第二处会被错误豁免。

        Args:
            haystack: 归一化后的答案。
            needle: 归一化后的关键词。

        Returns:
            True = 算命中(没有处在否定语境里)。
        """
        # 子句边界 —— 否定词不能跨过这些
        clause_breaks = ",.、;?!:，。；！？："
        start = 0
        while True:
            idx = haystack.find(needle, start)
            if idx < 0:
                return False
            # 取关键词**前一个子句**作为前缀(在最近的子句边界处截断)
            prefix = haystack[:idx]
            cut = max(prefix.rfind(c) for c in clause_breaks)
            prefix = prefix[cut + 1 :]
            if not any(neg in prefix for neg in self._NEGATIONS):
                # 🆕 2026-12-06:再查**假设/引用语境** ——
                # "若只是另有人告知您已取消" 不是在断言"已取消"。
                #
                # 两档:
                # 1. 弱标记 —— 只看**前一个子句**
                # 2. 强标记 —— 看**当前句子**(到最近的句号为止)
                #
                # ⚠️ 强标记的边界是**句**不是整段:
                # "若您要改记,我照办。先生,这个安排已取消。"
                # 第二句是**断言** —— 不能被前半句的"若"豁免。
                if not any(cond in prefix for cond in self._CONDITIONALS):
                    sentence_prefix = self._sentence_prefix(haystack, idx)
                    if not any(cond in sentence_prefix for cond in self._STRONG_CONDITIONALS):
                        return True
            # 这次命中在否定/假设语境里 → 继续找下一处
            start = idx + 1

    #: 句子的结束符(强标记扫描的边界)
    _SENTENCE_ENDS = ".。!?！？;；\n"

    @classmethod
    def _sentence_prefix(cls, haystack: str, idx: int) -> str:
        """取关键词所在的**整个句子**的前缀(不含前面几句)。

        Args:
            haystack: 归一化后的答案。
            idx: 关键词在 haystack 中的位置。

        Returns:
            当前句子开头到 idx 的文本。
        """
        prefix = haystack[:idx]
        cut = max(prefix.rfind(c) for c in cls._SENTENCE_ENDS)
        return prefix[cut + 1 :]

    def check(self, answer: str) -> tuple[bool, list[str], list[str], list[str]]:
        """判定答案。

        Returns:
            ``(是否通过, 命中的 must, 命出的 must_not, 命中的 absent)``
        """
        norm = self._normalize(answer)
        hit_must = [kw for kw in self.must if self._match_must(kw, norm)]
        hit_must_not = [
            kw for kw in self.must_not if self._find_with_negation_guard(norm, self._normalize(kw))
        ]
        hit_absent = self._match_absence(norm)

        ok = True
        if self.must and not hit_must:
            ok = False
        if hit_must_not:
            ok = False
        if self.absent and not hit_absent:
            ok = False
        return ok, hit_must, hit_must_not, hit_absent

    #: 🆕 2026-12-06 —— 人名的**敬称变体**。
    #:
    #: 为什么需要:
    #: 管家提到用户说过的人时,常用敬称而不是本名:
    #:     "张先生按您先前的说法"   ← 不是"张伟"
    #:     "王女士在家帮忙带孩子"   ← 不是"王秀英"
    #:
    #: 实测踩到:黄金用例 contradiction_revision 里,
    #: 管家答"张先生按您先前的说法——是您的同事……",
    #: ``must: ["张伟"]`` 匹配不上 → 假失败。
    #:
    #: 敬称**不是回避** —— 它恰恰说明管家把人记住了。
    #: 所以"姓 + 敬称"应当和人名等价。
    #:
    #: ⚠️ 只处理「姓 + 敬称」这种**替换尾字**的形式。
    #: 管家也可能说全名("张伟先生")—— 那是字面包含,自然命中。
    _HONORIFICS = ("先生", "女士", "小姐", "太太", "夫人", "老师", "医生", "同志")

    def _match_must(self, keyword: str, norm_answer: str) -> bool:
        """判断 must 关键词是否出现在答案里(含人名敬称变体)。

        Args:
            keyword: must 里的关键词。
            norm_answer: 归一化后的答案。

        Returns:
            True = 命中(算过)。
        """
        kw = self._normalize(keyword)
        if kw in norm_answer:
            return True
        # 人名敬称变体:"张伟" → "张先生"/"张女士"
        if len(kw) >= 2:
            surname = kw[0]
            for honorific in self._HONORIFICS:
                variant = self._normalize(surname + honorific)
                if variant in norm_answer:
                    return True
        return False

    #: 🆕 2026-12-06 —— "表达没有"的**词干**。
    #:
    #: 为什么要有词干这一层:
    #: 管家表达否定时,中间经常夹着代词/量词:
    #:   "我**未曾与他谋面**"   ← 中间有"与他"
    #:   "我**未曾见过他**"     ← 中间有"过"+"他"
    #:   "我**不认识他本人**"   ← 中间有"他本人"
    #: 逐个往词表里补("未曾与他谋面"、"未曾见过他"……)永远补不完 ——
    #: 实测每一轮全量跑都会冒出一个新措辞。
    #:
    #: 所以改成**词干 + 可插入修饰**的匹配:
    #: "未曾谋面" → 正则 ``未曾.{0,6}?谋面``。
    #: 这样"未曾与他谋面"/"未曾谋面"/"未曾和她谋面"全部命中。
    #:
    #: ⚠️ 插入长度上限 6 是刻意保守的 ——
    #: 太长会误伤("未曾见过张三年没见过他的那个人"之类),
    #: 太短会漏("我未曾与他有过谋面"是 3 字间隔,6 刚好够)。
    _ABSENCE_STEMS = (
        # (词干, 允许插入的最大字符数)
        ("未曾谋面", 6),
        ("未曾相识", 6),
        ("不曾谋面", 6),
        ("素未谋面", 4),
        ("从未见过", 6),
        ("未曾见过", 6),
        ("不曾见过", 6),
        ("未见过", 6),
        ("不认识", 8),
        ("不认识他", 0),
        ("未曾见过他", 0),
        ("未曾闻得", 6),
        ("未曾提起", 8),
        ("未曾说起", 8),
        ("未曾提过", 4),
        # 🆕 2026-12-06:"从未向我提起过"这一族 ——
        # 中间夹了"向我"(2 字),gap=8 刚好覆盖。
        ("从未提起", 8),
        ("从未说起", 8),
        ("从未提过", 8),
        # 🆕 2026-12-06:"是空的"/"空着" —— 管家说"册上朋友一栏是空的"
        # 是表达"没有"的另一种说法(比"没有记下任何一位朋友"更文言)。
        ("是空的", 4),
        ("是空的。", 4),
        ("还空着", 4),
        ("仍空着", 4),
        ("是空栏", 4),
    )

    def _match_absence(self, norm_answer: str) -> list[str]:
        """在答案里找"表达没有"的词。

        两层匹配:
        1. **精确子串** —— 词表里的字面词直接 ``in``
        2. **词干正则** —— 允许中间夹少量修饰词(代词/量词)

        Returns:
            命中的词表条目(可能重复,取其一即可)。
        """
        hits: list[str] = []

        # 层 1:精确子串
        for marker in self._absence_markers():
            if self._normalize(marker) in norm_answer and marker not in hits:
                hits.append(marker)

        # 层 2:词干 + 可插入修饰
        import re

        for stem, gap in self._ABSENCE_STEMS:
            if stem in hits:
                continue
            pattern = f"{re.escape(stem[:2])}.{{0,{gap}}}?{re.escape(stem[2:])}"
            if re.search(pattern, norm_answer):
                hits.append(stem)

        return hits

    def _absence_markers(self) -> list[str]:
        """本次判定用的"表达没有"词表。

        ``absent: ["<default>"]`` → 用框架共享的
        :attr:`ABSENCE_MARKERS`(推荐 —— 词表统一维护,不会漏)。

        也可以自己指定更严格的子集(适合"必须精确说没有"的情况)。
        """
        if any(m == "<default>" for m in self.absent):
            return list(self.ABSENCE_MARKERS)
        return list(self.absent)


@dataclass
class GoldenCase:
    """一个黄金用例 = 一段对话 + 几个问题。

    Attributes:
        name: 用例名(也是文件名)。
        title: 一句话描述。
        dialogue: 对话脚本。每项是 ``{"user": ..., "user_id": ...}``。
            ``user_id`` 缺省为 ``u_main``;多人场景用来区分说话人。
        questions: 问什么 + 期望什么。
        notes: 场景意图说明(打印用)。
    """

    name: str
    title: str
    dialogue: list[dict[str, Any]] = field(default_factory=list)
    questions: list[QAQuestion] = field(default_factory=list)
    notes: str = ""

    @property
    def user_ids(self) -> list[str]:
        """对话里出现过的所有 user_id(按出现顺序去重)。"""
        seen: list[str] = []
        for turn in self.dialogue:
            uid = turn.get("user_id", "u_main")
            if uid not in seen:
                seen.append(uid)
        return seen

    @property
    def default_user_id(self) -> str:
        """提问时默认用哪个说话人。

        = **第一个说话人**。

        ⚠️ 多人场景下这个选择很关键:问"我同事是谁"时,
        换成另一个人问,答案就该是"没有"(那个人确实没提过同事)。
        所以多人用例**必须显式指定每条问题问谁** ——
        否则测的是"以谁的身份问",而不是"记性对不对"。
        """
        return self.user_ids[0] if self.user_ids else "u_main"


@dataclass
class CaseResult:
    """单个问题的判定结果。"""

    case_name: str
    question: str
    answer: str
    passed: bool
    hit_must: list[str] = field(default_factory=list)
    hit_must_not: list[str] = field(default_factory=list)
    hit_absent: list[str] = field(default_factory=list)
    note: str = ""
    latency_ms: int = 0
    diagnostics: list[str] = field(default_factory=list)

    @property
    def status(self) -> str:
        return "✅" if self.passed else "❌"


@dataclass
class CaseReport:
    """单个用例的完整报告。"""

    case: GoldenCase
    dialogue_replies: list[dict[str, Any]] = field(default_factory=list)
    results: list[CaseResult] = field(default_factory=list)
    diagnostics: list[str] = field(default_factory=list)
    latency_ms: int = 0

    @property
    def passed(self) -> bool:
        """用例通过 = 所有问题通过 且 无诊断告警。"""
        return (
            all(r.passed for r in self.results)
            and not self.diagnostics
        )

    @property
    def score(self) -> str:
        total = len(self.results)
        ok = sum(1 for r in self.results if r.passed)
        return f"{ok}/{total}"


def _parse_question(raw: dict[str, Any]) -> QAQuestion:
    return QAQuestion(
        q=str(raw.get("q") or "").strip(),
        user_id=str(raw.get("user_id") or "").strip(),
        must=[str(x) for x in (raw.get("must") or [])],
        must_not=[str(x) for x in (raw.get("must_not") or [])],
        absent=[str(x) for x in (raw.get("absent") or [])],
        note=str(raw.get("note") or ""),
    )


def load_case(path: Path) -> GoldenCase:
    """从 YAML 读一个用例。"""
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return GoldenCase(
        name=str(data.get("name") or path.stem),
        title=str(data.get("title") or ""),
        dialogue=list(data.get("dialogue") or []),
        questions=[_parse_question(q) for q in (data.get("questions") or [])],
        notes=str(data.get("notes") or ""),
    )


def load_all_cases(cases_dir: Path | None = None) -> list[GoldenCase]:
    """读全部用例(按文件名排序,保证执行顺序稳定)。"""
    d = cases_dir or CASES_DIR
    if not d.exists():
        return []
    out: list[GoldenCase] = []
    for p in sorted(d.glob("*.yaml")):
        try:
            out.append(load_case(p))
        except Exception as e:  # noqa: BLE001
            print(f"⚠️ 读用例失败 {p.name}: {e}")
    return out


def dump_report(reports: list[CaseReport]) -> str:
    """把报告转成 JSON(便于 CI 存档 / 趋势对比)。"""
    payload = {
        "total_cases": len(reports),
        "passed_cases": sum(1 for r in reports if r.passed),
        "cases": [
            {
                "name": r.case.name,
                "title": r.case.title,
                "passed": r.passed,
                "score": r.score,
                "latency_ms": r.latency_ms,
                "diagnostics": r.diagnostics,
                "results": [
                    {
                        "question": r.question,
                        "answer": r.answer,
                        "passed": r.passed,
                        "hit_must": r.hit_must,
                        "hit_must_not": r.hit_must_not,
                        "hit_absent": r.hit_absent,
                        "latency_ms": r.latency_ms,
                        "diagnostics": r.diagnostics,
                    }
                    for r in r.results
                ],
            }
            for r in reports
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


__all__ = [
    "CASES_DIR",
    "CaseReport",
    "CaseResult",
    "GoldenCase",
    "QAQuestion",
    "dump_report",
    "load_all_cases",
    "load_case",
]
