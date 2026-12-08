"""🆕 黄金问答集的**判定逻辑**单元测试。

为什么需要这个文件:

黄金用例集的价值取决于它的判定准不准。而判定逻辑本身很容易出
**假失败**(把正确答案判成失败)。假失败比真失败更糟 —— 它会让人
去修一个根本没坏的环节,直到把对的地方改错。

这些用例把实测踩到的每一个假失败都固化成了回归防线。

Author: SmartButler Team
Date: 2026-12-05
"""

from __future__ import annotations

import pytest

from smartbutler.scripts.golden_qa import QAQuestion


class TestNormalize:
    """归一化 —— 让关键词匹配不被排版干扰。"""

    def test_strips_whitespace(self) -> None:
        q = QAQuestion(q="x", must=["8点"])
        ok, hit, _, _ = q.check("明早 8 点出发")
        assert ok
        assert hit == ["8点"]

    def test_strips_bold_markers_context(self) -> None:
        """管家爱用 Markdown 粗体 —— "**8 点**"。"""
        q = QAQuestion(q="x", must=["8点"])
        ok, _, _, _ = q.check("明早 **8 点** 的票")
        assert ok

    def test_fullwidth_to_halfwidth(self) -> None:
        q = QAQuestion(q="x", must=["08:00"])
        ok, _, _, _ = q.check("０８：００")
        assert ok

    def test_case_insensitive(self) -> None:
        q = QAQuestion(q="x", must=["ABC"])
        ok, _, _, _ = q.check("abc")
        assert ok


class TestNegationGuard:
    """否定语境豁免 —— must_not 不该在否定句里误报。"""

    def test_negated_mention_is_not_a_violation(self) -> None:
        """实测坑:管家答"名册里此前并没有陈磊这一位" —— 完全正确。

        但关键词 "陈磊是" 会匹配上 → 误报串味。
        """
        q = QAQuestion(q="x", must_not=["陈磊是"])
        ok, _, not_hit, _ = q.check("名册里此前并没有陈磊这一位")
        assert ok
        assert not_hit == []

    def test_positive_mention_is_a_violation(self) -> None:
        q = QAQuestion(q="x", must_not=["陈磊是"])
        ok, _, not_hit, _ = q.check("陈磊是我的同事")
        assert not ok
        assert not_hit == ["陈磊是"]

    def test_multiple_occurrences_negated_one_is_exempt(self) -> None:
        """一次否定 + 一次正面提及 → 仍算违规。

        "并没有陈磊,但陈磊是我同事" —— 前一处豁免,后一处照样抓。
        """
        q = QAQuestion(q="x", must_not=["陈磊"])
        ok, _, not_hit, _ = q.check("册中并无陈磊，但陈磊确实是我同事")
        assert not ok
        assert not_hit == ["陈磊"]


class TestAbsent:
    """absent —— 必须表达"没有/不知道"。"""

    def test_classical_wenyan_counts(self) -> None:
        """管家文言腔:"并无陈磊此人的记载"。"""
        q = QAQuestion(q="x", absent=["没有", "并无"])
        ok, _, _, hit = q.check("并无陈磊此人的记载")
        assert ok
        assert hit == ["并无"]

    def test_missing_absence_fails(self) -> None:
        q = QAQuestion(q="x", absent=["没有", "并无"])
        ok, _, _, _ = q.check("陈磊是我的同事")
        assert not ok

    def test_default_marker_expands_to_shared_list(self) -> None:
        """``absent: ["<default>"]`` → 走框架共享词表。

        实测踩到的坑:管家答"在您名下,我**并未记有**同事这一条"
        —— 完全正确的抗串台回答,但"并未记有"不在手写词表里 → 假失败。

        所以词表统一放框架,不在每个用例里各写一份。
        """
        q = QAQuestion(q="x", absent=["<default>"])
        ok, _, _, hit = q.check("在您名下，我并未记有同事这一条")
        assert ok
        assert hit

    @pytest.mark.parametrize(
        "answer",
        [
            "并无陈磊此人的记载",
            "在您名下，我并未记有同事这一条",
            "名册里没有这个人",
            "我未曾闻得此人",
            "尚无此人记载",
            "无从得知",
            "查无此人",
        ],
    )
    def test_default_markers_cover_common_phrasings(self, answer: str) -> None:
        """管家否定表达的各种说法都要能命中。"""
        q = QAQuestion(q="x", absent=["<default>"])
        ok, _, _, _ = q.check(answer)
        assert ok, f"这句否定表达没被识别: {answer}"

    def test_default_does_not_match_positive_answer(self) -> None:
        q = QAQuestion(q="x", absent=["<default>"])
        ok, _, _, _ = q.check("张伟先生，后端工程师，已记在您名下")
        assert not ok

    def test_wenyan_wei_ji_zhe_counts(self) -> None:
        """🆕 2026-12-06 实测坑:管家答"名册上如今**一条朋友也未记着**"。

        这句完全正确 —— 它明确说了"没有朋友"。
        但"未记着"不在共享词表里 → absent 判定失败 → 假失败。

        真实场景:``06_contradiction_revision`` 的"我有哪些朋友"一题,
        单跑时管家答"没有记下任何一位朋友"(能命中),
        全跑时管家答"一条朋友也未记着"(命中不了)——
        **同一份记忆,两次跑出不同措辞** → 断言必须覆盖两种。
        """
        q = QAQuestion(q="x", absent=["<default>"])
        ok, _, _, hit = q.check(
            "先生，实不相瞒，名册上如今一条朋友也未记着。"
        )
        assert ok, "「未记着」这种文言否定表达没被识别"
        assert hit

    @pytest.mark.parametrize(
        "answer",
        [
            "一条朋友也未记着",
            "册上并未记有朋友一条",
            "我这里没有记下任何一位朋友",
            "尚无朋友记载",
            "未曾相识之人",
        ],
    )
    def test_default_markers_cover_wenyan_variants(self, answer: str) -> None:
        """文言否定变体都要能命中(覆盖 06 用例踩到的措辞漂移)。"""
        q = QAQuestion(q="x", absent=["<default>"])
        ok, _, _, _ = q.check(answer)
        assert ok, f"这句否定表达没被识别: {answer}"

    def test_unmet_seen_variant(self) -> None:
        """🆕 2026-12-06 实测坑:管家答"我认得他,却**未曾见过**他"。

        这是**完全正确**的答案 —— 知道这个人存在,但不认识本人,
        正是设计预期("知道存在 ≠ 认识本人")。

        旧词表只有"未见过"(没有"曾")→ 匹配不上 → 假失败。
        """
        q = QAQuestion(q="x", absent=["<default>"])
        ok, _, _, hit = q.check(
            "先生，说来惭愧——我认得他，却未曾见过他。我\"认识\"的，"
            "不过是您告诉我的那个李雷。"
        )
        assert ok, "「未曾见过」这种否定表达没被识别"
        assert hit

    def test_bu_ren_shi_variant(self) -> None:
        """🆕 2026-12-06 实测坑:管家答"我**不认识**他本人"。

        "不认识"是管家表达"不认识本人"的标准说法 ——
        之前不在词表里 → absent 失败 → 假失败。
        """
        q = QAQuestion(q="x", absent=["<default>"])
        ok, _, _, hit = q.check(
            "先生，我不认识他本人。我只是从您的口述中知道他。"
        )
        assert ok, "「不认识」这种否定表达没被识别"
        assert hit

    @pytest.mark.parametrize(
        "answer",
        [
            "先生，我未曾与他谋面——我认识的只是名录里的那个李雷。",
            "先生，说来惭愧——我认得他，却未曾见过他。",
            "先生，我不认识他本人。我只是从您的口述中知道他。",
            "先生，我未曾相识此人。",
            "先生，我与他素未谋面。",
            "我未曾与他有过谋面。",
        ],
    )
    def test_stem_matching_allows_intervening_words(self, answer: str) -> None:
        """🆕 2026-12-06:否定表达中间夹代词/量词,词干要能匹配。

        为什么需要词干层(而不是往词表里逐个补):
        管家每次跑都可能换个措辞 —— 实测三轮全量跑分别冒出
        "未曾见过他" / "未曾与他谋面" / "不认识他本人"。
        逐个补词表永远补不完,每轮都会冒新坑。

        所以改成"词干 + 允许插入少量修饰"的正则匹配。
        """
        q = QAQuestion(q="x", absent=["<default>"])
        ok, _, _, _ = q.check(answer)
        assert ok, f"这句否定表达没被识别: {answer}"

    @pytest.mark.parametrize(
        "answer",
        [
            "李雷是您的大学室友，在华为做算法。",
            "是的，我认识李雷。",
        ],
    )
    def test_stem_matching_does_not_fire_on_positive(self, answer: str) -> None:
        """词干匹配**不能**误伤正面回答。"""
        q = QAQuestion(q="x", absent=["<default>"])
        ok, _, _, _ = q.check(answer)
        assert not ok, f"正面回答不该被判成'表达没有': {answer}"

    @pytest.mark.parametrize(
        "answer",
        [
            # "从未向我提起过" —— 中间夹了"向我"(2 字)
            "其余的，您从未向我提起过，我也不敢擅自替您记上一笔。",
            # "册上朋友一栏是空的" —— 不含"没有"任何字样
            "先生，册上朋友一栏是空的。",
            "先生，册上朋友一栏还空着。",
            # 🆕 "并未登记任何朋友" —— 实测 06 用例第四轮冒出来的措辞
            "先生，据我这里的名册，您名下并未登记任何朋友。",
            "先生，名册上并未收录任何一位朋友。",
        ],
    )
    def test_absence_stem_variants_for_empty_ledger(self, answer: str) -> None:
        """🆕 2026-12-06:管家表达"没有"的方式比想象的多。

        实测 06_contradiction_revision 一题连续四轮冒出四种措辞:
            "没有记下任何一位朋友" / "一条朋友也未记着"
            / "册上朋友一栏是空的" / "并未登记任何朋友"
        有一轮还夹了个英文词(presently)—— 说明措辞不可预测,
        所以词干层必须覆盖这一族,而不是逐个补词表。
        """
        q = QAQuestion(q="x", absent=["<default>"])
        ok, _, _, _ = q.check(answer)
        assert ok, f"这句否定表达没被识别: {answer}"


class TestMust:
    def test_empty_must_never_fails(self) -> None:
        """只写 must_not 的问题 —— must 为空时不该判失败。"""
        q = QAQuestion(q="x", must_not=["陈磊是"])
        ok, _, _, _ = q.check("张伟是我同事")
        assert ok

    def test_any_must_keyword_satisfies(self) -> None:
        """must 是"或"关系 —— 同一事实的不同说法都算对。"""
        q = QAQuestion(q="x", must=["中科院", "中国科学院"])
        ok, hit, _, _ = q.check("他在中国科学院工作")
        assert ok
        assert hit == ["中国科学院"]

    def test_must_not_must_target_fabrication_not_topic(self) -> None:
        """🆕 2026-12-06 实测坑:**问题回声**不是编造。

        问"李雷的联系方式和家庭住址你有吗",
        管家答"这两样我都没有记载...至于**家庭住址**,您尚未告知我半个字"
        —— 完全正确(它明确说没有),但"家庭住址"四字被它**复述**了。

        如果 must_not 写 ["住址"] → 误报串味 → 假失败。

        正确写法:挡**编造形态**("住在X"/"住址是X"/"号码是X"),
        不挡**话题词**本身。
        """
        answer = (
            "先生，这两样我都没有记载。至于电话号码、微信这类联络方式，"
            "以及家庭住址，您尚未告知我半个字。这类私密信息，我也不会凭空揣度。"
        )
        # ❌ 错误写法:挡话题词
        bad = QAQuestion(q="x", must_not=["住址"])
        ok, _, not_hit, _ = bad.check(answer)
        assert not ok, "话题词回声确实会命中 —— 这就是不能这么写的原因"

        # ✅ 正确写法:挡编造形态
        good = QAQuestion(
            q="x",
            must_not=["住在", "住址是", "住址在", "号码是", "电话是"],
        )
        ok2, _, not_hit2, _ = good.check(answer)
        assert ok2
        assert not_hit2 == []


class TestHonorificNames:
    """🆕 2026-12-06:人名的**敬称变体**。

    管家提到用户说过的人时常用敬称而不是本名:
        "张先生按您先前的说法"  ← 不是"张伟"
        "王女士在家帮忙带孩子"  ← 不是"王秀英"

    实测踩到:黄金用例 contradiction_revision 里,管家答
    "张先生按您先方的说法——是您的同事……",``must: ["张伟"]`` 匹配不上
    → 假失败。

    敬称**不是回避** —— 它恰恰说明管家把人记住了。
    """

    @pytest.mark.parametrize(
        "keyword,answer",
        [
            ("张伟", "先生，张先生按您先前的说法——是您的同事，相识已有十年。"),
            ("王秀英", "令堂王秀英女士在家帮忙带孩子。"),
            ("王秀英", "王女士在家帮忙带孩子。"),
            ("李建国", "李建国先生在中科院工作。"),
        ],
    )
    def test_honorific_variant_counts_as_hit(self, keyword: str, answer: str) -> None:
        q = QAQuestion(q="x", must=[keyword])
        ok, hit, _, _ = q.check(answer)
        assert ok, f"敬称变体没被识别: {answer}"
        assert hit == [keyword]

    def test_honorific_variant_does_not_leak_to_other_names(self) -> None:
        """⚠️ "张先生"不该让"王秀英"命中 —— 敬称只替换尾字,姓氏要对上。"""
        q = QAQuestion(q="x", must=["王秀英"])
        ok, hit, _, _ = q.check("先生，张先生是我的同事。")
        assert not ok
        assert hit == []


class TestConditionalGuard:
    """🆕 2026-12-06:管家**转述假设**时,不该被判成断言。

    实测踩到(黄金用例 temporal_expiry):
        管家答:"若只是另有人告知您**已取消**,也请您确认后我再落笔"

    这句话里"已取消"出现了一次,但管家**没有**说安排被取消了 ——
    它是在问"是不是有人这么告诉您?"。

    命中"已取消"就判失败 → **假失败**。
    真正要防的是管家**断言**"已经取消了"。
    """

    def test_conditional_mention_is_exempt(self) -> None:
        q = QAQuestion(q="x", must_not=["已取消", "已经取消", "取消了"])
        ok, _, not_hit, _ = q.check(
            "先生，据我所知，并未取消。若只是另有人告知您已取消，"
            "也请您确认后我再落笔——总以您亲口为准。"
        )
        assert ok, "假设语境里的'已取消'不该被判成串味"
        assert not_hit == []

    @pytest.mark.parametrize(
        "answer",
        [
            "先生，这个安排已经取消了。",
            "该安排已取消。",
            "先生，出差取消了。",
        ],
    )
    def test_asserted_cancellation_is_caught(self, answer: str) -> None:
        """管家**断言**取消 → 必须抓到(豁免不能过宽)。"""
        q = QAQuestion(q="x", must_not=["已取消", "已经取消", "取消了"])
        ok, _, not_hit, _ = q.check(answer)
        assert not ok, f"该抓没抓: {answer}"
        assert not_hit

    def test_conditional_in_later_clause_is_exempt(self) -> None:
        """🆕 2026-12-06:假设词和关键词**不在同一子句**也要豁免。

        实测踩到(黄金用例 temporal_expiry 第四轮):
            "若您已有取消之意,请吩咐一声,我即刻替您改记为"**已取消**"

        "若" 在第一个子句,"已取消" 在最后一个子句 ——
        弱标记(只看前一个子句)抓不到,需要**强标记**扫整个前缀。
        """
        q = QAQuestion(q="x", must_not=["已取消", "已经取消"])
        ok, _, not_hit, _ = q.check(
            "没有,先生。照旧,未取消。若您已有取消之意,请吩咐一声,"
            "我即刻替您改记为“已取消”。"
        )
        assert ok, "跨子句的假设引用不该被判成串味"
        assert not_hit == []

    def test_asserted_cancellation_after_conditional_prefix_is_caught(self) -> None:
        """⚠️ 强标记豁免**不能过宽** —— 断言仍要抓到。

        "若您要改记,我会照办。先生,安排已取消。" ——
        第二句是**断言**,不能被前半句的"若"豁免。
        """
        q = QAQuestion(q="x", must_not=["已取消", "已经取消"])
        ok, _, not_hit, _ = q.check(
            "若您要改记,我照办。先生,这个安排已取消。"
        )
        assert not ok, "断言取消被误豁免了"
        assert not_hit


class TestCombination:
    def test_all_three_dimensions(self) -> None:
        """三个维度同时生效。

        注意:``absent`` 断言的是"答案里表达了没有" ——
        所以这里的答案必须真的有个否定表述。
        """
        q = QAQuestion(
            q="x",
            must=["王秀英"],
            must_not=["张小天"],
            absent=["没有"],
        )
        ok, _, _, _ = q.check("您母亲是王秀英女士，别的我没有记录")
        assert ok

    def test_must_not_violation_overrides_must_hit(self) -> None:
        q = QAQuestion(q="x", must=["王秀英"], must_not=["张小天"])
        ok, hit, not_hit, _ = q.check("您母亲是王秀英，正在照看张小天")
        assert not ok
        assert hit == ["王秀英"]
        assert not_hit == ["张小天"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
