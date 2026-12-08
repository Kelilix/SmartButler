"""backchannel 白名单判定的单元测试。

重点验证:
- 完整匹配(不误伤"对不起"这类含应答词的句子)
- 保守白名单(否定/纠正类词**不**在白名单里)
"""

from __future__ import annotations

import pytest

from smartbutler.voice.backchannel import (
    BACKCHANNEL_WHITELIST,
    is_backchannel,
    normalize_text,
)


class TestNormalizeText:
    """归一化。"""

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("嗯", "嗯"),
            ("嗯。", "嗯"),
            ("嗯嗯嗯", "嗯嗯嗯"),
            ("好 的", "好的"),
            ("OK", "ok"),
            ("好的！", "好的"),
            ("  对  ", "对"),
            ("嗯。嗯。", "嗯嗯"),
            ("", ""),
        ],
    )
    def test_normalize(self, raw: str, expected: str) -> None:
        assert normalize_text(raw) == expected

    def test_strips_common_punctuation(self) -> None:
        assert normalize_text("嗯，好！好的？") == "嗯好好的"


class TestIsBackchannel:
    """白名单判定。"""

    @pytest.mark.parametrize(
        "text",
        [
            "嗯",
            "嗯嗯",
            "嗯嗯嗯",
            "嗯。",
            "对",
            "对对对",
            "哦",
            "好",
            "好的",
            "好的。",
            "好吧",
            "行",
            "行吧",
            "是",
            "是的",
            "知道了",
            "明白了",
            "收到",
            "OK",
            "ok",
            "嗯好",
            "对对",
        ],
    )
    def test_backchannel_recognized(self, text: str) -> None:
        assert is_backchannel(text) is True

    @pytest.mark.parametrize(
        "text",
        [
            # ⚠️ 否定/纠正类 —— 必须能打断
            "不是",
            "不对",
            "不是的",
            "等等",
            "等一下",
            "停",
            "停下",
            "不要",
            "别说了",
            # 正常指令
            "帮我查下天气",
            "订一张去上海的机票",
            "把灯关了",
            "今天天气怎么样",
            "我叫李雷",
            # ⚠️ 含应答词但有别的意思 —— 不能被误判
            "对不起",
            "对不起打扰了",
            "对上海很感兴趣",
            "不太对劲",
            "好想吃龙虾",
            "是对的方案",
            "订单确认了",
        ],
    )
    def test_not_backchannel(self, text: str) -> None:
        assert is_backchannel(text) is False

    def test_empty_not_backchannel(self) -> None:
        assert is_backchannel("") is False
        assert is_backchannel("   ") is False

    def test_punctuation_only_not_backchannel(self) -> None:
        assert is_backchannel("。。。") is False

    def test_substring_not_matched(self) -> None:
        """⚠️ 核心回归:子串不能命中。"""
        # "对" 在白名单里,但这些整句都不该命中
        assert "对" in BACKCHANNEL_WHITELIST
        for text in ("对不起", "对上海感兴趣", "我不同意"):
            assert is_backchannel(text) is False, f"{text!r} 不该被当成应答"

    def test_whitelist_has_no_negation_words(self) -> None:
        """白名单里不能有否定/纠正/打断意图的词。"""
        forbidden = {
            "不是",
            "不对",
            "不是的",
            "不行",
            "不要",
            "别",
            "等等",
            "等一下",
            "停",
            "停下",
            "等等",
            "等等等",
            "算了",
            "取消",
        }
        assert not (forbidden & BACKCHANNEL_WHITELIST)

    def test_long_text_not_backchannel(self) -> None:
        """长句即使包含白名单词也不该命中(完整匹配)。"""
        assert is_backchannel("嗯然后我想问一下明天的安排") is False
