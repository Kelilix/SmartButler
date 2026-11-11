"""应答词(backchannel)识别 —— 判断用户这句是不是"只是应一声"。

## 要解决的问题

用户说「嗯」「对」「好的」这类**纯应答**时,不应该打断管家正在算的回复。

场景:

    管家:"先生,明天的天气是晴转多云,气温 18 到 26 度,适合外出..."
    用户:"嗯"          ← 应答,不是换话题
    管家: ...继续播完  ✅ 应该这样

反过来:

    管家:"先生,明天的天气是晴转多云..."
    用户:"等一下,我想订去上海的机票"   ← 换话题,应该打断
    管家: ...立刻闭嘴,开始处理新请求  ✅ 应该这样

## 实现:白名单 + 完整匹配(零 LLM 调用)

用**规则**而不是 LLM 判断,理由:
- **零延迟**:不引入 LLM 调用,不影响打断响应速度
- **零成本**:不烧 token
- **可预测**:行为确定,便于调试

### ⚠️ 关键:必须"完整匹配",不能子串匹配

    ❌ "对" in text  →  "对不起" / "对上海感兴趣" / "不太对" 全被误判
    ✅ normalized in WHITELIST  →  只有孤零零一个"对"才命中

### ⚠️ 白名单要保守:宁可漏判,不可误判

漏判的代价:用户说了"嗯",管家还是被打断了 → 用户再说一遍,体验略差但可接受。
误判的代价:用户说了"不对"(明确在纠正),管家却继续播 → **用户的话被忽略**,
这在管家产品里是不可接受的。

所以以下词语**故意不在白名单里**:

- ``"不是"`` / ``"不对"`` —— 可能是**否定管家的话**,必须能打断
- ``"等等"`` / ``"停"`` / ``"等一下"`` —— 明确的打断意图
- ``"不要"`` / ``"别"`` —— 明确的否定

## 归一化

ASR 输出可能带标点、空格、大小写差异,统一处理后再比对:

    "嗯。"  → "嗯"
    "嗯嗯嗯" → "嗯嗯嗯"
    "好 的" → "好的"

Author: SmartButler Team
Date: 2026-11-11
"""

from __future__ import annotations

import re

__all__ = ["is_backchannel", "normalize_text", "BACKCHANNEL_WHITELIST"]


#: 纯应答词白名单(归一化后**完整匹配**)。
#:
#: ⚠️ 只放"100% 不携带新信息"的词。带否定义/纠正意图的词**故意排除**。
BACKCHANNEL_WHITELIST: frozenset[str] = frozenset(
    {
        # 嗯 / 噢
        "嗯",
        "嗯嗯",
        "嗯嗯嗯",
        "嗯嗯嗯嗯",
        "嗯好",
        "嗯行",
        "嗯好行",
        "哦",
        "哦哦",
        "哦噢",
        "噢",
        "噢噢",
        "喔",
        "喔喔",
        "唔",
        "唔嗯",
        # 对
        "对",
        "对对",
        "对对对",
        "对对对对",
        # 好
        "好",
        "好的",
        "好吧",
        "好好",
        "好好好",
        "行",
        "行行",
        "行吧",
        "可以的",
        "可以",
        # 是
        "是",
        "是的",
        "是啊",
        "是呀",
        "是哦",
        # 知道了 / 明白
        "知道了",
        "知道",
        "明白了",
        "明白",
        "懂了",
        "懂了懂了",
        "收到",
        "收到收到",
        "了解",
        "了解了",
        # 确认 / 同意
        "确认",
        "同意",
        "没问题",
        "对的",  # 注意:"对的"是完整词,不含否定意图
        "没错",
        # 英文(ASR 偶尔会输出英文应答)
        "ok",
        "okay",
        "yes",
        "yeah",
        "yep",
        "right",
        "sure",
        "great",
        "fine",
    }
)


#: 需要剥离的标点/空白字符。
_PUNCT_RE = re.compile(r"[\s,，。.!！?？、;；:：~～\-—_·…\"'“”‘’()（）\[\]【】]")


def normalize_text(text: str) -> str:
    """归一化 ASR 文本:去标点、去空格、转小写。

    Args:
        text: 原始 ASR 文本。

    Returns:
        归一化后的文本(可能为空串)。

    Example:
        >>> normalize_text("嗯。")
        '嗯'
        >>> normalize_text("好 的")
        '好的'
    """
    if not text:
        return ""
    lowered = text.strip().lower()
    return _PUNCT_RE.sub("", lowered)


def is_backchannel(text: str) -> bool:
    """判断这句是不是"纯应答"(不含新信息)。

    Args:
        text: ASR 文本。

    Returns:
        True = 纯应答,不应该打断管家的回复。

    Example:
        >>> is_backchannel("嗯")
        True
        >>> is_backchannel("嗯嗯。")
        True
        >>> is_backchannel("不对")
        False
        >>> is_backchannel("帮我查下天气")
        False
    """
    if not text:
        return False
    normalized = normalize_text(text)
    if not normalized:
        return False
    return normalized in BACKCHANNEL_WHITELIST
