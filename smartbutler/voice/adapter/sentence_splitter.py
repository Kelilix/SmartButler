"""流式播报的分句器。

## 为什么需要分句

LLM 流式输出的是**token 碎片**,不能直接送 TTS:
1. EdgeTTS 的 ``Communicate(text, voice)`` 只接受**完整文本**,不支持增量喂入。
2. 碎片送 TTS 会导致每个字一个音频块,音质极差且请求数爆炸。

所以要把 token 流切成**语义完整的句子**,一句一句送 TTS。

## 切句规则

- **强标点**(。！？…\n)与**弱标点**(,;:)统一看 ``min_chars``(默认 30):
  累积不够就不切,短句自动和后半句合并 —— 口语短句多,见标点就切
  会碎成 2~5 字的片段,每片一次 EdgeTTS 请求 + 一次 waveOut open/close,
  句间停顿明显。攒够长度再切,首句只多等后半句 token(通常几百 ms)。
- **长度兜底**:累积超过 ``max_chars``(默认 120)强制切 —— 防止 LLM 一口气输出
  一大段(比如列清单)导致迟迟不播。
- **流结束**:把剩余的尾巴切出来(短回复如"好的。"靠 flush 吐出,不会丢)。

## 打断处理

新代次到来时,上游会关闭文本流,此时 ``flush()`` 会把**已累积但未播**的
尾巴也切出来。但如果已被打断,调用方应该丢弃它 —— 由上层判断。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from smartbutler.config.voice import load_voice_settings

__all__ = ["SentenceSplitter", "split_sentences"]


#: 强标点 —— 累积够 min_chars 才切(2026-11-19 修碎句)。
# 旧逻辑"见标点就切"会把口语短句切成 2~5 字碎片,
# 每个碎片一次 EdgeTTS 请求 + 一次 waveOut open/close,句间停顿明显。
# 新逻辑与弱标点一致:攒够长度再切,短句自动与后半句合并。
_STRONG_PUNCTUATION = frozenset("。！？!?…\n")

#: 弱标点 —— 累积够了才切。
#
# ⚠️ 2026-11-12:去掉了顿号"、"。
# 实测 LLM 中文回答里枚举很多("苹果、香蕉、橘子"),顿号处切会把
# 一句话切成一堆两三字的碎片,听起来一顿一顿。
# 顿号只靠 max_chars 兜底,不主动切。
_WEAK_PUNCTUATION = frozenset(",，;；:：")

#: 句末标点(包含中英文)—— 切句后要带上,否则 TTS 语调会平。
_SENTENCE_END = frozenset("。！？!?…\n")


@dataclass
class SentenceSplitter:
    """把 token 流切成句子。

    Attributes:
        min_chars: 弱标点处切句的最小长度。
        max_chars: 强制切句的最大长度。
    """

    min_chars: int = 30
    max_chars: int = 120
    _buffer: str = field(default="", init=False, repr=False)

    def feed(self, text: str) -> list[str]:
        """喂入一段 token,返回本次可以播的句子。

        Args:
            text: 新到达的文本片段。

        Returns:
            本次切出的句子列表(可能为空)。
        """
        if not text:
            return []

        self._buffer += text
        sentences: list[str] = []

        while self._buffer:
            cut = self._find_cut_point()
            if cut is None:
                break
            sentence = self._buffer[:cut].strip()
            self._buffer = self._buffer[cut:].lstrip()
            if sentence:
                sentences.append(sentence)

        return sentences

    def flush(self) -> list[str]:
        """流结束,把剩余尾巴切出来。

        Returns:
            最后一段文本(可能为空字符串)。
        """
        rest = self._buffer.strip()
        self._buffer = ""
        return [rest] if rest else []

    def _find_cut_point(self) -> int | None:
        """找下一个切点。

        Returns:
            切点索引(含);None = 还没到切点。
        """
        buf = self._buffer
        n = len(buf)

        # 1) 标点切句:强标点与弱标点统一看 min_chars(2026-11-19 修碎句)。
        #
        # 旧逻辑"见强标点就切"会把口语短句切成 2~5 字的碎片,
        # 每个碎片一次 EdgeTTS 请求 + 一次 waveOut open/close,
        # 句间停顿很明显,听起来一顿一顿。
        #
        # 新逻辑:标点处 buffer 长度 >= min_chars 才切。
        # 短句("好的。")会继续攒,和后半句合并成一句再播;
        # 流结束时 flush() 会把尾巴吐出来,不会丢。
        # 首句延迟只增加"等后半句 token"的时间(通常几百 ms),
        # 换来整句连贯,值得。
        for i, ch in enumerate(buf):
            if ch in _STRONG_PUNCTUATION or ch in _WEAK_PUNCTUATION:
                if (i + 1) >= self.min_chars:
                    # 包含标点本身
                    return i + 1

        # 2) 长度兜底:太长强制切(尽量切在最近的标点处,强标点优先)
        if n >= self.max_chars:
            # 从 max_chars 往前找最近的标点:先找强标点,再找弱标点
            for i in range(self.max_chars, 0, -1):
                if buf[i - 1] in _STRONG_PUNCTUATION:
                    return i
            for i in range(self.max_chars, 0, -1):
                if buf[i - 1] in _WEAK_PUNCTUATION:
                    return i
            return self.max_chars

        return None


async def split_sentences(
    token_stream: AsyncIterator[str],
    *,
    min_chars: int | None = None,
    max_chars: int | None = None,
) -> AsyncIterator[str]:
    """把 token 流切成句子流。

    Usage:
        async for sentence in split_sentences(llm_token_stream()):
            print(sentence)

    ## 参数从哪来

    ``min_chars`` / ``max_chars`` 留空 → 从 ``VoiceSettings`` 读
    (环境变量 ``SMARTBUTLER_VOICE_STREAM_MIN_CHARS`` /
    ``SMARTBUTLER_VOICE_STREAM_MAX_CHARS``,或项目根 ``.env``)。

    ⚠️ **在调用时解析,不在导入时**:
    - 单测可以显式传参覆盖(不受本机 .env 影响)
    - 运行时改 .env 后重启即生效,不需要动代码

    Args:
        token_stream: token 文本流。
        min_chars: 弱标点处切句的最小长度。None → 用配置值。
        max_chars: 强制切句的最大长度。None → 用配置值。

    Yields:
        一句一句的文本。
    """
    if min_chars is None or max_chars is None:
        settings = load_voice_settings()
        if min_chars is None:
            min_chars = settings.stream_min_chars
        if max_chars is None:
            max_chars = settings.stream_max_chars

    # ⚠️ 配置写反了(min > max)→ 强制切句逻辑会失效(切点永远在 min 之后)。
    #   这里兜底:保证 max 至少比 min 大一点。
    if max_chars <= min_chars:
        max_chars = min_chars + 1

    splitter = SentenceSplitter(min_chars=min_chars, max_chars=max_chars)
    async for token in token_stream:
        for sentence in splitter.feed(token):
            yield sentence
    for sentence in splitter.flush():
        yield sentence
