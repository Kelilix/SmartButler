"""流式播报的测试(2026-11-12)。

## 目标

LLM 整段返回 ~2100ms,但**首 token 只要 ~300~500ms**。
流式让第一句话能早 ~1.5 秒开始播。

## 关键约束

- EdgeTTS 只接受**完整文本** → 必须按句切分,不能逐字播。
- 流式播报要独占播放锁,句子之间不能被别的播报抢走。
- 代次过期要立刻中止,不能把后面的句子继续念出来。
- **LLM 不会并行** —— 同一个请求、同一轮对话、严格串行。
"""

from __future__ import annotations

import asyncio

import pytest

from smartbutler.voice.adapter.sentence_splitter import SentenceSplitter, split_sentences
from smartbutler.voice.adapter.tts_output_adapter import TTSOutputAdapter
from smartbutler.voice.generation import GenerationTracker


class TestSentenceSplitter:
    """分句器。"""

    def test_strong_punctuation_splits_immediately(self) -> None:
        """强标点攒够长度才切(2026-11-19 修碎句:短句合并)。"""
        splitter = SentenceSplitter(min_chars=5)
        result = splitter.feed("今天天气不错。")
        assert result == ["今天天气不错。"]

    def test_short_sentences_merge_until_min_chars(self) -> None:
        """短句不碎:长度不够时强标点也不切,攒够后合并。"""
        splitter = SentenceSplitter(min_chars=10, max_chars=120)
        assert splitter.feed("好的。") == []
        result = splitter.feed("我马上帮你查一下。")
        assert result == ["好的。我马上帮你查一下。"]
        assert splitter.flush() == []

    def test_weak_punctuation_waits_for_min_chars(self) -> None:
        """弱标点不足长度不切。"""
        splitter = SentenceSplitter(min_chars=12)
        assert splitter.feed("好的，") == []

    def test_weak_punctuation_splits_when_long_enough(self) -> None:
        """弱标点够了长度就切。"""
        splitter = SentenceSplitter(min_chars=10)
        result = splitter.feed("我先看一下今天的日程安排，")
        assert result == ["我先看一下今天的日程安排，"]

    def test_max_chars_forces_split(self) -> None:
        """太长强制切,避免迟迟不播。

        注意:``feed()`` 会**保留尾部缓冲**(不足 max_chars 的部分),
        要等 ``flush()`` 才吐出来 —— 所以完整文本要拼 feed+flush。
        """
        splitter = SentenceSplitter(max_chars=20, min_chars=100)
        result = splitter.feed("一" * 50)
        # 50 字在 max_chars=20 下会被切成多段,每段不超过 20
        assert len(result) >= 2, f"太长必须切多段:{result}"
        assert all(len(s) <= 20 for s in result), f"每段不能超长:{result}"

        # feed + flush 合起来不能丢字
        tail = splitter.flush()
        assert "".join(result + tail) == "一" * 50, "不能丢字"

    def test_flush_returns_tail(self) -> None:
        """流结束的尾巴要吐出来。"""
        splitter = SentenceSplitter()
        splitter.feed("你好")
        assert splitter.flush() == ["你好"]
        assert splitter.flush() == []

    @pytest.mark.asyncio
    async def test_split_sentences_stream(self) -> None:
        """token 流 → 句子流(短句在 min_chars 下合并)。"""

        async def tokens():
            for t in ["今天", "是", "星期", "三。", "明天", "会", "下雨", "。"]:
                yield t

        out = [s async for s in split_sentences(tokens(), min_chars=5, max_chars=60)]
        assert out == ["今天是星期三。", "明天会下雨。"]

    async def test_split_sentences_short_merge(self) -> None:
        """短句默认合并成一句(修碎句的核心用例)。"""

        async def tokens():
            for t in ["今天", "是", "星期", "三。", "明天", "会", "下雨", "。"]:
                yield t

        out = [s async for s in split_sentences(tokens(), min_chars=30, max_chars=120)]
        assert out == ["今天是星期三。明天会下雨。"]

    @pytest.mark.asyncio
    async def test_split_sentences_no_punctuation(self) -> None:
        """整段没有标点 → 流结束时也要吐出来。"""

        async def tokens():
            yield "完全没有标点的回答"

        out = [s async for s in split_sentences(tokens())]
        assert out == ["完全没有标点的回答"]


class TestSentenceSplitterConfig:
    """分句参数走配置(.env / 环境变量)。"""

    def test_settings_defaults(self, monkeypatch) -> None:
        """配置有默认值,不用配也能跑。

        ⚠️ 不能断言绝对值 —— 本机 .env / 环境变量可能已经改过
        (比如实测后调过)。这里只验证"字段存在 + 取值合法"。
        """
        from smartbutler.config.voice import VoiceSettings

        # 显式构造,绕开本机 .env
        settings = VoiceSettings(_env_file=None)
        assert settings.stream_min_chars == 30
        assert settings.stream_max_chars == 120

    def test_settings_read_from_env(self, monkeypatch) -> None:
        """⚠️ 核心:环境变量能覆盖默认值。"""
        from smartbutler.config.voice import load_voice_settings

        monkeypatch.setenv("SMARTBUTLER_VOICE_STREAM_MIN_CHARS", "25")
        monkeypatch.setenv("SMARTBUTLER_VOICE_STREAM_MAX_CHARS", "100")

        settings = load_voice_settings()
        assert settings.stream_min_chars == 25
        assert settings.stream_max_chars == 100

    @pytest.mark.asyncio
    async def test_split_uses_config_when_not_given(self, monkeypatch) -> None:
        """⚠️ 核心:不传参 → 用配置值。"""
        monkeypatch.setenv("SMARTBUTLER_VOICE_STREAM_MIN_CHARS", "25")
        monkeypatch.setenv("SMARTBUTLER_VOICE_STREAM_MAX_CHARS", "100")

        async def tokens():
            yield "我先看一下今天的日程安排，"
            yield "然后告诉你。"

        out = [s async for s in split_sentences(tokens())]

        # min_chars=25 > 13 字 → 逗号处不切,攒到句号
        assert out == ["我先看一下今天的日程安排，然后告诉你。"]

    @pytest.mark.asyncio
    async def test_explicit_params_override_config(self, monkeypatch) -> None:
        """⚠️ 核心:显式传参优先于配置(单测要能覆盖本机 .env)。"""
        monkeypatch.setenv("SMARTBUTLER_VOICE_STREAM_MIN_CHARS", "25")

        async def tokens():
            yield "我先看一下今天的日程安排，"

        out = [s async for s in split_sentences(tokens(), min_chars=5, max_chars=60)]

        # 显式 min_chars=5 → 逗号处切(13 字 >= 5)
        assert out == ["我先看一下今天的日程安排，"]

    @pytest.mark.asyncio
    async def test_min_greater_than_max_is_clamped(self, monkeypatch) -> None:
        """⚠️ 核心:配置写反了(min > max)→ 兜底,不崩。"""
        monkeypatch.setenv("SMARTBUTLER_VOICE_STREAM_MIN_CHARS", "100")
        monkeypatch.setenv("SMARTBUTLER_VOICE_STREAM_MAX_CHARS", "10")

        async def tokens():
            yield "这是一段没有任何标点的文字内容"

        out = [s async for s in split_sentences(tokens())]

        # 不能空(切点永远找不到会导致整段都不播)
        assert out, "min > max 时也必须能切出句子"
        assert "".join(out) == "这是一段没有任何标点的文字内容"


class _RecordingTTS:
    """记录被送去做 TTS 的文本。"""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def speak(self, text: str, voice=None):
        self.calls.append(text)
        yield text.encode("utf-8")

    async def close(self) -> None:
        pass


class _RecordingPlayer:
    """记录播了什么。"""

    def __init__(self) -> None:
        self.played: list[str] = []
        self.interrupt_count = 0
        self._interrupted = False

    async def play(self, stream) -> None:
        chunks = []
        async for chunk in stream:
            chunks.append(chunk)
            if self._interrupted:
                break
            await asyncio.sleep(0.01)
        self.played.append(b"".join(chunks).decode("utf-8", errors="ignore"))

    async def play_gated(self, stream) -> None:
        await self.play(stream)

    def interrupt(self) -> None:
        self.interrupt_count += 1
        self._interrupted = True

    async def close(self) -> None:
        pass


class TestPushStream:
    """TTSOutputAdapter.push_stream。"""

    @pytest.mark.asyncio
    async def test_sentences_are_spoken_in_order(self) -> None:
        """句子按顺序播。"""
        tts = _RecordingTTS()
        player = _RecordingPlayer()
        adapter = TTSOutputAdapter(tts=tts, player=player)

        async def sentences():
            yield "第一句。"
            yield "第二句。"
            yield "第三句。"

        await adapter.push_stream(sentences())

        assert tts.calls == ["第一句。", "第二句。", "第三句。"]
        assert len(player.played) == 3

    @pytest.mark.asyncio
    async def test_stale_generation_stops_early(self) -> None:
        """⚠️ 核心:代次过期 → 立刻停,不再念后面的句子。"""
        tracker = GenerationTracker()
        tts = _RecordingTTS()
        player = _RecordingPlayer()
        adapter = TTSOutputAdapter(
            tts=tts, player=player, generation_tracker=tracker
        )

        gen = await tracker.issue()

        async def sentences():
            yield "第一句。"
            # 用户插嘴了 → 代次推进
            await tracker.issue()
            yield "第二句。"
            yield "第三句。"

        await adapter.push_stream(sentences(), generation=gen)

        # 第二句开始前就该发现过期
        assert "第二句。" not in tts.calls, f"过期后不该继续播:{tts.calls}"

    @pytest.mark.asyncio
    async def test_fresh_generation_all_spoken(self) -> None:
        """代次没变 → 全播。"""
        tracker = GenerationTracker()
        tts = _RecordingTTS()
        player = _RecordingPlayer()
        adapter = TTSOutputAdapter(
            tts=tts, player=player, generation_tracker=tracker
        )

        gen = await tracker.issue()

        async def sentences():
            yield "第一句。"
            yield "第二句。"

        await adapter.push_stream(sentences(), generation=gen)

        assert tts.calls == ["第一句。", "第二句。"]

    @pytest.mark.asyncio
    async def test_empty_sentences_skipped(self) -> None:
        """空句跳过。"""
        tts = _RecordingTTS()
        player = _RecordingPlayer()
        adapter = TTSOutputAdapter(tts=tts, player=player)

        async def sentences():
            yield ""
            yield "   "
            yield "有效内容。"

        await adapter.push_stream(sentences())

        assert tts.calls == ["有效内容。"]

    @pytest.mark.asyncio
    async def test_no_player_consumes_stream(self) -> None:
        """没有播放器 → 消费掉流,不让上游悬挂。"""
        tts = _RecordingTTS()
        adapter = TTSOutputAdapter(tts=tts, player=None)

        consumed = []

        async def sentences():
            for s in ["一。", "二。"]:
                consumed.append(s)
                yield s

        await adapter.push_stream(sentences())

        assert consumed == ["一。", "二。"], "流必须被消费掉"

    @pytest.mark.asyncio
    async def test_stream_holds_lock_continuously(self) -> None:
        """⚠️ 核心:整个流期间持播放锁,句子之间不会被抢。"""
        tts = _RecordingTTS()
        player = _RecordingPlayer()
        adapter = TTSOutputAdapter(tts=tts, player=player)

        lock_held_during = []

        async def sentences():
            for i in range(3):
                lock_held_during.append(adapter._speaking_lock.locked())
                yield f"第{i}句。"

        await adapter.push_stream(sentences())

        assert all(lock_held_during), (
            f"句子之间播放锁必须一直持有:{lock_held_during}"
        )
        assert not adapter._speaking_lock.locked(), "流结束后要释放锁"

    @pytest.mark.asyncio
    async def test_playing_generation_cleared_after_stream(self) -> None:
        """流结束后播放代次要清空。"""
        tracker = GenerationTracker()
        tts = _RecordingTTS()
        player = _RecordingPlayer()
        adapter = TTSOutputAdapter(
            tts=tts, player=player, generation_tracker=tracker
        )

        gen = await tracker.issue()

        async def sentences():
            yield "内容。"

        await adapter.push_stream(sentences(), generation=gen)

        assert adapter._playing_generation == 0


class TestPushStreamNonBlocking:
    """非阻塞流式播报。"""

    @pytest.mark.asyncio
    async def test_returns_immediately(self) -> None:
        """⚠️ 核心:非阻塞模式必须立刻返回,不等播完。"""
        tts = _RecordingTTS()
        player = _RecordingPlayer()
        adapter = TTSOutputAdapter(tts=tts, player=player)

        async def sentences():
            yield "第一句。"
            yield "第二句。"

        start = asyncio.get_running_loop().time()
        await adapter.push_stream(sentences(), non_blocking=True)
        elapsed = asyncio.get_running_loop().time() - start

        assert elapsed < 0.1, f"非阻塞模式等了 {elapsed:.2f}s,说明还在同步播"

    @pytest.mark.asyncio
    async def test_background_task_actually_plays(self) -> None:
        """⚠️ 核心:丢到后台的任务真的会把内容播出去。"""
        tts = _RecordingTTS()
        player = _RecordingPlayer()
        adapter = TTSOutputAdapter(tts=tts, player=player)

        async def sentences():
            yield "后台播的内容。"

        await adapter.push_stream(sentences(), non_blocking=True)

        # 等后台任务跑完
        for _ in range(50):
            if tts.calls:
                break
            await asyncio.sleep(0.01)

        assert tts.calls == ["后台播的内容。"], f"后台没播:{tts.calls}"

    @pytest.mark.asyncio
    async def test_background_task_tracked(self) -> None:
        """后台任务要被追踪(否则被 GC 掉)。"""
        tts = _RecordingTTS()
        player = _RecordingPlayer()
        adapter = TTSOutputAdapter(tts=tts, player=player)

        async def sentences():
            yield "内容。"

        await adapter.push_stream(sentences(), non_blocking=True)

        assert len(adapter._background_tasks) >= 1, "后台任务必须被追踪"

    @pytest.mark.asyncio
    async def test_stream_drained_on_cancel(self) -> None:
        """⚠️ 核心:后台任务被取消 → 上游流必须被抽干(否则协程泄漏)。"""
        consumed: list[str] = []

        async def sentences():
            try:
                for s in ["甲。", "乙。", "丙。"]:
                    consumed.append(s)
                    yield s
                    await asyncio.sleep(10)
            finally:
                drained.append(True)

        drained: list[bool] = []

        tts = _RecordingTTS()
        player = _RecordingPlayer()
        adapter = TTSOutputAdapter(tts=tts, player=player)

        await adapter.push_stream(sentences(), non_blocking=True)
        await asyncio.sleep(0.05)

        # 取消所有后台任务
        for task in list(adapter._background_tasks):
            task.cancel()
        await asyncio.gather(*adapter._background_tasks, return_exceptions=True)

        assert drained, "上游流必须被抽干(generator 的 finally 要跑)"
