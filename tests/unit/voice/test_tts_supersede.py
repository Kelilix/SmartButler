"""端到端复现:"连问两个问题,管家依次回了两个答案"。

## 场景(2026-11-11 实测)

    15:32:29  "后天是星期几" 的 LLM 算完 → 开始播(10 秒)
    15:32:32  用户问"大后天是星期几" → 事件进队列
    15:32:40  "后天" 播完 → 才开始处理"大后天"
    15:32:56  "大后天" 播完

结果:管家依次回了两个答案,每个都慢了十几秒。

## 根因

EventBus 消费循环是串行 await 的,而 ``AnswerRouter.route()`` 会
``await adapter.push()`` —— 阻塞式播放把整个事件总线卡住了。

## 期望(修复后)

    "后天" 的 LLM 算完 → 投递到后台播 → 消费循环立即释放
    "大后天" 的事件立刻被处理 → LLM 算完 → 投递
    代次仲裁:第二条代次更大 → 打断第一条 → 用户只听到第二条 ✅
"""

from __future__ import annotations

import asyncio

import pytest

from smartbutler.server.adapters import ButlerReply
from smartbutler.voice.adapter.tts_output_adapter import TTSOutputAdapter
from smartbutler.voice.generation import GenerationTracker


class RecordingPlayer:
    """记录实际播了哪些内容。"""

    def __init__(self) -> None:
        self.played: list[str] = []
        self.interrupt_count = 0
        self._interrupted = False
        self._last_text = ""

    async def play(self, stream) -> None:
        async for _ in stream:
            if self._interrupted:
                break
            await asyncio.sleep(0.05)
        self.played.append(self._last_text)

    async def play_gated(self, stream) -> None:
        # 记录本轮播放的内容(TTS 把文本编码进字节流)
        chunks = []
        async for chunk in stream:
            chunks.append(chunk)
            if self._interrupted:
                break
            await asyncio.sleep(0.05)
        self._last_text = b"".join(chunks).decode("utf-8", errors="ignore")
        self.played.append(self._last_text)

    def interrupt(self) -> None:
        self.interrupt_count += 1
        self._interrupted = True

    async def close(self) -> None:
        pass


class TextTTS:
    """把内容编码进音频字节,方便断言播了哪条。"""

    def __init__(self, chunks: int = 10, delay: float = 0.05) -> None:
        self.chunks = chunks
        self.delay = delay
        self.calls: list[str] = []

    async def speak(self, text: str, voice=None):
        self.calls.append(text)
        for _ in range(self.chunks):
            await asyncio.sleep(self.delay)
            yield text.encode("utf-8")

    async def close(self) -> None:
        pass


class TestTwoQuestionsOneAnswer:
    """连问两个问题,只应回最后一个。"""

    @pytest.mark.asyncio
    async def test_second_question_supersedes_first(self) -> None:
        """⚠️ 核心回归:第二条代次更大 → 打断第一条,只播第二条。"""
        tracker = GenerationTracker()
        player = RecordingPlayer()
        tts = TextTTS(chunks=20, delay=0.05)
        adapter = TTSOutputAdapter(
            tts=tts,
            player=player,
            generation_tracker=tracker,
            blocking=False,
        )

        # 第一问
        gen1 = await tracker.issue()
        await adapter.push(_reply("后天是星期几", gen1))
        await asyncio.sleep(0.2)  # 让第一条开始播

        # 第二问(用户继续追问)
        gen2 = await tracker.issue()
        await adapter.push(_reply("大后天是星期几", gen2))
        await asyncio.sleep(0.3)

        # 第二条应打断第一条
        assert player.interrupt_count >= 1, "第二条应打断第一条"
        # 最后播的是第二条(用户听到的最终答案)
        assert player.played, "应该至少播了一条"
        assert "大后天是星期几" in player.played[-1], (
            f"最后播的应是第二条,实际: {player.played}"
        )
        # 第一条被打断 → 播出的内容应**少于**完整内容
        # (TTS 每 chunk 重复整个文本,所以按 chunk 数比)
        if len(player.played) >= 2:
            first = player.played[0]
            assert len(first) < len("后天是星期几") * 20, (
                f"第一条不该完整播完(20 chunk),实际: {first!r}"
            )

        await adapter.close()

    @pytest.mark.asyncio
    async def test_push_latency_not_blocked_by_playback(self) -> None:
        """⚠️ 核心回归:第二条 push() 的延迟不该受第一条播放影响。"""
        tracker = GenerationTracker()
        player = RecordingPlayer()
        tts = TextTTS(chunks=100, delay=0.05)  # 模拟长音频(5 秒)
        adapter = TTSOutputAdapter(
            tts=tts,
            player=player,
            generation_tracker=tracker,
            blocking=False,
        )

        gen1 = await tracker.issue()
        await adapter.push(_reply("第一条", gen1))
        await asyncio.sleep(0.2)

        gen2 = await tracker.issue()
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        await adapter.push(_reply("第二条", gen2))
        elapsed = loop.time() - t0

        assert elapsed < 0.5, (
            f"第二条 push() 阻塞了 {elapsed:.2f}s —— 播放阻塞了事件处理"
        )

        await adapter.close()

    @pytest.mark.asyncio
    async def test_event_bus_not_blocked_by_playback(self) -> None:
        """⚠️ 核心回归:模拟 EventBus 串行消费,验证不会被播放卡住。

        这是最贴近真实场景的验证:一个串行的消费者循环里
        连续处理两个事件,第二个的处理延迟不应该被第一个的播放拖慢。
        """
        tracker = GenerationTracker()
        player = RecordingPlayer()
        tts = TextTTS(chunks=100, delay=0.05)
        adapter = TTSOutputAdapter(
            tts=tts,
            player=player,
            generation_tracker=tracker,
            blocking=False,
        )

        # 模拟 EventBus._consume_loop 的串行处理
        queue: asyncio.Queue = asyncio.Queue()

        async def consume() -> list[float]:
            """消费事件,记录每个事件的处理延迟。"""
            delays: list[float] = []
            while True:
                item = await queue.get()
                if item is None:
                    break
                text, gen = item
                t0 = asyncio.get_running_loop().time()
                reply = _reply(text, gen)
                await adapter.push(reply)
                delays.append(asyncio.get_running_loop().time() - t0)
            return delays

        consumer = asyncio.create_task(consume())

        # 第一个事件
        gen1 = await tracker.issue()
        await queue.put(("后天", gen1))
        await asyncio.sleep(0.2)

        # 第二个事件(此时第一个还在播)
        gen2 = await tracker.issue()
        await queue.put(("大后天", gen2))
        await asyncio.sleep(0.2)

        await queue.put(None)
        delays = await asyncio.wait_for(consumer, timeout=3)

        assert len(delays) == 2, f"应处理 2 个事件,实际 {len(delays)}"
        assert delays[1] < 0.5, (
            f"第二个事件处理延迟 {delays[1]:.2f}s —— 被前一个的播放卡住了"
        )

        await adapter.close()


def _reply(text: str, generation: int) -> ButlerReply:
    return ButlerReply(
        content=text,
        user_id="u1",
        source="proactive",
        metadata={"generation": generation},
    )
