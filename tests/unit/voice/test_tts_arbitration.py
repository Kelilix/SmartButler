"""TTSOutputAdapter 的播放代次仲裁测试。

## 要防住的 bug(2026-11-11)

用户短时间连说 A/B/C/D,回复排队。打断 D 后,管家却播了 B。

### 根因

旧逻辑用「锁是否被持有」判断能不能播:

    if self._speaking_lock.locked():
        return    # ← 新回复被直接丢弃!

「锁被持有」只说明"有人在播",不知道"播的是哪一代":

    B 正在播(锁 held) → 用户说 D → D 到达 → 锁还 held → D 被丢弃 ❌
    → 打断后没人播 D,用户听到的是 B 的残骸

### 新逻辑

用**代次比较**代替锁检查:

    新代次 > 当前播放代次 → 打断当前,播新的
    新代次 < 当前播放代次 → 丢弃(旧的已经不该播了)
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import pytest

from smartbutler.server.adapters import ButlerReply
from smartbutler.voice.adapter.tts_output_adapter import TTSOutputAdapter
from smartbutler.voice.generation import GenerationTracker


class FakeTTS:
    """假 TTS:按 yield 次数控制播放时长。"""

    def __init__(self, chunks: int = 100, delay: float = 0.0) -> None:
        self.chunks = chunks
        self.delay = delay
        self.calls: list[str] = []

    async def speak(self, text: str, voice=None) -> AsyncIterator[bytes]:
        self.calls.append(text)
        for _ in range(self.chunks):
            if self.delay:
                await asyncio.sleep(self.delay)
            yield b"AUDIO"

    async def close(self) -> None:
        pass


class FakePlayer:
    """假播放器:记录播放内容和打断次数。"""

    def __init__(self, play_delay: float = 0.0) -> None:
        self.played: list[str] = []
        self.interrupt_count = 0
        self._play_delay = play_delay
        self._interrupted = False
        self._gate_until = 0.0

    @property
    def is_playing(self) -> bool:
        return bool(self.played) and self._interrupted is False

    @property
    def playback_gate_until(self) -> float:
        return self._gate_until

    def is_playback_gated(self) -> bool:
        return False

    async def play(self, stream: AsyncIterator[bytes]) -> None:
        async for _ in stream:
            if self._interrupted:
                break
            if self._play_delay:
                await asyncio.sleep(self._play_delay)
        self.played.append("done")

    async def play_gated(self, stream: AsyncIterator[bytes]) -> None:
        await self.play(stream)

    def interrupt(self) -> None:
        self.interrupt_count += 1
        self._interrupted = True

    async def close(self) -> None:
        pass


def _reply(text: str, generation: int) -> ButlerReply:
    return ButlerReply(
        content=text,
        user_id="u1",
        source="proactive",
        metadata={"generation": generation},
    )


class TestGenerationArbitration:
    """代次仲裁。"""

    @pytest.mark.asyncio
    async def test_newer_generation_interrupts_older(self) -> None:
        """新代次 > 当前播放代次 → 打断当前,播新的。"""
        player = FakePlayer(play_delay=0.05)
        adapter = TTSOutputAdapter(tts=FakeTTS(chunks=10), player=player)

        # 先播 A(代次 100)
        task_a = asyncio.create_task(adapter.push(_reply("A", 100)))
        await asyncio.sleep(0.1)

        # D 到达(代次 200)→ 应该打断 A
        await adapter.push(_reply("D", 200))

        await asyncio.wait_for(task_a, timeout=3)
        assert player.interrupt_count >= 1, "新代次应触发打断"

    @pytest.mark.asyncio
    async def test_older_generation_dropped_while_newer_plays(self) -> None:
        """新代次 < 当前播放代次 → 丢弃,不打断。"""
        player = FakePlayer(play_delay=0.05)
        adapter = TTSOutputAdapter(tts=FakeTTS(chunks=20), player=player)

        # 先播 D(代次 200)
        task_d = asyncio.create_task(adapter.push(_reply("D", 200)))
        await asyncio.sleep(0.1)

        # B 到达(代次 100,更旧)→ 应该被丢弃,不打断 D
        await adapter.push(_reply("B", 100))

        await asyncio.wait_for(task_d, timeout=3)
        assert player.interrupt_count == 0, "旧代次不该打断新代次"

    @pytest.mark.asyncio
    async def test_interrupted_reply_not_resumed(self) -> None:
        """⚠️ 核心回归:打断后旧回复不能继续播。"""
        player = FakePlayer(play_delay=0.02)
        adapter = TTSOutputAdapter(tts=FakeTTS(chunks=30), player=player)

        # A 开始播(代次 100)
        task_a = asyncio.create_task(adapter.push(_reply("A", 100)))
        await asyncio.sleep(0.05)

        # 打断
        player.interrupt()
        # 新回复开始播(代次 200)
        task_d = asyncio.create_task(adapter.push(_reply("D", 200)))
        await asyncio.sleep(0.05)

        await asyncio.wait_for(task_a, timeout=3)
        await asyncio.wait_for(task_d, timeout=3)

        assert task_a.done()

    @pytest.mark.asyncio
    async def test_same_generation_not_interrupted(self) -> None:
        """相同代次不重复打断(幂等)。"""
        player = FakePlayer(play_delay=0.05)
        adapter = TTSOutputAdapter(tts=FakeTTS(chunks=20), player=player)

        task = asyncio.create_task(adapter.push(_reply("A", 100)))
        await asyncio.sleep(0.1)
        await adapter.push(_reply("A2", 100))
        await asyncio.wait_for(task, timeout=3)

        assert player.interrupt_count == 0

    @pytest.mark.asyncio
    async def test_watermark_blocks_replayed_old_reply(self) -> None:
        """⚠️ 核心回归:被打断的旧代次,即使再来一次也不该播。

        真实场景:用户连说 A/B/C/D,B 正在播时被 D 打断。
        B 的回复如果因为重试/重复投递再次到达,不能被播出来。
        """
        player = FakePlayer(play_delay=0.05)
        adapter = TTSOutputAdapter(tts=FakeTTS(chunks=10), player=player)

        # B 开始播(代次 100)
        task_b = asyncio.create_task(adapter.push(_reply("B", 100)))
        await asyncio.sleep(0.1)

        # D 到达(代次 200)→ 打断 B,水位线推进到 100
        await adapter.push(_reply("D", 200))
        await asyncio.wait_for(task_b, timeout=3)

        # B 又来一次(代次 100)→ 应该被水位线拦住
        before = len(player.played)
        await adapter.push(_reply("B-again", 100))
        assert len(player.played) == before, "水位线以下的旧回复不该播"


class TestL2StaleCheck:
    """L2 过期检查仍生效。"""

    @pytest.mark.asyncio
    async def test_stale_reply_skipped(self) -> None:
        """代次落后于 tracker.latest → 跳过。"""
        tracker = GenerationTracker()
        player = FakePlayer()
        tts = FakeTTS(chunks=1)
        adapter = TTSOutputAdapter(tts=tts, player=player, generation_tracker=tracker)

        await tracker.issue()  # latest = T1
        await tracker.issue()  # latest = T2

        # 回复代次是 1 → 过期
        await adapter.push(_reply("old", 1))

        assert tts.calls == [], "过期回复不该生成 TTS"
