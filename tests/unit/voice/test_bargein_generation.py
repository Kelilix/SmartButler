"""VoiceAdapter 打断时推进代次号的测试。

## 要防住的 bug(2026-11-11)

用户在管家说话时插嘴:

    T0  用户开始插嘴(管家正在播 B)
    T1  🛑 打断触发 → waveOutReset,B 的音频停了
    T2  ⬜ **2~3 秒空窗**(用户还在说话,ASR 还没出结果)
    T3  用户说完 → _flush_buffer → 签发 D 的代次

在 T2 这个窗口里,代次号**还是旧的** → 队列里和 LLM 处理中的
旧回复(C 等)检查代次时发现"我still是最新的" → **照播不误** ❌

用户看到的现象:"打断后管家播的是 B 而不是 D,D 又进队列排队了"。

## 修复

打断确认的**那一刻**就签发新代次 → 所有在途旧回复立即作废。
"""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from smartbutler.voice.adapter.voice_adapter import VoiceAdapter
from smartbutler.voice.generation import GenerationTracker


class FakePlayer:
    """假播放器。"""

    def __init__(self) -> None:
        self.interrupt_count = 0
        self._playing = False

    @property
    def is_playing(self) -> bool:
        return self._playing

    def is_playback_gated(self) -> bool:
        return self._playing

    def interrupt(self) -> None:
        self.interrupt_count += 1
        self._playing = False

    async def play(self, stream):  # pragma: no cover - 未使用
        async for _ in stream:
            pass

    async def play_gated(self, stream):  # pragma: no cover - 未使用
        await self.play(stream)

    async def close(self) -> None:
        pass


def _make_adapter(player: FakePlayer) -> VoiceAdapter:
    """造一个最小可用的 VoiceAdapter(不接麦克风)。"""
    adapter = VoiceAdapter.__new__(VoiceAdapter)
    adapter._generation = GenerationTracker()
    adapter._last_generation = 0
    adapter._player = player
    adapter._interrupt_event = asyncio.Event()
    adapter._barge_in_enabled = True
    adapter._barge_in_energy_ratio = 3.0
    adapter._barge_in_min_rms = 0.1
    adapter._barge_in_trigger_chunks = 3
    adapter._barge_in_baseline_alpha = 0.05
    adapter._echo_baseline_rms = 0.0
    adapter._barge_in_streak = 0
    adapter._barge_in_fired = False
    return adapter


class TestBargeInGeneration:
    """打断推进代次号。"""

    @pytest.mark.asyncio
    async def test_barge_in_advances_generation(self) -> None:
        """⚠️ 核心回归:打断后代次号必须推进。"""
        player = FakePlayer()
        adapter = _make_adapter(player)

        # 先有一个代次(代表之前的发言)
        gen_before = await adapter._generation.issue()
        adapter._last_generation = gen_before

        # 模拟管家正在播 → 用户插嘴
        player._playing = True
        adapter._echo_baseline_rms = 0.05  # 已有回声基线

        # 连续 3 块高能量 → 触发打断
        loud = np.full(1600, 0.5, dtype=np.float32)
        for _ in range(3):
            await adapter._maybe_trigger_barge_in(loud, is_speech=True)

        gen_after = adapter._generation.latest_seq()
        assert gen_after > gen_before, (
            f"打断后代次号应推进: {gen_before} → {gen_after}"
        )
        assert adapter._last_generation == gen_after, (
            "_last_generation 必须同步更新,否则 backchannel 会复用旧代次"
        )
        assert player.interrupt_count == 1, "应调用 player.interrupt()"

    @pytest.mark.asyncio
    async def test_barge_in_invalidates_inflight_reply(self) -> None:
        """打断后,在途回复应被判为过期(L2)。"""
        player = FakePlayer()
        adapter = _make_adapter(player)
        tracker = adapter._generation

        gen_inflight = await tracker.issue()  # B 的回复正在算
        assert not tracker.is_stale(gen_inflight)

        player._playing = True
        adapter._echo_baseline_rms = 0.05
        loud = np.full(1600, 0.5, dtype=np.float32)
        for _ in range(3):
            await adapter._maybe_trigger_barge_in(loud, is_speech=True)

        # B 的回复现在应过期 → 不会被播出
        assert tracker.is_stale(gen_inflight), "打断后旧回复应立即过期"

    @pytest.mark.asyncio
    async def test_barge_in_invalidates_queued_event(self) -> None:
        """打断后,队列里的旧事件应被丢弃(L1)。"""
        player = FakePlayer()
        adapter = _make_adapter(player)
        tracker = adapter._generation

        gen_queued = await tracker.issue()  # C 还在队列里

        player._playing = True
        adapter._echo_baseline_rms = 0.05
        loud = np.full(1600, 0.5, dtype=np.float32)
        for _ in range(3):
            await adapter._maybe_trigger_barge_in(loud, is_speech=True)

        assert tracker.is_stale(gen_queued), "打断后队列里的旧事件应过期"

    @pytest.mark.asyncio
    async def test_no_barge_in_when_not_playing(self) -> None:
        """不在播报时,高能量不触发打断(也不算代次推进)。"""
        player = FakePlayer()
        adapter = _make_adapter(player)
        gen_before = await adapter._generation.issue()

        player._playing = False  # 没在播
        loud = np.full(1600, 0.5, dtype=np.float32)
        for _ in range(3):
            await adapter._maybe_trigger_barge_in(loud, is_speech=True)

        assert adapter._generation.latest_seq() == gen_before
        assert player.interrupt_count == 0

    @pytest.mark.asyncio
    async def test_barge_in_fires_only_once(self) -> None:
        """同一次插嘴只触发一次打断(不重复推进代次)。"""
        player = FakePlayer()
        adapter = _make_adapter(player)
        await adapter._generation.issue()

        player._playing = True
        adapter._echo_baseline_rms = 0.05
        loud = np.full(1600, 0.5, dtype=np.float32)
        for _ in range(6):
            await adapter._maybe_trigger_barge_in(loud, is_speech=True)

        assert player.interrupt_count == 1, "同一次插嘴只打断一次"
