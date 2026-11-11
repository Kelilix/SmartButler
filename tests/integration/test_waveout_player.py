"""waveOut 播放器的真实设备冒烟测试(需要 Windows + 音频设备)。

这个测试会真的发声,标记为 ``@pytest.mark.integration``。
"""

from __future__ import annotations

import asyncio
import math
import struct
import time

import pytest

from smartbutler.voice.player.pcm import decode_to_pcm
from smartbutler.voice.player.waveout_player import WaveOutAudioPlayer


def _make_wav(sample_rate: int = 22050, seconds: float = 2.0) -> bytes:
    """造一段单声道 WAV(440Hz 正弦)。"""
    import io
    import wave

    n = int(sample_rate * seconds)
    pcm = b"".join(
        struct.pack("<h", int(20000 * math.sin(2 * math.pi * 440 * i / sample_rate)))
        for i in range(n)
    )
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buf.getvalue()


async def _stream(data: bytes, delay: float = 0.0):
    if delay:
        await asyncio.sleep(delay)
    yield data


@pytest.mark.integration
@pytest.mark.asyncio
async def test_waveout_plays_without_error() -> None:
    """能正常播完(不验证声音,只验证不抛异常)。"""
    player = WaveOutAudioPlayer()
    await player.play(_stream(_make_wav(seconds=1.0)))
    assert not player.is_playing


@pytest.mark.integration
@pytest.mark.asyncio
async def test_waveout_interrupt_stops_early() -> None:
    """打断能让播放提前结束(不等播完)。"""
    player = WaveOutAudioPlayer()
    wav = _make_wav(seconds=5.0)

    async def player_task() -> None:
        await player.play(_stream(wav))

    task = asyncio.create_task(player_task())
    await asyncio.sleep(0.6)  # 等它开始播
    assert player.is_playing

    t0 = time.monotonic()
    player.interrupt()
    await asyncio.wait_for(task, timeout=3.0)
    elapsed = time.monotonic() - t0

    # 5 秒的音频被打断后应该很快结束
    assert elapsed < 1.0, f"打断后应立即结束,实际耗时 {elapsed:.2f}s"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_waveout_interrupt_before_play_does_nothing() -> None:
    """播放前打断 → 直接放弃,不报错。"""
    player = WaveOutAudioPlayer()
    player.interrupt()
    await player.play(_stream(_make_wav(seconds=1.0)))
    assert not player.is_playing


def test_decode_to_pcm_wav() -> None:
    """WAV → PCM 转换正确。"""
    pcm = decode_to_pcm(_make_wav(sample_rate=22050, seconds=0.5), target_sample_rate=22050)
    assert pcm.sample_rate == 22050
    assert pcm.duration_ms == pytest.approx(500, abs=50)
    assert len(pcm.data) % 2 == 0
