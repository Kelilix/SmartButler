"""waveOut 播放器的数据完整性测试(不依赖真实声卡)。

核心回归:**首字不能被吞掉**。

2026-11-11 的 bug:预缓冲逻辑写成
    ``while offset < total and offset < priming_bytes: offset += block_bytes``
这只是移动了 offset,前 priming_bytes 的音频**从没写进 waveOut**
→ 每次播放都丢掉开头 200ms → 「先(xian)」只听到「an」。

本测试用 Fake 设备记录写入的字节数,断言**总字节数 == 输入总字节数**。
"""

from __future__ import annotations

import asyncio
import io
import math
import struct
import wave

import pytest

from smartbutler.voice.player.waveout_player import WaveOutAudioPlayer


def _make_wav(sample_rate: int = 22050, seconds: float = 1.0) -> bytes:
    n = int(sample_rate * seconds)
    pcm = b"".join(
        struct.pack("<h", int(15000 * math.sin(2 * math.pi * 440 * i / sample_rate)))
        for i in range(n)
    )
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buf.getvalue()


class _FakeDevice:
    """记录写入内容的假 waveOut 设备。"""

    def __init__(self, fmt, header_count: int) -> None:
        self.fmt = fmt
        self.header_count = header_count
        self.written: list[bytes] = []
        self.reset_called = 0

    def write(self, pcm: bytes, index: int) -> int:
        self.written.append(pcm)
        return len(pcm)

    def unprepare(self, index: int) -> bool:
        return True  # 永远"已播完" → 不会阻塞

    def reset(self) -> None:
        self.reset_called += 1

    def close(self) -> None:
        pass

    @property
    def total_bytes(self) -> int:
        return sum(len(c) for c in self.written)


@pytest.fixture
def fake_device(monkeypatch: pytest.MonkeyPatch):
    """把 WaveOutDevice.open 换成假设备。"""
    from smartbutler.voice.player import waveout_player

    devices: list[_FakeDevice] = []

    def fake_open(fmt, *, header_count: int = 4):
        dev = _FakeDevice(fmt, header_count)
        devices.append(dev)
        return dev

    monkeypatch.setattr(waveout_player, "WaveOutDevice", type("M", (), {
        "open": staticmethod(fake_open),
    }))
    return devices


async def _stream(data: bytes):
    yield data


class TestDataIntegrity:
    """数据完整性 —— 首字不能丢。"""

    @pytest.mark.asyncio
    async def test_all_bytes_written(self, fake_device) -> None:
        """⚠️ 核心回归:写入 waveOut 的字节数必须等于输入字节数。"""
        player = WaveOutAudioPlayer(priming_ms=200, block_ms=100)
        wav = _make_wav(seconds=1.0)

        await player.play(_stream(wav))

        assert len(fake_device) == 1
        dev = fake_device[0]
        # WAV 有 44 字节头,PCM 部分 = 22050 samples * 2 bytes = 44100
        expected_pcm = 22050 * 2
        assert dev.total_bytes == expected_pcm, (
            f"写入字节数 {dev.total_bytes} != 期望 {expected_pcm},"
            f"差 {expected_pcm - dev.total_bytes} 字节(= 首字被吞的量)"
        )

    @pytest.mark.asyncio
    async def test_no_gap_in_written_bytes(self, fake_device) -> None:
        """写入的块必须**连续无缺口** —— 不能跳过开头。"""
        player = WaveOutAudioPlayer(priming_ms=200, block_ms=100)
        wav = _make_wav(seconds=1.0)

        await player.play(_stream(wav))

        dev = fake_device[0]
        # 每块都应该是 block_bytes(除最后一块)
        assert len(dev.written) >= 10, f"块数太少: {len(dev.written)}"
        # 第一块必须非空
        assert len(dev.written[0]) > 0
        # 中间块大小一致
        sizes = {len(c) for c in dev.written[:-1]}
        assert len(sizes) == 1, f"块大小不一致: {sizes}"

    @pytest.mark.asyncio
    async def test_zero_priming_still_complete(self, fake_device) -> None:
        """priming=0 也要写全。"""
        player = WaveOutAudioPlayer(priming_ms=0, block_ms=100)
        wav = _make_wav(seconds=0.5)

        await player.play(_stream(wav))

        dev = fake_device[0]
        assert dev.total_bytes == int(22050 * 0.5) * 2

    @pytest.mark.asyncio
    async def test_large_priming_still_complete(self, fake_device) -> None:
        """priming 很大时也不能吞数据(不能超过 header 池)。"""
        player = WaveOutAudioPlayer(priming_ms=5000, block_ms=100, header_count=4)
        wav = _make_wav(seconds=2.0)

        await player.play(_stream(wav))

        dev = fake_device[0]
        assert dev.total_bytes == 22050 * 2 * 2


class TestInterruptBehavior:
    """打断行为。"""

    @pytest.mark.asyncio
    async def test_interrupt_stops_writing(self, fake_device) -> None:
        """打断后不再写入新块。"""
        player = WaveOutAudioPlayer(priming_ms=200, block_ms=100)
        wav = _make_wav(seconds=10.0)

        task = asyncio.create_task(player.play(_stream(wav)))
        await asyncio.sleep(0.1)
        player.interrupt()
        await asyncio.wait_for(task, timeout=3)

        dev = fake_device[0]
        assert dev.reset_called >= 1, "打断后应调用 waveOutReset"
        # 不可能写完 10 秒
        assert dev.total_bytes < 22050 * 2 * 10

    @pytest.mark.asyncio
    async def test_interrupt_before_play_is_cleared(self, fake_device) -> None:
        """播放前的打断会被清除(不影响下一次播放)。

        设计意图:``play()`` 开头调 ``_clear_interrupt()``,
        避免上一次遗留的打断标志让新播放直接被跳过。
        """
        player = WaveOutAudioPlayer()
        player.interrupt()
        await player.play(_stream(_make_wav(seconds=1.0)))
        # 正常播放(不被上一次的打断影响)
        assert len(fake_device) == 1
        assert fake_device[0].total_bytes == 22050 * 2
