"""PCM 解码与 waveOut 底层封装的单元测试。

不依赖真实音频设备(用 mock / 纯数据)。
"""

from __future__ import annotations

import io
import math
import struct
import wave

import numpy as np
import pytest

from smartbutler.voice.player.pcm import (
    PcmAudio,
    decode_to_pcm,
    is_wav,
    strip_wav_header,
    wav_info,
)


def _make_wav(
    sample_rate: int = 22050,
    seconds: float = 0.5,
    channels: int = 1,
    width: int = 2,
) -> bytes:
    """造一段测试 WAV。"""
    n = int(sample_rate * seconds)
    if width == 2:
        pcm = b"".join(
            struct.pack("<h", int(10000 * math.sin(2 * math.pi * 440 * i / sample_rate)))
            for i in range(n)
        )
    elif width == 1:
        pcm = bytes([128] * n)
    else:
        raise ValueError("unsupported width")

    # ⚠️ writeframes 要写 **帧数 × 声道数** 个样本
    if channels == 2:
        pcm = pcm * 2

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buf.getvalue()


class TestWavHelpers:
    """WAV 辅助函数。"""

    def test_is_wav(self) -> None:
        assert is_wav(_make_wav()) is True
        assert is_wav(b"not a wav file") is False
        assert is_wav(b"") is False

    def test_wav_info(self) -> None:
        rate, channels = wav_info(_make_wav(sample_rate=16000, channels=1))
        assert rate == 16000
        assert channels == 1

    def test_wav_info_invalid(self) -> None:
        with pytest.raises(ValueError):
            wav_info(b"garbage")

    def test_strip_wav_header(self) -> None:
        wav = _make_wav(sample_rate=22050, seconds=0.5)
        pcm, rate, channels = strip_wav_header(wav)
        assert rate == 22050
        assert channels == 1
        assert len(pcm) == 22050  # 0.5s * 22050 samples * 2 bytes


class TestDecodeToPcm:
    """PCM 解码。"""

    def test_wav_same_rate_passthrough(self) -> None:
        wav = _make_wav(sample_rate=22050, seconds=0.5)
        pcm = decode_to_pcm(wav, target_sample_rate=22050)
        assert isinstance(pcm, PcmAudio)
        assert pcm.sample_rate == 22050
        assert len(pcm.data) == 22050
        assert len(pcm.data) % 2 == 0

    def test_wav_resample(self) -> None:
        """22050 → 16000,长度应按比例缩放。"""
        wav = _make_wav(sample_rate=22050, seconds=1.0)
        pcm = decode_to_pcm(wav, target_sample_rate=16000)
        assert pcm.sample_rate == 16000
        # 1 秒 @16k = 16000 samples * 2 bytes = 32000
        assert abs(len(pcm.data) - 32000) < 200

    def test_stereo_to_mono(self) -> None:
        wav = _make_wav(sample_rate=22050, seconds=0.5, channels=2)
        pcm = decode_to_pcm(wav, target_sample_rate=22050)
        # 双声道 0.5s → 单声道 0.5s
        assert abs(len(pcm.data) - 22050) < 100

    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError):
            decode_to_pcm(b"")

    def test_garbage_fallback_to_raw_pcm(self) -> None:
        """无法识别的字节 → 当作裸 PCM16 兜底(长度需为偶数)。"""
        raw = b"\x01\x02\x03\x04"
        pcm = decode_to_pcm(raw, target_sample_rate=22050)
        assert pcm.data == raw

    def test_duration_ms(self) -> None:
        pcm = PcmAudio(b"\x00" * 32000, 16000)
        assert pcm.duration_ms == 1000


class TestWaveOutFormat:
    """WaveOutFormat 的参数校验。"""

    def test_valid(self) -> None:
        from smartbutler.voice.player.waveout import WaveOutFormat

        fmt = WaveOutFormat(22050, 1, 16)
        assert fmt.block_align == 2
        assert fmt.bytes_per_second == 44100

    def test_invalid_params(self) -> None:
        from smartbutler.voice.player.waveout import WaveOutFormat

        with pytest.raises(ValueError):
            WaveOutFormat(0, 1, 16)
        with pytest.raises(ValueError):
            WaveOutFormat(22050, 3, 16)
        with pytest.raises(ValueError):
            WaveOutFormat(22050, 1, 24)


class TestWaveOutStructures:
    """结构体布局 —— 这些是踩过坑的地方,必须锁死。"""

    def test_waveformatex_size(self) -> None:
        """WAVEFORMATEX 必须 packed → 18 字节。"""
        from smartbutler.voice.player.waveout import _WAVEFORMATEX

        assert _WAVEFORMATEX._pack_ == 1
        assert np.dtype  # noqa: B018
        import ctypes

        assert ctypes.sizeof(_WAVEFORMATEX) == 18

    def test_wavehdr_size(self) -> None:
        """WAVEHDR 必须默认对齐 → 48 字节(64 位指针)。"""
        import ctypes

        from smartbutler.voice.player.waveout import _WAVEHDR, WAVEHDR_SIZE

        # 不能 packed!packed 会得到 44 字节 → waveOutPrepareHeader 报 INVALPARAM
        assert not hasattr(_WAVEHDR, "_pack_") or _WAVEHDR._pack_ != 1
        assert ctypes.sizeof(_WAVEHDR) == 48
        assert WAVEHDR_SIZE == 48

    def test_lpdata_is_64bit_pointer(self) -> None:
        """lpData 必须是 64 位指针(Python 3.12+ buffer 地址可能超 4GB)。"""
        import ctypes

        from smartbutler.voice.player.waveout import _WAVEHDR

        lpdata_field = dict(_WAVEHDR._fields_)["lpData"]
        assert lpdata_field is ctypes.c_void_p
        assert ctypes.sizeof(lpdata_field) == 8


class TestWaveOutUnsupported:
    """非 Windows 平台的行为。"""

    def test_is_waveout_supported(self) -> None:
        import sys

        from smartbutler.voice.player.waveout import is_waveout_supported

        expected = sys.platform == "win32"
        # Windows 上应该 True;其他平台 False
        assert is_waveout_supported() is expected


class TestBasePlayerInterrupt:
    """BaseAudioPlayer 的 interrupt 接口 + 门控 bug 修复。"""

    async def test_interrupt_default_is_noop_flag(self) -> None:
        from smartbutler.voice.player.pygame_player import FakeAudioPlayer

        player = FakeAudioPlayer()
        player.interrupt()
        assert player._interrupted is True

    async def test_gate_covers_whole_playback(self) -> None:
        """⚠️ 回归:门控必须覆盖**整个播放期间**,不只是头 0.3 秒。"""
        import asyncio

        from smartbutler.voice.player.base import BaseAudioPlayer

        class SlowPlayer(BaseAudioPlayer):
            def __init__(self) -> None:
                super().__init__(playback_tail_seconds=0.3)
                self.gate_samples: list[bool] = []

            async def play(self, audio_stream) -> None:
                for _ in range(5):
                    await asyncio.sleep(0.05)
                    self.gate_samples.append(self.is_playback_gated())

            async def close(self) -> None:
                pass

        player = SlowPlayer()

        async def stream():
            yield b"x"

        await player.play_gated(stream())
        # 播放期间每一刻都应该处于门控状态
        assert all(player.gate_samples), f"播放期间门控失效: {player.gate_samples}"
        # 播放结束后进入尾音期
        assert player.is_playback_gated() is True
