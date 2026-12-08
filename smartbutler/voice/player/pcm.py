"""音频格式探测与 PCM 转换 —— 喂给 waveOut 播放器的统一入口。

## 为什么需要这个模块

``waveOut`` 只认 **裸 PCM**(RIFF 头要剥掉)。而上游 TTS 给的格式不统一:

============  ==============  ==============================
TTS 实现      输出格式        需要处理
============  ==============  ==============================
edge-tts      MP3            解码 → PCM16
piper         WAV(含 44 字节头)  剥头 → PCM16
fake          任意 bytes      尝试解码,失败则当 PCM
============  ==============  ==============================

## 关于"流式解码"的取舍(2026-11-11)

曾经的设想是"边收 MP3 边解 PCM",但实测**不可行**:

- ``soundfile`` 0.14 底层用 libsndfile 1.2.2,MP3 解码器是 mpg123
- mpg123 **需要 seek**(报错 ``Cannot seek back!``)
- 单帧 MP3 **无法独立解码**(帧间有依赖)

所以本模块采用**批量解码**:收完 → 一次解码 → PCM。

这不影响"打断"能力:
- EdgeTTS 的 ``communicate.stream()`` 本身是**网络流式**的
- 打断检查点放在:TTS 流循环内(可提前退出)+ 解码后播放前 + 播放中
- 唯一损失是**首字延迟**(要等全部音频收完)—— 那是独立优化项,不是本次目标

Author: SmartButler Team
Date: 2026-11-11
"""

from __future__ import annotations

import io
import wave

import numpy as np

__all__ = [
    "PcmAudio",
    "decode_to_pcm",
    "is_wav",
    "strip_wav_header",
    "wav_info",
]


#: waveOut 默认输出采样率。
#:
#: 22050 是 Windows 音频设备的**原生**格式之一(所有声卡都支持),
#: 避免驱动做重采样(重采样会引入延迟和失真)。
#:
#: ⚠️ 但 TTS 音频的采样率可能不同(EdgeTTS 是 24kHz,piper 常用 22050Hz)。
#: 采样率不匹配时 waveOut 会变速播放(变调/变快),所以必须重采样。
DEFAULT_SAMPLE_RATE = 22050


class PcmAudio:
    """裸 PCM 音频(已去掉容器头,采样率与设备一致)。

    Attributes:
        data: int16 单声道 PCM 数据(``bytes``)。
        sample_rate: 采样率(Hz)。
    """

    __slots__ = ("data", "sample_rate")

    def __init__(self, data: bytes, sample_rate: int) -> None:
        self.data = data
        self.sample_rate = sample_rate

    @property
    def duration_ms(self) -> int:
        """时长(毫秒)。"""
        if self.sample_rate <= 0:
            return 0
        return int(len(self.data) / 2 / self.sample_rate * 1000)

    def __len__(self) -> int:
        return len(self.data)

    def __repr__(self) -> str:
        return (
            f"PcmAudio({len(self.data)} bytes, {self.sample_rate}Hz, "
            f"{self.duration_ms}ms)"
        )


def is_wav(data: bytes) -> bool:
    """判断字节流是否为 WAV(RIFF/WAVE)。"""
    return len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE"


def wav_info(wav_bytes: bytes) -> tuple[int, int]:
    """读取 WAV 的采样率与声道数。

    Args:
        wav_bytes: WAV 字节流。

    Returns:
        ``(采样率, 声道数)``。

    Raises:
        ValueError: 不是合法 WAV 或头部损坏。
    """
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as w:
            return w.getframerate(), w.getnchannels()
    except Exception as e:
        raise ValueError(f"无法解析 WAV 头: {e}") from e


def strip_wav_header(wav_bytes: bytes) -> tuple[bytes, int, int]:
    """剥掉 WAV 头,返回裸 PCM 与格式信息。

    Args:
        wav_bytes: WAV 字节流。

    Returns:
        ``(pcm_bytes, sample_rate, channels)``。

    Raises:
        ValueError: 不是合法 WAV。
    """
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as w:
            rate = w.getframerate()
            channels = w.getnchannels()
            width = w.getsampwidth()
            frames = w.readframes(w.getnframes())
    except Exception as e:
        raise ValueError(f"无法解析 WAV: {e}") from e

    if width != 2:
        # 8bit / 24bit / 32bit → 转成 16bit
        frames = _convert_to_int16(frames, width, channels)
    return frames, rate, channels


def _convert_to_int16(raw: bytes, width: int, channels: int) -> bytes:
    """把任意位深的 PCM 转成 int16。"""
    if width == 1:
        # 8bit 是无符号的
        arr = np.frombuffer(raw, dtype=np.uint8).astype(np.int16) - 128
        arr = arr * 256
        return arr.astype("<i2").tobytes()
    if width == 3:
        # 24bit → 32bit 右移
        usable = len(raw) - (len(raw) % 3)
        arr = np.frombuffer(raw[:usable], dtype=np.uint8).reshape(-1, 3)
        as_int32 = (
            arr[:, 0].astype(np.int32)
            | (arr[:, 1].astype(np.int32) << 8)
            | (arr[:, 2].astype(np.int32) << 16)
        )
        as_int32 = np.where(as_int32 & 0x800000, as_int32 - 0x1000000, as_int32)
        return (as_int32 >> 8).astype("<i2").tobytes()
    if width == 4:
        arr = np.frombuffer(raw, dtype="<i4")
        return (arr >> 16).astype("<i2").tobytes()
    raise ValueError(f"不支持的采样位深: {width}")


def _resample_to_pcm16(
    samples: np.ndarray,
    src_rate: int,
    dst_rate: int,
) -> bytes:
    """重采样 + 转单声道 int16。

    用**线性插值**。对语音 TTS 来说足够(语音的频谱上限低,
    线性插值的混叠影响可忽略),而且不需要 scipy。

    Args:
        samples: float32 形状 ``(n,)`` 或 ``(n, channels)``。
        src_rate: 源采样率。
        dst_rate: 目标采样率。

    Returns:
        int16 单声道 PCM bytes。
    """
    # 降混为单声道
    if samples.ndim == 2:
        samples = samples.mean(axis=1)

    if src_rate != dst_rate and len(samples) > 1:
        # 目标长度 = 源长度 * dst/src
        dst_len = max(1, int(round(len(samples) * dst_rate / src_rate)))
        src_idx = np.linspace(0, len(samples) - 1, dst_len, dtype=np.float64)
        samples = np.interp(src_idx, np.arange(len(samples)), samples)

    # float [-1, 1] → int16
    clipped = np.clip(samples, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def decode_to_pcm(
    audio_bytes: bytes,
    *,
    target_sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> PcmAudio:
    """把任意音频字节流转成 waveOut 可播的单声道 int16 PCM。

    处理流程:
    1. **WAV** → 剥头 → (必要时)降位深 → 重采样到目标采样率
    2. **其他格式**(MP3/AAC/FLAC/OGG)→ soundfile 解码 → 重采样
    3. **解码失败** → 当作已经是裸 PCM16 处理(兜底)

    Args:
        audio_bytes: 原始音频字节。
        target_sample_rate: 目标采样率。默认 22050Hz(Windows 设备原生格式)。

    Returns:
        :class:`PcmAudio`。

    Raises:
        ValueError: 音频为空。
    """
    if not audio_bytes:
        raise ValueError("音频数据为空,无法解码")

    if is_wav(audio_bytes):
        pcm, rate, channels = strip_wav_header(audio_bytes)
        if channels == 1 and rate == target_sample_rate:
            return PcmAudio(pcm, rate)
        # 需要重采样或降混 → 走 numpy 路径
        arr = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        if channels == 2:
            arr = arr.reshape(-1, 2)
        return PcmAudio(
            _resample_to_pcm16(arr, rate, target_sample_rate),
            target_sample_rate,
        )

    # 非 WAV → soundfile 解码
    try:
        import soundfile as sf
    except ImportError as e:
        raise ValueError(
            f"缺少 soundfile 依赖,无法解码压缩音频: {e}"
        ) from e

    try:
        data, samplerate = sf.read(
            io.BytesIO(audio_bytes), dtype="float32", always_2d=False
        )
    except Exception as e:
        # 兜底:当作裸 PCM16
        if len(audio_bytes) % 2 == 0:
            return PcmAudio(audio_bytes, target_sample_rate)
        raise ValueError(f"音频解码失败: {e}") from e

    if len(data) == 0:
        raise ValueError("音频解码结果为空")

    return PcmAudio(
        _resample_to_pcm16(data, samplerate, target_sample_rate),
        target_sample_rate,
    )
