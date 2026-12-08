"""VoiceAdapterConfig — VoiceAdapter 配置。

Author: SmartButler Team
Date: 2026-10-15
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from smartbutler.voice.asr.base import BaseASR
    from smartbutler.voice.capture.base import BaseAudioCapture
    from smartbutler.voice.player.base import BaseAudioPlayer
    from smartbutler.voice.speaker.base import BaseSpeakerEmbedder
    from smartbutler.voice.tts.base import BaseTTS, TTSVoice
    from smartbutler.voice.vad.base import BaseVAD
    from smartbutler.voice.wake_word.base import BaseWakeWordDetector


@dataclass
class VoiceAdapterConfig:
    """VoiceAdapter 配置。

    设计:所有硬件依赖通过依赖注入传入,不在这里硬编码。
    这样可以在单测中注入 FakeMicCapture / FakeVAD / FakeASR 等 mock 对象。

    Attributes:
        device_id: 设备 ID(音箱/麦克风设备唯一标识)。
        user_id: 兜底 user ID。

            🆕 2026-11-01 语义变更:以前这个字段是"设备归属人(家主)",
            会被直接写进 VoiceEvent.user_id,导致所有人的对话都记成同一个人。

            现在 **event.user_id 优先取声纹识别出的说话人**;这个字段只在
            声纹不可用(无 embedder / 无 registry / ASR 失败)时作为降级兜底。
        capture: 音频采集器(BaseAudioCapture 实现)。
        vad: 语音活动检测器(BaseVAD 实现)。
        asr: 自动语音识别器(BaseASR 实现)。
        tts: 文本转语音器(BaseTTS 实现)。
        embedder: 声纹识别器(BaseSpeakerEmbedder 实现,Phase 7.6 启用)。
        wake_word_detector: 唤醒词检测器(BaseWakeWordDetector 实现,可选)。
        player: 音频播放器(BaseAudioPlayer 实现),用于播放 TTS 生成的音频。
        tts_voice: TTS 默认音色配置。
        sample_rate: 采样率(Hz),默认 16000。
        silence_timeout_ms: 静音超时(毫秒),超过此时间无语音自动结束一段话。
        max_segment_duration_ms: 单段最大时长(毫秒),超过强制截断。
        buffer_max_ms: 缓冲最大时长(毫秒),超过强制送 ASR。
    """

    device_id: str
    user_id: str

    # 硬件依赖(依赖注入)
    capture: "BaseAudioCapture | None" = None
    vad: "BaseVAD | None" = None
    asr: "BaseASR | None" = None
    tts: "BaseTTS | None" = None
    embedder: "BaseSpeakerEmbedder | None" = None
    wake_word_detector: "BaseWakeWordDetector | None" = None
    player: "BaseAudioPlayer | None" = None
    tts_voice: "TTSVoice | None" = None

    # 音频参数
    sample_rate: int = 16000
    channels: int = 1

    # 时序参数
    silence_timeout_ms: int = 3000
    max_segment_duration_ms: int = 30000
    buffer_max_ms: int = 5000

    # 🆕 2026-11-11 (L3 barge-in):打断相关参数。
    #
    # ## 问题
    # 管家说话时,麦克风会录到**管家自己的声音**(声学回声)。
    # 如果直接用 VAD 判断"有人在说话",管家会**打断自己**。
    #
    # ## 方案:双阈值能量判定
    # 播放期间持续统计麦克风 RMS,作为**回声基线**。
    # 只有当某一块的 RMS **显著超过基线**(倍数 + 绝对下限)时,
    # 才认为"用户真的在插嘴",触发打断。
    #
    # 物理依据:用户离麦克风比扬声器近,插嘴时混音的能量明显更高。
    #
    # ⚠️ 这是**启发式**,不是 AEC。没有硬件 AEC 时这是软件层能达到的较好水平。
    #    如果误判率不满意,升级路径是引入 WebRTC AEC。
    barge_in_enabled: bool = True
    #: 触发打断所需的 RMS 相对基线的倍数
    barge_in_energy_ratio: float = 3.0
    #: 触发打断所需的 RMS 绝对下限(避免基线极低时噪声误触发)
    barge_in_min_rms: float = 0.02
    #: 连续多少块超过阈值才确认打断(防瞬时爆音误触发)
    barge_in_trigger_chunks: int = 3
    #: 回声基线的 EMA 系数(0~1,越小越平滑)
    barge_in_baseline_alpha: float = 0.1

    # 调试
    debug_audio_path: str | None = None  # 调试用:写原始音频到文件

    def validate(self) -> None:
        """校验配置合法性。"""
        if not self.device_id:
            raise ValueError("device_id must be non-empty")
        if not self.user_id:
            raise ValueError("user_id must be non-empty")
        if self.sample_rate < 8000 or self.sample_rate > 48000:
            raise ValueError(f"sample_rate must be 8-48kHz, got {self.sample_rate}")


__all__ = ["VoiceAdapterConfig"]
