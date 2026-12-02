"""SileroVAD — Silero 语音活动检测实现。

Dependencies:
    torch (pip install torch)
    silero-vad (pip install silero-vad)

懒加载 torch,避免未安装时无法导入。

Author: SmartButler Team
Date: 2026-10-15
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import numpy as np

from smartbutler.voice.vad.base import BaseVAD, VADError

_logger = logging.getLogger(__name__)


def _torch_hub_dir() -> Path:
    """返回 torch hub 缓存目录。"""
    try:
        import torch

        return Path(torch.hub.get_dir())
    except Exception:
        return Path.home() / ".cache" / "torch" / "hub"


def _find_local_silero_repo() -> Path | None:
    """查找本地已缓存的 snakers4/silero-vad 仓库。

    顺序:
    1. ``SILERO_VAD_LOCAL_REPO`` 环境变量(用户可手动指定解压路径)
    2. ``torch.hub.get_dir()/snakers4_silero-vad_master``
    """
    env_path = os.environ.get("SILERO_VAD_LOCAL_REPO", "").strip()
    candidates: list[Path] = []
    if env_path:
        candidates.append(Path(env_path))
    try:
        candidates.append(_torch_hub_dir() / "snakers4_silero-vad_master")
    except Exception:
        pass
    for p in candidates:
        try:
            if p.is_dir() and (p / "hubconf.py").is_file():
                return p
        except Exception:
            continue
    return None


class SileroVAD(BaseVAD):
    """Silero VAD 实现。

    Usage:
        vad = SileroVAD()
        is_speech = vad.is_speech(audio_chunk)

    Attributes:
        threshold: 语音阈值 [0.0, 1.0],默认 0.5。高于此值判定为语音。
        min_speech_duration_ms: 最小语音时长(毫秒),默认 250ms。
        min_silence_duration_ms: 最小静音时长(毫秒),默认 200ms。
        fallback_energy_threshold: 🆕 2026-11-12 模型加载失败时的能量兜底阈值
            (RMS)。默认 0.02 —— 和测试用的 FakeVAD / 唤醒词能量阈值同一量级。
        enable_energy_fallback: 🆕 2026-11-12 是否允许能量兜底。
            True = 模型下不下来也不炸,用 RMS 顶上(能听,但精度下降);
            False = 保持旧行为,加载失败就抛 VADError。
    """

    def __init__(
        self,
        threshold: float = 0.5,
        min_speech_duration_ms: int = 250,
        min_silence_duration_ms: int = 200,
        fallback_energy_threshold: float = 0.02,
        enable_energy_fallback: bool = True,
    ) -> None:
        self._threshold = threshold
        self._min_speech = min_speech_duration_ms
        self._min_silence = min_silence_duration_ms
        self._model: Any = None
        self._get_speech_timestamps: Any = None
        self._loaded = False
        self._load_error: Exception | None = None
        # 🆕 2026-11-12:能量兜底状态
        self._fallback_threshold = fallback_energy_threshold
        self._energy_fallback = enable_energy_fallback
        self._fallback_warned = False
        self._backend = "silero"

    # ------------------------------------------------------------------
    # 模型加载
    # ------------------------------------------------------------------

    def _ensure_model(self) -> None:
        """懒加载 Silero VAD 模型(首次调用时加载)。

        🐛 必须在后台线程调用!同步 torch.hub.load() 会卡住 asyncio 事件循环。
        应该用 await self.ensure_ready() 预加载。

        🆕 2026-11-12 离线容错:
        1. 优先用本地 torch hub 缓存(``source="local"``,不碰 github);
        2. 再试远程 ``torch.hub.load("snakers4/silero-vad")``;
        3. 再试本地 ONNX(缓存里自带的 ``silero_vad*.onnx``);
        4. 全失败 → 能量兜底(默认)而不是抛异常炸掉监听循环。
        """
        if self._loaded:
            return
        # 之前失败过:兜底模式下直接返回(不再重试,避免每次都卡几十秒);
        # 严格模式下才继续抛,保持旧行为。
        if self._load_error is not None:
            if self._energy_fallback:
                return
            raise self._load_error
        try:
            import torch

            torch.set_num_threads(1)
        except ImportError as e:
            err = VADError("torch not installed: pip install torch")
            err.__cause__ = e
            self._load_error = err
            if self._energy_fallback:
                self._warn_fallback_once(f"torch 不可用({e}),已降级为能量 VAD")
                return
            raise self._load_error

        errors: list[str] = []

        # 1) 本地缓存(source="local",零网络请求)
        try:
            if self._try_load_local_jit():
                return
        except Exception as e:
            errors.append(f"local-jit: {e}")

        # 2) 远程 github(原逻辑)
        try:
            import torch

            model, utils = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                trust_repo=True,
            )
            self._model = model
            self._get_speech_timestamps = utils[0]
            self._loaded = True
            self._backend = "silero-remote"
            _logger.info("Silero VAD 模型加载成功(backend=remote-github)")
            return
        except Exception as e:
            errors.append(f"remote: {e}")

        # 3) 本地 ONNX(缓存目录自带,不需要 github,也不需要 .jit)
        try:
            if self._try_load_local_onnx():
                return
        except Exception as e:
            errors.append(f"local-onnx: {e}")

        # 4) 全失败
        detail = " | ".join(errors) if errors else "unknown error"
        err = VADError(f"Failed to load Silero VAD model: {detail}")
        self._load_error = err
        if self._energy_fallback:
            self._warn_fallback_once(
                f"Silero VAD 模型加载失败,已降级为能量 VAD(RMS>{self._fallback_threshold}): {detail}"
            )
            return
        raise self._load_error

    def _try_load_local_jit(self) -> bool:
        """尝试从本地 torch hub 缓存加载 JIT 模型,不访问网络。"""
        repo = _find_local_silero_repo()
        if repo is None:
            return False
        import torch

        model, utils = torch.hub.load(
            repo_or_dir=str(repo),
            model="silero_vad",
            source="local",
            trust_repo=True,
        )
        self._model = model
        self._get_speech_timestamps = utils[0]
        self._loaded = True
        self._backend = "silero-local-jit"
        _logger.info("Silero VAD 模型加载成功(backend=local-jit, repo=%s)", repo)
        return True

    def _try_load_local_onnx(self) -> bool:
        """尝试从本地缓存加载 ONNX 模型(需要 onnxruntime)。

        缓存目录 ``src/silero_vad/data/silero_vad*.onnx`` 是跟着
        ``torch.hub`` 缓存一起下下来的,不需要访问 github。
        """
        try:
            import onnxruntime  # noqa: F401
        except ImportError as e:
            raise RuntimeError(f"onnxruntime 未安装,无法用 ONNX 兜底: {e}") from e
        repo = _find_local_silero_repo()
        if repo is None:
            raise RuntimeError("本地无 silero-vad 缓存目录")
        data_dir = repo / "src" / "silero_vad" / "data"
        candidates = sorted(data_dir.glob("silero_vad*.onnx"))
        if not candidates:
            raise RuntimeError(f"本地缓存无 onnx 权重: {data_dir}")
        # 优先 16k 的 op18 版本(和缓存里实际存在的文件一致)
        model_path = candidates[0]
        for c in candidates:
            if "16k" in c.name or "op18" in c.name:
                model_path = c
                break
        import sys

        src_dir = str(repo / "src")
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)
        from silero_vad.utils_vad import OnnxWrapper

        self._model = OnnxWrapper(str(model_path), force_onnx_cpu=True)
        self._get_speech_timestamps = None
        self._loaded = True
        self._backend = "silero-local-onnx"
        _logger.info("Silero VAD 模型加载成功(backend=local-onnx, model=%s)", model_path)
        return True

    def _warn_fallback_once(self, msg: str) -> None:
        if not self._fallback_warned:
            self._fallback_warned = True
            _logger.warning("%s", msg)

    async def ensure_ready(self) -> None:
        """异步预加载模型(在后台线程跑,避免阻塞事件循环)。

        🆕 2026-11-12:兜底模式下加载失败不再抛异常(只告警),
        调用方 ``VoiceAdapter.start()`` 无需改动即可继续跑。
        """
        if self._loaded:
            return
        # 之前失败过 + 兜底开着 → 直接返回,不再重试(避免启动时反复卡住)
        if self._load_error is not None and self._energy_fallback:
            return
        import asyncio
        await asyncio.to_thread(self._ensure_model)

    # ------------------------------------------------------------------
    # 推理
    # ------------------------------------------------------------------

    def _energy_is_speech(self, audio: np.ndarray) -> bool:
        """能量兜底: RMS 超阈值即判为语音。"""
        try:
            if audio is None or len(audio) == 0:
                return False
            rms = float(np.sqrt(np.mean(np.asarray(audio, dtype=np.float32) ** 2)))
            return rms > self._fallback_threshold
        except Exception:
            return False

    @property
    def using_fallback(self) -> bool:
        """当前是否处于能量兜底模式(模型没加载出来)。"""
        return not self._loaded

    @property
    def backend(self) -> str:
        """当前后端: silero-remote / silero-local-jit / silero-local-onnx / energy-fallback。"""
        if self._loaded:
            return self._backend
        return "energy-fallback"

    def is_speech(self, audio: np.ndarray) -> bool:
        """Silero VAD 判断是否有人说话。

        🐛 Silero 模型只接受 512 样本(16kHz) = 32ms 的窗口。
        我们 capture 的是 100ms = 1600 样本,所以需要**切窗**多次调 VAD,取**任一窗口判定为语音**即视为语音。

        🆕 2026-11-12:模型不可用时自动降级为能量检测,绝不抛异常炸监听循环
        (除非 ``enable_energy_fallback=False`` 显式要求严格模式)。
        """
        try:
            self._ensure_model()
        except VADError:
            if self._energy_fallback:
                return self._energy_is_speech(audio)
            raise

        if not self._loaded:
            # 兜底模式(模型没下来):能量判定
            return self._energy_is_speech(audio)

        # 确保 float32 16kHz
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)

        import torch

        # Silero 16kHz: 每次处理 512 样本(32ms)
        window_size = 512
        n = len(audio)
        if n < window_size:
            # 不足一个窗口:补零到 512
            padded = np.zeros(window_size, dtype=np.float32)
            padded[:n] = audio
            audio = padded
            n = window_size

        try:
            with torch.no_grad():
                max_prob = 0.0
                # 切窗:每 512 样本调一次 VAD,取最大概率
                for start in range(0, n, window_size):
                    end = min(start + window_size, n)
                    if end - start < window_size:
                        # 末尾不足一个窗口:补零
                        chunk = np.zeros(window_size, dtype=np.float32)
                        chunk[: end - start] = audio[start:end]
                    else:
                        chunk = audio[start:end]
                    tensor = torch.from_numpy(chunk).float().unsqueeze(0)
                    prob = self._model(tensor, 16000).item()
                    if prob > max_prob:
                        max_prob = prob
                return max_prob > self._threshold
        except Exception as e:
            # 推理期异常(模型坏了/设备掉了)也不炸,降级为能量
            if self._energy_fallback:
                self._warn_fallback_once(f"Silero VAD 推理失败({e}),本块改用能量判定")
                return self._energy_is_speech(audio)
            raise

    def reset(self) -> None:
        """Silero 无状态,reset 为空操作。"""
        pass

    def __repr__(self) -> str:
        return f"SileroVAD(threshold={self._threshold}, backend={self.backend})"


# ---------------------------------------------------------------------------
# Fake 实现(单测用)
# ---------------------------------------------------------------------------

class FakeVAD(BaseVAD):
    """单测用假 VAD,固定返回预设值。

    Usage:
        vad = FakeVAD(is_speech_values=[True, True, False, True])
        for expected in [True, True, False, True]:
            assert vad.is_speech(some_audio) == expected
    """

    def __init__(self, is_speech_values: list[bool] | None = None) -> None:
        """
        Args:
            is_speech_values: 每次调用 is_speech 返回的值列表(循环使用)。
                               None=永远返回 True。
        """
        self._values = is_speech_values or [True]
        self._idx = 0

    def is_speech(self, audio: np.ndarray) -> bool:
        result = self._values[self._idx % len(self._values)]
        self._idx += 1
        return result

    def reset(self) -> None:
        self._idx = 0


__all__ = ["SileroVAD", "FakeVAD", "VADError", "BaseVAD"]
