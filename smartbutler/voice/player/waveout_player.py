"""WaveOutAudioPlayer —— Windows 可打断的流式音频播放器。

## 与 WinsoundAudioPlayer 的区别

===================  ==========================  ==========================
能力                  WinsoundAudioPlayer         WaveOutAudioPlayer
===================  ==========================  ==========================
播放方式              ``PlaySound`` 同步阻塞       waveOut 异步流式
能否中途打断          ❌ 无句柄,停不下来          ✅ ``waveOutReset`` 立即停
首字延迟              等全部音频 + 转码            等全部音频 + 转码(同)
跨平台                Windows only                Windows only
===================  ==========================  ==========================

**打断**是本播放器的核心价值:用户在管家说话时插嘴,管家能立刻闭嘴。

## 播放流程

    TTS 流 → 收集 chunks → 解码成 PCM → 分块喂 waveOut → 扬声器

播放循环的关键:
1. **环形 header 池**:一个 header 同一时刻只能挂一块待播数据,
   必须多个 header 轮转(否则第二次 write 返回 ``WAVERR_STILLPLAYING``)
2. **预缓冲**:先攒够 ``priming_ms`` 再启动,消除启动抖动
3. **让出控制权**:每次写完让出 GIL,让 ``interrupt()`` 有机会被响应
4. **打断检查**:每块写入前检查 ``_interrupted`` 标志

## 线程模型

⚠️ **waveOut 要求同一线程内完成 open/reset/write/close**
(Windows 音频设备绑定线程)。

因此本播放器的所有 winmm 调用都在**一个** executor 线程内完成:
- ``play()`` 把整个播放循环提交给 executor
- ``interrupt()`` 只设置一个标志(线程安全),由播放线程自己调 ``waveOutReset``

Author: SmartButler Team
Date: 2026-11-11
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator

from smartbutler.voice.player.base import AudioPlayerError, BaseAudioPlayer
from smartbutler.voice.player.pcm import DEFAULT_SAMPLE_RATE, PcmAudio, decode_to_pcm
from smartbutler.voice.player.waveout import (
    WaveOutDevice,
    WaveOutError,
    WaveOutFormat,
    is_waveout_supported,
)

__all__ = ["WaveOutAudioPlayer", "FakeWaveOutPlayer"]

#: 每个音频块的目标时长(毫秒)。越小打断延迟越低,但写调用越频繁。
DEFAULT_BLOCK_MS = 100

#: 预缓冲时长(毫秒)。启动前先攒够这么多,消除"起播抖动"。
DEFAULT_PRIMING_MS = 200


class _PlaybackSession:
    """一次播放会话(带独立的打断标志)。

    🆕 2026-11-11:解决"共享打断标志互相干扰"的问题。

    每次 :meth:`WaveOutAudioPlayer.play` 创建一个独立会话,
    ``interrupt()`` 只置**当前活跃会话**的标志 —— 精确命中正在播的那次,
    不会影响紧接着开始的新播放。
    """

    __slots__ = ("interrupted",)

    def __init__(self) -> None:
        self.interrupted = False


class WaveOutAudioPlayer(BaseAudioPlayer):
    """Windows waveOut 播放器(支持打断)。

    Usage:
        player = WaveOutAudioPlayer()
        await player.play(tts.speak("你好"))
        # 另一处协程:
        player.interrupt()   # 立刻停止发声
    """

    def __init__(
        self,
        *,
        block_ms: int = DEFAULT_BLOCK_MS,
        priming_ms: int = DEFAULT_PRIMING_MS,
        header_count: int = 4,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
    ) -> None:
        """构造。

        Args:
            block_ms: 每个音频块的目标时长(毫秒)。
            priming_ms: 预缓冲时长(毫秒)。越大越不容易"起播咔哒"。
            header_count: header 环形池大小。至少要 2 才能连续播放。
            sample_rate: 输出采样率。默认 22050Hz(Windows 设备原生格式)。
        """
        super().__init__()
        self._block_ms = max(20, block_ms)
        self._priming_ms = max(0, priming_ms)
        self._header_count = max(2, header_count)
        self._sample_rate = sample_rate

        # 🆕 2026-11-11 (L3 fix):打断令牌改为**每次播放独立**。
        #
        # ## 为什么不能是共享 bool
        # 旧实现是 player 级的一个 ``self._interrupted``:
        #     B 正在播 → 用户打断 → interrupt() 置位
        #     → D 紧接着调 play() → 开头 _clear_interrupt() 把标志抹了
        #     → B 的播放循环看到标志=False → **B 继续播** ❌
        #
        # 加上"共享标志"还会让两个并发 play() 互相干扰。
        #
        # ## 新实现:播放会话对象
        # 每次 ``play()`` 创建一个 ``_PlaybackSession``,带自己的 interrupted 标志。
        # ``interrupt()`` 只置**当前活跃会话**的标志 —— 精确命中正在播的那次。
        self._active_session: _PlaybackSession | None = None

    # ------------------------------------------------------------------
    # 属性
    # ------------------------------------------------------------------

    @property
    def is_playing(self) -> bool:
        """当前是否正在播放。"""
        return self._active_session is not None

    @property
    def block_ms(self) -> int:
        """每块音频的目标时长(毫秒)。"""
        return self._block_ms

    # ------------------------------------------------------------------
    # 打断
    # ------------------------------------------------------------------

    def interrupt(self) -> None:
        """请求停止当前播放(幂等,可从任意线程调用)。

        线程安全:只置一个 bool 标志,实际停止由播放线程完成
        (``waveOutReset`` 必须在打开设备的线程里调用)。

        如果当前没有播放,这个调用不会有任何副作用 —— 下次播放不受影响。
        """
        session = self._active_session
        if session is not None:
            session.interrupted = True

    # ------------------------------------------------------------------
    # 播放
    # ------------------------------------------------------------------

    async def play(self, audio_stream: AsyncIterator[bytes]) -> None:
        """播放音频流(可被打断)。

        流程:
        1. 收集所有 chunks(EdgeTTS 是网络流式,这里边收边检查打断)
        2. 解码成单声道 int16 PCM
        3. 分块喂给 waveOut,循环直到播完或被打断

        Args:
            audio_stream: 音频分片流。

        Raises:
            AudioPlayerError: 平台不支持、解码失败或播放异常。
        """
        if not is_waveout_supported():
            raise AudioPlayerError(
                "WaveOutAudioPlayer 只支持 Windows(winmm.dll 不可用)"
            )

        # 🆕 2026-11-11:创建**独立的播放会话**。
        #
        # 关键:不再用 player 级的共享 ``self._interrupted``。
        # 否则"B 正在播 → 打断 → D 紧接着 play() 清了标志 → B 继续播"。
        session = _PlaybackSession()
        self._active_session = session

        try:
            # ---- 1. 收集音频(边收边检查打断) ----
            chunks: list[bytes] = []
            async for chunk in audio_stream:
                if session.interrupted:
                    # 还在收音频阶段就被打断 → 直接放弃,不用解码
                    return
                if chunk:
                    chunks.append(chunk)

            if not chunks:
                return
            if session.interrupted:
                return

            # ---- 2. 解码 ----
            try:
                pcm = decode_to_pcm(
                    b"".join(chunks),
                    target_sample_rate=self._sample_rate,
                )
            except Exception as e:
                raise AudioPlayerError(f"音频解码失败: {e}") from e

            if not pcm.data:
                return

            # ---- 3. 播放 ----
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, self._play_pcm_sync, pcm, session)
        finally:
            # 只在"我还是活跃会话"时才清 —— 如果期间开始了新会话,
            # 不能把新会话的引用抹掉。
            if self._active_session is session:
                self._active_session = None

    def _play_pcm_sync(self, pcm: PcmAudio, session: _PlaybackSession) -> None:
        """同步播放 PCM(在 executor 线程里跑)。"""
        fmt = WaveOutFormat(
            sample_rate=pcm.sample_rate,
            channels=1,
            bits_per_sample=16,
        )
        try:
            device = WaveOutDevice.open(fmt, header_count=self._header_count)
        except WaveOutError as e:
            raise AudioPlayerError(f"打开 waveOut 设备失败: {e}") from e

        try:
            bytes_per_ms = fmt.block_align * fmt.sample_rate // 1000
            block_bytes = max(
                fmt.block_align,
                (self._block_ms * bytes_per_ms // fmt.block_align) * fmt.block_align,
            )
            data = pcm.data
            total = len(data)
            offset = 0
            # 空闲槽位队列(header 池)
            free_slots = list(range(self._header_count))
            # 已写入但可能还在播的槽位
            playing_slots: list[int] = []

            # ---- 预缓冲 ----
            #
            # ⚠️ 2026-11-11 修复一个严重 bug。
            #
            # 原实现:
            #     while offset < total and offset < priming_bytes:
            #         offset += block_bytes
            # 这只是**移动了 offset**,前 priming_bytes 的音频**从没写进 waveOut**
            # → 每次播放都丢掉开头 200ms → 「先(xian)」只听到「an」
            #
            # 正确语义:预缓冲是"先写几块进设备,让设备缓冲里有内容",
            # 而不是"跳过前面的数据"。
            #
            # 实现:先用 priming 覆盖的块数占满槽位(写进设备),
            # 之后再进入正常播放循环(数据从 offset 继续,前面已写过的
            # 块由 pending 列表追踪)。
            priming_blocks = 0
            if self._priming_ms > 0:
                priming_blocks = min(
                    max(1, self._priming_ms // self._block_ms),
                    self._header_count,
                )

            for _ in range(priming_blocks):
                if offset >= total:
                    break
                chunk = data[offset : offset + block_bytes]
                if len(chunk) % fmt.block_align != 0:
                    chunk = chunk[: len(chunk) - (len(chunk) % fmt.block_align)]
                if not chunk:
                    break
                slot = free_slots.pop(0)
                try:
                    device.write(chunk, slot)
                except WaveOutError as e:
                    free_slots.insert(0, slot)
                    if e.code == 33:  # WAVERR_STILLPLAYING
                        break
                    raise
                playing_slots.append(slot)
                offset += len(chunk)

            while offset < total:
                # 打断检查(在每次写之前)
                if session.interrupted:
                    device.reset()
                    return

                chunk = data[offset : offset + block_bytes]
                # block_align 对齐
                if len(chunk) % fmt.block_align != 0:
                    chunk = chunk[: len(chunk) - (len(chunk) % fmt.block_align)]
                if not chunk:
                    break

                # 等到有空槽位(上一轮写过的块播完了)
                while not free_slots:
                    if session.interrupted:
                        device.reset()
                        return
                    # 轮询:哪个槽位播完了就回收
                    still_playing: list[int] = []
                    for slot in playing_slots:
                        if device.unprepare(slot):
                            free_slots.append(slot)  # 播完了 → 可复用
                        else:
                            still_playing.append(slot)
                    playing_slots = still_playing
                    if not free_slots:
                        time.sleep(0.005)

                slot = free_slots.pop()
                try:
                    device.write(chunk, slot)
                except WaveOutError as e:
                    if e.code == 33:  # WAVERR_STILLPLAYING
                        # 上一块还没播完 → 放回空闲队列,稍后重试
                        free_slots.append(slot)
                        time.sleep(0.01)
                        continue
                    raise

                playing_slots.append(slot)
                offset += len(chunk)

                # 让出 GIL,给 interrupt() 机会被响应
                time.sleep(0.002)

            # 播完(或被打断)→ 等待设备把剩余数据消化完
            if not session.interrupted:
                self._drain(device, playing_slots, session)
        finally:
            device.close()

    def _drain(
        self,
        device: WaveOutDevice,
        playing_slots: list[int],
        session: _PlaybackSession,
    ) -> None:
        """等待设备播完剩余的音频。

        通过反复 ``unprepare`` 探测"这块是否播完"
        (``waveOutUnprepareHeader`` 只在数据播完后才成功)。
        """
        deadline = time.monotonic() + 30.0
        pending = list(playing_slots)
        while pending and time.monotonic() < deadline:
            if session.interrupted:
                device.reset()
                return
            still_playing: list[int] = []
            for slot in pending:
                if device.unprepare(slot):
                    pass  # 播完了
                else:
                    still_playing.append(slot)
            pending = still_playing
            if pending:
                time.sleep(0.01)

    async def close(self) -> None:
        """释放资源。"""
        self.interrupt()


class FakeWaveOutPlayer(BaseAudioPlayer):
    """单测用的假 waveOut 播放器(记录调用但不实际播放)。"""

    def __init__(self) -> None:
        super().__init__()
        self.played: list[bytes] = []
        self.interrupt_count = 0
        self._interrupted = False

    async def play(self, audio_stream: AsyncIterator[bytes]) -> None:
        async for chunk in audio_stream:
            if self._interrupted:
                break
            self.played.append(chunk)

    def interrupt(self) -> None:
        self.interrupt_count += 1
        self._interrupted = True

    async def close(self) -> None:
        pass


__all__ = [
    "WaveOutAudioPlayer",
    "FakeWaveOutPlayer",
    "DEFAULT_BLOCK_MS",
    "DEFAULT_PRIMING_MS",
]
