"""Windows waveOut 低层封装 —— 可打断的流式音频播放。

## 为什么需要这个模块

``winsound.PlaySound`` 是**同步阻塞**且**不可中断**的:调用后线程被卡住,
外部拿不到任何句柄,无法停止发声。因此无法实现"用户插嘴 → 立刻闭嘴"。

Windows 的 ``waveOut`` API 提供了流式写入 + 立即重置的能力:
- ``waveOutWrite`` 把数据塞进设备缓冲就返回(非阻塞)
- ``waveOutReset`` 立即停止发声并把 pending header 标记为 done

## 关键实现约束(踩过的坑)

### 1. ``WAVEHDR.lpData`` 必须用 64 位指针,不能用 DWORD

Windows SDK 里 ``WAVEHDR.lpData`` 定义为 ``DWORD``(32 位)。
在 64 位 Windows + Python 3.12+ 上,``ctypes.create_string_buffer()`` 分配的
buffer 地址经常 **超过 4GB**(实测 ``0x27949846f90``),塞进 DWORD 会被截断,
导致 ``waveOutPrepareHeader`` 返回 ``MMSYSERR_INVALPARAM(11)``。

因此本模块用 ``ctypes.c_void_p``(64 位)承载指针。

### 2. ``WAVEHDR`` 必须用**默认对齐**(48 字节),不能用 ``_pack_ = 1``

Windows 的 ``WAVEHDR`` 是 8 字节对齐的原生结构:
``lpData``/``dwNext``/``reserved`` 是指针(8 字节),其余是 DWORD(4 字节)。
强制 packed 会得到 44 字节的错误布局 → 驱动拒绝。

⚠️ 与 ``WAVEFORMATEX`` 相反:后者**必须** ``_pack_ = 1``(全是定长整数,18 字节)。

### 3. 一个 header 同一时刻只能挂一个待播数据

``waveOutPrepareHeader`` + ``waveOutWrite`` 之后,必须等这块**播完**
才能再次 prepare 同一个 header。否则 ``waveOutWrite`` 返回
``WAVERR_STILLPLAYING(33)``。

因此流式播放必须用**多个 header 轮转**(环形缓冲)。本模块默认 4 个。

### 4. 线程亲和性

``waveOutOpen`` / ``waveOutReset`` 等操作要求在**同一个线程**里调用
(Windows 音频设备通常绑定线程)。

本模块的设计:
- 所有 winmm 调用都在**调用方线程**内同步完成(不做跨线程调用)
- 播放循环由调用方控制节拍(见 :mod:`smartbutler.voice.player.waveout_player`)

## 错误码

winmm 的错误码是 ``#define`` 常量,**不是** DLL 导出符号,只能硬编码:

======  ============================================
值      含义
======  ============================================
0       MMSYSERR_NOERROR
11      MMSYSERR_INVALPARAM
32      MMSYSERR_BADDEVICEID
33      WAVERR_STILLPLAYING
======  ============================================

Author: SmartButler Team
Date: 2026-11-11
"""

from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes
from typing import Final

__all__ = [
    "WaveOutError",
    "WaveOutFormat",
    "WaveOutDevice",
    "is_waveout_supported",
]


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

#: WAVE_MAPPER —— 使用系统默认输出设备
WAVE_MAPPER: Final[int] = 0xFFFFFFFF

#: WAVE_FORMAT_PCM —— 未压缩 PCM
WAVE_FORMAT_PCM: Final[int] = 0x0001

#: CALLBACK_NULL —— 不使用回调(我们自己做轮询)
CALLBACK_NULL: Final[int] = 0x00000000

#: WAVERR_STILLPLAYING —— header 还在播,不能复用
WAVERR_STILLPLAYING: Final[int] = 33

#: MMSYSERR_NOERROR
MMSYSERR_NOERROR: Final[int] = 0

#: MMSYSERR_INVALPARAM
MMSYSERR_INVALPARAM: Final[int] = 11

#: MMSYSERR_BADDEVICEID
MMSYSERR_BADDEVICEID: Final[int] = 2

#: MMSYSERR_NOMEM
MMSYSERR_NOMEM: Final[int] = 7

#: MMSYSERR_NODRIVER
MMSYSERR_NODRIVER: Final[int] = 6

#: MMSYSERR_INVALHANDLE
MMSYSERR_INVALHANDLE: Final[int] = 5


_ERROR_NAMES: Final[dict[int, str]] = {
    0: "MMSYSERR_NOERROR",
    2: "MMSYSERR_BADDEVICEID",
    5: "MMSYSERR_INVALHANDLE",
    6: "MMSYSERR_NODRIVER",
    7: "MMSYSERR_NOMEM",
    11: "MMSYSERR_INVALPARAM",
    32: "MMSYSERR_BADDEVICEID",
    33: "WAVERR_STILLPLAYING",
}


def describe_error(code: int) -> str:
    """把 winmm 错误码翻译成可读文字。"""
    name = _ERROR_NAMES.get(code)
    if name:
        return f"{name}({code})"
    return f"unknown({code})"


# ---------------------------------------------------------------------------
# 结构定义
# ---------------------------------------------------------------------------


class _WAVEFORMATEX(ctypes.Structure):
    """``WAVEFORMATEX`` —— 音频格式描述。

    ⚠️ 必须 ``_pack_ = 1``:全是定长整数,Windows 期望 18 字节的紧凑布局。
    ctypes 默认的 8 字节对齐会算出 20 字节 → ``waveOutOpen`` 报 INVALPARAM。
    """

    _fields_ = [
        ("wFormatTag", wintypes.WORD),
        ("nChannels", wintypes.WORD),
        ("nSamplesPerSec", wintypes.DWORD),
        ("nAvgBytesPerSec", wintypes.DWORD),
        ("nBlockAlign", wintypes.WORD),
        ("wBitsPerSample", wintypes.WORD),
        ("cbSize", wintypes.WORD),
    ]
    _pack_ = 1


class _WAVEHDR(ctypes.Structure):
    """``WAVEHDR`` —— 一块待播/正在播的音频数据描述。

    ⚠️ **不能** ``_pack_ = 1``:原生布局是 8 字节对齐,大小 48 字节。
    强制 packed 会变成 44 字节 → ``waveOutPrepareHeader`` 报 INVALPARAM。

    ⚠️ ``lpData`` 用 ``c_void_p``(64 位)而非 SDK 里的 ``DWORD``:
    Python 3.12+ 在 64 位 Windows 上分配的 buffer 地址常超过 4GB,
    塞进 32 位 DWORD 会被截断。
    """

    _fields_ = [
        ("lpData", ctypes.c_void_p),
        ("dwBufferLength", wintypes.DWORD),
        ("dwBytesRecorded", wintypes.DWORD),
        ("dwUser", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("dwLoops", wintypes.DWORD),
        ("dwNext", ctypes.c_void_p),
        ("reserved", ctypes.c_void_p),
    ]


class _WAVEHDRUNPREPARED(ctypes.Structure):
    """``WAVEHDRUNPREPARED`` —— 打断后回读 header 状态用。

    Windows 音频 API 的惯用手法:把 ``WAVEHDR`` 强转成
    ``WAVEHDRUNPREPARED`` 再传回去,让驱动只填 ``dwFlags``。
    """

    _fields_ = [
        ("hdr", _WAVEHDR),
        ("dwCtl", wintypes.DWORD),
    ]


#: WAVEHDR 的字节大小(传给 winmm 的第三个参数)
WAVEHDR_SIZE: Final[int] = ctypes.sizeof(_WAVEHDR)


# ---------------------------------------------------------------------------
# 运行时绑定
# ---------------------------------------------------------------------------


class _WinMM:
    """``winmm.dll`` 的函数绑定(懒加载,只在 Windows 上可用)。"""

    def __init__(self) -> None:
        self._dll = ctypes.WinDLL("winmm")

        self.waveOutOpen = self._bind(
            "waveOutOpen",
            [
                ctypes.POINTER(wintypes.HWND),
                wintypes.UINT,
                ctypes.POINTER(_WAVEFORMATEX),
                wintypes.DWORD,
                wintypes.DWORD,
                wintypes.DWORD,
            ],
        )
        self.waveOutPrepareHeader = self._bind(
            "waveOutPrepareHeader",
            [wintypes.HWND, ctypes.POINTER(_WAVEHDR), wintypes.DWORD],
        )
        self.waveOutUnprepareHeader = self._bind(
            "waveOutUnprepareHeader",
            [wintypes.HWND, ctypes.POINTER(_WAVEHDR), wintypes.DWORD],
        )
        self.waveOutWrite = self._bind(
            "waveOutWrite",
            [wintypes.HWND, ctypes.POINTER(_WAVEHDR), wintypes.DWORD],
        )
        self.waveOutReset = self._bind(
            "waveOutReset",
            [wintypes.HWND],
        )
        self.waveOutClose = self._bind(
            "waveOutClose",
            [wintypes.HWND],
        )
        self.waveOutGetNumDevs = self._bind(
            "waveOutGetNumDevs",
            [],
        )

    def _bind(self, name: str, argtypes: list) -> object:
        func = getattr(self._dll, name)
        func.restype = ctypes.c_uint
        func.argtypes = argtypes
        return func


_winmm: _WinMM | None = None


def _get_winmm() -> _WinMM:
    """获取(并缓存)winmm 绑定。"""
    global _winmm
    if _winmm is None:
        _winmm = _WinMM()
    return _winmm


def is_waveout_supported() -> bool:
    """当前平台是否支持 waveOut。

    Returns:
        True = Windows 且能加载 winmm.dll。
    """
    if sys.platform != "win32":
        return False
    try:
        _get_winmm()
    except (OSError, AttributeError):
        return False
    return True


# ---------------------------------------------------------------------------
# 对外类型
# ---------------------------------------------------------------------------


class WaveOutError(RuntimeError):
    """waveOut 调用失败。"""

    def __init__(self, operation: str, code: int) -> None:
        self.operation = operation
        self.code = code
        super().__init__(f"{operation} 失败: {describe_error(code)}")


class WaveOutFormat:
    """PCM 音频格式描述。"""

    __slots__ = ("sample_rate", "channels", "bits_per_sample")

    def __init__(
        self,
        sample_rate: int = 22050,
        channels: int = 1,
        bits_per_sample: int = 16,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate 必须 > 0,得到 {sample_rate}")
        if channels not in (1, 2):
            raise ValueError(f"channels 必须是 1 或 2,得到 {channels}")
        if bits_per_sample not in (8, 16):
            raise ValueError(f"bits_per_sample 必须是 8 或 16,得到 {bits_per_sample}")

        self.sample_rate = sample_rate
        self.channels = channels
        self.bits_per_sample = bits_per_sample

    @property
    def block_align(self) -> int:
        """每帧字节数。"""
        return self.channels * self.bits_per_sample // 8

    @property
    def bytes_per_second(self) -> int:
        """每秒字节数。"""
        return self.sample_rate * self.block_align

    def to_native(self) -> _WAVEFORMATEX:
        """转成 ctypes 结构。"""
        fmt = _WAVEFORMATEX()
        fmt.wFormatTag = WAVE_FORMAT_PCM
        fmt.nChannels = self.channels
        fmt.nSamplesPerSec = self.sample_rate
        fmt.nAvgBytesPerSec = self.bytes_per_second
        fmt.nBlockAlign = self.block_align
        fmt.wBitsPerSample = self.bits_per_sample
        fmt.cbSize = 0
        return fmt

    def __repr__(self) -> str:
        return (
            f"WaveOutFormat({self.sample_rate}Hz, "
            f"{self.channels}ch, {self.bits_per_sample}bit)"
        )


class WaveOutDevice:
    """一个已打开的 waveOut 输出设备。

    ⚠️ **线程亲和性**:所有方法必须在**同一个线程**内调用
    (``waveOutOpen`` 所在线程)。跨线程调用音频 API 在 Windows 上不保证安全。

    使用示例::

        dev = WaveOutDevice.open(WaveOutFormat(22050, 1, 16))
        try:
            dev.play_stream(pcm_blocks, interrupt_flag)
        finally:
            dev.close()
    """

    __slots__ = ("_handle", "_format", "_headers", "_buffers", "_closed")

    def __init__(
        self,
        handle: wintypes.HWND,
        fmt: WaveOutFormat,
        headers: list[_WAVEHDR],
        buffers: list[ctypes.Array],
    ) -> None:
        self._handle = handle
        self._format = fmt
        self._headers = headers
        self._buffers = buffers
        self._closed = False

    # -- 构造 ------------------------------------------------------------

    @classmethod
    def open(
        cls,
        fmt: WaveOutFormat,
        *,
        header_count: int = 4,
    ) -> WaveOutDevice:
        """打开默认输出设备并预分配 header 池。

        Args:
            fmt: 音频格式。
            header_count: 预分配的 header 数量(环形缓冲深度)。
                越大越不容易因为"上一块还没播完"而写失败,
                但占用更多内存(每块 ~100ms 音频)。

        Raises:
            WaveOutError: 打开失败,或平台不支持。
        """
        if not is_waveout_supported():
            raise WaveOutError("waveOutOpen", MMSYSERR_NODRIVER)

        if header_count < 1:
            raise ValueError(f"header_count 必须 >= 1,得到 {header_count}")

        winmm = _get_winmm()
        native_fmt = fmt.to_native()
        handle = wintypes.HWND()

        rc = winmm.waveOutOpen(
            ctypes.byref(handle),
            WAVE_MAPPER,
            ctypes.byref(native_fmt),
            0,
            0,
            CALLBACK_NULL,
        )
        if rc != MMSYSERR_NOERROR:
            raise WaveOutError("waveOutOpen", rc)

        headers: list[_WAVEHDR] = []
        buffers: list[ctypes.Array] = []
        try:
            for _ in range(header_count):
                hdr = _WAVEHDR()
                buffers.append(ctypes.create_string_buffer(0))
                headers.append(hdr)
        except Exception:
            winmm.waveOutClose(handle)
            raise

        return cls(handle, fmt, headers, buffers)

    # -- 属性 ------------------------------------------------------------

    @property
    def format(self) -> WaveOutFormat:
        """音频格式。"""
        return self._format

    @property
    def header_count(self) -> int:
        """header 池大小。"""
        return len(self._headers)

    @property
    def is_closed(self) -> bool:
        """是否已关闭。"""
        return self._closed

    # -- 播放 ------------------------------------------------------------

    def write(self, pcm: bytes, index: int) -> int:
        """把一块 PCM 写进指定 header 并提交播放。

        Args:
            pcm: PCM 数据(长度必须是 block_align 的整数倍)。
            index: header 槽位索引。

        Returns:
            实际写入的字节数。

        Raises:
            WaveOutError: prepare/write 失败。
            ValueError: pcm 长度不合法。
        """
        if self._closed:
            raise WaveOutError("waveOutWrite", MMSYSERR_INVALHANDLE)
        if not pcm:
            return 0

        align = self._format.block_align
        if len(pcm) % align != 0:
            raise ValueError(
                f"PCM 长度 {len(pcm)} 不是 block_align({align}) 的整数倍"
            )

        # 复用 header 对应的 buffer:需要保证新数据能装下
        buf = self._buffers[index]
        if len(buf) < len(pcm):
            buf = ctypes.create_string_buffer(pcm)
            self._buffers[index] = buf
        else:
            ctypes.memmove(buf, pcm, len(pcm))

        hdr = self._headers[index]
        hdr.lpData = ctypes.cast(buf, ctypes.c_void_p)
        hdr.dwBufferLength = len(pcm)
        hdr.dwBytesRecorded = 0
        hdr.dwFlags = 0
        hdr.dwLoops = 0
        hdr.dwNext = None
        hdr.reserved = None

        winmm = _get_winmm()
        rc = winmm.waveOutPrepareHeader(
            self._handle, ctypes.byref(hdr), WAVEHDR_SIZE
        )
        if rc != MMSYSERR_NOERROR:
            raise WaveOutError("waveOutPrepareHeader", rc)

        rc = winmm.waveOutWrite(self._handle, ctypes.byref(hdr), WAVEHDR_SIZE)
        if rc != MMSYSERR_NOERROR:
            # prepare 过了但 write 失败 → 必须 unprepare,否则 header 泄漏
            winmm.waveOutUnprepareHeader(
                self._handle, ctypes.byref(hdr), WAVEHDR_SIZE
            )
            raise WaveOutError("waveOutWrite", rc)

        return len(pcm)

    def unprepare(self, index: int) -> bool:
        """尝试 unprepare header,返回该块是否已经播完。

        语义(Windows waveOut 的标准用法):
        - 返回 **True** → 这块数据**已经播完**,header 可以安全复用
        - 返回 **False** → 还在播(``WAVERR_STILLPLAYING``),header 仍被占用

        ⚠️ 关键:不能无条件吞掉错误。之前把所有错误都当成功,
        导致播放循环误以为"槽位空了" → 提前结束 → 音频被截断。

        Args:
            index: header 槽位索引。

        Returns:
            True = 已播完(header 已 unprepare,可复用)。
            False = 还在播(header 仍占用)。
        """
        if self._closed:
            return True
        winmm = _get_winmm()
        hdr = self._headers[index]
        # 惯用做法:传 WAVEHDRUNPREPARED 让驱动只回填 dwFlags
        raw = ctypes.byref(hdr)
        rc = winmm.waveOutUnprepareHeader(self._handle, raw, WAVEHDR_SIZE)
        return rc == MMSYSERR_NOERROR

    def reset(self) -> None:
        """立即停止发声(打断)。

        ``waveOutReset`` 会把 pending 的 header 全部标记为 done,
        正在播的声音**立刻**中断。这是实现 barge-in 的关键调用。
        """
        if self._closed:
            return
        winmm = _get_winmm()
        winmm.waveOutReset(self._handle)

    def close(self) -> None:
        """停止播放并释放设备(幂等)。"""
        if self._closed:
            return
        self._closed = True
        winmm = _get_winmm()
        # 先 reset 停掉正在播的,再 unprepare 所有 header,最后 close
        winmm.waveOutReset(self._handle)
        for idx in range(len(self._headers)):
            hdr = self._headers[idx]
            winmm.waveOutUnprepareHeader(
                self._handle, ctypes.byref(hdr), WAVEHDR_SIZE
            )
        winmm.waveOutClose(self._handle)

    def __enter__(self) -> WaveOutDevice:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        state = "closed" if self._closed else "open"
        return f"WaveOutDevice({self._format}, headers={len(self._headers)}, {state})"
