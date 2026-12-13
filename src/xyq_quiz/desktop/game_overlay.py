"""Small, non-activating Windows overlay, independent of the preview window."""
from __future__ import annotations

import ctypes as ct
from ctypes import wintypes as wt
import logging
import struct
import threading
from typing import Callable

import numpy as np

from xyq_quiz.capture.models import Rect
from xyq_quiz.recognition.models import ConfidenceLevel
from xyq_quiz.runtime.coordinator import GameHint


def answer_bounds(hint: GameHint, bounds: list[Rect]) -> Rect | None:
    """Use physical WGC pixels. Never stretch an old answer across a resize."""
    width, height = hint.frame_size
    x, y, w, h = hint.rect
    if (hint.level not in (ConfidenceLevel.CANDIDATE, ConfidenceLevel.HIGH)
            or not (0 <= x < x+w <= 1.000001 and 0 <= y < y+h <= 1.000001)):
        return None
    for area in bounds:
        if (area.width, area.height) != (width, height):
            continue
        left, top = round(width*x), round(height*y)
        right, bottom = round(width*(x+w)), round(height*(y+h))
        if right <= left or bottom <= top:
            return None
        return Rect(area.x + left, area.y + top, right-left, bottom-top)
    return None


def border_pixels(width: int, height: int, stroke: int, dashed: bool) -> np.ndarray:
    pixels = np.zeros((height, width, 4), dtype=np.uint8)
    red = (68, 68, 239, 255)  # BGRA #ef4444
    step = stroke * 5 if dashed else max(height, width)
    dash = stroke * 3 if dashed else step
    for x in range(0, width, step):
        pixels[:stroke, x:x+dash] = pixels[-stroke:, x:x+dash] = red
    for y in range(0, height, step):
        pixels[y:y+dash, :stroke] = pixels[y:y+dash, -stroke:] = red
    return pixels


def _api(dll, name, result, *args):
    function = getattr(dll, name)
    function.argtypes = args
    function.restype = result
    return function


class OverlayWindow:
    """All Win32 resources and message dispatch stay on one dedicated thread."""

    def __init__(self):
        u = self.user = ct.WinDLL("user32", use_last_error=True)
        g = self.gdi = ct.WinDLL("gdi32", use_last_error=True)
        dwm = ct.WinDLL("dwmapi", use_last_error=True)
        ptr, number, hwnd, flag = ct.c_void_p, ct.c_int, wt.HWND, wt.BOOL
        set_dpi = _api(u, "SetThreadDpiAwarenessContext", ptr, ptr)
        if not set_dpi(-4):  # PER_MONITOR_AWARE_V2 on this thread only
            raise ct.WinError(ct.get_last_error())
        _api(u, "CreateWindowExW", hwnd, wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD,
             number, number, number, number, hwnd, ptr, ptr, ptr)
        _api(u, "GetForegroundWindow", hwnd)
        _api(u, "GetWindowThreadProcessId", wt.DWORD, hwnd, ptr)
        _api(u, "IsWindowVisible", flag, hwnd)
        _api(u, "IsIconic", flag, hwnd)
        _api(u, "GetWindowRect", flag, hwnd, ptr)
        _api(u, "GetClientRect", flag, hwnd, ptr)
        _api(u, "ClientToScreen", flag, hwnd, ptr)
        self._dwm_bounds = _api(dwm, "DwmGetWindowAttribute", ct.c_long, hwnd, wt.DWORD, ptr, wt.DWORD)
        _api(u, "UpdateLayeredWindow", flag, hwnd, ptr, ptr, ptr, ptr, ptr, wt.DWORD, ptr, wt.DWORD)
        _api(u, "SetWindowPos", flag, hwnd, hwnd, number, number, number, number, wt.UINT)
        _api(u, "ShowWindow", flag, hwnd, number)
        _api(u, "DestroyWindow", flag, hwnd)
        _api(u, "PeekMessageW", flag, ptr, hwnd, wt.UINT, wt.UINT, wt.UINT)
        _api(u, "DispatchMessageW", ct.c_ssize_t, ptr)
        _api(g, "CreateCompatibleDC", ptr, ptr)
        _api(g, "CreateDIBSection", ptr, ptr, ptr, wt.UINT, ptr, ptr, wt.DWORD)
        _api(g, "SelectObject", ptr, ptr, ptr)
        _api(g, "DeleteObject", flag, ptr)
        _api(g, "DeleteDC", flag, ptr)
        # WS_EX_LAYERED | TRANSPARENT | NOACTIVATE | TOOLWINDOW. No owner,
        # child window, keyboard hook or event forwarding to the game.
        self.hwnd = u.CreateWindowExW(
            0x80000 | 0x20 | 0x08000000 | 0x80, "STATIC", "XYQQuiz 答案框",
            0x80000000, 0, 0, 1, 1, None, None, None, None,
        )
        if not self.hwnd:
            raise ct.WinError(ct.get_last_error())
        self._shown = None

    def _target(self, hint: GameHint) -> Rect | None:
        u, hwnd = self.user, hint.hwnd
        if u.GetForegroundWindow() != hwnd or u.IsIconic(hwnd) or not u.IsWindowVisible(hwnd):
            return None
        pid = wt.DWORD()
        if not u.GetWindowThreadProcessId(hwnd, ct.byref(pid)) or pid.value != hint.pid:
            return None
        bounds = []
        box = wt.RECT()
        # WGC normally uses extended frame bounds, excluding invisible resize
        # borders. Also handle borderless windows and client-only frame sizes.
        if self._dwm_bounds(hwnd, 9, ct.byref(box), ct.sizeof(box)) == 0 and box.right > box.left and box.bottom > box.top:
            bounds.append(Rect(box.left, box.top, box.right-box.left, box.bottom-box.top))
        if u.GetWindowRect(hwnd, ct.byref(box)) and box.right > box.left and box.bottom > box.top:
            bounds.append(Rect(box.left, box.top, box.right-box.left, box.bottom-box.top))
        origin = wt.POINT()
        if (u.GetClientRect(hwnd, ct.byref(box)) and u.ClientToScreen(hwnd, ct.byref(origin))
                and box.right > 0 and box.bottom > 0):
            bounds.append(Rect(origin.x, origin.y, box.right, box.bottom))
        return answer_bounds(hint, bounds)

    def _paint(self, rect: Rect, stroke: int, dashed: bool):
        g = self.gdi
        dc = g.CreateCompatibleDC(None)
        if not dc:
            raise ct.WinError(ct.get_last_error())
        bitmap = old = None
        try:
            header = struct.pack("<IiiHHIIiiII", 40, rect.width, -rect.height, 1, 32, 0, 0, 0, 0, 0, 0)
            bits = ct.c_void_p()
            bitmap = g.CreateDIBSection(dc, header, 0, ct.byref(bits), None, 0)
            if not bitmap or not bits.value:
                raise ct.WinError(ct.get_last_error())
            pixels = border_pixels(rect.width, rect.height, stroke, dashed)
            ct.memmove(bits, pixels.ctypes.data, pixels.nbytes)
            old = g.SelectObject(dc, bitmap)
            blend = (ct.c_ubyte * 4)(0, 0, 255, 1)
            if not old or not self.user.UpdateLayeredWindow(
                self.hwnd, None, ct.byref(wt.POINT(rect.x, rect.y)),
                ct.byref(wt.SIZE(rect.width, rect.height)), dc, ct.byref(wt.POINT()), 0, blend, 2,
            ):
                raise ct.WinError(ct.get_last_error())
        finally:
            if old:
                g.SelectObject(dc, old)
            if bitmap:
                g.DeleteObject(bitmap)
            g.DeleteDC(dc)

    def update(self, hint: GameHint | None) -> None:
        u = self.user
        message = wt.MSG()
        while u.PeekMessageW(ct.byref(message), None, 0, 0, 1):
            u.DispatchMessageW(ct.byref(message))
        rect = self._target(hint) if hint else None
        if rect is None:
            if self._shown is not None:
                u.ShowWindow(self.hwnd, 0)
                self._shown = None
            return
        style = (rect.width, rect.height, max(3, hint.frame_size[0] // 400),
                 hint.level is ConfidenceLevel.CANDIDATE)
        if self._shown == (rect, style):
            return
        if self._shown is None or self._shown[1] != style:
            self._paint(rect, style[2], style[3])
        # HWND_TOPMOST, SWP_NOACTIVATE | SWP_SHOWWINDOW
        if not u.SetWindowPos(self.hwnd, -1, rect.x, rect.y, rect.width, rect.height, 0x50):
            raise ct.WinError(ct.get_last_error())
        self._shown = (rect, style)

    def close(self):
        self.user.DestroyWindow(self.hwnd)


class GameOverlay:
    def __init__(self, source: Callable[[], GameHint | None], *, factory=OverlayWindow):
        self._source = source
        self._factory = factory
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._worker: threading.Thread | None = None
        self.error = ""

    @property
    def enabled(self) -> bool:
        return self._ready.is_set() and not self._stop.is_set() and not self.error

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            if not enabled:
                self._stop.set()
                if self._worker:
                    self._worker.join(timeout=1)
                return
            if self.enabled:
                return
            if self._worker and self._worker.is_alive():
                raise RuntimeError("浮层正在关闭，请稍后再试")
            self._stop.clear()
            self._ready.clear()
            self.error = ""
            self._worker = threading.Thread(target=self._run, name="xyq-answer-overlay", daemon=True)
            self._worker.start()
            if not self._ready.wait(2) or self.error:
                self._stop.set()
                raise RuntimeError(self.error or "浮层启动超时，请继续使用预览模式")

    def _run(self) -> None:
        try:
            window = self._factory()
            try:
                window.update(self._source())
                self._ready.set()
                while not self._stop.wait(.016):
                    window.update(self._source())
            finally:
                window.close()
        except Exception:
            logging.getLogger(__name__).exception("游戏浮层不可用")
            self.error = "游戏浮层不可用，已恢复预览模式"
        finally:
            self._stop.set()
            self._ready.set()
