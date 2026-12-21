"""Win32 desktop actuator: smooth, human-like mouse motion + keyboard input.

Everything here uses ctypes + SendInput so there are no extra dependencies and
keystrokes work in any app (including ones that ignore synthetic window messages).
"""

from __future__ import annotations

import ctypes
import math
import random
import threading
import time
from ctypes import wintypes

user32 = ctypes.WinDLL("user32", use_last_error=True)
try:
    shcore = ctypes.WinDLL("shcore", use_last_error=True)
except OSError:  # pragma: no cover - pre Windows 8.1
    shcore = None

ULONG_PTR = ctypes.c_size_t


# ----------------------------------------------------------------------------
# DPI awareness
# ----------------------------------------------------------------------------
def enable_dpi_awareness() -> None:
    """Make screenshots and cursor coordinates share the same physical pixels."""
    try:
        user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        user32.SetProcessDpiAwarenessContext.restype = wintypes.BOOL
        if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):  # PER_MONITOR_AWARE_V2
            return
    except Exception:
        pass
    try:
        if shcore is not None:
            shcore.SetProcessDpiAwareness(2)
            return
    except Exception:
        pass
    try:
        user32.SetProcessDPIAware()
    except Exception:
        pass


# ----------------------------------------------------------------------------
# Structures / constants
# ----------------------------------------------------------------------------
class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD), ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD)]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


INPUT_MOUSE, INPUT_KEYBOARD = 0, 1
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_UNICODE = 0x0004
KEYEVENTF_SCANCODE = 0x0008

MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP = 0x0002, 0x0004
MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP = 0x0008, 0x0010
MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP = 0x0020, 0x0040
MOUSEEVENTF_WHEEL, MOUSEEVENTF_HWHEEL = 0x0800, 0x1000

user32.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int)
user32.SendInput.restype = wintypes.UINT
user32.MapVirtualKeyW.argtypes = (wintypes.UINT, wintypes.UINT)
user32.MapVirtualKeyW.restype = wintypes.UINT

EXTENDED_VKS = {0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E, 0x5B, 0x5C, 0x5D, 0x5F, 0x90, 0xA3, 0xA5}

VK_NAMES: dict[str, int] = {
    "ctrl": 0x11, "control": 0x11, "lctrl": 0xA2, "rctrl": 0xA3,
    "shift": 0x10, "lshift": 0xA0, "rshift": 0xA1,
    "alt": 0x12, "menu": 0x12, "lalt": 0xA4, "ralt": 0xA5,
    "win": 0x5B, "cmd": 0x5B, "meta": 0x5B, "super": 0x5B,
    "enter": 0x0D, "return": 0x0D, "esc": 0x1B, "escape": 0x1B, "tab": 0x09, "space": 0x20,
    "backspace": 0x08, "back": 0x08, "delete": 0x2E, "del": 0x2E, "insert": 0x2D, "ins": 0x2D,
    "home": 0x24, "end": 0x23, "pageup": 0x21, "pgup": 0x21, "pagedown": 0x22, "pgdn": 0x22,
    "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27,
    "capslock": 0x14, "printscreen": 0x2C, "prtsc": 0x2C, "pause": 0x13, "apps": 0x5D,
    "plus": 0xBB, "minus": 0xBD, "-": 0xBD, "+": 0xBB, "comma": 0xBC, "period": 0xBE, "dot": 0xBE,
    "slash": 0xBF, "semicolon": 0xBA, "backtick": 0xC0, "grave": 0xC0,
    "bracketleft": 0xDB, "bracketright": 0xDD, "backslash": 0xDC, "quote": 0xDE,
    "numpad0": 0x60, "numpad1": 0x61, "numpad2": 0x62, "numpad3": 0x63, "numpad4": 0x64,
    "numpad5": 0x65, "numpad6": 0x66, "numpad7": 0x67, "numpad8": 0x68, "numpad9": 0x69,
    "numlock": 0x90, "volumeup": 0xAF, "volumedown": 0xAE, "volumemute": 0xAD,
    "nexttrack": 0xB0, "prevtrack": 0xB1, "playpause": 0xB3,
}
for _i in range(1, 25):
    VK_NAMES[f"f{_i}"] = 0x6F + _i


class ActuatorError(Exception):
    pass


# ----------------------------------------------------------------------------
# Low-level helpers
# ----------------------------------------------------------------------------
def get_cursor() -> tuple[int, int]:
    pt = wintypes.POINT()
    user32.GetCursorPos(ctypes.byref(pt))
    return int(pt.x), int(pt.y)


def set_cursor(x: int, y: int) -> None:
    user32.SetCursorPos(int(round(x)), int(round(y)))


def virtual_screen_rect() -> tuple[int, int, int, int]:
    """(left, top, width, height) of the whole virtual desktop."""
    left = user32.GetSystemMetrics(76)
    top = user32.GetSystemMetrics(77)
    width = user32.GetSystemMetrics(78)
    height = user32.GetSystemMetrics(79)
    if width <= 0 or height <= 0:
        width, height, left, top = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1), 0, 0
    return int(left), int(top), int(width), int(height)


def _send(inputs: list[INPUT]) -> None:
    if not inputs:
        return
    arr = (INPUT * len(inputs))(*inputs)
    sent = user32.SendInput(len(inputs), arr, ctypes.sizeof(INPUT))
    if sent != len(inputs):
        raise ActuatorError("Windows blocked a synthetic input event.")


def _mouse_input(flags: int, dx: int = 0, dy: int = 0, data: int = 0) -> INPUT:
    inp = INPUT()
    inp.type = INPUT_MOUSE
    inp.mi = MOUSEINPUT(dx, dy, ctypes.c_uint32(data & 0xFFFFFFFF).value, flags, 0, 0)
    return inp


def _key_input(vk: int, up: bool = False, extended: bool | None = None, unicode_unit: int | None = None) -> INPUT:
    inp = INPUT()
    inp.type = INPUT_KEYBOARD
    if unicode_unit is not None:
        inp.ki = KEYBDINPUT(0, unicode_unit & 0xFFFF, KEYEVENTF_UNICODE | (KEYEVENTF_KEYUP if up else 0), 0, 0)
    else:
        if extended is None:
            extended = vk in EXTENDED_VKS
        scan = user32.MapVirtualKeyW(vk, 0) & 0xFF
        flags = (KEYEVENTF_KEYUP if up else 0) | (KEYEVENTF_EXTENDEDKEY if extended else 0)
        inp.ki = KEYBDINPUT(vk, scan, flags, 0, 0)
    return inp


def vk_for(token: str) -> int:
    t = token.strip().lower()
    if not t:
        raise ActuatorError("Empty key name.")
    if t in VK_NAMES:
        return VK_NAMES[t]
    if len(t) == 1:
        ch = t.upper()
        if "A" <= ch <= "Z" or "0" <= ch <= "9":
            return ord(ch)
        mapped = user32.VkKeyScanW(ord(t))
        if mapped != -1:
            return mapped & 0xFF
    raise ActuatorError(f"Unknown key name: {token!r}")


def parse_combo(combo: str | list | tuple) -> list[int]:
    if isinstance(combo, (list, tuple)):
        tokens = [str(t) for t in combo if str(t).strip()]
    else:
        tokens = [t for t in str(combo).replace(" ", "").split("+") if t != ""]
    if not tokens:
        raise ActuatorError("No keys given.")
    return [vk_for(t) for t in tokens]


def busy_sleep(seconds: float) -> None:
    """Sleep that is accurate to ~1 ms (time.sleep can overshoot on Windows)."""
    if seconds <= 0:
        return
    if seconds > 0.03:
        time.sleep(seconds - 0.02)
        seconds = 0.02
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        time.sleep(0)


# ----------------------------------------------------------------------------
# Actuator
# ----------------------------------------------------------------------------
class Actuator:
    """Executes mouse/keyboard actions with smooth movement and safe abort."""

    def __init__(self) -> None:
        self.stop_event = threading.Event()
        self.takeover_event = threading.Event()
        self.pause_on_mouse = True
        self.mouse_speed = 0.2           # 0 = instant, 1 = very silky
        self.type_speed = 0.25           # 0 = fast, 1 = slow & human
        self.abort_radius = 30           # px of mouse deviation treated as "user took over"
        self.on_action = None            # optional callback(kind, detail) for overlay ripples

        self._expected: tuple[int, int] | None = None
        self._expected_lock = threading.Lock()
        self._monitor_stop = threading.Event()
        self._monitor_thread: threading.Thread | None = None
        # Takeover detection is only armed while the agent is actually driving the mouse/keyboard.
        # While the model is "thinking" the user can move the mouse freely - that used to abort
        # the task during every slow step.
        self._armed = threading.Event()
        self.box_width = 0

    # -- session / safety ----------------------------------------------------
    def begin_session(self) -> None:
        self._armed.clear()
        self.stop_event.clear()
        self.takeover_event.clear()
        with self._expected_lock:
            self._expected = get_cursor()
        self._monitor_stop.clear()
        if self._monitor_thread is None or not self._monitor_thread.is_alive():
            self._monitor_thread = threading.Thread(target=self._monitor_loop, name="takeover-monitor", daemon=True)
            self._monitor_thread.start()

    def end_session(self) -> None:
        self._monitor_stop.set()
        t = self._monitor_thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=0.4)
        self._monitor_thread = None
        with self._expected_lock:
            self._expected = None

    def request_stop(self) -> None:
        self.stop_event.set()

    def arm_takeover(self) -> None:
        """Start watching for the user grabbing the mouse - called right before an action."""
        with self._expected_lock:
            self._expected = get_cursor()
        self._armed.set()

    def disarm_takeover(self) -> None:
        """Stop watching for mouse takeover (nothing is being driven right now)."""
        self._armed.clear()

    def _set_expected(self, x: int, y: int) -> None:
        with self._expected_lock:
            self._expected = (x, y)

    def _monitor_loop(self) -> None:
        off = 0
        while not self._monitor_stop.wait(0.02):
            if self.stop_event.is_set():
                off = 0
                continue
            cx, cy = get_cursor()
            if not self.pause_on_mouse or not self._armed.is_set():
                # Idle between actions / waiting on the model: follow the user's cursor instead of
                # treating their movement as an interruption.
                off = 0
                self._set_expected(cx, cy)
                continue
            with self._expected_lock:
                exp = self._expected
            if exp is None:
                continue
            dx, dy = cx - exp[0], cy - exp[1]
            if dx * dx + dy * dy > self.abort_radius * self.abort_radius:
                off += 1
                if off >= 3:
                    self.takeover_event.set()
                    self.stop_event.set()
                    return
            else:
                off = 0

    def _check_stop(self) -> None:
        if self.stop_event.is_set():
            raise StopRequested()

    def _emit(self, kind: str, detail: dict | None = None) -> None:
        cb = self.on_action
        if cb is not None:
            try:
                cb(kind, detail or {})
            except Exception:
                pass

    # -- timing helpers ------------------------------------------------------
    def move_duration(self, distance: float) -> float:
        # Blazing fast by default: a full-screen glide takes about 0.08 s at the default
        # speed (0.2); the curve stays smooth. Sliding to "silky" (1.0) stretches it to a
        # slow, human-like sweep, and 0 is an instant jump.
        base = 0.008 + distance / 22000.0
        dur = base * (0.35 + 2.35 * max(0.0, min(1.0, self.mouse_speed)))
        return max(0.02, min(1.4, dur))

    # -- mouse ---------------------------------------------------------------
    def smooth_move(self, tx: float, ty: float, duration: float | None = None, arc: bool = True) -> None:
        """Glide the cursor to (tx, ty) along a gently curved eased path."""
        tx, ty = float(tx), float(ty)
        sx, sy = get_cursor()
        dx, dy = tx - sx, ty - sy
        dist = math.hypot(dx, dy)
        if dist < 1.0:
            set_cursor(tx, ty)
            self._set_expected(*get_cursor())
            return
        dur = duration if duration is not None else self.move_duration(dist)
        steps = max(6, int(dur * 120))
        ux, uy = dx / dist, dy / dist
        px, py = -uy, ux
        if arc and dist > 70:
            side = random.choice((-1.0, 1.0))
            bow = min(dist * 0.075, 46.0) * random.uniform(0.55, 1.0) * side
        else:
            bow = 0.0
        c1x, c1y = sx + dx * 0.30 + px * bow, sy + dy * 0.30 + py * bow
        c2x, c2y = sx + dx * 0.70 + px * bow * 0.55, sy + dy * 0.70 + py * bow * 0.55

        start = time.perf_counter()
        for i in range(1, steps + 1):
            if i % 4 == 0:
                self._check_stop()
            t = i / steps
            # easeInOutCubic: soft acceleration, long smooth glide, soft landing
            e = 4 * t * t * t if t < 0.5 else 1 - pow(-2 * t + 2, 3) / 2
            mt = 1 - e
            x = mt * mt * mt * sx + 3 * mt * mt * e * c1x + 3 * mt * e * e * c2x + e * e * e * tx
            y = mt * mt * mt * sy + 3 * mt * mt * e * c1y + 3 * mt * e * e * c2y + e * e * e * ty
            set_cursor(x, y)
            self._set_expected(int(round(x)), int(round(y)))
            busy_sleep(start + dur * t - time.perf_counter())
        set_cursor(tx, ty)
        self._set_expected(*get_cursor())

    def _button_flags(self, button: str) -> tuple[int, int]:
        b = (button or "left").lower()
        if b == "right":
            return MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP
        if b in ("middle", "wheel"):
            return MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP
        return MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP

    def click(self, x: float | None = None, y: float | None = None, button: str = "left", count: int = 1,
              move: bool = True) -> None:
        if x is not None and y is not None:
            if move:
                self.smooth_move(x, y)
            else:
                set_cursor(x, y)
                self._set_expected(*get_cursor())
        self._check_stop()
        down, up = self._button_flags(button)
        count = max(1, min(3, int(count or 1)))
        cx, cy = get_cursor()
        for i in range(count):
            _send([_mouse_input(down)])
            busy_sleep(random.uniform(0.006, 0.012))
            _send([_mouse_input(up)])
            if i < count - 1:
                busy_sleep(random.uniform(0.03, 0.045))
        self._emit("click", {"x": cx, "y": cy, "button": button, "count": count})

    def drag(self, fx: float, fy: float, tx: float, ty: float, duration: float | None = None,
             button: str = "left") -> None:
        self.smooth_move(fx, fy)
        self._check_stop()
        down, up = self._button_flags(button)
        cx, cy = get_cursor()
        _send([_mouse_input(down)])
        self._emit("drag", {"x": cx, "y": cy})
        try:
            busy_sleep(0.02)
            dist = math.hypot(tx - fx, ty - fy)
            dur = duration if duration is not None else max(0.05, min(0.6, 0.03 + dist / 6000.0))
            self.smooth_move(tx, ty, duration=dur, arc=False)
            busy_sleep(0.02)
        finally:
            _send([_mouse_input(up)])

    def scroll(self, amount: int, direction: str = "down") -> None:
        """amount is in wheel notches (1 notch ~ 3 lines)."""
        self._check_stop()
        d = (direction or "down").lower()
        n = max(1, min(60, abs(int(amount or 3))))
        if d in ("up", "down"):
            delta = 120 * n * (-1 if d == "down" else 1)
            flag = MOUSEEVENTF_WHEEL
        else:
            delta = 120 * n * (-1 if d == "left" else 1)
            flag = MOUSEEVENTF_HWHEEL
        # Several small ticks feel smoother than one big jump in most apps.
        ticks = max(1, min(n, 12))
        per = int(delta / ticks)
        for i in range(ticks):
            self._check_stop()
            _send([_mouse_input(flag, data=per + (delta - per * ticks if i == ticks - 1 else 0))])
            busy_sleep(random.uniform(0.004, 0.008))

    # -- keyboard ------------------------------------------------------------
    def press_keys(self, combo: str | list | tuple) -> None:
        self._check_stop()
        vks = parse_combo(combo)
        downs = [_key_input(vk) for vk in vks]
        ups = [_key_input(vk, up=True) for vk in reversed(vks)]
        _send(downs)
        busy_sleep(random.uniform(0.006, 0.012))
        _send(ups)

    def type_text(self, text: str) -> None:
        if not text:
            return
        self._check_stop()
        # Blazing fast by default (~7 ms per character at 0.25); the Typing speed slider still
        # slows it down to a human rhythm at the top end.
        base = 0.002 + 0.020 * max(0.0, min(1.0, self.type_speed))
        for ch in text:
            self._check_stop()
            if ch == "\r":
                continue
            if ch == "\n":
                _send([_key_input(0x0D), _key_input(0x0D, up=True)])
                busy_sleep(base * 1.8)
                continue
            if ch == "\t":
                _send([_key_input(0x09), _key_input(0x09, up=True)])
                busy_sleep(base * 1.8)
                continue
            data = ch.encode("utf-16-le")
            for i in range(0, len(data), 2):
                unit = data[i] | (data[i + 1] << 8)
                _send([_key_input(0, unicode_unit=unit), _key_input(0, up=True, unicode_unit=unit)])
            busy_sleep(base * random.uniform(0.62, 1.45))


class StopRequested(Exception):
    """Raised inside an action when the run was stopped (user or button)."""


# ----------------------------------------------------------------------------
# Global emergency hotkey (Ctrl+Alt+Q by default)
# ----------------------------------------------------------------------------
WM_HOTKEY = 0x0312
WM_QUIT = 0x0012
MOD_ALT, MOD_CONTROL, MOD_SHIFT, MOD_WIN, MOD_NOREPEAT = 0x0001, 0x0002, 0x0004, 0x0008, 0x4000


class GlobalHotkey(threading.Thread):
    def __init__(self, callback, modifiers: int = MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, vk: int = 0x51):
        super().__init__(name="global-hotkey", daemon=True)
        self.callback = callback
        self.modifiers = modifiers
        self.vk = vk
        self.registered = False
        self._ready = threading.Event()
        self._thread_id = 0

    def run(self) -> None:
        self._thread_id = ctypes.windll.kernel32.GetCurrentThreadId()
        self.registered = bool(user32.RegisterHotKey(None, 1, self.modifiers, self.vk))
        self._ready.set()
        if not self.registered:
            return
        msg = wintypes.MSG()
        try:
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == WM_HOTKEY and msg.wParam == 1:
                    try:
                        self.callback()
                    except Exception:
                        pass
        finally:
            user32.UnregisterHotKey(None, 1)

    def stop(self) -> None:
        self._ready.wait(0.5)
        if self._thread_id:
            user32.PostThreadMessageW(self._thread_id, WM_QUIT, 0, 0)
