"""Click-through desktop overlay: control banner + expanding click ripples.

The overlay is only shown while the agent is working.  It never accepts mouse
or keyboard input (WS_EX_TRANSPARENT | WS_EX_NOACTIVATE on Windows), so the
user can keep interacting with whatever is underneath.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QGuiApplication, QLinearGradient, QPainter, QPainterPath, QPen, QRadialGradient
from PySide6.QtWidgets import QWidget

from ..actuator import virtual_screen_rect
from . import theme as T

HOTKEY_TEXT = "Ctrl+Alt+Q"


def _logical_screen_rects() -> list[tuple[QRectF, float, float, float]]:
    """Return [(qt_rect, phys_x, phys_y, physical_width_in_qt_px)] per screen.

    physical width in Qt px == qt_rect.width() * dpr, so phys → qt is
    ``qt_x + (px - phys_x) / (qt_w * dpr) * qt_w`` = ``qt_x + (px - phys_x) / dpr``.
    """
    out: list[tuple[QRectF, float, float, float]] = []
    try:
        screens = QGuiApplication.screens()
    except Exception:
        return out
    primary = QGuiApplication.primaryScreen()
    prim_geo = primary.geometry() if primary is not None else None
    for s in screens:
        g = s.geometry()
        dpr = float(s.devicePixelRatio() or 1.0)
        if prim_geo is not None and s is primary:
            phys_x, phys_y = 0.0, 0.0
        else:
            phys_x, phys_y = g.x() * dpr, g.y() * dpr
        out.append((QRectF(g), phys_x, phys_y, dpr))
    return out


def physical_to_logical(px: float, py: float) -> QPointF:
    """Map a physical virtual-desktop pixel (actuator space) into Qt logical coords."""
    rects = _logical_screen_rects()
    if not rects:
        return QPointF(px, py)
    for rect, phx, phy, dpr in rects:
        pw, ph = rect.width() * dpr, rect.height() * dpr
        if phx - 1 <= px <= phx + pw + 1 and phy - 1 <= py <= phy + ph + 1:
            return QPointF(rect.x() + (px - phx) / dpr, rect.y() + (py - phy) / dpr)
    # Fall back to the primary screen mapping
    rect, phx, phy, dpr = rects[0]
    return QPointF(rect.x() + (px - phx) / dpr, rect.y() + (py - phy) / dpr)


@dataclass
class _Ripple:
    x: float
    y: float
    born: float
    kind: str = "click"           # click | drag
    duration: float = 0.55


class ScreenOverlay(QWidget):
    """Transparent full-desktop overlay.  All coordinates passed to ripple() are physical px."""

    def __init__(self, show_ripples: bool = True, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
            | Qt.WindowType.NoDropShadowWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.show_ripples = show_ripples
        self._ripples: list[_Ripple] = []
        self._banner_alpha = 0.0
        self._banner_target = 0.0
        self._t0 = time.monotonic()
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._tick)
        self._geom_ok = False

    # -- geometry ------------------------------------------------------------
    def fit_to_desktop(self) -> None:
        try:
            vx, vy, vw, vh = virtual_screen_rect()
        except Exception:
            vw = vh = 0
        if vw <= 0 or vh <= 0:
            return
        tl = physical_to_logical(vx, vy)
        br = physical_to_logical(vx + vw, vy + vh)
        self.setGeometry(int(tl.x()), int(tl.y()), int(round(br.x() - tl.x())), int(round(br.y() - tl.y())))
        self._geom_ok = True

    # -- control -------------------------------------------------------------
    def activate(self) -> None:
        """Show the overlay with the control banner (call when an agent run starts)."""
        if not self._geom_ok:
            self.fit_to_desktop()
        self._banner_target = 1.0
        if not self.isVisible():
            self.show()
        if not self._timer.isActive():
            self._timer.start()
        self.update()

    def deactivate(self) -> None:
        self._banner_target = 0.0
        self.update()

    def ripple(self, x: float, y: float, kind: str = "click") -> None:
        if not self.show_ripples:
            return
        if not self.isVisible():
            self.activate()
            self._banner_target = 0.0
        now = time.monotonic()
        self._ripples.append(_Ripple(float(x), float(y), now, kind))
        if len(self._ripples) > 10:
            self._ripples = self._ripples[-10:]
        if not self._timer.isActive():
            self._timer.start()

    def clear_ripples(self) -> None:
        self._ripples.clear()
        self.update()

    def finish(self) -> None:
        """Fade the banner out; hide once fully faded and no ripples remain."""
        self._banner_target = 0.0

    def _tick(self) -> None:
        now = time.monotonic()
        self._ripples = [r for r in self._ripples if now - r.born < r.duration]
        self._banner_alpha += (self._banner_target - self._banner_alpha) * 0.18
        if self._banner_target == 0.0 and self._banner_alpha < 0.02:
            self._banner_alpha = 0.0
        self.update()
        if not self._ripples and self._banner_alpha <= 0.0 and self._banner_target == 0.0:
            self._timer.stop()
            self.hide()

    # -- painting ------------------------------------------------------------
    def _to_local(self, px: float, py: float) -> QPointF:
        rects = _logical_screen_rects()
        if not rects:
            q = QPointF(px, py)
        else:
            q = physical_to_logical(px, py)
        return QPointF(q.x() - self.x(), q.y() - self.y())

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        now = time.monotonic()
        w, h = self.width(), self.height()

        # ---- ripples -------------------------------------------------------
        for r in self._ripples:
            age = (now - r.born) / r.duration
            if age < 0 or age > 1:
                continue
            c = self._to_local(r.x, r.y)
            ease = 1.0 - pow(1.0 - age, 3)
            # Neutral ripples: a soft dark halo under white rings, so they read on any wallpaper.
            base_col = QColor("#FFFFFF")
            halo_r = 12 + 30 * ease
            hg = QRadialGradient(c, halo_r)
            hg.setColorAt(0.0, QColor(0, 0, 0, int(100 * (1 - age))))
            hg.setColorAt(1.0, QColor(0, 0, 0, 0))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(hg)
            p.drawEllipse(c, halo_r, halo_r)
            # expanding ring
            for k, delay in enumerate((0.0, 0.18)):
                a2 = (age - delay) / (1.0 - delay)
                if a2 <= 0 or a2 > 1:
                    continue
                rr = 8 + 38 * (1.0 - pow(1.0 - a2, 2.5))
                alpha = int(230 * pow(1.0 - a2, 1.4))
                pen = QPen(T.with_alpha(base_col.name(), alpha), 3.0 - 1.8 * a2)
                pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                p.setPen(pen)
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(c, rr, rr)
            # bright core dot
            core_a = int(255 * max(0.0, 1.0 - age * 1.7))
            if core_a > 0:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(255, 255, 255, core_a))
                p.drawEllipse(c, 3.6 * (1.0 - 0.4 * age), 3.6 * (1.0 - 0.4 * age))

        # ---- control banner -------------------------------------------------
        if self._banner_alpha > 0.01:
            self._paint_banner(p, w, h, self._banner_alpha)
        p.end()

    def _paint_banner(self, p: QPainter, w: int, h: int, alpha: float) -> None:
        p.setOpacity(max(0.0, min(1.0, alpha)))
        text_main = "DeskPilot is in control"
        text_sub = f"Move the mouse or press {HOTKEY_TEXT} to take over"
        f_main = T.primary_font(13.5, 700)
        f_sub = T.primary_font(12.0, 500)
        p.setFont(f_main)
        w_main = p.fontMetrics().horizontalAdvance(text_main)
        p.setFont(f_sub)
        w_sub = p.fontMetrics().horizontalAdvance(text_sub)
        pad = 16.0
        gap = 12.0
        dot_w = 22.0
        bw = pad + dot_w + gap + max(w_main, w_sub) + pad
        bh = 54.0
        bx = (w - bw) / 2.0
        by = 18.0 if h > 300 else max(6.0, (h - bh) / 2.0)
        rect = QRectF(bx, by, bw, bh)

        # shadow
        for i in range(5, 0, -1):
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(0, 0, 0, 10))
            p.drawRoundedRect(rect.adjusted(-i * 1.5, -i * 1.0 + 4, i * 1.5, i * 1.0 + 4), 18 + i, 18 + i)
        # body: solid near-black pill with white text — deliberately independent of the app
        # theme so it reads clearly over whatever is on the desktop.
        p.setPen(QPen(QColor(255, 255, 255, 30), 1.1))
        p.setBrush(QColor(12, 12, 14, 246))
        p.drawRoundedRect(rect, 18, 18)

        # pulsing dot (white, with a breathing halo)
        t = time.monotonic() - self._t0
        pulse = 0.5 + 0.5 * math.sin(t * 4.2)
        cx, cy = bx + pad + 8, by + bh / 2.0
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 255, 255, int(44 + 64 * pulse)))
        p.drawEllipse(QPointF(cx, cy), 9 + 3 * pulse, 9 + 3 * pulse)
        p.setBrush(QColor("#FFFFFF"))
        p.drawEllipse(QPointF(cx, cy), 5.0, 5.0)

        tx = bx + pad + dot_w + gap
        p.setFont(f_main)
        p.setPen(QColor("#FAFAFA"))
        p.drawText(QRectF(tx, by + 8, bw - (tx - bx) - pad, 20), int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), text_main)
        p.setFont(f_sub)
        p.setPen(QColor(250, 250, 250, 168))
        p.drawText(QRectF(tx, by + 28, bw - (tx - bx) - pad, 18), int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), text_sub)
        p.setOpacity(1.0)
