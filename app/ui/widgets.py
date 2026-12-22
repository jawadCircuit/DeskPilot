"""Reusable DeskPilot widgets: orb, toggles, nav, status pill, activity feed, cards."""

from __future__ import annotations

import math
import time
from typing import Any

from PySide6.QtCore import (
    Property, QEasingCurve, QPointF, QPropertyAnimation, QRectF, QSize, Qt, QTimer, Signal,
)
from PySide6.QtGui import (
    QBrush, QColor, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap, QRadialGradient,
)
from PySide6.QtWidgets import (
    QAbstractButton, QComboBox, QFrame, QGraphicsOpacityEffect, QHBoxLayout, QLabel, QPlainTextEdit,
    QPushButton, QScrollArea, QSizePolicy, QVBoxLayout, QWidget,
)

from . import theme as T


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def repolish(w: QWidget) -> None:
    try:
        w.style().unpolish(w)
        w.style().polish(w)
        w.update()
    except Exception:
        pass


def label(text: str, name: str = "", wrap: bool = False, *, plain: bool = True) -> QLabel:
    lb = QLabel(text)
    if name:
        lb.setObjectName(name)
    if wrap:
        lb.setWordWrap(True)
        if plain:
            lb.setTextFormat(Qt.TextFormat.PlainText)
    return lb


def _qcolor(role: str, alpha: int | None = None) -> QColor:
    """QColor for a semantic role (or hex) with an optional 0..255 alpha."""
    c = QColor(T.color(role))
    if alpha is not None:
        c.setAlpha(max(0, min(255, int(alpha))))
    return c


def _lerp_color(a: str, b: str, t: float) -> QColor:
    ca, cb = QColor(a), QColor(b)
    t = max(0.0, min(1.0, t))
    return QColor(int(ca.red() + (cb.red() - ca.red()) * t),
                  int(ca.green() + (cb.green() - ca.green()) * t),
                  int(ca.blue() + (cb.blue() - ca.blue()) * t))


def bind_pixmap(lb: QLabel, icon: str, role: str = "muted", size: int = 16, dpr: float | None = None,
                *, fixed: bool = True) -> None:
    """Show an icon in a label and remember how to repaint it after a theme switch.

    ``role`` is a semantic palette role ("muted", "green", "amber", "red", "accent"…)
    or a raw hex colour.
    """
    lb._icon_bind = ("pixmap", icon, role, size, dpr, fixed)  # type: ignore[attr-defined]
    _apply_pixmap_bind(lb)


def _apply_pixmap_bind(lb: QLabel) -> None:
    bind = getattr(lb, "_icon_bind", None)
    if not bind or bind[0] != "pixmap":
        return
    _, icon, role, size, dpr, fixed = bind
    d = float(dpr if dpr is not None else (lb.devicePixelRatioF() or 1.0))
    if fixed:
        lb.setFixedSize(size, size)
    lb.setPixmap(T.icon_pixmap(icon, T.color(role), size, d))


def bind_button_icon(b: QAbstractButton, icon: str, role: str | None = None, size: int = 17,
                     active_role: str | None = None) -> None:
    """Set a button icon by role and keep it in sync with the button class and theme.

    With ``role=None`` the colour follows the button class: primary → ink, danger → red,
    link → accent, everything else → dim (brightening to text on hover).
    """
    b._icon_bind = ("button", icon, role, size, active_role)  # type: ignore[attr-defined]
    _apply_button_bind(b)


def _apply_button_bind(b: QAbstractButton) -> None:
    bind = getattr(b, "_icon_bind", None)
    if not bind or bind[0] != "button":
        return
    _, icon, role, size, active_role = bind
    cls = str(b.property("class") or "")
    if role is None:
        if cls == "primary":
            role, active_role = "ink", "ink"
        elif cls == "danger":
            role, active_role = "red", "red"
        elif cls == "link":
            role, active_role = "accent", "accent"
        else:
            role, active_role = "dim", "text"
    elif active_role is None:
        active_role = role
    b.setIcon(T.make_icon(icon, T.color(role), size, 2, active_color=T.color(active_role)))
    b.setIconSize(QSize(size, size))


def retheme_tree(root: QWidget) -> None:
    """Re-resolve every role-bound icon and repaint custom widgets after a theme switch."""
    if root is None:
        return
    for w in [root, *root.findChildren(QWidget)]:
        bind = getattr(w, "_icon_bind", None)
        if bind:
            if bind[0] == "pixmap" and isinstance(w, QLabel):
                _apply_pixmap_bind(w)
            elif bind[0] == "button" and isinstance(w, QAbstractButton):
                _apply_button_bind(w)
        if hasattr(w, "retheme"):
            try:
                w.retheme()
            except Exception:
                pass
        # No per-widget repolish: Qt re-polishes every widget itself when the
        # application stylesheet is replaced, and doing it again here is slow.


def hline() -> QFrame:
    f = QFrame()
    f.setObjectName("hline")
    f.setFixedHeight(1)
    return f


def vbox(parent: QWidget | None = None, margins: tuple[int, int, int, int] = (0, 0, 0, 0), spacing: int = 10) -> QVBoxLayout:
    lay = QVBoxLayout(parent) if parent is not None else QVBoxLayout()
    lay.setContentsMargins(*margins)
    lay.setSpacing(spacing)
    return lay


def hbox(parent: QWidget | None = None, margins: tuple[int, int, int, int] = (0, 0, 0, 0), spacing: int = 10) -> QHBoxLayout:
    lay = QHBoxLayout(parent) if parent is not None else QHBoxLayout()
    lay.setContentsMargins(*margins)
    lay.setSpacing(spacing)
    return lay


def btn(text: str, cls: str = "ghost", icon: str | None = None, icon_color: str | None = None,
        icon_size: int = 17) -> QPushButton:
    b = QPushButton(text)
    b.setProperty("class", cls)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    if icon:
        bind_button_icon(b, icon, icon_color, icon_size)
    return b


def icon_btn(icon: str, tooltip: str, size: int = 38, icon_size: int = 20, color: str = "dim",
             cls: str = "icon", active: str | None = None) -> QPushButton:
    b = QPushButton()
    b.setProperty("class", cls)
    bind_button_icon(b, icon, color, icon_size, active)
    b.setFixedSize(size, size)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    b.setToolTip(tooltip)
    b.setAccessibleName(tooltip)
    return b


def set_btn_icon(b: QPushButton, icon: str, color: str | None = None, size: int = 17,
                 active: str | None = None) -> None:
    """Change a button's icon.  ``color`` / ``active`` are roles ("ink", "dim", "accent"…) or hex."""
    bind_button_icon(b, icon, color, size, active)


def combo_label(text: str, hint: str | None = None) -> QWidget:
    w = QWidget()
    lay = vbox(w, (0, 0, 0, 0), 4)
    lay.addWidget(label(text, "fieldLabel"))
    if hint:
        h = label(hint, "fieldHint", wrap=True)
        lay.addWidget(h)
    return w


# ----------------------------------------------------------------------------
# Card
# ----------------------------------------------------------------------------
class Card(QFrame):
    def __init__(self, parent: QWidget | None = None, margins: tuple[int, int, int, int] = (18, 16, 18, 16),
                 spacing: int = 12, soft: bool = False):
        super().__init__(parent)
        self.setObjectName("cardSoft" if soft else "card")
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(*margins)
        self.lay.setSpacing(spacing)

    def add_header(self, title: str, hint: str | None = None, right: QWidget | None = None, icon: str | None = None) -> QWidget:
        row = QWidget()
        h = hbox(row, (0, 0, 0, 0), 10)
        if icon:
            ic = QLabel()
            bind_pixmap(ic, icon, "accent_soft", 18)
            h.addWidget(ic, 0, Qt.AlignmentFlag.AlignTop)
        col = QWidget()
        v = vbox(col, (0, 0, 0, 0), 2)
        v.addWidget(label(title, "cardTitle", wrap=True))
        if hint:
            v.addWidget(label(hint, "cardHint", wrap=True))
        h.addWidget(col, 1)
        if right is not None:
            h.addWidget(right, 0, Qt.AlignmentFlag.AlignTop)
        self.lay.addWidget(row)
        return row


# ----------------------------------------------------------------------------
# Page header
# ----------------------------------------------------------------------------
class PageHeader(QWidget):
    def __init__(self, title: str, subtitle: str, parent: QWidget | None = None):
        super().__init__(parent)
        h = hbox(self, (0, 0, 0, 0), 12)
        col = QWidget()
        v = vbox(col, (0, 0, 0, 0), 3)
        self.title = label(title, "pageTitle")
        self.subtitle = label(subtitle, "pageSubtitle", wrap=True)
        v.addWidget(self.title)
        v.addWidget(self.subtitle)
        h.addWidget(col, 1)
        self.right = QWidget()
        self.right_lay = hbox(self.right, (0, 0, 0, 0), 8)
        h.addWidget(self.right, 0, Qt.AlignmentFlag.AlignVCenter)

    def add_right(self, w: QWidget) -> None:
        self.right_lay.addWidget(w, 0, Qt.AlignmentFlag.AlignVCenter)


# ----------------------------------------------------------------------------
# Sidebar nav button (fully custom painted)
# ----------------------------------------------------------------------------
class NavButton(QAbstractButton):
    def __init__(self, icon: str, text: str, parent: QWidget | None = None):
        super().__init__(parent)
        self._icon = icon
        self._text = text
        self._hover = False
        self.setCheckable(True)
        self.setAutoExclusive(False)
        self.setFixedHeight(44)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setAccessibleName(text)

    def enterEvent(self, e) -> None:  # noqa: N802
        self._hover = True
        self.update()
        super().enterEvent(e)

    def leaveEvent(self, e) -> None:  # noqa: N802
        self._hover = False
        self.update()
        super().leaveEvent(e)

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        r = QRectF(0.5, 0.5, w - 1, h - 1)
        active = self.isChecked()
        # Active = solid inverted pill (white in dark theme, near-black in light theme).
        if active:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(T.ACCENT))
            p.drawRoundedRect(r, 11, 11)
        elif self._hover:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(T.HOVER))
            p.drawRoundedRect(r, 11, 11)
        color = T.ACCENT_INK if active else (T.TEXT if self._hover else T.MUTED)
        dpr = float(self.devicePixelRatioF() or 1.0)
        pm = T.icon_pixmap(self._icon, color, 20, dpr)
        p.drawPixmap(QPointF(15, (h - 20) / 2.0), pm)
        p.setFont(T.primary_font(13.5, 700 if active else 500))
        p.setPen(QColor(color))
        p.drawText(QRectF(46, 0, w - 54, h), int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), self._text)
        p.end()


# ----------------------------------------------------------------------------
# Status pill
# ----------------------------------------------------------------------------
_PILL_STATES = ("idle", "working", "acting", "voice", "warn", "error", "ok")


def _pill_style(state: str) -> tuple[str, int, int, int]:
    """(hex, fill alpha, line alpha, pulse alpha 0..255) for a pill state in the active theme."""
    styles = {
        "idle": (T.MUTED, 14, 46, 0),
        "working": (T.ACCENT, 22, 74, 70),
        "acting": (T.ACCENT, 34, 100, 84),
        "voice": (T.ACCENT, 22, 74, 0),
        "warn": (T.AMBER, 22, 80, 0),
        "error": (T.RED, 24, 84, 0),
        "ok": (T.GREEN, 20, 68, 0),
    }
    return styles.get(state, styles["idle"])


class StatusPill(QWidget):
    def __init__(self, text: str = "Ready", state: str = "idle", parent: QWidget | None = None):
        super().__init__(parent)
        self._text = text
        self._state = state
        self._pulse = 0.0
        self.setFixedHeight(30)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._timer = QTimer(self)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self._tick)

    def _tick(self) -> None:
        self._pulse = (self._pulse + 0.05) % 1.0
        self.update()

    def set_state(self, state: str, text: str | None = None) -> None:
        if text is not None:
            self._text = text
        self._state = state if state in _PILL_STATES else "idle"
        self._pulse = 0.0
        if self._state in ("working", "acting"):
            if not self._timer.isActive():
                self._timer.start()
        else:
            self._timer.stop()
        self.updateGeometry()
        self.adjustSize()
        self.update()

    def sizeHint(self) -> QSize:  # noqa: N802
        fm = self.fontMetrics()
        return QSize(40 + fm.horizontalAdvance(self._text), 30)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return self.sizeHint()

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        color, fill_a, line_a, pulse_a = _pill_style(self._state)
        p.setPen(QPen(T.with_alpha(color, line_a), 1))
        p.setBrush(T.with_alpha(color, fill_a))
        p.drawRoundedRect(QRectF(0.5, 0.5, w - 1, h - 1), (h - 1) / 2.0, (h - 1) / 2.0)
        cx, cy = 17.0, h / 2.0
        if pulse_a:
            pr = 5.0 + 6.0 * self._pulse
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(T.with_alpha(color, int(pulse_a * (1.0 - self._pulse))))
            p.drawEllipse(QPointF(cx, cy), pr, pr)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(color))
        p.drawEllipse(QPointF(cx, cy), 3.6, 3.6)
        p.setFont(T.primary_font(12.2, 600))
        p.setPen(QColor(T.MUTED if self._state == "idle" else T.TEXT_DIM))
        p.drawText(QRectF(29, 0, w - 37, h), int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), self._text)
        p.end()


# ----------------------------------------------------------------------------
# Toggle switch
# ----------------------------------------------------------------------------
class ToggleSwitch(QAbstractButton):
    def __init__(self, checked: bool = False, parent: QWidget | None = None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(checked)
        self.setFixedSize(44, 26)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._offset = 1.0 if checked else 0.0
        self._anim = QPropertyAnimation(self, b"offset", self)
        self._anim.setDuration(150)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)

    def _get_offset(self) -> float:
        return self._offset

    def _set_offset(self, v: float) -> None:
        self._offset = float(v)
        self.update()

    offset = Property(float, _get_offset, _set_offset)

    def set_checked_silent(self, value: bool) -> None:
        self.setChecked(bool(value))
        self._anim.stop()
        self._set_offset(1.0 if value else 0.0)

    def nextCheckState(self) -> None:  # noqa: N802
        super().nextCheckState()
        self._animate()

    def _animate(self) -> None:
        target = 1.0 if self.isChecked() else 0.0
        self._anim.stop()
        self._anim.setStartValue(self._offset)
        self._anim.setEndValue(target)
        self._anim.start()

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        track = QRectF(1, 3, 42, 20)
        mix = max(0.0, min(1.0, self._offset))
        if self.isEnabled() and self.hasFocus():
            p.setPen(QPen(_qcolor("accent", 90), 1.5))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(track.adjusted(-1.0, -1.0, 1.0, 1.0), 11, 11)
        # Track slides from a quiet grey to the inverted accent; knob from grey to ink/white.
        p.setPen(QPen(_qcolor("border", 220), 1))
        p.setBrush(_lerp_color(T.TOGGLE_OFF, T.ACCENT, mix))
        p.drawRoundedRect(track, 10, 10)
        cx = 12.0 + 20.0 * mix
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(_lerp_color(T.KNOB_OFF, T.KNOB_ON, mix))
        p.drawEllipse(QPointF(cx, 13), 7.4, 7.4)
        p.end()


# ----------------------------------------------------------------------------
# Orb (animated voice presence)
# ----------------------------------------------------------------------------
_ORB_STATES = ("off", "waiting", "awake", "listening", "listening_once", "thinking", "transcribing",
               "speaking", "connecting", "reconnecting")


class Orb(QWidget):
    """A flat, monochrome presence disc that reacts to the voice state.

    Active states are a solid accent disc (white in the dark theme, near-black in the
    light theme) with ink-drawn rings and a centre dot that breathes with the voice.
    Negotiating states turn amber; "waiting" (asleep, listening for the wake word) is a
    quiet recessed disc with one slow pulse; "off" is a quiet recessed disc at rest.
    """

    def __init__(self, parent: QWidget | None = None, diameter: int = 200):
        super().__init__(parent)
        self._state = "off"
        self._level = 0.0           # 0..1 smoothed voice level
        self._target_level = 0.0
        self._t0 = time.monotonic()
        self.setFixedSize(diameter, diameter)
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)

    def showEvent(self, e) -> None:  # noqa: N802
        self._timer.start()
        super().showEvent(e)

    def hideEvent(self, e) -> None:  # noqa: N802
        self._timer.stop()
        super().hideEvent(e)

    def state(self) -> str:
        return self._state

    def set_state(self, state: str) -> None:
        if state not in _ORB_STATES:
            state = "listening" if state == "idle" else "off"
        if state != self._state:
            self._state = state
            self.update()

    def set_level(self, db: float) -> None:
        # db is roughly -60..0
        lv = max(0.0, min(1.0, (float(db) + 58.0) / 50.0))
        self._target_level = lv

    def _tick(self) -> None:
        self._level += (self._target_level - self._level) * 0.25
        self._target_level *= 0.9
        self.update()

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        cx, cy = w / 2.0, h / 2.0
        R = min(w, h) * 0.205
        t = time.monotonic() - self._t0
        st = self._state
        off = st == "off"
        quiet = st == "waiting"
        warm = st in ("connecting", "reconnecting")
        tone = T.AMBER if warm else (T.MUTED if (off or quiet) else T.ACCENT)
        ink = T.MUTED if (off or quiet) else T.on_color(tone)
        lv = self._level if st in ("speaking", "listening", "listening_once", "awake") else 0.0

        # ---- state specific outer effects (no glow: thin rings, arcs and dots) ----------
        if quiet:
            # Asleep, listening for the wake word: a recessed disc with one slow, quiet pulse.
            ph = (t * 0.35) % 1.0
            rr = R * (1.42 + 0.55 * ph)
            p.setPen(QPen(T.with_alpha(T.MUTED, int(130 * (1.0 - ph))), 1.3))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QPointF(cx, cy), rr, rr)
            p.setPen(QPen(T.with_alpha(T.MUTED, 80), 1.1))
            p.drawEllipse(QPointF(cx, cy), R * 1.42, R * 1.42)
        elif st == "awake":
            # Woken up, waiting for the request: steady accent rings (no outward pulses).
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(T.with_alpha(tone, 150), 1.6))
            p.drawEllipse(QPointF(cx, cy), R * 1.42, R * 1.42)
            p.setPen(QPen(T.with_alpha(tone, 70), 1.1))
            p.drawEllipse(QPointF(cx, cy), R * 1.66, R * 1.66)
        elif st in ("listening", "listening_once"):
            speed = 0.95 if st == "listening_once" else 0.55
            for i in range(2):
                ph = (t * speed + i * 0.5) % 1.0
                rr = R * (1.42 + 0.85 * ph)
                p.setPen(QPen(T.with_alpha(tone, int((160 if st == "listening_once" else 100) * (1.0 - ph))), 1.4))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(QPointF(cx, cy), rr, rr)
            p.setPen(QPen(T.with_alpha(tone, 44), 1.1))
            p.drawEllipse(QPointF(cx, cy), R * 1.42, R * 1.42)
        elif st in ("thinking", "transcribing", "connecting", "reconnecting"):
            speed = {"thinking": 210.0, "transcribing": 300.0, "connecting": 150.0, "reconnecting": 120.0}[st]
            ring_r = R * 1.48
            p.setPen(QPen(T.with_alpha(tone, 46), 1.3))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QPointF(cx, cy), ring_r, ring_r)
            rect = QRectF(cx - ring_r, cy - ring_r, ring_r * 2, ring_r * 2)
            pen = QPen(QColor(tone), 3.0)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            start = int((-t * speed) * 16)
            p.drawArc(rect, start, int(90 * 16))
            pen2 = QPen(T.with_alpha(tone, 150), 3.0)
            pen2.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen2)
            p.drawArc(rect, start + int(150 * 16), int(24 * 16))
            if warm:
                a = t * 2.4
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(tone))
                p.drawEllipse(QPointF(cx + ring_r * math.cos(a), cy + ring_r * math.sin(a)), 3.4, 3.4)
        elif st == "speaking":
            # three orbiting dots that swell with the voice level
            for i in range(3):
                a = t * 1.9 + i * (2 * math.pi / 3)
                orbit = R * (1.56 + 0.05 * math.sin(t * 3.0 + i))
                bx, by = cx + orbit * math.cos(a), cy + orbit * math.sin(a)
                br = R * (0.17 + 0.04 * math.sin(t * 6.0 + i * 1.7) + 0.06 * lv)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(T.with_alpha(tone, 240 - i * 60))
                p.drawEllipse(QPointF(bx, by), br, br)
            p.setPen(QPen(T.with_alpha(tone, 42), 1.1))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QPointF(cx, cy), R * 1.48, R * 1.48)

        # ---- core disc --------------------------------------------------------------
        breath = math.sin(t * 2.1) * 0.035
        if st == "speaking":
            breath = math.sin(t * 8.5) * 0.045 + lv * 0.16
        elif st in ("listening", "listening_once", "awake"):
            breath = math.sin(t * 2.6) * 0.04 + lv * 0.12
        elif quiet:
            breath = math.sin(t * 1.5) * 0.03
        elif warm:
            breath = math.sin(t * 3.6) * 0.02
        elif off:
            breath = 0.0
        r = R * (1.0 + breath)
        if off or quiet:
            p.setPen(QPen(QColor(T.BORDER), 1.2))
            p.setBrush(QColor(T.PANEL_3))
        else:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(tone))
        p.drawEllipse(QPointF(cx, cy), r, r)

        # ---- ink details drawn on the disc ------------------------------------------
        if off or quiet:
            # Resting dot; while waiting for the wake word it breathes gently.
            dot_r = R * (0.10 + (0.035 * (0.5 + 0.5 * math.sin(t * 1.5)) if quiet else 0.0))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(T.with_alpha(ink, 170))
            p.drawEllipse(QPointF(cx, cy), dot_r, dot_r)
        else:
            p.setPen(QPen(T.with_alpha(ink, 56), 1.6))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QPointF(cx, cy), r * 0.62, r * 0.62)
            if st in ("thinking", "transcribing", "connecting", "reconnecting"):
                dot_r = r * (0.14 + 0.035 * math.sin(t * 5.0))
            else:
                dot_r = r * (0.15 + 0.11 * lv)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(T.with_alpha(ink, 210))
            p.drawEllipse(QPointF(cx, cy), dot_r, dot_r)
        p.end()


# ----------------------------------------------------------------------------
# Level meter (thin bars)
# ----------------------------------------------------------------------------
class LevelMeter(QWidget):
    def __init__(self, parent: QWidget | None = None, bars: int = 28):
        super().__init__(parent)
        self._bars = bars
        self._vals = [0.0] * bars
        self._target = 0.0
        self.setFixedHeight(26)
        self.setMinimumWidth(140)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._tick)

    def showEvent(self, e) -> None:  # noqa: N802
        self._timer.start()
        super().showEvent(e)

    def hideEvent(self, e) -> None:  # noqa: N802
        self._timer.stop()
        super().hideEvent(e)

    def set_level(self, db: float) -> None:
        self._target = max(0.0, min(1.0, (float(db) + 56.0) / 46.0))

    def _tick(self) -> None:
        self._target *= 0.86
        self._vals = self._vals[1:] + [self._target]
        if any(v > 0.01 for v in self._vals) or self._target > 0.01:
            self.update()
        else:
            self.update()

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        n = self._bars
        gap = 3.0
        bw = max(2.0, (w - gap * (n - 1)) / n)
        cy = h / 2.0
        for i, v in enumerate(self._vals):
            phase = 0.5 + 0.5 * math.sin(i * 0.55)
            hh = 2.2 + v * (h - 4.0) * (0.45 + 0.55 * phase)
            x = i * (bw + gap)
            # monochrome: bars in the accent colour, alpha follows the level
            col = QColor(T.ACCENT)
            col.setAlpha(58 + int(190 * min(1.0, v * 2.2)))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(col)
            p.drawRoundedRect(QRectF(x, cy - hh / 2.0, bw, hh), bw / 2.0, bw / 2.0)
        p.end()


# ----------------------------------------------------------------------------
# Combo box with a painted chevron
# ----------------------------------------------------------------------------
class Combo(QComboBox):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumHeight(38)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMaxVisibleItems(14)

    def paintEvent(self, e) -> None:  # noqa: N802
        super().paintEvent(e)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        color = T.FAINT if not self.isEnabled() else (T.ACCENT if self.underMouse() else T.MUTED)
        dpr = float(self.devicePixelRatioF() or 1.0)
        pm = T.icon_pixmap("chevron-down", color, 14, dpr)
        p.drawPixmap(QPointF(self.width() - 25, (self.height() - 14) / 2.0), pm)
        p.end()


# ----------------------------------------------------------------------------
# Bubbles
# ----------------------------------------------------------------------------
class BubbleRow(QWidget):
    """A chat bubble that hugs its text and never grows past ~82% of the feed."""

    def __init__(self, text: str, role: str = "user", meta: str = "", parent: QWidget | None = None):
        super().__init__(parent)
        self.role = role
        self._bubble = QFrame()
        self._bubble.setObjectName("bubbleUser" if role == "user" else "bubbleAssistant")
        v = vbox(self._bubble, (13, 9, 13, 10), 4)
        self._label = QLabel(text)
        self._label.setObjectName("bubbleUserText" if role == "user" else "bubbleAssistantText")
        self._label.setWordWrap(True)
        self._label.setTextFormat(Qt.TextFormat.PlainText)
        self._label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._label.setStyleSheet("background: transparent; border: none;")
        v.addWidget(self._label)
        self._meta = QLabel(meta)
        self._meta.setObjectName("bubbleUserMeta" if role == "user" else "bubbleAssistantMeta")
        self._meta.setStyleSheet("background: transparent; border: none;")
        self._meta.setVisible(bool(meta))
        v.addWidget(self._meta)
        self._row = hbox(self, (0, 0, 0, 0), 0)
        if role == "user":
            self._row.addStretch(1)
            self._row.addWidget(self._bubble)
        else:
            self._row.addWidget(self._bubble)
            self._row.addStretch(1)

        self._fit()

    def text(self) -> str:
        return self._label.text()

    def set_text(self, text: str) -> None:
        self._label.setText(text)
        self._fit()

    def set_meta(self, meta: str) -> None:
        self._meta.setText(meta)
        self._meta.setVisible(bool(meta))
        self._fit()

    def _fit(self) -> None:
        """Hug short messages; wrap long ones at ~80% of the feed instead of squeezing to a column."""
        w = self.width()
        avail = max(200, int((w if w > 0 else 520) * 0.80))
        self._label.ensurePolished()
        fm = self._label.fontMetrics()
        text_w = max((fm.horizontalAdvance(line) for line in self._label.text().split("\n")), default=0)
        meta_w = 0
        if self._meta.text():
            self._meta.ensurePolished()
            meta_w = self._meta.fontMetrics().horizontalAdvance(self._meta.text())
        want = max(text_w, meta_w) + 30          # bubble left/right padding (13 + 13) + slack
        self._bubble.setFixedWidth(int(max(88, min(avail, want))))

    def resizeEvent(self, e) -> None:  # noqa: N802
        super().resizeEvent(e)
        if e.oldSize().width() != e.size().width():
            self._fit()


# ----------------------------------------------------------------------------
# Info / error lines
# ----------------------------------------------------------------------------
_LINE_KINDS = ("info", "success", "warn", "error", "stop", "think")


def _line_style(kind: str) -> tuple[str, str]:
    """(icon name, colour role) for an info line kind."""
    return {
        "info": ("info", "muted"),
        "success": ("check", "green"),
        "warn": ("alert", "amber"),
        "error": ("alert", "red"),
        "stop": ("stop", "dim"),
        "think": ("spark", "accent_soft"),
    }.get(kind, ("info", "muted"))


class InfoLine(QWidget):
    def __init__(self, text: str, kind: str = "info", parent: QWidget | None = None):
        super().__init__(parent)
        self._kind = kind if kind in _LINE_KINDS else "info"
        icon, role = _line_style(self._kind)
        h = hbox(self, (4, 2, 4, 2), 8)
        ic = QLabel()
        bind_pixmap(ic, icon, role, 15)
        h.addWidget(ic, 0, Qt.AlignmentFlag.AlignTop)
        self._label = QLabel(text)
        self._label.setObjectName("lineInfo")
        self._label.setProperty("kind", "warn" if self._kind == "stop" else self._kind)
        self._label.setWordWrap(True)
        self._label.setTextFormat(Qt.TextFormat.PlainText)
        self._label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        h.addWidget(self._label, 1)

    def text(self) -> str:
        return self._label.text()

    def set_text(self, text: str) -> None:
        self._label.setText(text)


# ----------------------------------------------------------------------------
# Step card + action row
# ----------------------------------------------------------------------------
class ActionRow(QFrame):
    def __init__(self, kind: str, text: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.kind = kind
        self.setObjectName("actionRow")
        h = hbox(self, (0, 2, 0, 2), 9)
        ic = QLabel()
        bind_pixmap(ic, T.ACTION_ICONS.get(kind, "dot"), "accent_soft", 16)
        h.addWidget(ic, 0, Qt.AlignmentFlag.AlignTop)
        self._icon = ic
        self._kind = kind
        self.label = QLabel(text)
        self.label.setObjectName("actionLabel")
        self.label.setWordWrap(True)
        self.label.setTextFormat(Qt.TextFormat.PlainText)
        self.label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        h.addWidget(self.label, 1)
        self.state_icon = QLabel()
        self.state_icon.setFixedSize(16, 16)
        h.addWidget(self.state_icon, 0, Qt.AlignmentFlag.AlignTop)
        self.set_state("pending")

    def set_state(self, state: str, error: str = "") -> None:
        if state == "ok":
            bind_pixmap(self.state_icon, "check", "green", 16)
            bind_pixmap(self._icon, T.ACTION_ICONS.get(self._kind, "dot"), "dim", 16)
        elif state == "failed":
            bind_pixmap(self.state_icon, "x", "red", 16)
            bind_pixmap(self._icon, T.ACTION_ICONS.get(self._kind, "dot"), "red", 16)
            self.state_icon.setToolTip(error or "Action failed")
        else:
            bind_pixmap(self.state_icon, "dot", "faint", 12)
            bind_pixmap(self._icon, T.ACTION_ICONS.get(self._kind, "dot"), "accent_soft", 16)
        self.label.setProperty("done", "failed" if state == "failed" else "")
        repolish(self.label)


class StepCard(QFrame):
    def __init__(self, step: int, max_steps: int | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self.step = step
        self.setObjectName("stepCard")
        self.setProperty("active", "false")
        v = vbox(self, (14, 11, 14, 12), 8)
        head = QWidget()
        h = hbox(head, (0, 0, 0, 0), 8)
        chip = QFrame()
        chip.setObjectName("stepChip")
        cl = hbox(chip, (8, 3, 8, 3), 0)
        cl.addWidget(label(f"STEP {step}", "stepChipText"))
        h.addWidget(chip, 0, Qt.AlignmentFlag.AlignVCenter)
        h.addStretch(1)
        self.count = label(f"{step} / {max_steps}" if max_steps else "", "stepCount")
        h.addWidget(self.count, 0, Qt.AlignmentFlag.AlignVCenter)
        v.addWidget(head)
        self.thought = QLabel()
        self.thought.setObjectName("thoughtText")
        self.thought.setWordWrap(True)
        self.thought.setTextFormat(Qt.TextFormat.PlainText)
        self.thought.setVisible(False)
        v.addWidget(self.thought)
        self.actions_host = QWidget()
        self.actions_host.setVisible(False)
        self.actions_lay = vbox(self.actions_host, (0, 2, 0, 0), 5)
        v.addWidget(self.actions_host)
        self._rows: dict[int, ActionRow] = {}

    def set_active(self, active: bool) -> None:
        self.setProperty("active", "true" if active else "false")
        repolish(self)

    def set_thought(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        self.thought.setText(f"\u201c{text}\u201d")
        self.thought.setVisible(True)

    def add_action(self, index: int, kind: str, text: str) -> ActionRow:
        row = ActionRow(kind, text)
        self._rows[index] = row
        self.actions_lay.addWidget(row)
        self.actions_host.setVisible(True)
        return row

    def finish_action(self, index: int, ok: bool, error: str = "") -> None:
        row = self._rows.get(index)
        if row is not None:
            row.set_state("ok" if ok else "failed", error)


# ----------------------------------------------------------------------------
# Empty state
# ----------------------------------------------------------------------------
class EmptyState(QWidget):
    def __init__(self, icon: str, title: str, body: str, parent: QWidget | None = None):
        super().__init__(parent)
        v = vbox(self, (20, 16, 20, 16), 9)
        v.addStretch(1)
        badge = QLabel()
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge.setFixedSize(54, 54)
        badge.setPixmap(T.logo_pixmap(54, 2.0))
        badge.setStyleSheet("background: transparent;")
        self._badge = badge
        v.addWidget(badge, 0, Qt.AlignmentFlag.AlignHCenter)
        self.title = label(title, "emptyTitle")
        self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title.setWordWrap(True)
        v.addWidget(self.title)
        self.body = label(body, "emptyBody", wrap=True)
        self.body.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # A fixed wrap width lets Qt compute the exact wrapped height; otherwise the
        # label is squeezed to ~2 lines inside stacked/centred layouts and clips.
        self.body.setFixedWidth(330)
        self.body.setMinimumHeight(max(self.body.heightForWidth(330), self.body.sizeHint().height()))
        v.addWidget(self.body, 0, Qt.AlignmentFlag.AlignHCenter)
        self._chips_host = QWidget()
        self._chips = vbox(self._chips_host, (0, 6, 0, 0), 7)
        v.addWidget(self._chips_host, 0, Qt.AlignmentFlag.AlignHCenter)
        v.addStretch(1)

    def set_chips(self, chips: list[QPushButton]) -> None:
        while self._chips.count():
            it = self._chips.takeAt(0)
            if it.widget() is not None:
                it.widget().deleteLater()
        for c in chips:
            self._chips.addWidget(c, 0, Qt.AlignmentFlag.AlignHCenter)
        self._chips_host.setVisible(bool(chips))


# ----------------------------------------------------------------------------
# Activity feed (scroll area that sticks to the bottom)
# ----------------------------------------------------------------------------
class ActivityFeed(QScrollArea):
    def __init__(self, parent: QWidget | None = None, spacing: int = 10):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.viewport().setAutoFillBackground(False)
        self._content = QWidget()
        self._content.setObjectName("feedContent")
        self._lay = QVBoxLayout(self._content)
        self._lay.setContentsMargins(2, 2, 8, 2)
        self._lay.setSpacing(spacing)
        self._lay.addStretch(1)
        self.setWidget(self._content)
        self._items: list[QWidget] = []
        self._max_items = 140
        self._pinned = True
        sb = self.verticalScrollBar()
        sb.rangeChanged.connect(self._on_range)
        sb.valueChanged.connect(self._on_value)

    # -- scrolling -----------------------------------------------------------
    def _on_range(self, _lo: int, hi: int) -> None:
        if self._pinned:
            self.verticalScrollBar().setValue(hi)

    def _on_value(self, v: int) -> None:
        sb = self.verticalScrollBar()
        self._pinned = v >= sb.maximum() - 24

    def scroll_to_bottom(self) -> None:
        self._pinned = True
        QTimer.singleShot(0, lambda: self.verticalScrollBar().setValue(self.verticalScrollBar().maximum()))

    # -- content -------------------------------------------------------------
    def add(self, w: QWidget) -> QWidget:
        self._items.append(w)
        self._lay.insertWidget(self._lay.count() - 1, w)
        while len(self._items) > self._max_items:
            old = self._items.pop(0)
            self._lay.removeWidget(old)
            old.deleteLater()
        self.scroll_to_bottom()
        return w

    def items(self) -> list[QWidget]:
        return list(self._items)

    def remove(self, w: QWidget) -> None:
        if w in self._items:
            self._items.remove(w)
            self._lay.removeWidget(w)
            w.deleteLater()

    def clear(self) -> None:
        for w in self._items:
            self._lay.removeWidget(w)
            w.deleteLater()
        self._items.clear()


# ----------------------------------------------------------------------------
# Screen preview (live view)
# ----------------------------------------------------------------------------
class ScreenPreview(QWidget):
    def __init__(self, parent: QWidget | None = None, min_height: int = 196):
        super().__init__(parent)
        self._pix: QPixmap | None = None
        self._placeholder = "Screenshots appear here\nwhile DeskPilot works"
        self.setMinimumHeight(min_height)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def has_image(self) -> bool:
        return self._pix is not None and not self._pix.isNull()

    def set_jpeg(self, jpeg: bytes) -> None:
        pm = QPixmap()
        if pm.loadFromData(jpeg):
            self._pix = pm
            self.update()

    def clear_image(self) -> None:
        self._pix = None
        self.update()

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        w, h = self.width(), self.height()
        rect = QRectF(0.5, 0.5, w - 1, h - 1)
        clip = QPainterPath()
        clip.addRoundedRect(rect, 12, 12)
        p.setClipPath(clip)
        p.fillRect(self.rect(), QColor(T.PANEL_2))
        if self.has_image():
            pm = self._pix
            pw, ph = pm.width(), pm.height()
            scale = min(w / pw, h / ph)
            dw, dh = pw * scale, ph * scale
            dx, dy = (w - dw) / 2.0, (h - dh) / 2.0
            p.drawPixmap(QRectF(dx, dy, dw, dh), pm, QRectF(0, 0, pw, ph))
        else:
            # viewfinder crop marks in the four corners
            m, ln = 13.0, 11.0
            p.setPen(QPen(T.with_alpha(T.FAINT, 130), 1.2))
            for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
                x0 = m if sx > 0 else w - m
                y0 = m if sy > 0 else h - m
                p.drawLine(QPointF(x0, y0), QPointF(x0 + sx * ln, y0))
                p.drawLine(QPointF(x0, y0), QPointF(x0, y0 + sy * ln))
            dpr = float(self.devicePixelRatioF() or 1.0)
            pm = T.icon_pixmap("control", T.FAINT, 30, dpr)
            p.drawPixmap(QPointF((w - 30) / 2.0, h / 2.0 - 42), pm)
            p.setFont(T.primary_font(12.5, 500))
            p.setPen(QColor(T.MUTED))
            p.drawText(QRectF(0, h / 2.0 - 2, w, 46), int(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop),
                       self._placeholder)
        p.setClipping(False)
        p.setPen(QPen(QColor(T.BORDER), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(rect, 12, 12)
        p.end()


# ----------------------------------------------------------------------------
# Composer (multi-line input with Enter to send)
# ----------------------------------------------------------------------------
class Composer(QPlainTextEdit):
    submitted = Signal()

    def __init__(self, placeholder: str, parent: QWidget | None = None, max_height: int = 96,
                 short_placeholder: str = ""):
        super().__init__(parent)
        # Placeholder candidates, longest first: the widest one that fits the field is shown.
        self._placeholders = tuple(p for p in (placeholder, short_placeholder) if p)
        self._ph = ""
        # The theme's padding already spaces the text; a document margin on top of it makes a
        # single line taller than the 46 px field and keeps a stray scrollbar on screen.
        self.document().setDocumentMargin(0)
        self._fit_placeholder()
        self.setTabChangesFocus(True)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.setAccessibleName(placeholder)
        self.textChanged.connect(self._fit)
        # _fit pins the height with setFixedHeight (which also overwrites the widget's maximum),
        # so the real cap lives here instead of in the widget's maximumHeight property.
        self._max_height = int(max_height)
        self.setFixedHeight(46)

    def keyPressEvent(self, e) -> None:  # noqa: N802
        if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not (e.modifiers() & Qt.KeyboardModifier.ShiftModifier):
            self.submitted.emit()
            e.accept()
            return
        super().keyPressEvent(e)

    def _fit_placeholder(self) -> None:
        avail = max(40, self.viewport().width() - 6)
        fm = self.fontMetrics()
        pick = next((p for p in self._placeholders if fm.horizontalAdvance(p) <= avail), self._placeholders[-1])
        if pick != self._ph:
            self._ph = pick
            self.setPlaceholderText(pick)

    def resizeEvent(self, e) -> None:  # noqa: N802
        super().resizeEvent(e)
        self._fit_placeholder()
        if e.oldSize().width() != e.size().width():
            # A narrower field wraps into more lines: grow (or shrink) to match.
            self._fit()

    def _document_pixels(self) -> float:
        """Height of the wrapped text in pixels.

        QPlainTextEdit's document().size().height() counts lines, not pixels, so ask the layout
        for the bottom of the last block instead.
        """
        doc = self.document()
        margin = 2.0 * doc.documentMargin()
        layout = doc.documentLayout()
        last = doc.lastBlock()
        if layout is not None and last.isValid():
            return float(layout.blockBoundingRect(last).bottom()) + margin
        return doc.size().height() * self.fontMetrics().lineSpacing() + margin

    def _fit(self) -> None:
        try:
            self.ensurePolished()
            cm = self.contentsMargins()
            chrome = cm.top() + cm.bottom()          # QSS border + padding around the viewport
            doc_h = math.ceil(self._document_pixels() - 1e-6) + 4   # + line leading QPlainTextEdit adds
            h = int(min(self._max_height, max(46, doc_h + chrome)))
            if h != self.height():
                self.setFixedHeight(h)
            sb = self.verticalScrollBar()
            if sb.maximum() == 0 and sb.value() != 0:
                sb.setValue(0)
        except Exception:
            pass


# ----------------------------------------------------------------------------
# Setting row with label + control (used on Settings / Voice pages)
# ----------------------------------------------------------------------------
class SettingRow(QWidget):
    def __init__(self, title: str, hint: str, control: QWidget, parent: QWidget | None = None, vertical: bool = False):
        super().__init__(parent)
        if vertical:
            v = vbox(self, (0, 0, 0, 0), 6)
            t = label(title, "fieldLabel")
            v.addWidget(t)
            if hint:
                v.addWidget(label(hint, "fieldHint", wrap=True))
            v.addWidget(control)
        else:
            h = hbox(self, (0, 0, 0, 0), 14)
            col = QWidget()
            v = vbox(col, (0, 0, 0, 0), 2)
            v.addWidget(label(title, "fieldLabel", wrap=True))
            if hint:
                v.addWidget(label(hint, "fieldHint", wrap=True))
            h.addWidget(col, 1)
            h.addWidget(control, 0, Qt.AlignmentFlag.AlignVCenter)


# ----------------------------------------------------------------------------
# Theme switch (segmented Dark / Light control in the sidebar)
# ----------------------------------------------------------------------------
class ThemeSwitch(QWidget):
    """Two-way segmented switch for the Dark / Light themes."""

    changed = Signal(str)

    def __init__(self, current: str = "dark", parent: QWidget | None = None):
        super().__init__(parent)
        self._current = current if current in ("dark", "light") else "dark"
        h = hbox(self, (0, 0, 0, 0), 6)
        self._btns: dict[str, QPushButton] = {}
        for name, text, icon in (("dark", "Dark", "moon"), ("light", "Light", "sun")):
            b = QPushButton(text)
            b.setProperty("class", "themeOption")
            b.setCheckable(True)
            b.setAutoExclusive(False)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            b.setChecked(name == self._current)
            b.setAccessibleName(f"{text} theme")
            b.setToolTip(f"Switch to the {text.lower()} theme")
            b.clicked.connect(lambda _c=False, n=name: self._pick(n))
            h.addWidget(b, 1)
            self._btns[name] = b
        self._sync_icons()

    def theme(self) -> str:
        return self._current

    def _pick(self, name: str) -> None:
        previous = self._current
        self.set_theme_name(name)
        if name != previous:
            self.changed.emit(name)

    def _sync_icons(self) -> None:
        for n, b in self._btns.items():
            icon = "moon" if n == "dark" else "sun"
            if n == self._current:
                bind_button_icon(b, icon, "ink", 14, "ink")
            else:
                bind_button_icon(b, icon, "muted", 14, "text")

    def set_theme_name(self, name: str) -> None:
        name = name if name in self._btns else "dark"
        self._current = name
        for n, b in self._btns.items():
            b.setChecked(n == name)
        self._sync_icons()


def fade_in(w: QWidget, duration: int = 180) -> None:
    """Subtle entrance for new feed items."""
    try:
        eff = QGraphicsOpacityEffect(w)
        eff.setOpacity(0.0)
        w.setGraphicsEffect(eff)
        anim = QPropertyAnimation(eff, b"opacity", w)
        anim.setDuration(duration)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        anim.finished.connect(lambda: w.setGraphicsEffect(None))
        anim.start(QPropertyAnimation.DeletionPolicy.DeleteWhenStopped)
    except Exception:
        pass


class ThemeFadeOverlay(QWidget):
    """Crossfade helper: paints a snapshot of the previous theme over the window and fades it out.

    The opacity is derived from wall-clock time on every tick and paint (ease-out cubic),
    so the fade stays correct even if a timer tick is late.  It ignores the mouse.
    """

    def __init__(self, parent: QWidget, snapshot: QPixmap, duration: float = 0.26):
        super().__init__(parent)
        self._pix = snapshot
        self._duration = max(0.06, float(duration))
        self._t0 = time.perf_counter()
        self._timer = QTimer(self)
        self._timer.setInterval(15)
        self._timer.timeout.connect(self._tick)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setGeometry(parent.rect())

    def _alpha(self) -> float:
        p = (time.perf_counter() - self._t0) / self._duration
        if p >= 1.0:
            return 0.0
        if p <= 0.0:
            return 1.0
        return (1.0 - p) ** 3

    def start(self) -> None:
        self.show()
        self.raise_()
        self._timer.start()

    def stop(self) -> None:
        try:
            self._timer.stop()
        except Exception:
            pass
        self.hide()

    def paintEvent(self, _event) -> None:  # noqa: N802
        alpha = self._alpha()
        if alpha <= 0.0:
            return
        p = QPainter(self)
        p.setOpacity(alpha)
        p.drawPixmap(0, 0, self._pix)
        p.end()

    def _tick(self) -> None:
        if self._alpha() <= 0.0:
            self.stop()
            self.deleteLater()
            return
        self.update()
