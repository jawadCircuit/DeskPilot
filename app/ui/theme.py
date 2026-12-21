"""Visual language for DeskPilot: monochrome palette (dark / light), stylesheet and painted icons."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Callable

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import (
    QBrush, QColor, QFont, QFontDatabase, QIcon, QLinearGradient, QPainter, QPainterPath,
    QPalette, QPen, QPixmap, QRadialGradient,
)
from PySide6.QtWidgets import QApplication

# ----------------------------------------------------------------------------
# Palette
# ----------------------------------------------------------------------------
# Two pure monochrome themes.  In "dark" the accent is near-white and primary
# controls are inverted (white fills, dark ink); in "light" the accent is
# near-black.  Colour is reserved for status only (green / amber / red).
_THEMES: dict[str, dict[str, str]] = {
    "dark": {
        "BG": "#09090B",
        "BG_SIDEBAR": "#0C0C0E",
        "PANEL": "#111113",
        "PANEL_2": "#151518",
        "PANEL_3": "#1D1D21",
        "INPUT_BG": "#0E0E10",
        "BORDER": "#242428",
        "BORDER_SOFT": "#1A1A1D",
        "TEXT": "#F4F4F5",
        "TEXT_DIM": "#D4D4D8",
        "MUTED": "#8C8C94",
        "FAINT": "#5C5C64",
        "ACCENT": "#FAFAFA",
        "ACCENT_HOVER": "#FFFFFF",
        "ACCENT_PRESS": "#D4D4D8",
        "ACCENT_INK": "#09090B",
        "ACCENT_SOFT": "#E4E4E7",
        "HOVER": "#1E1E22",
        "SELECTION": "#27272A",
        "GREEN": "#4ADE80",
        "AMBER": "#FBBF24",
        "RED": "#F87171",
        "DANGER_BG": "#2A1518",
        "DANGER_HOVER": "#3A1B20",
        "DANGER_BORDER": "#5C2B32",
        "DANGER_TEXT": "#FCA5A5",
        "TOGGLE_OFF": "#26262B",
        "KNOB_OFF": "#8C8C94",
        "KNOB_ON": "#09090B",
        "IS_LIGHT": "0",
    },
    "light": {
        "BG": "#F3F3F4",
        "BG_SIDEBAR": "#FAFAFA",
        "PANEL": "#FFFFFF",
        "PANEL_2": "#F8F8F9",
        "PANEL_3": "#ECECEE",
        "INPUT_BG": "#FFFFFF",
        "BORDER": "#E1E1E5",
        "BORDER_SOFT": "#EBEBEE",
        "TEXT": "#0E0E10",
        "TEXT_DIM": "#27272A",
        "MUTED": "#6B6B74",
        "FAINT": "#9C9CA6",
        "ACCENT": "#111113",
        "ACCENT_HOVER": "#27272A",
        "ACCENT_PRESS": "#3F3F46",
        "ACCENT_INK": "#FAFAFA",
        "ACCENT_SOFT": "#18181B",
        "HOVER": "#EBEBEE",
        "SELECTION": "#E4E4E7",
        "GREEN": "#16A34A",
        "AMBER": "#B45309",
        "RED": "#DC2626",
        "DANGER_BG": "#FEF2F2",
        "DANGER_HOVER": "#FEE2E2",
        "DANGER_BORDER": "#FCA5A5",
        "DANGER_TEXT": "#B91C1C",
        "TOGGLE_OFF": "#D4D4D8",
        "KNOB_OFF": "#FFFFFF",
        "KNOB_ON": "#FFFFFF",
        "IS_LIGHT": "1",
    },
}
_current_theme = "dark"

# Module-level colour names (rebound by set_theme).  Legacy names CYAN / VIOLET /
# PINK are kept as neutral aliases so older code keeps working after the redesign.
BG = BG_SIDEBAR = PANEL = PANEL_2 = PANEL_3 = INPUT_BG = BORDER = BORDER_SOFT = ""
TEXT = TEXT_DIM = MUTED = FAINT = ACCENT = ACCENT_HOVER = ACCENT_PRESS = ACCENT_INK = ACCENT_SOFT = ""
HOVER = SELECTION = GREEN = AMBER = RED = DANGER_BG = DANGER_HOVER = DANGER_BORDER = DANGER_TEXT = ""
TOGGLE_OFF = KNOB_OFF = KNOB_ON = ""
CYAN = CYAN_SOFT = VIOLET = VIOLET_SOFT = PINK = ""

# semantic role -> palette key (widgets bind icons/text by role so they survive a theme switch)
_ROLES: dict[str, str] = {
    "accent": "ACCENT",
    "accent_hover": "ACCENT_HOVER",
    "accent_soft": "ACCENT_SOFT",
    "ink": "ACCENT_INK",
    "text": "TEXT",
    "dim": "TEXT_DIM",
    "muted": "MUTED",
    "faint": "FAINT",
    "green": "GREEN",
    "amber": "AMBER",
    "red": "RED",
    "bg": "BG",
    "panel": "PANEL",
    "panel2": "PANEL_2",
    "panel3": "PANEL_3",
    "border": "BORDER",
    "green_soft": "GREEN",
}


def theme_name() -> str:
    return _current_theme


def set_theme(name: str) -> str:
    """Switch the active palette.  Returns the canonical name ("dark" or "light")."""
    global _current_theme, CYAN, CYAN_SOFT, VIOLET, VIOLET_SOFT, PINK
    name = name if name in _THEMES else "dark"
    _current_theme = name
    g = globals()
    for key, value in _THEMES[name].items():
        g[key] = value
    CYAN = g["ACCENT"]
    CYAN_SOFT = g["ACCENT_SOFT"]
    VIOLET = g["MUTED"]
    VIOLET_SOFT = g["MUTED"]
    PINK = g["ACCENT_SOFT"]
    try:
        make_icon.cache_clear()
    except Exception:
        pass
    return name


def is_light() -> bool:
    return _current_theme == "light"


def color(role: str) -> str:
    """Resolve a semantic role ("accent", "dim", "green"...) or pass a hex colour through."""
    key = _ROLES.get(role)
    return globals()[key] if key else role


def web_rgba(hex_color: str, alpha: float) -> str:
    """'rgba(r, g, b, a)' string for stylesheets (alpha 0..1)."""
    c = QColor(hex_color)
    return f"rgba({c.red()}, {c.green()}, {c.blue()}, {max(0.0, min(1.0, alpha)):.3f})"


def on_color(hex_color: str) -> str:
    """Readable ink colour (near-black or near-white) for text drawn on top of hex_color."""
    c = QColor(hex_color)
    lum = (0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue()) / 255.0
    return "#09090B" if lum > 0.6 else "#FAFAFA"


FONT_CANDIDATES = ("Segoe UI Variable Display", "Segoe UI Variable Text", "Segoe UI", "Inter", "Arial")


@lru_cache(maxsize=1)
def pick_font_family() -> str:
    try:
        families = set(QFontDatabase.families())
    except Exception:
        return "Segoe UI"
    for name in FONT_CANDIDATES:
        if name in families:
            return name
    return "Segoe UI"


def primary_font(px: float = 13.0, weight: int = 400) -> QFont:
    f = QFont(pick_font_family())
    f.setPixelSize(max(1, int(round(px))))
    f.setWeight(QFont.Weight(weight))
    if weight >= 600:
        f.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    return f


def with_alpha(hex_color: str, alpha: int) -> QColor:
    c = QColor(hex_color)
    c.setAlpha(max(0, min(255, alpha)))
    return c


# ----------------------------------------------------------------------------
# Stylesheet
# ----------------------------------------------------------------------------
def build_qss() -> str:
    """Application stylesheet for the active monochrome theme."""
    accent_line = web_rgba(ACCENT, 0.38)
    accent_soft_bg = web_rgba(ACCENT, 0.10)
    accent_soft_line = web_rgba(ACCENT, 0.22)
    danger_line = DANGER_BORDER
    return f"""
* {{ outline: none; }}
QWidget {{ color: {TEXT}; font-size: 13px; }}
QMainWindow, QWidget#root {{ background: {BG}; }}
QToolTip {{ background: {PANEL_3}; color: {TEXT}; border: 1px solid {BORDER}; padding: 6px 9px; border-radius: 7px; }}

/* ---------- sidebar ---------- */
QWidget#sidebar {{ background: {BG_SIDEBAR}; border-right: 1px solid {BORDER_SOFT}; }}
QLabel#brandName {{ font-size: 18px; font-weight: 700; color: {TEXT}; letter-spacing: -0.2px; }}
QLabel#brandTag {{ font-size: 10.5px; color: {MUTED}; }}
QLabel#sideSection {{ font-size: 9.5px; font-weight: 700; color: {FAINT}; letter-spacing: 1.5px; }}
QFrame#providerChip {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 12px; }}
QFrame#providerChip:hover {{ background: {PANEL_2}; border-color: {FAINT}; }}
QLabel#providerChipTitle {{ font-size: 12.5px; font-weight: 600; color: {TEXT}; }}
QLabel#providerChipSub {{ font-size: 11px; color: {MUTED}; }}

/* ---------- typography ---------- */
QLabel#pageTitle {{ font-size: 26px; font-weight: 700; color: {TEXT}; letter-spacing: -0.5px; }}
QLabel#pageSubtitle {{ font-size: 13px; color: {MUTED}; }}
QLabel#cardTitle {{ font-size: 13px; font-weight: 600; color: {TEXT}; letter-spacing: 0.1px; }}
QLabel#cardHint {{ font-size: 12px; color: {MUTED}; }}
QLabel#fieldLabel {{ font-size: 12px; font-weight: 600; color: {TEXT_DIM}; }}
QLabel#fieldHint {{ font-size: 11.5px; color: {MUTED}; }}
QLabel#muted {{ color: {MUTED}; }}
QLabel#dim {{ color: {TEXT_DIM}; }}
QLabel#accentText {{ color: {ACCENT}; font-weight: 600; }}
QLabel#orbState {{ font-size: 18px; font-weight: 600; color: {TEXT}; }}
QLabel#orbSub {{ font-size: 12.5px; color: {MUTED}; }}
QLabel#emptyTitle {{ font-size: 16px; font-weight: 600; color: {TEXT}; }}
QLabel#emptyBody {{ font-size: 12.5px; color: {MUTED}; }}
QLabel#previewPlaceholder {{ font-size: 12.5px; color: {FAINT}; }}
QLabel#stepBadge {{
    background: {accent_soft_bg}; border: 1px solid {accent_soft_line}; border-radius: 13px;
    color: {ACCENT}; font-weight: 700; font-size: 12px;
}}

/* ---------- cards ---------- */
QFrame#hline {{ background: {BORDER_SOFT}; border: none; }}
QFrame#card {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 14px; }}
QFrame#cardSoft {{ background: {PANEL_2}; border: 1px solid {BORDER_SOFT}; border-radius: 12px; }}
QFrame#stepCard {{ background: {PANEL_2}; border: 1px solid {BORDER_SOFT}; border-radius: 12px; }}
QFrame#stepCard[active="true"] {{ border: 1px solid {accent_line}; background: {PANEL_3}; }}
QFrame#stepChip {{ background: transparent; border: 1px solid {BORDER}; border-radius: 6px; }}
QLabel#stepChipText {{ font-size: 9.5px; font-weight: 700; color: {TEXT_DIM}; letter-spacing: 1.2px; }}
QLabel#stepCount {{ font-size: 11px; color: {FAINT}; }}
QLabel#thoughtText {{ font-size: 12.5px; color: {TEXT_DIM}; }}
QLabel#actionLabel {{ font-size: 12.5px; color: {TEXT}; }}
QLabel#actionLabel[done="failed"] {{ color: {RED}; }}
QFrame#actionRow {{ background: transparent; border: none; }}
QFrame#bubbleUser {{ background: {ACCENT}; border: 1px solid {ACCENT}; border-radius: 14px; border-bottom-right-radius: 5px; }}
QLabel#bubbleUserText {{ font-size: 13px; color: {ACCENT_INK}; background: transparent; border: none; }}
QLabel#bubbleUserMeta {{ font-size: 10.5px; color: {web_rgba(ACCENT_INK, 0.62)}; background: transparent; border: none; }}
QFrame#bubbleAssistant {{ background: {PANEL_2}; border: 1px solid {BORDER}; border-radius: 14px; border-bottom-left-radius: 5px; }}
QLabel#bubbleAssistantText {{ font-size: 13px; color: {TEXT}; background: transparent; border: none; }}
QLabel#bubbleAssistantMeta {{ font-size: 10.5px; color: {FAINT}; background: transparent; border: none; }}
QLabel#lineInfo {{ font-size: 12px; color: {MUTED}; }}
QLabel#lineInfo[kind="error"] {{ color: {RED}; }}
QLabel#lineInfo[kind="warn"] {{ color: {AMBER}; }}
QLabel#lineInfo[kind="success"] {{ color: {GREEN}; }}
QLabel#lineInfo[kind="info"] {{ color: {TEXT_DIM}; }}
QLabel#connStatus {{ font-size: 12px; color: {MUTED}; }}
QLabel#connStatus[kind="error"] {{ color: {RED}; }}
QLabel#connStatus[kind="ok"] {{ color: {GREEN}; }}
QLabel#connStatus[kind="working"] {{ color: {TEXT_DIM}; }}
QLabel#voiceName {{ font-weight: 600; font-size: 13px; background: transparent; color: {TEXT}; }}
QLabel#voiceDesc {{ font-size: 11.5px; background: transparent; color: {MUTED}; }}
QLabel#configNote {{ font-size: 11.5px; color: {FAINT}; }}

/* ---------- buttons ---------- */
QPushButton {{ border: none; background: transparent; color: {TEXT}; padding: 8px 14px; border-radius: 10px; font-size: 13px; }}
QPushButton[class="primary"] {{
    background: {ACCENT}; color: {ACCENT_INK}; font-weight: 700; padding: 10px 20px; border-radius: 10px;
}}
QPushButton[class="primary"]:hover {{ background: {ACCENT_HOVER}; }}
QPushButton[class="primary"]:pressed {{ background: {ACCENT_PRESS}; }}
QPushButton[class="primary"]:disabled {{ background: {PANEL_3}; color: {FAINT}; }}
QPushButton[class="ghost"] {{ background: transparent; border: 1px solid {BORDER}; color: {TEXT_DIM}; padding: 9px 16px; font-weight: 600; }}
QPushButton[class="ghost"]:hover {{ background: {PANEL_3}; border-color: {FAINT}; color: {TEXT}; }}
QPushButton[class="ghost"]:pressed {{ background: {PANEL_2}; }}
QPushButton[class="ghost"]:disabled {{ color: {FAINT}; border-color: {BORDER_SOFT}; }}
QPushButton[class="danger"] {{ background: {DANGER_BG}; border: 1px solid {danger_line}; color: {DANGER_TEXT}; padding: 9px 16px; font-weight: 600; }}
QPushButton[class="danger"]:hover {{ background: {DANGER_HOVER}; border-color: {RED}; }}
QPushButton[class="danger"]:disabled {{ background: {PANEL_2}; border-color: {BORDER_SOFT}; color: {FAINT}; }}
QPushButton[class="link"] {{ color: {ACCENT}; padding: 4px 2px; font-weight: 600; }}
QPushButton[class="link"]:hover {{ color: {MUTED}; }}
QPushButton[class="link"]:disabled {{ color: {FAINT}; }}
QPushButton[class="chip"] {{ background: transparent; border: 1px solid {BORDER}; border-radius: 15px; padding: 6px 14px; color: {TEXT_DIM}; font-size: 12px; }}
QPushButton[class="chip"]:hover {{ background: {PANEL_3}; color: {TEXT}; border-color: {FAINT}; }}
QPushButton[class="chip"]:pressed {{ background: {PANEL_2}; }}
QPushButton[class="icon"] {{ background: transparent; border: 1px solid transparent; border-radius: 10px; padding: 7px; }}
QPushButton[class="icon"]:hover {{ background: {PANEL_3}; border: 1px solid {BORDER}; }}
QPushButton[class="icon"]:pressed {{ background: {PANEL_2}; }}
QPushButton[class="icon"]:disabled {{ background: transparent; }}
QPushButton[class="mic"] {{ background: transparent; border: 1px solid {BORDER}; border-radius: 21px; padding: 0px; }}
QPushButton[class="mic"]:hover {{ background: {PANEL_3}; border-color: {FAINT}; }}
QPushButton[class="mic"][listening="true"] {{ background: {ACCENT}; border: 1px solid {ACCENT}; }}
QPushButton[class="themeOption"] {{
    background: transparent; border: 1px solid {BORDER}; border-radius: 8px; padding: 6px 4px;
    font-size: 11.5px; font-weight: 600; color: {MUTED};
}}
QPushButton[class="themeOption"]:hover {{ color: {TEXT}; border-color: {FAINT}; }}
QPushButton[class="themeOption"]:checked {{ background: {ACCENT}; border-color: {ACCENT}; color: {ACCENT_INK}; }}

/* ---------- inputs ---------- */
QLineEdit, QPlainTextEdit, QSpinBox {{
    background: {INPUT_BG}; border: 1px solid {BORDER}; border-radius: 10px; padding: 8px 11px; color: {TEXT};
    selection-background-color: {ACCENT}; selection-color: {ACCENT_INK};
}}
QLineEdit:hover, QPlainTextEdit:hover, QSpinBox:hover {{ border-color: {FAINT}; }}
QLineEdit:focus, QPlainTextEdit:focus, QSpinBox:focus {{ border: 1px solid {ACCENT}; }}
QLineEdit:disabled, QSpinBox:disabled {{ color: {FAINT}; background: {PANEL_2}; border-color: {BORDER_SOFT}; }}
QLineEdit[invalid="true"] {{ border: 1px solid {RED}; }}
QPlainTextEdit#composer {{ font-size: 13.5px; padding: 10px 12px; border-radius: 12px; }}
QSpinBox::up-button, QSpinBox::down-button {{ width: 0px; border: none; }}

QComboBox {{ background: {INPUT_BG}; border: 1px solid {BORDER}; border-radius: 10px; padding: 8px 30px 8px 11px; color: {TEXT}; min-height: 18px; }}
QComboBox:hover {{ border-color: {FAINT}; }}
QComboBox:focus, QComboBox:on {{ border-color: {ACCENT}; }}
QComboBox:disabled {{ color: {FAINT}; background: {PANEL_2}; border-color: {BORDER_SOFT}; }}
QComboBox::drop-down {{ border: none; width: 28px; background: transparent; }}
QComboBox::down-arrow {{ image: none; width: 0px; height: 0px; }}
QComboBox QAbstractItemView {{
    background: {PANEL_3}; border: 1px solid {BORDER}; border-radius: 8px; padding: 4px; outline: 0;
    selection-background-color: {SELECTION}; selection-color: {TEXT}; color: {TEXT};
}}
QComboBox QAbstractItemView::item {{ padding: 7px 10px; min-height: 22px; border-radius: 6px; }}

/* ---------- scroll areas ---------- */
QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px 1px 2px 1px; }}
QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 4px; min-height: 32px; }}
QScrollBar::handle:vertical:hover {{ background: {FAINT}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0px; background: transparent; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 1px 2px 1px 2px; }}
QScrollBar::handle:horizontal {{ background: {BORDER}; border-radius: 4px; min-width: 32px; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0px; background: transparent; }}
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{ background: transparent; }}

/* ---------- sliders ---------- */
QSlider::groove:horizontal {{ height: 4px; background: {PANEL_3}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::add-page:horizontal {{ background: {PANEL_3}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {BG}; width: 14px; height: 14px; margin: -6px 0; border-radius: 8px; border: 2px solid {ACCENT}; }}
QSlider::handle:horizontal:hover {{ background: {ACCENT}; }}

/* ---------- lists ---------- */
QListWidget {{ background: transparent; border: none; outline: 0; }}
QListWidget::item {{ border-radius: 8px; padding: 0px; margin: 0px; color: {TEXT}; border: 1px solid transparent; }}
QListWidget::item:hover {{ background: {HOVER}; }}
QListWidget::item:selected {{ background: {SELECTION}; border: 1px solid {accent_soft_line}; }}

QSplitter::handle {{ background: transparent; }}
"""


_styled_app_id: int | None = None


def apply_theme(app: QApplication, name: str | None = None) -> None:
    """Apply the monochrome palette + stylesheet + base font (optionally switching theme)."""
    global _styled_app_id
    if name:
        set_theme(name)
    if _styled_app_id != id(app):
        # The widget style and base font only need to be installed once per application:
        # repeating them on every theme switch forces Qt to re-polish the whole UI.
        app.setStyle("Fusion")
        app.setFont(primary_font(13))
        _styled_app_id = id(app)
    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, QColor(BG))
    pal.setColor(QPalette.ColorRole.WindowText, QColor(TEXT))
    pal.setColor(QPalette.ColorRole.Base, QColor(INPUT_BG))
    pal.setColor(QPalette.ColorRole.AlternateBase, QColor(PANEL))
    pal.setColor(QPalette.ColorRole.Text, QColor(TEXT))
    pal.setColor(QPalette.ColorRole.Button, QColor(PANEL))
    pal.setColor(QPalette.ColorRole.ButtonText, QColor(TEXT))
    pal.setColor(QPalette.ColorRole.Highlight, QColor(ACCENT))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor(ACCENT_INK))
    pal.setColor(QPalette.ColorRole.ToolTipBase, QColor(PANEL_3))
    pal.setColor(QPalette.ColorRole.ToolTipText, QColor(TEXT))
    pal.setColor(QPalette.ColorRole.PlaceholderText, QColor(FAINT))
    pal.setColor(QPalette.ColorRole.Link, QColor(ACCENT))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor(FAINT))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor(FAINT))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, QColor(FAINT))
    app.setPalette(pal)
    qss = build_qss()
    # Replacing one non-empty application stylesheet with another makes Qt run a slow
    # double re-polish over every widget.  Clearing it first and then setting the new
    # one is several times faster, and nothing repaints in between.
    if app.styleSheet():
        app.setStyleSheet("")
    app.setStyleSheet(qss)


def style_window_frame(win, dark: bool | None = None) -> None:  # noqa: ANN001
    """Ask DWM to match the native title bar to the active theme (Windows 10/11 only, best effort)."""
    try:
        import ctypes
        hwnd = int(win.winId())
        dwm = ctypes.windll.dwmapi
        if dark is None:
            dark = _current_theme == "dark"
        on = ctypes.c_int(1 if dark else 0)
        # 20 = DWMWA_USE_IMMERSIVE_DARK_MODE (Win10 2004+), 19 = older Win10 betas.
        for attr in (20, 19):
            if dwm.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(on), ctypes.sizeof(on)) == 0:
                break

        def _cref(hex_color: str) -> "ctypes.c_int":
            c = QColor(hex_color)
            return ctypes.c_int((c.blue() << 16) | (c.green() << 8) | c.red())

        # Windows 11: caption, text and border colours (COLORREF is 0x00BBGGRR).
        for attr, val in ((35, _cref(BG_SIDEBAR)), (36, _cref(TEXT)), (34, _cref(BORDER))):
            try:
                dwm.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(val), ctypes.sizeof(val))
            except Exception:
                pass
    except Exception:
        pass


# ----------------------------------------------------------------------------
# Painted icons (24 x 24 design grid, crisp at any size)
# ----------------------------------------------------------------------------
def _pen(color: str, width: float = 1.9) -> QPen:
    pen = QPen(QColor(color))
    pen.setWidthF(width)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    return pen


def _stroke(p: QPainter, color: str, width: float = 1.9, fill: str | None = None) -> None:
    p.setPen(_pen(color, width))
    p.setBrush(QBrush(QColor(fill)) if fill else Qt.BrushStyle.NoBrush)


def _arrow_head(p: QPainter, color: str, tip: QPointF, direction: tuple[float, float], size: float = 3.4) -> None:
    dx, dy = direction
    ln = math.hypot(dx, dy) or 1.0
    dx, dy = dx / ln, dy / ln
    bx, by = tip.x() - dx * size, tip.y() - dy * size
    px, py = -dy, dx
    path = QPainterPath()
    path.moveTo(tip)
    path.lineTo(QPointF(bx + px * size * 0.62, by + py * size * 0.62))
    path.lineTo(QPointF(bx - px * size * 0.62, by - py * size * 0.62))
    path.closeSubpath()
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(color))
    p.drawPath(path)


def _draw_control(p: QPainter, c: str) -> None:
    path = QPainterPath()
    path.moveTo(5.0, 3.2)
    path.lineTo(5.0, 19.2)
    path.lineTo(9.5, 15.2)
    path.lineTo(12.3, 20.9)
    path.lineTo(15.0, 19.6)
    path.lineTo(12.2, 14.1)
    path.lineTo(18.2, 14.1)
    path.closeSubpath()
    _stroke(p, c, 1.7, c)
    p.drawPath(path)


def _draw_mouse(p: QPainter, c: str) -> None:
    _stroke(p, c, 1.8)
    p.drawRoundedRect(QRectF(6.8, 2.8, 10.4, 18.4), 5.2, 5.2)
    p.drawLine(QPointF(12, 3.2), QPointF(12, 9.2))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(c))
    p.drawEllipse(QPointF(12, 11.6), 1.15, 1.15)


def _draw_mic(p: QPainter, c: str) -> None:
    _stroke(p, c, 1.9)
    p.drawRoundedRect(QRectF(9.0, 3.0, 6.0, 11.0), 3.0, 3.0)
    path = QPainterPath()
    path.moveTo(5.4, 11.2)
    path.cubicTo(5.4, 14.9, 8.3, 17.8, 12, 17.8)
    path.cubicTo(15.7, 17.8, 18.6, 14.9, 18.6, 11.2)
    p.drawPath(path)
    p.drawLine(QPointF(12, 17.9), QPointF(12, 21.0))
    p.drawLine(QPointF(8.4, 21.0), QPointF(15.6, 21.0))


def _draw_settings(p: QPainter, c: str) -> None:
    _stroke(p, c, 1.9)
    rows = ((6.2, 9.0), (12.0, 15.2), (17.8, 8.0))
    for y, kx in rows:
        p.drawLine(QPointF(3.6, y), QPointF(kx - 3.1, y))
        p.drawLine(QPointF(kx + 3.1, y), QPointF(20.4, y))
        p.setBrush(QColor(c))
        p.drawEllipse(QPointF(kx, y), 2.6, 2.6)


def _draw_help(p: QPainter, c: str) -> None:
    _stroke(p, c, 1.9)
    p.drawEllipse(QPointF(12, 12), 9.0, 9.0)
    path = QPainterPath()
    path.moveTo(9.3, 9.5)
    path.cubicTo(9.3, 7.5, 10.6, 6.5, 12.1, 6.5)
    path.cubicTo(13.9, 6.5, 15.0, 7.6, 15.0, 9.1)
    path.cubicTo(15.0, 11.3, 12.0, 11.6, 12.0, 13.9)
    p.drawPath(path)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(c))
    p.drawEllipse(QPointF(12.0, 17.1), 1.25, 1.25)


def _draw_send(p: QPainter, c: str) -> None:
    _stroke(p, c, 2.1)
    p.drawLine(QPointF(12, 19.2), QPointF(12, 5.0))
    path = QPainterPath()
    path.moveTo(6.2, 10.6)
    path.lineTo(12, 4.8)
    path.lineTo(17.8, 10.6)
    p.drawPath(path)


def _draw_stop(p: QPainter, c: str) -> None:
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(c))
    p.drawRoundedRect(QRectF(6.6, 6.6, 10.8, 10.8), 2.8, 2.8)


def _draw_play(p: QPainter, c: str) -> None:
    _stroke(p, c, 2.0, c)
    path = QPainterPath()
    path.moveTo(8.2, 5.4)
    path.lineTo(18.6, 12.0)
    path.lineTo(8.2, 18.6)
    path.closeSubpath()
    p.drawPath(path)


def _draw_eye(p: QPainter, c: str) -> None:
    _stroke(p, c, 1.8)
    path = QPainterPath()
    path.moveTo(2.6, 12.0)
    path.cubicTo(5.4, 7.3, 8.6, 5.6, 12.0, 5.6)
    path.cubicTo(15.4, 5.6, 18.6, 7.3, 21.4, 12.0)
    path.cubicTo(18.6, 16.7, 15.4, 18.4, 12.0, 18.4)
    path.cubicTo(8.6, 18.4, 5.4, 16.7, 2.6, 12.0)
    path.closeSubpath()
    p.drawPath(path)
    p.drawEllipse(QPointF(12.0, 12.0), 2.9, 2.9)


def _draw_eye_off(p: QPainter, c: str) -> None:
    _stroke(p, c, 1.8)
    path = QPainterPath()
    path.moveTo(2.6, 12.0)
    path.cubicTo(5.4, 7.3, 8.6, 5.6, 12.0, 5.6)
    path.cubicTo(15.4, 5.6, 18.6, 7.3, 21.4, 12.0)
    path.cubicTo(18.6, 16.7, 15.4, 18.4, 12.0, 18.4)
    path.cubicTo(8.6, 18.4, 5.4, 16.7, 2.6, 12.0)
    path.closeSubpath()
    p.drawPath(path)
    p.drawEllipse(QPointF(12.0, 12.0), 2.9, 2.9)
    p.drawLine(QPointF(4.4, 4.4), QPointF(19.6, 19.6))


def _draw_refresh(p: QPainter, c: str) -> None:
    _stroke(p, c, 1.9)
    rect = QRectF(4.2, 4.2, 15.6, 15.6)
    start, span = 55.0, 285.0
    p.drawArc(rect, int(start * 16), int(span * 16))
    end_a = math.radians(start + span)
    ex, ey = 12 + 7.8 * math.cos(end_a), 12 - 7.8 * math.sin(end_a)
    _arrow_head(p, c, QPointF(ex, ey), (-math.sin(end_a), -math.cos(end_a)), 3.9)


def _draw_check(p: QPainter, c: str) -> None:
    _stroke(p, c, 2.2)
    path = QPainterPath()
    path.moveTo(5.0, 12.6)
    path.lineTo(10.0, 17.4)
    path.lineTo(19.2, 7.0)
    p.drawPath(path)


def _draw_x(p: QPainter, c: str) -> None:
    _stroke(p, c, 2.1)
    p.drawLine(QPointF(6.4, 6.4), QPointF(17.6, 17.6))
    p.drawLine(QPointF(17.6, 6.4), QPointF(6.4, 17.6))


def _draw_spark(p: QPainter, c: str) -> None:
    path = QPainterPath()
    path.moveTo(11.0, 2.6)
    path.cubicTo(11.7, 7.4, 14.6, 10.3, 19.4, 11.0)
    path.cubicTo(14.6, 11.7, 11.7, 14.6, 11.0, 19.4)
    path.cubicTo(10.3, 14.6, 7.4, 11.7, 2.6, 11.0)
    path.cubicTo(7.4, 10.3, 10.3, 7.4, 11.0, 2.6)
    path.closeSubpath()
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(c))
    p.drawPath(path)
    # little companion star
    path2 = QPainterPath()
    path2.moveTo(18.4, 14.2)
    path2.cubicTo(18.7, 16.2, 19.9, 17.4, 21.9, 17.7)
    path2.cubicTo(19.9, 18.0, 18.7, 19.2, 18.4, 21.2)
    path2.cubicTo(18.1, 19.2, 16.9, 18.0, 14.9, 17.7)
    path2.cubicTo(16.9, 17.4, 18.1, 16.2, 18.4, 14.2)
    path2.closeSubpath()
    p.drawPath(path2)


def _draw_key(p: QPainter, c: str) -> None:
    _stroke(p, c, 1.9)
    p.drawEllipse(QPointF(8.3, 15.7), 4.0, 4.0)
    p.drawLine(QPointF(11.2, 12.8), QPointF(20.2, 3.8))
    p.drawLine(QPointF(16.8, 7.2), QPointF(19.0, 9.4))
    p.drawLine(QPointF(14.0, 10.0), QPointF(15.9, 11.9))


def _draw_keyboard(p: QPainter, c: str) -> None:
    _stroke(p, c, 1.8)
    p.drawRoundedRect(QRectF(2.4, 5.8, 19.2, 12.4), 3.0, 3.0)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(c))
    for x in (6.4, 9.8, 13.2, 16.6):
        p.drawEllipse(QPointF(x, 10.0), 0.95, 0.95)
    p.drawRoundedRect(QRectF(8.2, 13.2, 7.6, 1.7), 0.85, 0.85)


def _draw_external(p: QPainter, c: str) -> None:
    _stroke(p, c, 2.0)
    p.drawLine(QPointF(8.2, 15.8), QPointF(16.4, 7.6))
    path = QPainterPath()
    path.moveTo(9.6, 7.6)
    path.lineTo(16.4, 7.6)
    path.lineTo(16.4, 14.4)
    p.drawPath(path)


def _draw_lock(p: QPainter, c: str) -> None:
    _stroke(p, c, 1.9)
    p.drawRoundedRect(QRectF(5.2, 10.8, 13.6, 9.4), 2.6, 2.6)
    path = QPainterPath()
    path.moveTo(8.2, 10.8)
    path.lineTo(8.2, 8.2)
    path.cubicTo(8.2, 5.9, 9.9, 4.2, 12.0, 4.2)
    path.cubicTo(14.1, 4.2, 15.8, 5.9, 15.8, 8.2)
    path.lineTo(15.8, 10.8)
    p.drawPath(path)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(c))
    p.drawEllipse(QPointF(12.0, 15.5), 1.25, 1.25)


def _draw_shield(p: QPainter, c: str) -> None:
    _stroke(p, c, 1.9)
    path = QPainterPath()
    path.moveTo(12.0, 2.8)
    path.lineTo(19.2, 5.8)
    path.lineTo(19.2, 11.4)
    path.cubicTo(19.2, 16.1, 16.2, 19.5, 12.0, 21.3)
    path.cubicTo(7.8, 19.5, 4.8, 16.1, 4.8, 11.4)
    path.lineTo(4.8, 5.8)
    path.closeSubpath()
    p.drawPath(path)
    cpath = QPainterPath()
    cpath.moveTo(8.8, 12.0)
    cpath.lineTo(11.2, 14.4)
    cpath.lineTo(15.4, 9.6)
    p.drawPath(cpath)


def _draw_info(p: QPainter, c: str) -> None:
    _stroke(p, c, 1.9)
    p.drawEllipse(QPointF(12, 12), 9.0, 9.0)
    p.drawLine(QPointF(12, 11.0), QPointF(12, 16.6))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(c))
    p.drawEllipse(QPointF(12.0, 7.9), 1.2, 1.2)


def _draw_alert(p: QPainter, c: str) -> None:
    _stroke(p, c, 1.9)
    path = QPainterPath()
    path.moveTo(12.0, 3.4)
    path.lineTo(21.2, 19.4)
    path.lineTo(2.8, 19.4)
    path.closeSubpath()
    p.drawPath(path)
    p.drawLine(QPointF(12, 9.6), QPointF(12, 14.2))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(c))
    p.drawEllipse(QPointF(12.0, 16.8), 1.15, 1.15)


def _draw_bolt(p: QPainter, c: str) -> None:
    path = QPainterPath()
    path.moveTo(13.4, 2.4)
    path.lineTo(5.2, 13.6)
    path.lineTo(11.0, 13.6)
    path.lineTo(10.0, 21.6)
    path.lineTo(18.8, 10.2)
    path.lineTo(12.8, 10.2)
    path.closeSubpath()
    _stroke(p, c, 1.4, c)
    p.drawPath(path)


def _draw_globe(p: QPainter, c: str) -> None:
    _stroke(p, c, 1.8)
    p.drawEllipse(QPointF(12, 12), 9.0, 9.0)
    p.drawEllipse(QPointF(12, 12), 4.0, 9.0)
    p.drawLine(QPointF(3.2, 12.0), QPointF(20.8, 12.0))
    path = QPainterPath()
    path.moveTo(4.8, 7.4)
    path.cubicTo(8.0, 8.6, 16.0, 8.6, 19.2, 7.4)
    path.moveTo(4.8, 16.6)
    path.cubicTo(8.0, 15.4, 16.0, 15.4, 19.2, 16.6)
    p.drawPath(path)


def _draw_speaker(p: QPainter, c: str) -> None:
    _stroke(p, c, 1.9)
    path = QPainterPath()
    path.moveTo(4.0, 9.4)
    path.lineTo(7.8, 9.4)
    path.lineTo(12.4, 5.4)
    path.lineTo(12.4, 18.6)
    path.lineTo(7.8, 14.6)
    path.lineTo(4.0, 14.6)
    path.closeSubpath()
    p.drawPath(path)
    p.drawArc(QRectF(13.2, 8.4, 5.0, 7.2), -55 * 16, 110 * 16)
    p.drawArc(QRectF(14.6, 5.8, 6.8, 12.4), -50 * 16, 100 * 16)


def _draw_chevron_right(p: QPainter, c: str) -> None:
    _stroke(p, c, 2.2)
    path = QPainterPath()
    path.moveTo(9.0, 5.4)
    path.lineTo(15.6, 12.0)
    path.lineTo(9.0, 18.6)
    p.drawPath(path)


def _draw_chevron_down(p: QPainter, c: str) -> None:
    _stroke(p, c, 2.1)
    path = QPainterPath()
    path.moveTo(5.6, 9.0)
    path.lineTo(12.0, 15.4)
    path.lineTo(18.4, 9.0)
    p.drawPath(path)


def _draw_wave(p: QPainter, c: str) -> None:
    _stroke(p, c, 2.0)
    for x, h in ((5.0, 4.0), (9.0, 8.0), (12.4, 11.0), (16.0, 7.0), (19.4, 3.5)):
        p.drawLine(QPointF(x, 12 - h), QPointF(x, 12 + h))


def _draw_cursor_click(p: QPainter, c: str) -> None:
    path = QPainterPath()
    path.moveTo(8.2, 4.0)
    path.lineTo(8.2, 18.0)
    path.lineTo(11.8, 14.8)
    path.lineTo(14.0, 19.6)
    path.lineTo(16.0, 18.7)
    path.lineTo(13.9, 14.0)
    path.lineTo(18.6, 14.0)
    path.closeSubpath()
    _stroke(p, c, 1.6, c)
    p.drawPath(path)


def _draw_drag(p: QPainter, c: str) -> None:
    _stroke(p, c, 1.9)
    p.drawLine(QPointF(7.0, 12.0), QPointF(17.0, 12.0))
    path = QPainterPath()
    path.moveTo(9.8, 8.8)
    path.lineTo(6.2, 12.0)
    path.lineTo(9.8, 15.2)
    path.moveTo(14.2, 8.8)
    path.lineTo(17.8, 12.0)
    path.lineTo(14.2, 15.2)
    p.drawPath(path)


def _draw_type(p: QPainter, c: str) -> None:
    _stroke(p, c, 1.9)
    p.drawLine(QPointF(5.0, 6.6), QPointF(19.0, 6.6))
    p.drawLine(QPointF(12.0, 6.6), QPointF(12.0, 18.4))
    p.drawLine(QPointF(8.8, 18.4), QPointF(15.2, 18.4))
    p.drawLine(QPointF(5.6, 10.0), QPointF(5.6, 13.2))
    p.drawLine(QPointF(18.4, 10.0), QPointF(18.4, 13.2))


def _draw_scroll(p: QPainter, c: str) -> None:
    _stroke(p, c, 1.9)
    path = QPainterPath()
    path.moveTo(12.0, 4.4)
    path.lineTo(12.0, 19.6)
    path.moveTo(7.8, 8.4)
    path.lineTo(12.0, 4.4)
    path.lineTo(16.2, 8.4)
    path.moveTo(7.8, 15.6)
    path.lineTo(12.0, 19.6)
    path.lineTo(16.2, 15.6)
    p.drawPath(path)


def _draw_wait(p: QPainter, c: str) -> None:
    _stroke(p, c, 1.9)
    p.drawEllipse(QPointF(12, 12), 8.8, 8.8)
    path = QPainterPath()
    path.moveTo(12.0, 7.2)
    path.lineTo(12.0, 12.0)
    path.lineTo(15.4, 14.2)
    p.drawPath(path)


def _draw_move(p: QPainter, c: str) -> None:
    _stroke(p, c, 1.9)
    p.drawEllipse(QPointF(12, 12), 3.4, 3.4)
    for a in range(0, 360, 90):
        r = math.radians(a)
        p.drawLine(QPointF(12 + 6.6 * math.cos(r), 12 + 6.6 * math.sin(r)),
                   QPointF(12 + 9.4 * math.cos(r), 12 + 9.4 * math.sin(r)))


def _draw_dot(p: QPainter, c: str) -> None:
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(c))
    p.drawEllipse(QPointF(12, 12), 4.2, 4.2)


def _draw_sun(p: QPainter, c: str) -> None:
    _stroke(p, c, 1.8)
    p.drawEllipse(QPointF(12, 12), 3.9, 3.9)
    for a in range(0, 360, 45):
        r = math.radians(a)
        p.drawLine(QPointF(12 + 7.1 * math.cos(r), 12 + 7.1 * math.sin(r)),
                   QPointF(12 + 9.5 * math.cos(r), 12 + 9.5 * math.sin(r)))


def _draw_moon(p: QPainter, c: str) -> None:
    _stroke(p, c, 1.8)
    path = QPainterPath()
    path.moveTo(14.6, 4.4)
    path.cubicTo(9.4, 5.4, 5.6, 9.9, 5.6, 14.6)
    path.cubicTo(5.6, 18.9, 8.4, 20.9, 11.6, 20.4)
    # crescent cut-out: sweep back up along an inner arc
    path.cubicTo(8.6, 18.6, 7.6, 15.6, 8.6, 12.4)
    path.cubicTo(9.6, 9.0, 11.9, 6.3, 14.6, 4.4)
    path.closeSubpath()
    p.drawPath(path)


_ICONS: dict[str, Callable[[QPainter, str], None]] = {
    "control": _draw_control, "mouse": _draw_mouse, "mic": _draw_mic, "settings": _draw_settings,
    "help": _draw_help, "send": _draw_send, "stop": _draw_stop, "play": _draw_play, "eye": _draw_eye,
    "eye-off": _draw_eye_off, "refresh": _draw_refresh, "check": _draw_check, "x": _draw_x,
    "spark": _draw_spark, "key": _draw_key, "keyboard": _draw_keyboard, "external": _draw_external,
    "lock": _draw_lock, "shield": _draw_shield, "info": _draw_info, "alert": _draw_alert,
    "bolt": _draw_bolt, "globe": _draw_globe, "speaker": _draw_speaker,
    "chevron-right": _draw_chevron_right, "chevron-down": _draw_chevron_down, "wave": _draw_wave,
    "click": _draw_cursor_click, "drag": _draw_drag, "type": _draw_type, "scroll": _draw_scroll,
    "wait": _draw_wait, "move": _draw_move, "dot": _draw_dot, "sun": _draw_sun, "moon": _draw_moon,
}

ACTION_ICONS = {
    "click": "click", "move": "move", "drag": "drag", "type": "type", "key": "keyboard",
    "scroll": "scroll", "wait": "wait",
}


def icon_pixmap(name: str, color: str = TEXT_DIM, size: int = 20, dpr: float = 2.0) -> QPixmap:
    px = max(1, int(round(size * dpr)))
    pm = QPixmap(px, px)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.scale(px / 24.0, px / 24.0)
    fn = _ICONS.get(name, _draw_dot)
    fn(p, color)
    p.end()
    pm.setDevicePixelRatio(dpr)
    return pm


@lru_cache(maxsize=512)
def make_icon(name: str, color: str = TEXT_DIM, size: int = 20, dpr: int = 2, active_color: str | None = None,
              disabled_color: str | None = None) -> QIcon:
    ic = QIcon()
    ic.addPixmap(icon_pixmap(name, color, size, dpr), QIcon.Mode.Normal, QIcon.State.Off)
    if active_color:
        ic.addPixmap(icon_pixmap(name, active_color, size, dpr), QIcon.Mode.Selected, QIcon.State.Off)
        ic.addPixmap(icon_pixmap(name, active_color, size, dpr), QIcon.Mode.Active, QIcon.State.Off)
        ic.addPixmap(icon_pixmap(name, active_color, size, dpr), QIcon.Mode.Normal, QIcon.State.On)
        ic.addPixmap(icon_pixmap(name, active_color, size, dpr), QIcon.Mode.Active, QIcon.State.On)
    if disabled_color:
        ic.addPixmap(icon_pixmap(name, disabled_color, size, dpr), QIcon.Mode.Disabled, QIcon.State.Off)
    return ic


def logo_pixmap(size: int = 40, dpr: float = 2.0) -> QPixmap:
    """Monochrome app mark: an ink rounded tile with a crisp four-point spark.

    The tile stays dark and the spark light in both themes, so the mark reads
    the same on a dark taskbar, a light taskbar and the sidebar.
    """
    px = max(1, int(round(size * dpr)))
    pm = QPixmap(px, px)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.scale(px / 48.0, px / 48.0)
    tile = QRectF(2, 2, 44, 44)
    # tile with a very subtle top-to-bottom sheen (pure grayscale)
    grad = QLinearGradient(0, 2, 0, 46)
    grad.setColorAt(0.0, QColor("#1B1B1F"))
    grad.setColorAt(1.0, QColor("#09090B"))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(grad))
    p.drawRoundedRect(tile, 13, 13)
    # hairline inner edge for definition on dark surfaces
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(QColor(255, 255, 255, 30), 1.2))
    p.drawRoundedRect(tile.adjusted(1.0, 1.0, -1.0, -1.0), 12, 12)
    # main four-point spark
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(QColor("#FAFAFA")))
    path = QPainterPath()
    path.moveTo(22.0, 9.4)
    path.cubicTo(23.2, 17.9, 26.4, 21.1, 34.9, 22.3)
    path.cubicTo(26.4, 23.5, 23.2, 26.7, 22.0, 35.2)
    path.cubicTo(20.8, 26.7, 17.6, 23.5, 9.1, 22.3)
    path.cubicTo(17.6, 21.1, 20.8, 17.9, 22.0, 9.4)
    path.closeSubpath()
    p.drawPath(path)
    # small companion spark, bottom-right
    path2 = QPainterPath()
    path2.moveTo(34.2, 28.4)
    path2.cubicTo(34.8, 31.7, 36.1, 33.0, 39.4, 33.6)
    path2.cubicTo(36.1, 34.2, 34.8, 35.5, 34.2, 38.8)
    path2.cubicTo(33.6, 35.5, 32.3, 34.2, 29.0, 33.6)
    path2.cubicTo(32.3, 33.0, 33.6, 31.7, 34.2, 28.4)
    path2.closeSubpath()
    p.drawPath(path2)
    p.end()
    pm.setDevicePixelRatio(dpr)
    return pm


def logo_icon() -> QIcon:
    ic = QIcon()
    for s in (16, 24, 32, 48, 64, 128, 256):
        ic.addPixmap(logo_pixmap(s, dpr=1.0))
    return ic


def app_icon_pixmap(size: int) -> QPixmap:
    return logo_pixmap(size, dpr=1.0)


# Initialise the module-level palette names for the default theme.
set_theme("dark")
