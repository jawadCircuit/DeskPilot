"""Main window: sidebar + Control / Voice / Settings / Help pages and all wiring."""

from __future__ import annotations

import threading
import time
import traceback
from contextlib import contextmanager
from typing import Any

from PySide6.QtCore import QObject, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QFrame, QGridLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow,
    QPushButton, QScrollArea, QSlider, QSpinBox, QStackedWidget, QVBoxLayout, QWidget,
)

from .. import APP_TAGLINE, __version__
from ..actuator import Actuator, GlobalHotkey
from ..agent import AgentRunner
from ..audio_io import ClipPlayer, PcmPlayer
from ..config import PROVIDERS, Config, decrypt_secret, encrypt_secret, log_error
from ..llm import LLMClient, LLMError, resolve_models
from ..voice import GEMINI_VOICES, OPENAI_VOICES, VoiceManager
from . import theme as T
from .help_page import build_help_page
from .overlay import HOTKEY_TEXT, ScreenOverlay
from .widgets import (
    ActivityFeed, BubbleRow, Card, Combo, Composer, EmptyState, InfoLine, LevelMeter, NavButton, Orb, PageHeader,
    ScreenPreview, SettingRow, StatusPill, StepCard, ThemeFadeOverlay, ThemeSwitch, ToggleSwitch, bind_pixmap, btn,
    fade_in, hbox, hline, icon_btn, label, repolish, retheme_tree, set_btn_icon, vbox,
)

PAGES = ("control", "voice", "settings", "help")
ENGINE_CHOICES = (
    ("Auto — Gemini Live, else local voice", "auto"),
    ("Gemini Live — real-time voice", "live"),
    ("Local voice — on-device speech, free", "local"),
    ("Silent fallback — cloud speech via provider", "silent"),
    ("Off", "off"),
)
EXAMPLE_TASKS = (
    "Open Notepad and write a poem",
    "Search for Paint in Start",
    "Turn the volume down",
)
_MODEL_SEARCH_MIN = 8      # show the search box when a provider lists more models than this


def _model_search_words(query: str) -> list[str]:
    """Split what the user typed into lowercase keywords (any spacing or case)."""
    return [w for w in query.lower().replace(",", " ").split() if w]


def _letters_in_order(word: str, text: str) -> bool:
    """True if the letters of ``word`` appear in ``text`` in order (not necessarily next to each other)."""
    it = iter(text)
    return all(ch in it for ch in word)


def _model_matches_words(label: str, words: list[str], fuzzy: bool = False) -> bool:
    low = label.lower()
    return all(w in low or (fuzzy and _letters_in_order(w, low)) for w in words)


def _filter_models(rows: list[tuple[str, str]], query: str) -> list[tuple[str, str]]:
    """Models whose names contain every keyword typed (any order, any case).

    ``free`` finds every ``:free`` model, ``vl free`` finds the free vision models, and if
    nothing contains the keywords as-is it falls back to letters-in-order matching so a
    half-typed or slightly misspelled keyword still finds its models (``nemon`` -> nemotron).
    """
    words = _model_search_words(query)
    if not words:
        return list(rows)
    strict = [(label, data) for label, data in rows if _model_matches_words(label, words)]
    if strict:
        return strict
    return [(label, data) for label, data in rows if _model_matches_words(label, words, fuzzy=True)]


_NON_CHAT_TOKENS = ("embedding", "tts", "transcribe", "whisper", "dall-e", "moderation", "rerank", "image", "imagen",
                    "veo", "aqa", "learnlm", "live", "native-audio", "guard")
_LIVE_TOKENS = ("live", "native-audio")
_STT_TOKENS = ("whisper", "transcribe", "audio", "speech-to-text", "-stt", "voxtral")
_TTS_TOKENS = ("tts", "audio-speech", "speech-")


class Bridge(QObject):
    """Carries worker-thread events onto the Qt main thread."""
    event = Signal(str, object)


def _scroll_column(width: int, spacing: int = 12, right_margin: int = 10) -> tuple[QScrollArea, QVBoxLayout]:
    """Fixed-width side column that scrolls vertically instead of squashing its cards on short windows."""
    sc = QScrollArea()
    sc.setWidgetResizable(True)
    sc.setFrameShape(QFrame.Shape.NoFrame)
    sc.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    sc.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
    sc.setFixedWidth(width)
    inner = QWidget()
    lay = vbox(inner, (0, 0, right_margin, 0), spacing)
    sc.setWidget(inner)
    return sc, lay


class _ClickableFrame(QFrame):
    """A QFrame that behaves like a button (used for the provider chip)."""
    clicked = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)

    def mouseReleaseEvent(self, e) -> None:  # noqa: N802
        if e.button() == Qt.MouseButton.LeftButton and self.rect().contains(e.position().toPoint()):
            self.clicked.emit()
        super().mouseReleaseEvent(e)


def _set_btn(b: QPushButton, text: str, cls: str | None = None, icon: str | None = None,
             icon_color: str | None = None, icon_size: int = 17, tooltip: str | None = None) -> None:
    b.setText(text)
    if cls is not None and b.property("class") != cls:
        b.setProperty("class", cls)
        repolish(b)
    if icon is not None:
        # icon_color=None lets the icon follow the button class (ink on primary, red on danger…).
        set_btn_icon(b, icon, icon_color, icon_size)
    if tooltip is not None:
        b.setToolTip(tooltip)


def _fmt_latency(sec: float) -> str:
    return f"{sec:.2f}s" if sec < 10 else f"{sec:.1f}s"


class MainWindow(QMainWindow):
    def __init__(self, cfg: Config | None = None, actuator: Actuator | None = None,
                 autostart_voice: bool = False, enable_hotkey: bool = True, parent: QWidget | None = None):
        super().__init__(parent)
        self.cfg = cfg or Config()
        # Apply the saved theme before anything is built so every widget renders in it.
        saved_theme = str(self.cfg.get("theme") or "dark")
        app = QApplication.instance()
        if app is not None:
            T.apply_theme(app, saved_theme if saved_theme in ("dark", "light") else "dark")
        else:
            T.set_theme(saved_theme)
        self._loading = False
        self._closing = False
        self._page = "control"
        self.bridge = Bridge(self)
        self.bridge.event.connect(self._on_event)

        # ---- shared runtime objects ----------------------------------------
        self.actuator = actuator or Actuator()
        self.actuator.on_action = self._on_actuator_action
        self.player = PcmPlayer(on_speaking=lambda on: self.bridge.event.emit("speaking", {"on": bool(on)}))
        self.clip_player = ClipPlayer()
        self._task_active = threading.Event()
        self._task_source = "typed"
        self._task_text = ""
        self._worker: threading.Thread | None = None
        self._dead_worker_ticks = 0
        self._pending_speak = ""
        self._last_step = 0

        # ---- UI state ------------------------------------------------------
        self._voice_state = "off"
        self._voice_mode = "off"
        self._voice_online = False
        self._voice_signature: tuple | None = None
        self._speaking = False
        self._agent_status = "idle"
        self._agent_status_text = ""
        self._current_step_card: StepCard | None = None
        self._step_cards: dict[int, StepCard] = {}
        self._live_bubble: BubbleRow | None = None
        self._user_live_bubble: BubbleRow | None = None
        self._pending_send = ""   # message typed while Gemini Live was still connecting
        self._voice_has_messages = False
        self._feed_has_items = False
        self._testing = False
        self._fetching = False
        self._preview_meta = ""

        # ---- window --------------------------------------------------------
        self.setWindowTitle(f"DeskPilot — {APP_TAGLINE}")
        self.setWindowIcon(T.logo_icon())
        self.setMinimumSize(1000, 660)
        self.resize(1260, 830)
        self._build_ui()
        self._build_shortcuts()
        self.overlay = ScreenOverlay(show_ripples=bool(self.cfg.get("show_ripple", True)))

        self.voice = VoiceManager(
            emit=lambda e, d: self.bridge.event.emit(f"voice.{e}", dict(d or {})),
            player=self.player, clip_player=self.clip_player,
            on_task=lambda task: self.bridge.event.emit("voice.task", {"task": task}),
            on_stop=self.actuator.request_stop, task_running=self._task_active.is_set,
            speak_enabled=lambda: bool(self.cfg.get("speak_replies", True)),
        )
        self._voice_timer = QTimer(self)
        self._voice_timer.setSingleShot(True)
        self._voice_timer.setInterval(350)
        self._voice_timer.timeout.connect(self._apply_voice_config)
        # Watchdog: a task must never stay marked "running" after its worker thread is gone.
        self._task_watch = QTimer(self)
        self._task_watch.setInterval(1000)
        self._task_watch.timeout.connect(self._check_task_worker)
        self._task_watch.start()

        self.hotkey: GlobalHotkey | None = None
        if enable_hotkey:
            try:
                self.hotkey = GlobalHotkey(callback=lambda: self.bridge.event.emit("hotkey", {}))
                self.hotkey.start()
            except Exception:
                self.hotkey = None

        self._restore_window()
        self._load_settings_into_widgets()
        self._refresh_voice_list()
        self._refresh_voice_descriptions()
        self._sync_voice_ui()
        self._update_pill()
        self.show_page(str(self.cfg.get("window_page") or "control"), save=False)

        # Background niceties (never block startup).
        QTimer.singleShot(350, self._maybe_autofetch_models)
        if autostart_voice:
            QTimer.singleShot(450, self._autostart_voice)

    # ========================================================================
    # UI construction
    # ========================================================================
    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        h = hbox(root, (0, 0, 0, 0), 0)
        h.addWidget(self._build_sidebar())
        right = QWidget()
        v = vbox(right, (26, 22, 24, 20), 0)
        self.stack = QStackedWidget()
        v.addWidget(self.stack)
        h.addWidget(right, 1)

        self._pages: dict[str, QWidget] = {
            "control": self._build_control_page(),
            "voice": self._build_voice_page(),
            "settings": self._build_settings_page(),
            "help": build_help_page(),
        }
        for name in PAGES:
            self.stack.addWidget(self._pages[name])

    # ---- sidebar -------------------------------------------------------------
    def _build_sidebar(self) -> QWidget:
        side = QWidget()
        side.setObjectName("sidebar")
        side.setFixedWidth(226)
        v = vbox(side, (14, 20, 14, 16), 6)

        brand = QWidget()
        bh = hbox(brand, (6, 0, 0, 0), 9)
        logo = QLabel()
        logo.setPixmap(T.logo_pixmap(36, self.devicePixelRatioF() or 1.0))
        logo.setFixedSize(36, 36)
        logo.setStyleSheet("background: transparent;")
        bh.addWidget(logo)
        bcol = QWidget()
        bv = vbox(bcol, (0, 0, 0, 0), 0)
        bv.addWidget(label("DeskPilot", "brandName"))
        bv.addWidget(label("Open computer-use copilot", "brandTag"))
        bh.addWidget(bcol, 1)
        v.addWidget(brand)
        v.addSpacing(16)

        section = label("WORKSPACE", "sideSection")
        section.setContentsMargins(10, 0, 0, 2)
        v.addWidget(section)

        self._nav: dict[str, NavButton] = {}
        nav_defs = (("control", "control", "Control"), ("voice", "mic", "Voice"),
                    ("settings", "settings", "Settings"), ("help", "help", "Help"))
        for name, icon, text in nav_defs:
            b = NavButton(icon, text)
            b.clicked.connect(lambda _checked=False, n=name: self.show_page(n))
            self._nav[name] = b
            v.addWidget(b)
        v.addStretch(1)

        # appearance: segmented Dark / Light switch
        appearance = label("APPEARANCE", "sideSection")
        appearance.setContentsMargins(10, 0, 0, 2)
        v.addWidget(appearance)
        self.theme_switch = ThemeSwitch(str(self.cfg.get("theme") or "dark"))
        self.theme_switch.changed.connect(self._on_theme_changed)
        v.addWidget(self.theme_switch)
        v.addSpacing(8)

        # provider chip
        chip = _ClickableFrame()
        chip.setObjectName("providerChip")
        chip.setCursor(Qt.CursorShape.PointingHandCursor)
        chip.setToolTip("Open Settings")
        ch = hbox(chip, (11, 10, 11, 10), 10)
        dot = QLabel()
        dot.setFixedSize(10, 10)
        self._chip_dot = dot
        ch.addWidget(dot, 0, Qt.AlignmentFlag.AlignVCenter)
        col = QWidget()
        cv = vbox(col, (0, 0, 0, 0), 1)
        self.chip_title = label("Google Gemini", "providerChipTitle")
        self.chip_sub = label("Add an API key", "providerChipSub")
        cv.addWidget(self.chip_title)
        cv.addWidget(self.chip_sub)
        ch.addWidget(col, 1)
        arrow = QLabel()
        bind_pixmap(arrow, "chevron-right", "faint", 14)
        arrow.setStyleSheet("background: transparent;")
        ch.addWidget(arrow, 0, Qt.AlignmentFlag.AlignVCenter)
        chip.clicked.connect(lambda: self.show_page("settings"))
        self.provider_chip = chip
        v.addWidget(chip)
        v.addSpacing(6)

        foot = label(f"v{__version__}  ·  {HOTKEY_TEXT} stops instantly", "brandTag")
        foot.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        v.addWidget(foot)
        return side

    # ---- control page ----------------------------------------------------------
    def _build_control_page(self) -> QWidget:
        page = QWidget()
        v = vbox(page, (0, 0, 0, 0), 14)
        header = PageHeader("Control", "Tell DeskPilot what to do in plain English — it sees your screen, then glides the mouse and types for you.")
        self.pill = StatusPill("Ready", "idle")
        header.add_right(self.pill)
        v.addWidget(header)

        body = QWidget()
        h = hbox(body, (0, 0, 0, 0), 16)
        v.addWidget(body, 1)

        # ----- left: activity feed + composer -----
        left = QWidget()
        lv = vbox(left, (0, 0, 0, 0), 12)
        h.addWidget(left, 1)

        self.feed_stack = QStackedWidget()
        self.feed_empty = EmptyState(
            "spark", "What should I do on your PC?",
            "Ask in plain English. DeskPilot looks at your screen, then moves the cursor in smooth curves and types like a person.\n"
            "Move your mouse at any moment to take back control.",
        )
        chips = []
        for text in EXAMPLE_TASKS:
            cb = btn(text, "chip")
            cb.clicked.connect(lambda _c=False, t=text: self._use_example(t))
            chips.append(cb)
        self.feed_empty.set_chips(chips)
        self.feed_stack.addWidget(self.feed_empty)

        feed_card = Card(margins=(10, 12, 4, 10), spacing=0)
        self.feed = ActivityFeed(spacing=10)
        feed_card.lay.addWidget(self.feed)
        self.feed_stack.addWidget(feed_card)
        lv.addWidget(self.feed_stack, 1)

        comp_card = Card(margins=(10, 10, 10, 10), spacing=0)
        ch = hbox()
        comp_card.lay.addLayout(ch)
        self.composer = Composer("Tell DeskPilot what to do…  (Enter to run)", short_placeholder="Ask DeskPilot…")
        self.composer.setToolTip("Enter runs the task · Shift+Enter adds a new line")
        self.composer.setObjectName("composer")
        self.composer.submitted.connect(self._on_run_clicked)
        ch.addWidget(self.composer, 1)
        self.quick_mic_btn = icon_btn("mic", "Talk instead (opens Voice)", 44, 20, "dim", cls="mic")
        self.quick_mic_btn.clicked.connect(self._on_quick_mic)
        ch.addWidget(self.quick_mic_btn, 0, Qt.AlignmentFlag.AlignBottom)
        self.run_btn = btn("Run", "primary", "play")
        self.run_btn.setMinimumHeight(44)
        self.run_btn.setMinimumWidth(112)
        self.run_btn.setToolTip("Start the task (Enter)")
        self.run_btn.clicked.connect(self._on_run_clicked)
        ch.addWidget(self.run_btn, 0, Qt.AlignmentFlag.AlignBottom)
        lv.addWidget(comp_card)

        # ----- right: live view / voice / tips (scrolls on short windows) -----
        right, rv = _scroll_column(342, 12, 10)
        h.addWidget(right, 0)

        live = Card(margins=(14, 14, 14, 14), spacing=10)
        lh = hbox()
        lh.addWidget(label("Live view", "cardTitle"))
        lh.addStretch(1)
        self.preview_caption = label("Idle", "stepCount")
        lh.addWidget(self.preview_caption)
        live.lay.addLayout(lh)
        self.preview = ScreenPreview(min_height=186)
        self.preview.setFixedHeight(190)
        live.lay.addWidget(self.preview)
        self.preview_sub = label("The screenshot the agent is looking at appears here while it works.", "cardHint", wrap=True)
        self.preview_sub.setMinimumHeight(32)
        live.lay.addWidget(self.preview_sub)
        rv.addWidget(live)

        vc = Card(margins=(14, 13, 14, 14), spacing=10)
        vh = hbox()
        vh.addWidget(label("Voice", "cardTitle"))
        vh.addStretch(1)
        self.control_voice_pill = StatusPill("Off", "idle")
        vh.addWidget(self.control_voice_pill)
        vc.lay.addLayout(vh)
        self.voice_summary = label("", "cardHint", wrap=True)
        self.voice_summary.setMinimumHeight(34)
        vc.lay.addWidget(self.voice_summary)
        self.open_voice_btn = btn("Open voice", "ghost", "mic")
        self.open_voice_btn.clicked.connect(lambda: self.show_page("voice"))
        vc.lay.addWidget(self.open_voice_btn)
        rv.addWidget(vc)

        tips = Card(margins=(14, 13, 14, 13), spacing=9)
        tips.add_header("Good to know")
        for icon, role, text in (
            ("mouse", "accent_soft", "Move the mouse at any time to pause and take over."),
            ("shield", "muted", f"Press {HOTKEY_TEXT} anywhere to stop instantly."),
            ("key", "amber", "Best experience: a Google Gemini API key in Settings."),
        ):
            row = QWidget()
            rh = hbox(row, (0, 0, 0, 0), 9)
            ic = QLabel()
            bind_pixmap(ic, icon, role, 16)
            rh.addWidget(ic, 0, Qt.AlignmentFlag.AlignTop)
            lb = label(text, "fieldHint", wrap=True)
            rh.addWidget(lb, 1)
            tips.lay.addWidget(row)
        rv.addWidget(tips)
        rv.addStretch(1)
        return page

    # ---- voice page ------------------------------------------------------------
    def _build_voice_page(self) -> QWidget:
        page = QWidget()
        v = vbox(page, (0, 0, 0, 0), 14)
        header = PageHeader("Voice", "Talk to DeskPilot. Gemini Live gives you real-time speech; every other setup uses free on-device speech automatically, so plain text models can talk too.")
        v.addWidget(header)

        body = QWidget()
        h = hbox(body, (0, 0, 0, 0), 16)
        v.addWidget(body, 1)

        # ----- left: orb + transcript + type-to-talk (scrolls on short windows) -----
        left = QScrollArea()
        left.setWidgetResizable(True)
        left.setFrameShape(QFrame.Shape.NoFrame)
        left.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        left.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        left_inner = QWidget()
        lv = vbox(left_inner, (0, 0, 10, 0), 12)
        left.setWidget(left_inner)
        h.addWidget(left, 1)

        orb_card = Card(margins=(18, 10, 18, 12), spacing=5)
        oh = hbox()
        oh.addStretch(1)
        self.orb = Orb(diameter=156)
        oh.addWidget(self.orb)
        oh.addStretch(1)
        orb_card.lay.addLayout(oh)
        self.orb_state = label("Voice is off", "orbState")
        self.orb_state.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        orb_card.lay.addWidget(self.orb_state)
        self.orb_sub = label("Press Start voice to talk with DeskPilot.", "orbSub", wrap=True)
        self.orb_sub.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self.orb_sub.setMinimumHeight(34)
        orb_card.lay.addWidget(self.orb_sub)
        mh = hbox()
        mh.addStretch(1)
        self.level_meter = LevelMeter(bars=30)
        self.level_meter.setFixedWidth(240)
        mh.addWidget(self.level_meter)
        mh.addStretch(1)
        orb_card.lay.addLayout(mh)
        orb_card.lay.addSpacing(2)
        bh = hbox()
        bh.setSpacing(10)
        bh.addStretch(1)
        self.voice_toggle_btn = btn("Start voice", "primary", "mic")
        self.voice_toggle_btn.setMinimumWidth(150)
        self.voice_toggle_btn.setMinimumHeight(42)
        self.voice_toggle_btn.clicked.connect(self._on_voice_toggle)
        bh.addWidget(self.voice_toggle_btn)
        self.listen_btn = btn("Listen once", "ghost", "wave")
        self.listen_btn.setMinimumHeight(42)
        self.listen_btn.setToolTip("Push-to-talk: capture your next sentence straight away")
        self.listen_btn.clicked.connect(self._on_listen_once)
        bh.addWidget(self.listen_btn)
        bh.addStretch(1)
        orb_card.lay.addLayout(bh)
        lv.addWidget(orb_card)

        self.voice_stack = QStackedWidget()
        self.voice_empty = EmptyState(
            "mic", "No conversation yet",
            "Press Start voice and make your request — or type below to send a message through the active voice engine.",
        )
        self.voice_stack.addWidget(self.voice_empty)
        vf_card = Card(margins=(10, 12, 4, 10), spacing=0)
        self.voice_feed = ActivityFeed(spacing=8)
        vf_card.lay.addWidget(self.voice_feed)
        self.voice_stack.addWidget(vf_card)
        lv.addWidget(self.voice_stack, 1)

        comp = Card(margins=(10, 10, 10, 10), spacing=0)
        ch = hbox()
        ch.setContentsMargins(0, 0, 0, 0)
        ch.setSpacing(8)
        comp.lay.addLayout(ch)
        self.voice_input = Composer("Type to talk…   (Enter to send)", max_height=92, short_placeholder="Type to talk…")
        self.voice_input.setObjectName("composer")
        self.voice_input.submitted.connect(self._on_voice_send)
        ch.addWidget(self.voice_input, 1)
        self.voice_send_btn = btn("Send", "primary", "send")
        self.voice_send_btn.setMinimumHeight(44)
        self.voice_send_btn.clicked.connect(self._on_voice_send)
        ch.addWidget(self.voice_send_btn, 0, Qt.AlignmentFlag.AlignBottom)
        lv.addWidget(comp)

        # ----- right: engine + voice + options (scrolls on short windows) -----
        right, rv = _scroll_column(340, 12, 10)
        h.addWidget(right, 0)

        engine = Card(margins=(16, 14, 16, 14), spacing=9)
        engine.add_header("Engine", "How DeskPilot listens and answers")
        self.engine_combo = Combo()
        for text, value in ENGINE_CHOICES:
            self.engine_combo.addItem(text, value)
        self.engine_combo.currentIndexChanged.connect(self._on_engine_changed)
        engine.lay.addWidget(self.engine_combo)
        self.engine_desc = label("", "fieldHint", wrap=True)
        self.engine_desc.setMinimumHeight(32)
        engine.lay.addWidget(self.engine_desc)
        rv.addWidget(engine)

        voices = Card(margins=(16, 14, 16, 14), spacing=9)
        voices.add_header("Voice", "Pick how DeskPilot sounds")
        self.voice_list = QListWidget()
        self.voice_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.voice_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.voice_list.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.voice_list.setMinimumHeight(148)
        self.voice_list.setSpacing(1)
        self.voice_list.currentRowChanged.connect(self._on_voice_picked)
        voices.lay.addWidget(self.voice_list, 1)
        self.voices_note = label("", "fieldHint", wrap=True)
        voices.lay.addWidget(self.voices_note)
        rv.addWidget(voices, 1)

        opts = Card(margins=(16, 14, 16, 14), spacing=11)
        opts.add_header("Options")
        self.speak_toggle = ToggleSwitch(bool(self.cfg.get("speak_replies", True)))
        self.speak_toggle.toggled.connect(self._on_speak_toggled)
        opts.lay.addWidget(SettingRow("Speak replies aloud", "Read answers with the provider's text-to-speech when available", self.speak_toggle))
        self.pause_toggle_voice = ToggleSwitch(bool(self.cfg.get("pause_on_mouse", True)))
        self.pause_toggle_voice.toggled.connect(self._on_pause_toggled)
        opts.lay.addWidget(SettingRow("Pause when I move the mouse", "Hand control back the moment you touch the mouse", self.pause_toggle_voice))
        rv.addWidget(opts)
        return page

    # ---- settings page -----------------------------------------------------------
    def _build_settings_page(self) -> QWidget:
        # Each model picker gets a small search box (shown when the provider lists many models).
        self._model_searches: dict[Combo, QLineEdit] = {}
        self._model_items: dict[Combo, list[tuple[str, str]]] = {}
        self._model_keys: dict[Combo, str] = {}
        page = QWidget()
        outer = vbox(page, (0, 0, 0, 0), 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = QWidget()
        v = vbox(inner, (0, 0, 14, 10), 14)
        scroll.setWidget(inner)
        outer.addWidget(scroll)

        header = PageHeader("Settings", "Connect a provider, choose models and tune how DeskPilot behaves. Changes save automatically.")
        self.saved_label = label("", "stepCount")
        header.add_right(self.saved_label)
        v.addWidget(header)

        # ---------- provider card ----------
        card = Card()
        self.key_link_btn = btn("Get an API key", "link", "external", "accent", 15)
        self.key_link_btn.clicked.connect(self._on_open_key_url)
        card.add_header("Provider", "The AI service that powers the agent, voice and speech", right=self.key_link_btn, icon="globe")

        pv = vbox(spacing=4)
        pv.addWidget(label("Provider", "fieldLabel"))
        self.provider_combo = Combo()
        for key, preset in PROVIDERS.items():
            self.provider_combo.addItem(preset["label"], key)
        self.provider_combo.currentIndexChanged.connect(self._on_provider_changed)
        pv.addWidget(self.provider_combo)
        self.provider_hint = label("", "fieldHint", wrap=True)
        pv.addWidget(self.provider_hint)
        card.lay.addLayout(pv)

        bv = vbox(spacing=4)
        bv.addWidget(label("API base URL", "fieldLabel"))
        self.base_url_edit = QLineEdit()
        self.base_url_edit.setPlaceholderText("https://your-server.example/v1")
        self.base_url_edit.editingFinished.connect(self._on_base_url_edited)
        bv.addWidget(self.base_url_edit)
        card.lay.addLayout(bv)

        kv = vbox(spacing=4)
        kv.addWidget(label("API key", "fieldLabel"))
        kh = hbox(spacing=8)
        self.key_edit = QLineEdit()
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.key_edit.setPlaceholderText("Paste your API key")
        self.key_edit.editingFinished.connect(self._on_key_edited)
        kh.addWidget(self.key_edit, 1)
        self.eye_btn = icon_btn("eye", "Show or hide the key", 38, 19)
        self.eye_btn.setCheckable(True)
        self.eye_btn.toggled.connect(self._on_eye_toggled)
        kh.addWidget(self.eye_btn)
        kv.addLayout(kh)
        self.key_hint_label = label("", "fieldHint", wrap=True)
        kv.addWidget(self.key_hint_label)
        card.lay.addLayout(kv)

        card.lay.addWidget(hline())
        self.native_toggle = ToggleSwitch(True)
        self.native_toggle.toggled.connect(self._on_native_toggled)
        card.lay.addWidget(SettingRow(
            "Use native Gemini features",
            "Native Gemini protocol with real-time Gemini Live voice and Gemini speech models. Turn off to reach Gemini through an OpenAI-compatible endpoint.",
            self.native_toggle,
        ))
        card.lay.addWidget(hline())

        sh = hbox(spacing=10)
        self.conn_icon = QLabel()
        self.conn_icon.setFixedSize(16, 16)
        self.conn_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        bind_pixmap(self.conn_icon, "dot", "faint", 12)
        sh.addWidget(self.conn_icon, 0, Qt.AlignmentFlag.AlignVCenter)
        self.conn_status = label("Not tested yet — press Test connection.", "connStatus", wrap=True)
        sh.addWidget(self.conn_status, 1)
        card.lay.addLayout(sh)

        bh_row = hbox(spacing=8)
        bh_row.addStretch(1)
        self.fetch_btn = btn("Fetch models", "ghost", "refresh")
        self.fetch_btn.clicked.connect(lambda: self._fetch_models(auto=False))
        bh_row.addWidget(self.fetch_btn)
        self.test_btn = btn("Test connection", "primary", "bolt")
        self.test_btn.clicked.connect(self._test_connection)
        bh_row.addWidget(self.test_btn)
        card.lay.addLayout(bh_row)
        v.addWidget(card)

        # ---------- models card ----------
        mcard = Card()
        mcard.add_header("Models", "Pick a vision-capable model for the agent. Speech models follow the provider unless you choose one.", icon="spark")
        grid = QWidget()
        gl = QGridLayout(grid)
        gl.setContentsMargins(0, 0, 0, 0)
        gl.setHorizontalSpacing(14)
        gl.setVerticalSpacing(10)
        gl.setColumnStretch(0, 1)
        gl.setColumnStretch(1, 1)
        self.model_combo = self._make_model_combo("model")
        self.live_combo = self._make_model_combo("live_model")
        self.stt_combo = self._make_model_combo("stt_model")
        self.tts_combo = self._make_model_combo("tts_model")
        for i, (title, hint, combo) in enumerate((
            ("Agent model", "Sees screenshots and decides the next step", self.model_combo),
            ("Live voice model", "Gemini Live only", self.live_combo),
            ("Speech-to-text", "Used by the Silent fallback (cloud speech)", self.stt_combo),
            ("Text-to-speech", "Speaks replies when available", self.tts_combo),
        )):
            cell = QWidget()
            cv = vbox(cell, (0, 0, 0, 0), 4)
            cv.addWidget(label(title, "fieldLabel"))
            search = self._model_searches.get(combo)
            if search is not None:
                cv.addWidget(search)
            cv.addWidget(combo)
            cv.addWidget(label(hint, "fieldHint"))
            gl.addWidget(cell, i // 2, i % 2)
        mcard.lay.addWidget(grid)
        self.models_note = label("", "fieldHint", wrap=True)
        mcard.lay.addWidget(self.models_note)
        v.addWidget(mcard)

        # ---------- behaviour card ----------
        bcard = Card()
        bcard.add_header("Behaviour", "How the agent moves, types and stays safe", icon="settings")

        mrow = QWidget()
        mh = hbox(mrow, (0, 0, 0, 0), 14)
        mcol = QWidget()
        mv = vbox(mcol, (0, 0, 0, 0), 2)
        mv.addWidget(label("Mouse smoothness", "fieldLabel"))
        self.mouse_hint = label("", "fieldHint", wrap=True)
        mv.addWidget(self.mouse_hint)
        mh.addWidget(mcol, 1)
        self.mouse_slider = QSlider(Qt.Orientation.Horizontal)
        self.mouse_slider.setRange(0, 100)
        self.mouse_slider.setFixedWidth(230)
        self.mouse_slider.valueChanged.connect(self._on_mouse_slider)
        mh.addWidget(self.mouse_slider, 0, Qt.AlignmentFlag.AlignVCenter)
        bcard.lay.addWidget(mrow)

        trow = QWidget()
        th = hbox(trow, (0, 0, 0, 0), 14)
        tcol = QWidget()
        tv = vbox(tcol, (0, 0, 0, 0), 2)
        tv.addWidget(label("Typing speed", "fieldLabel"))
        self.type_hint = label("", "fieldHint", wrap=True)
        tv.addWidget(self.type_hint)
        th.addWidget(tcol, 1)
        self.type_slider = QSlider(Qt.Orientation.Horizontal)
        self.type_slider.setRange(0, 100)
        self.type_slider.setFixedWidth(230)
        self.type_slider.valueChanged.connect(self._on_type_slider)
        th.addWidget(self.type_slider, 0, Qt.AlignmentFlag.AlignVCenter)
        bcard.lay.addWidget(trow)

        srow = hbox(spacing=14)
        scol = QWidget()
        sv = vbox(scol, (0, 0, 0, 0), 2)
        sv.addWidget(label("Maximum steps per task", "fieldLabel"))
        sv.addWidget(label("The agent stops and reports back after this many steps", "fieldHint", wrap=True))
        srow.addWidget(scol, 1)
        self.steps_spin = QSpinBox()
        self.steps_spin.setRange(3, 80)
        self.steps_spin.setFixedWidth(96)
        self.steps_spin.valueChanged.connect(self._on_steps_changed)
        srow.addWidget(self.steps_spin, 0, Qt.AlignmentFlag.AlignVCenter)
        bcard.lay.addLayout(srow)

        bcard.lay.addWidget(hline())
        self.pause_toggle = ToggleSwitch(True)
        self.pause_toggle.toggled.connect(self._on_pause_toggled)
        bcard.lay.addWidget(SettingRow("Pause when I move the mouse", "Hands control back the moment the cursor drifts away from DeskPilot", self.pause_toggle))
        self.overlay_toggle = ToggleSwitch(True)
        self.overlay_toggle.toggled.connect(self._on_overlay_toggled)
        bcard.lay.addWidget(SettingRow("Show the on-screen control banner", "A click-through banner reminds you that DeskPilot is in control", self.overlay_toggle))
        self.ripple_toggle = ToggleSwitch(True)
        self.ripple_toggle.toggled.connect(self._on_ripple_toggled)
        bcard.lay.addWidget(SettingRow("Show click ripples", "Animated rings bloom wherever the agent clicks or drags", self.ripple_toggle))
        self.thoughts_toggle = ToggleSwitch(True)
        self.thoughts_toggle.toggled.connect(self._on_thoughts_toggled)
        bcard.lay.addWidget(SettingRow("Show the agent's thoughts", "Display the short plan the model writes before each step", self.thoughts_toggle))
        v.addWidget(bcard)

        note = label("Settings live in %APPDATA%\\DeskPilot\\config.json. Your API key is encrypted with Windows DPAPI and only readable by your Windows account.", "fieldHint", wrap=True)
        note.setContentsMargins(4, 0, 4, 4)
        v.addWidget(note)
        v.addStretch(1)
        return page

    def _make_model_combo(self, key: str) -> Combo:
        c = Combo()
        c.currentIndexChanged.connect(lambda _i, k=key, cb=c: self._on_model_picked(k, cb))
        search = QLineEdit()
        search.setPlaceholderText("Search models… e.g. free, vl")
        search.setClearButtonEnabled(True)
        search.setMinimumHeight(34)
        search.setAccessibleName("Search models")
        search.textChanged.connect(lambda _t, cb=c: self._fill_model_combo(cb))
        search.returnPressed.connect(lambda cb=c: self._pick_first_model_match(cb))
        search.setVisible(False)
        self._model_searches[c] = search
        self._model_items[c] = []
        self._model_keys[c] = key
        return c

    def _build_shortcuts(self) -> None:
        for seq, page in (("Ctrl+1", "control"), ("Ctrl+2", "voice"), ("Ctrl+3", "settings"), ("Ctrl+4", "help")):
            sc = QShortcut(QKeySequence(seq), self)
            sc.activated.connect(lambda p=page: self.show_page(p))

    # ========================================================================
    # Settings: widgets <-> config
    # ========================================================================
    @contextmanager
    def _quiet(self):
        prev = self._loading
        self._loading = True
        try:
            yield
        finally:
            self._loading = prev

    def _flash_saved(self) -> None:
        if self._loading:
            return
        self.saved_label.setText("Saved ✓")
        self._saved_timer = getattr(self, "_saved_timer", None)
        if self._saved_timer is None:
            self._saved_timer = QTimer(self)
            self._saved_timer.setSingleShot(True)
            self._saved_timer.setInterval(2200)
            self._saved_timer.timeout.connect(lambda: self.saved_label.setText(""))
        self._saved_timer.start()

    def _load_settings_into_widgets(self) -> None:
        c = self.cfg
        with self._quiet():
            prov = str(c.get("provider") or "gemini")
            idx = self.provider_combo.findData(prov)
            if idx < 0:
                idx = self.provider_combo.findData("custom")
            self.provider_combo.setCurrentIndex(idx)
            self._sync_provider_ui()
            self.base_url_edit.setText(str(c.get("base_url") or ""))
            self.key_edit.setText(c.api_key())
            self.key_edit.setEchoMode(QLineEdit.EchoMode.Password)
            self.eye_btn.setChecked(False)
            set_btn_icon(self.eye_btn, "eye", "dim", 19)
            self.native_toggle.set_checked_silent(bool(c.get("native_gemini")))
            self._sync_key_hint()
            self.base_url_edit.setProperty("invalid", "false")
            repolish(self.base_url_edit)
            self._set_conn_status("Not tested yet — press Test connection.", "idle")
            self._refresh_model_combos()
            self._load_behaviour_widgets()
            self._sync_provider_chip()

    def _load_behaviour_widgets(self) -> None:
        c = self.cfg
        with self._quiet():
            sp = int(round(float(c.get("mouse_speed", 0.2)) * 100))
            self.mouse_slider.setValue(max(0, min(100, sp)))
            ts = int(round(float(c.get("type_speed", 0.25)) * 100))
            self.type_slider.setValue(max(0, min(100, ts)))
            self.steps_spin.setValue(max(3, min(80, int(c.get("max_steps", 25) or 25))))
            self.pause_toggle.set_checked_silent(bool(c.get("pause_on_mouse", True)))
            self.pause_toggle_voice.set_checked_silent(bool(c.get("pause_on_mouse", True)))
            self.overlay_toggle.set_checked_silent(bool(c.get("show_overlay", True)))
            self.ripple_toggle.set_checked_silent(bool(c.get("show_ripple", True)))
            self.thoughts_toggle.set_checked_silent(bool(c.get("show_thoughts", True)))
            self.speak_toggle.set_checked_silent(bool(c.get("speak_replies", True)))
            self._update_mouse_hint()
            self._update_type_hint()

    def _sync_provider_ui(self) -> None:
        prov = str(self.provider_combo.currentData() or "custom")
        preset = PROVIDERS.get(prov, PROVIDERS["custom"])
        self.provider_hint.setText(str(preset.get("hint") or ""))
        url = str(preset.get("key_url") or "")
        self.key_link_btn.setVisible(bool(url))
        self.key_link_btn.setProperty("url", url)
        self.key_edit.setPlaceholderText("Paste your API key" if preset.get("needs_key") else "Not required for this provider (leave empty)")
        if prov == "custom":
            self.base_url_edit.setPlaceholderText("https://your-server.example/v1")
        else:
            self.base_url_edit.setPlaceholderText(str(preset.get("base_url") or ""))

    def _sync_key_hint(self) -> None:
        key = self.cfg.api_key()
        prov = str(self.cfg.get("provider") or "gemini")
        preset = PROVIDERS.get(prov, PROVIDERS["custom"])
        if key:
            # Never echo any part of the key back on screen - not even its first/last characters.
            self.key_hint_label.setText("API key saved — encrypted with Windows DPAPI for your account only.")
        elif preset.get("needs_key"):
            self.key_hint_label.setText("No key saved yet. Paste one above — it is encrypted before it touches the disk.")
        else:
            self.key_hint_label.setText("No key needed for this provider. Add one only if your server asks for it.")

    def _sync_provider_chip(self) -> None:
        prov = str(self.cfg.get("provider") or "gemini")
        preset = PROVIDERS.get(prov, PROVIDERS["custom"])
        title = str(preset.get("label") or prov)
        # Elide the title to the chip's text column so long provider names never clip mid-word.
        cw = self.chip_title.width()
        max_w = (self.provider_chip.width() - 68) if self.provider_chip.width() > 20 and cw > 0 else 128
        self.chip_title.ensurePolished()
        self.chip_title.setText(self.chip_title.fontMetrics().elidedText(title, Qt.TextElideMode.ElideRight, max(60, max_w)))
        self.chip_title.setToolTip(title)
        key = self.cfg.api_key()
        native = bool(self.cfg.get("native_gemini"))
        if key:
            mode = "native Gemini" if native else "OpenAI-compatible"
            self.chip_sub.setText(f"Key saved · {mode}")
            self.chip_sub.setToolTip("An API key is saved (encrypted). Open Settings to replace it.")
            role = "green"
        elif prov in ("ollama", "lmstudio", "custom"):
            self.chip_sub.setText("No key — local / custom server")
            role = "accent"
        else:
            self.chip_sub.setText("Add an API key")
            role = "amber"
        dpr = float(self.devicePixelRatioF() or 1.0)
        bind_pixmap(self._chip_dot, "dot", role, 10, dpr)

    # ---- model combos ------------------------------------------------------------
    def _cached_models(self) -> list[str]:
        cache = self.cfg.get("models_cache") or []
        if isinstance(cache, dict):
            cache = cache.get("all") or []
        return [str(m) for m in cache]

    def _refresh_model_combos(self) -> None:
        c = self.cfg
        cached = self._cached_models()
        native = bool(c.get("native_gemini"))

        def pick(tokens: tuple[str, ...], include: bool = True) -> list[str]:
            return [m for m in cached if (any(t in m.lower() for t in tokens) == include)]

        agent_models = [m for m in cached if not any(t in m.lower() for t in _NON_CHAT_TOKENS)]
        live_models = pick(_LIVE_TOKENS, True)
        stt_models = pick(_STT_TOKENS, True)
        tts_models = pick(_TTS_TOKENS, True)
        if not native:
            # OpenAI-compatible lists are small; show everything that could plausibly work.
            stt_models = stt_models or [m for m in cached if "realtime" not in m.lower()]
            tts_models = tts_models or [m for m in cached if "realtime" not in m.lower()]

        specs = (
            (self.model_combo, "model", agent_models, "Auto — pick the best model"),
            (self.live_combo, "live_model", live_models, "Auto — best Gemini Live model"),
            (self.stt_combo, "stt_model", stt_models, "Auto — best transcription model"),
            (self.tts_combo, "tts_model", tts_models, "Auto — best speech model"),
        )
        with self._quiet():
            for combo, key, items, auto_label in specs:
                cur = str(c.get(key) or "auto").strip() or "auto"
                if cur != "auto" and cur not in items:
                    items = [cur] + list(items)
                rows: list[tuple[str, str]] = [(auto_label, "auto")]
                seen = {"auto"}
                for m in items:
                    if m in seen:
                        continue
                    seen.add(m)
                    rows.append((m, m))
                self._model_items[combo] = rows
                search = self._model_searches.get(combo)
                if search is not None:
                    search.blockSignals(True)
                    search.clear()
                    search.blockSignals(False)
                    # A search box only helps when the provider lists more than a handful of models.
                    search.setVisible(len(rows) - 1 > _MODEL_SEARCH_MIN)
                self._fill_model_combo(combo, cur, "")
                combo.setEnabled(True)
            self.live_combo.setEnabled(native)
        self._update_models_note()

    def _fill_model_combo(self, combo: Combo, cur: str | None = None, query: str | None = None) -> None:
        """Rebuild one model picker from its full list, filtered by the text in its search box.

        While a search is typed, the picker previews the best match (the saved choice is not
        changed until Enter or a click picks a model).
        """
        full = self._model_items.get(combo) or []
        search = self._model_searches.get(combo)
        if query is None:
            query = search.text().strip() if search is not None else ""
        if cur is None:
            key = self._model_keys.get(combo)
            cur = str(self.cfg.get(key) or "auto") if key else str(combo.currentData() or "auto")
        auto_row: tuple[str, str | None] = full[0] if full else ("Auto", "auto")
        ranked = _filter_models([(label, data) for label, data in full[1:]], query)
        rows: list[tuple[str, str | None]] = [auto_row]
        # The saved/current choice always stays visible, right under "Auto".
        for label, data in full[1:]:
            if data == cur:
                rows.append((label, data))
                break
        rows.extend((label, data) for label, data in ranked if data != cur)
        searching = bool(_model_search_words(query))
        if searching and not ranked:
            rows.append(("No models match the search — clear it to see all", None))
        target = ranked[0][1] if searching and ranked else cur
        with self._quiet():
            combo.clear()
            for row_label, row_data in rows:
                combo.addItem(row_label, row_data)
            idx = combo.findData(target)
            combo.setCurrentIndex(idx if idx >= 0 else 0)

    def _pick_first_model_match(self, combo: Combo) -> None:
        """Enter in the search box picks the top match and saves it."""
        search = self._model_searches.get(combo)
        q = search.text().strip() if search is not None else ""
        if not _model_search_words(q):
            return
        full = self._model_items.get(combo) or []
        matches = _filter_models([(label, data) for label, data in full[1:]], q)
        if not matches:
            return
        idx = combo.findData(matches[0][1])
        if idx >= 0:
            combo.setCurrentIndex(idx)      # may already be the previewed match
        key = self._model_keys.get(combo)
        if key:
            self._on_model_picked(key, combo)   # persist even if the preview was already showing it

    def _resolved_summary(self) -> dict[str, str]:
        c = self.cfg.as_dict()
        cached = self._cached_models()
        client = LLMClient(c)
        models = {"all": cached, "generate": cached, "live": [m for m in cached if any(t in m.lower() for t in _LIVE_TOKENS)]}
        return resolve_models(models, {**c, "native_gemini": client.native}, strict_agent=False)

    def _update_models_note(self) -> None:
        try:
            r = self._resolved_summary()
        except Exception as exc:  # pragma: no cover - defensive
            self.models_note.setText(f"Couldn't resolve models: {exc}")
            return
        cached = self._cached_models()
        parts = [f"Agent: {r['agent']}"]
        if self.cfg.get("native_gemini"):
            parts.append(f"Live: {r['live']}")
        parts += [f"STT: {r['stt']}", f"TTS: {r['tts']}"]
        tail = f"{len(cached)} models cached" if cached else "no model list fetched yet — auto picks well-known defaults"
        self.models_note.setText("Will use  ·  " + "  ·  ".join(parts) + f"   ({tail})")
        self._sync_provider_chip()

    # ---- behaviour hints ----------------------------------------------------------
    def _update_mouse_hint(self) -> None:
        v = self.mouse_slider.value() / 100.0
        if v < 0.12:
            t = "Instant — the cursor snaps straight to the target."
        elif v < 0.35:
            t = "Quick — fast eased glides with a light curve. Recommended."
        elif v < 0.62:
            t = "Smooth — visible curved glides that still feel prompt."
        elif v < 0.78:
            t = "Silky — slower curved glides that ease in and out."
        else:
            t = "Very silky — slow, deliberate, very human-like."
        self.mouse_hint.setText(t)

    def _update_type_hint(self) -> None:
        v = self.type_slider.value() / 100.0
        if v < 0.2:
            t = "Fast — almost instant, like a paste."
        elif v < 0.45:
            t = "Quick — light human rhythm. Recommended."
        elif v < 0.78:
            t = "Natural — human-like cadence with small pauses."
        else:
            t = "Slow — careful, one key at a time."
        self.type_hint.setText(t)

    # ---- settings handlers ---------------------------------------------------------
    def _schedule_voice_sync(self) -> None:
        if not self._loading:
            self._voice_timer.start()

    def _on_open_key_url(self) -> None:
        url = str(self.key_link_btn.property("url") or "")
        if url:
            QDesktopServices.openUrl(QUrl(url))

    def _stash_key(self, provider: str, key: str) -> None:
        keys = dict(self.cfg.get("saved_keys") or {})
        if key:
            keys[provider] = encrypt_secret(key)
        else:
            keys.pop(provider, None)
        self.cfg.set("saved_keys", keys, save=False)

    def _recall_key(self, provider: str) -> str:
        keys = self.cfg.get("saved_keys") or {}
        return decrypt_secret(str(keys.get(provider) or "")) if isinstance(keys, dict) else ""

    def _on_provider_changed(self, _idx: int) -> None:
        if self._loading:
            return
        prov = str(self.provider_combo.currentData() or "custom")
        old_provider = str(self.cfg.get("provider") or "gemini")
        old_base = str(self.cfg.get("base_url") or "")
        old_key = self.cfg.api_key()
        preset = PROVIDERS.get(prov, PROVIDERS["custom"])
        # Remember the key for the provider we are leaving; restore one if we already know it.
        self._stash_key(old_provider, old_key)
        new_base = str(preset.get("base_url") or "")
        new_key = self._recall_key(prov) if prov != old_provider else old_key
        base_changed = new_base != old_base or bool(preset.get("native")) != bool(self.cfg.get("native_gemini"))
        self.cfg.update({
            "provider": prov,
            "base_url": new_base,
            "api_key": new_key,
            "native_gemini": bool(preset.get("native")),
            "model": str(preset.get("agent_model") or "auto"),
            "live_model": "auto",
            "stt_model": "auto",
            "tts_model": "auto",
        }, save=True)
        if base_changed:
            self.cfg.set("models_cache", [])
        self._stash_key(prov, new_key)
        self.cfg.save()
        with self._quiet():
            self._sync_provider_ui()
            self.base_url_edit.setText(new_base)
            self.key_edit.setText(new_key)
            self.key_edit.setProperty("invalid", "false")
            repolish(self.key_edit)
            self.native_toggle.set_checked_silent(bool(preset.get("native")))
            self._set_conn_status("Not tested yet — press Test connection.", "idle")
        self._sync_key_hint()
        self._refresh_model_combos()
        self._refresh_voice_list()
        self._refresh_voice_descriptions()
        self._schedule_voice_sync()
        self._flash_saved()
        self._maybe_autofetch_models(force=True)

    def _on_base_url_edited(self) -> None:
        if self._loading:
            return
        url = self.base_url_edit.text().strip().rstrip("/")
        if url == str(self.cfg.get("base_url") or ""):
            self.base_url_edit.setProperty("invalid", "false")
            repolish(self.base_url_edit)
            return
        if not (url.startswith("http://") or url.startswith("https://")):
            self.base_url_edit.setProperty("invalid", "true")
            repolish(self.base_url_edit)
            self._set_conn_status("Base URL must start with http:// or https://", "error")
            return
        self.base_url_edit.setProperty("invalid", "false")
        repolish(self.base_url_edit)
        self.base_url_edit.setText(url)
        self.cfg.update({"base_url": url, "models_cache": [], "model": "auto" if self.cfg.get("provider") != "gemini" else self.cfg.get("model")}, save=True)
        self._sync_provider_ui()
        self._refresh_model_combos()
        self._schedule_voice_sync()
        self._flash_saved()
        self._maybe_autofetch_models(force=True)

    def _on_eye_toggled(self, shown: bool) -> None:
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Normal if shown else QLineEdit.EchoMode.Password)
        set_btn_icon(self.eye_btn, "eye-off" if shown else "eye", "accent" if shown else "dim", 19)

    def _on_key_edited(self) -> None:
        if self._loading:
            return
        key = self.key_edit.text().strip()
        old = self.cfg.api_key()
        self.key_edit.setProperty("invalid", "false")
        repolish(self.key_edit)
        if key == old:
            return
        self.cfg.set("api_key", key)
        self._stash_key(str(self.cfg.get("provider") or "gemini"), key)
        self.cfg.save()
        self._sync_key_hint()
        self._sync_provider_chip()
        self._refresh_voice_descriptions()
        self._schedule_voice_sync()
        self._flash_saved()
        if key:
            self._set_conn_status("Key saved. Press Test connection to verify it.", "idle")
            self._maybe_autofetch_models()
        else:
            self._set_conn_status("Key removed.", "idle")

    def _on_native_toggled(self, checked: bool) -> None:
        if self._loading:
            return
        self.cfg.update({"native_gemini": bool(checked), "models_cache": []}, save=True)
        self._refresh_model_combos()
        self._refresh_voice_list()
        self._refresh_voice_descriptions()
        self._schedule_voice_sync()
        self._flash_saved()
        self._maybe_autofetch_models(force=True)

    def _on_model_picked(self, key: str, combo: Combo) -> None:
        if self._loading:
            return
        data = combo.currentData()
        if data is None:
            # Placeholder row ("no models match"): put the real selection back.
            with self._quiet():
                combo.setCurrentIndex(max(0, combo.findData(str(self.cfg.get(key) or "auto"))))
            return
        val = str(data or "auto")
        if val == str(self.cfg.get(key) or "auto"):
            return
        self.cfg.set(key, val)
        self._update_models_note()
        self._refresh_voice_descriptions()
        self._schedule_voice_sync()
        self._flash_saved()

    def _on_mouse_slider(self, value: int) -> None:
        self._update_mouse_hint()
        if self._loading:
            return
        self.cfg.set("mouse_speed", round(value / 100.0, 3))
        self.actuator.mouse_speed = float(self.cfg.get("mouse_speed"))
        self._flash_saved()

    def _on_type_slider(self, value: int) -> None:
        self._update_type_hint()
        if self._loading:
            return
        self.cfg.set("type_speed", round(value / 100.0, 3))
        self._flash_saved()

    def _on_steps_changed(self, value: int) -> None:
        if self._loading:
            return
        self.cfg.set("max_steps", int(value))
        self._flash_saved()

    def _on_pause_toggled(self, checked: bool) -> None:
        self.pause_toggle.set_checked_silent(bool(checked))
        self.pause_toggle_voice.set_checked_silent(bool(checked))
        if self._loading:
            return
        self.cfg.set("pause_on_mouse", bool(checked))
        self.actuator.pause_on_mouse = bool(checked)
        self._flash_saved()

    def _on_overlay_toggled(self, checked: bool) -> None:
        if self._loading:
            return
        self.cfg.set("show_overlay", bool(checked))
        if not checked and not self._task_active.is_set():
            try:
                self.overlay.deactivate()
            except Exception:
                pass
        self._flash_saved()

    def _on_ripple_toggled(self, checked: bool) -> None:
        if self._loading:
            return
        self.cfg.set("show_ripple", bool(checked))
        try:
            self.overlay.show_ripples = bool(checked)
            if not checked:
                self.overlay.clear_ripples()
        except Exception:
            pass
        self._flash_saved()

    def _on_thoughts_toggled(self, checked: bool) -> None:
        if self._loading:
            return
        self.cfg.set("show_thoughts", bool(checked))
        self._flash_saved()

    def _on_speak_toggled(self, checked: bool) -> None:
        if self._loading:
            return
        self.cfg.set("speak_replies", bool(checked))
        self._flash_saved()

    def _set_conn_status(self, text: str, kind: str = "idle", icon: str | None = None) -> None:
        icons = {"idle": ("dot", "faint"), "ok": ("check", "green"), "success": ("check", "green"),
                 "error": ("alert", "red"), "warn": ("alert", "amber"), "working": ("spark", "accent")}
        name, role = icons.get(kind, icons["idle"])
        if icon:
            name = icon
        bind_pixmap(self.conn_icon, name, role, 16 if name != "dot" else 12)
        self.conn_status.setText(text)
        self.conn_status.setProperty("kind", {"idle": "", "success": "ok"}.get(kind, kind))
        repolish(self.conn_status)

    # ---- network: fetch models / test connection -----------------------------------
    def _needs_provider_key(self) -> bool:
        preset = PROVIDERS.get(str(self.cfg.get("provider") or "custom"), PROVIDERS["custom"])
        base = str(self.cfg.get("base_url") or "")
        local = "localhost" in base or "127.0.0.1" in base
        return bool(preset.get("needs_key")) and not local

    def _maybe_autofetch_models(self, force: bool = False) -> None:
        if self._closing or self._fetching or self._testing or self._task_active.is_set():
            return
        c = self.cfg
        if not force and self._cached_models():
            return
        if self._needs_provider_key() and not c.api_key():
            return
        if not str(c.get("base_url") or "").strip():
            return
        if force and not c.api_key() and c.get("provider") not in ("ollama", "lmstudio"):
            return
        self._fetch_models(auto=True)

    def _fetch_models(self, auto: bool = False) -> None:
        if self._fetching or self._testing:
            return
        cfgd = self.cfg.as_dict()
        client = LLMClient(cfgd)
        if not client.base_url:
            if not auto:
                self._set_conn_status("Enter an API base URL first.", "error")
            return
        self._fetching = True
        if not auto:
            self.fetch_btn.setEnabled(False)
            self.fetch_btn.setText("Fetching…")
        self._set_conn_status("Fetching the model list…", "working")

        def work() -> None:
            try:
                models = client.list_models()
                if not (models.get("all") or []):
                    raise LLMError("The provider returned an empty model list.")
                self.bridge.event.emit("models.fetched", {"ok": True, "auto": auto, "models": models, "base_url": client.base_url, "native": client.native})
            except LLMError as exc:
                self.bridge.event.emit("models.fetched", {"ok": False, "auto": auto, "error": exc.message, "base_url": client.base_url, "native": client.native})
            except Exception as exc:  # noqa: BLE001
                self.bridge.event.emit("models.fetched", {"ok": False, "auto": auto, "error": f"Unexpected error: {exc}", "base_url": client.base_url, "native": client.native})

        threading.Thread(target=work, name="fetch-models", daemon=True).start()

    def _on_models_fetched(self, d: dict[str, Any]) -> None:
        self._fetching = False
        self.fetch_btn.setEnabled(True)
        self.fetch_btn.setText("Fetch models")
        cur_base = str(self.cfg.get("base_url") or "").rstrip("/")
        stale = str(d.get("base_url") or "").rstrip("/") != cur_base or bool(d.get("native")) != bool(self.cfg.get("native_gemini"))
        if d.get("ok"):
            if stale:
                return
            models = d.get("models") or {}
            all_ids = list(models.get("all") or [])
            self.cfg.set("models_cache", all_ids)
            self._refresh_model_combos()
            self._refresh_voice_descriptions()
            self._schedule_voice_sync()
            self._set_conn_status(f"Model list updated — {len(all_ids)} models available.", "ok")
        else:
            if not d.get("auto"):
                self._set_conn_status(f"Couldn't fetch models: {d.get('error')}", "error")
            elif self._cached_models():
                pass
            else:
                self._set_conn_status(f"Couldn't fetch models: {d.get('error')}", "error")

    def _test_connection(self) -> None:
        if self._testing or self._fetching:
            return
        cfgd = self.cfg.as_dict()
        client = LLMClient(cfgd)
        try:
            client.validate()
        except LLMError as exc:
            self._set_conn_status(exc.message, "error")
            return
        if not client.base_url:
            self._set_conn_status("Enter an API base URL first.", "error")
            return
        self._testing = True
        self.test_btn.setEnabled(False)
        self.test_btn.setText("Testing…")
        self._set_conn_status("Contacting the provider…", "working")

        def work() -> None:
            try:
                report = client.test_connection(want_models=True)
                self.bridge.event.emit("models.tested", {"ok": True, "report": report, "base_url": client.base_url, "native": client.native})
            except LLMError as exc:
                self.bridge.event.emit("models.tested", {"ok": False, "error": exc.message, "base_url": client.base_url, "native": client.native})
            except Exception as exc:  # noqa: BLE001
                self.bridge.event.emit("models.tested", {"ok": False, "error": f"Unexpected error: {exc}", "base_url": client.base_url, "native": client.native})

        threading.Thread(target=work, name="test-connection", daemon=True).start()

    def _on_models_tested(self, d: dict[str, Any]) -> None:
        self._testing = False
        self.test_btn.setEnabled(True)
        self.test_btn.setText("Test connection")
        cur_base = str(self.cfg.get("base_url") or "").rstrip("/")
        stale = str(d.get("base_url") or "").rstrip("/") != cur_base or bool(d.get("native")) != bool(self.cfg.get("native_gemini"))
        if stale:
            return
        if not d.get("ok"):
            self._set_conn_status(str(d.get("error") or "Connection failed."), "error")
            return
        report = d["report"]
        models = report.get("models") or {}
        resolved = report.get("resolved") or {}
        all_ids = list(models.get("all") or [])
        if all_ids:
            self.cfg.set("models_cache", all_ids)
        if resolved.get("agent"):
            self.cfg.set("model", resolved["agent"])
        self._refresh_model_combos()
        self._refresh_voice_descriptions()
        self._schedule_voice_sync()
        self._flash_saved()
        latency = float(report.get("latency") or 0.0)
        label_txt = "Gemini" if report.get("kind") == "Gemini" else "Provider"
        n = len(all_ids)
        self._set_conn_status(
            f"Connected — {label_txt} replied “{report.get('reply') or 'ok'}” in {_fmt_latency(latency)} · {n} models · agent model: {resolved.get('agent', '')}",
            "ok",
        )
        self._feed_info(f"Connected to {self.chip_title.text()} — agent model {resolved.get('agent', '')} ({_fmt_latency(latency)}).", "success")

    # ========================================================================
    # Voice: UI glue
    # ========================================================================
    def _voice_native(self) -> bool:
        return bool(self.cfg.get("native_gemini"))

    def _voice_name(self) -> str:
        if self._voice_native():
            v = str(self.cfg.get("gemini_voice") or "Kore")
            return "Kore" if v.lower() == "auto" else v
        v = str(self.cfg.get("tts_voice") or "alloy")
        return "alloy" if v.lower() == "auto" else v

    def _refresh_voice_list(self) -> None:
        native = self._voice_native()
        voices = GEMINI_VOICES if native else OPENAI_VOICES
        current = self._voice_name()
        if not any(n == current for n, _ in voices):
            current = voices[0][0]
        with self._quiet():
            self.voice_list.clear()
            for name, desc in voices:
                item = QListWidgetItem()
                item.setData(Qt.ItemDataRole.UserRole, name)
                w = QWidget()
                w.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
                wv = vbox(w, (12, 5, 10, 5), 0)
                nl = QLabel(name)
                nl.setObjectName("voiceName")
                nl.setStyleSheet("background: transparent;")
                dl = QLabel(desc)
                dl.setObjectName("voiceDesc")
                dl.setStyleSheet("background: transparent;")
                wv.addWidget(nl)
                wv.addWidget(dl)
                item.setSizeHint(QSize(10, 46))
                self.voice_list.addItem(item)
                self.voice_list.setItemWidget(item, w)
            for i in range(self.voice_list.count()):
                if self.voice_list.item(i).data(Qt.ItemDataRole.UserRole) == current:
                    self.voice_list.setCurrentRow(i)
                    self.voice_list.scrollToItem(self.voice_list.item(i), QAbstractItemView.ScrollHint.PositionAtCenter)
                    break
        if native:
            self.voices_note.setText("Gemini voices are used by Gemini Live and by native Gemini speech.")
        else:
            self.voices_note.setText("Used when the Silent fallback speaks through your provider. Local voice uses your Windows speech voices instead (nothing is sent to the provider).")

    def _on_voice_picked(self, row: int) -> None:
        if self._loading or row < 0:
            return
        item = self.voice_list.item(row)
        if item is None:
            return
        name = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if not name:
            return
        key = "gemini_voice" if self._voice_native() else "tts_voice"
        if str(self.cfg.get(key) or "") != name:
            self.cfg.set(key, name)
            self._refresh_voice_descriptions()
            self._sync_voice_ui()
            self._schedule_voice_sync()

    def _refresh_voice_descriptions(self) -> None:
        try:
            cfgd = self.cfg.as_dict()
            mode, text = self.voice.describe(cfgd)
            # While running, describe the engine that is actually active (e.g. after an automatic
            # fallback from Gemini Live to the silent engine), not just the stored preference.
            active = self._voice_mode if self._voice_online else ""
            if active in ("live", "silent", "local") and mode != active:
                mode, text = self.voice.describe({**cfgd, "voice_mode": active})
        except Exception as exc:  # pragma: no cover - defensive
            mode, text = "off", f"Voice unavailable: {exc}"
        self.engine_desc.setText(text)
        self.voice_summary.setText(text)
        # Engine combo mirrors the stored preference.
        pref = str(self.cfg.get("voice_mode") or "auto")
        idx = self.engine_combo.findData(pref)
        with self._quiet():
            self.engine_combo.setCurrentIndex(max(0, idx))
        # Control-page voice pill
        if self._voice_online:
            if self._voice_state == "speaking":
                self.control_voice_pill.set_state("voice", "Speaking")
            elif self._voice_state in ("connecting", "reconnecting"):
                self.control_voice_pill.set_state("warn", "Connecting")
            elif self._voice_state in ("thinking", "transcribing"):
                self.control_voice_pill.set_state("voice", "Thinking")
            else:
                self.control_voice_pill.set_state("voice", "Listening" if self._voice_mode in ("silent", "local") else "Live")
        elif mode == "off":
            self.control_voice_pill.set_state("idle", "Off")
        else:
            self.control_voice_pill.set_state("ok", "Ready")
        mic_pref = self.voice.preferred_mode_for(self.cfg.as_dict()) in ("silent", "local")
        self.listen_btn.setEnabled(bool(mic_pref and self._voice_online))

    def _sync_voice_ui(self) -> None:
        st = self._voice_state if self._voice_online else "off"
        mode = self._voice_mode if self._voice_online else "off"
        orb_state = st if st in ("listening", "listening_once", "transcribing", "thinking", "speaking",
                                 "connecting", "reconnecting") else "off"
        self.orb.set_state(orb_state)
        voice_name = self._voice_name()
        live_model = ""
        try:
            live_model = self.voice.live_model() or ""
        except Exception:
            live_model = ""
        title = "Voice is off"
        sub = "Press Start voice to talk with DeskPilot."
        try:
            pref_mode, pref_text = self.voice.describe(self.cfg.as_dict())
        except Exception:
            pref_mode, pref_text = "off", ""
        if not self._voice_online:
            if pref_mode == "off":
                sub = pref_text or "Voice is off."
            else:
                sub = f"{pref_text}. Press Start voice to begin."
        elif st == "listening":
            if mode == "live":
                title = "Listening — live"
                sub = f"Gemini Live{f' · {live_model}' if live_model else ''} · voice {voice_name}. Speak naturally, or type below."
            elif mode == "local":
                title = "Listening"
                sub = "Local voice · on-device speech. Speak whenever you like, or press Listen once to push-to-talk."
            else:
                title = "Listening"
                sub = f"Silent fallback · {voice_name}. Speak whenever you like, or press Listen once to push-to-talk."
        elif st == "listening_once":
            title = "Listening…"
            sub = "Push-to-talk is armed — say your request now."
        elif st == "transcribing":
            title = "Transcribing…"
            sub = "Turning your speech into text."
        elif st == "thinking":
            title = "Thinking…"
            sub = "Working out the best answer."
        elif st == "speaking":
            title = "Speaking…"
            sub = "Press Stop voice to silence it, or interrupt in Live mode."
        elif st == "connecting":
            title = "Connecting to Gemini Live…"
            sub = f"Negotiating {live_model or voice_name}. This takes a moment."
        elif st == "reconnecting":
            title = "Reconnecting…"
            sub = "Gemini Live dropped the session — resuming it now."
        if self._task_active.is_set() and self._voice_online:
            sub = sub + "  A computer task is running in the background."
        self.orb_state.setText(title)
        self.orb_sub.setText(sub)
        if self._voice_online:
            _set_btn(self.voice_toggle_btn, "Stop voice", "danger", "stop")
            self.quick_mic_btn.setProperty("listening", "true")
        else:
            _set_btn(self.voice_toggle_btn, "Start voice", "primary", "mic")
            self.quick_mic_btn.setProperty("listening", "false")
        repolish(self.quick_mic_btn)
        # While voice is on the mic button is filled with the accent, so its icon flips to ink.
        set_btn_icon(self.quick_mic_btn, "mic", "ink" if self._voice_online else "dim", 20)
        self._refresh_voice_descriptions()
        self._update_pill()

    def _sig(self, cfgd: dict[str, Any]) -> tuple:
        return (
            self.voice.preferred_mode_for(cfgd), str(cfgd.get("provider") or ""), str(cfgd.get("base_url") or "").rstrip("/"),
            str(cfgd.get("api_key") or ""), bool(cfgd.get("native_gemini")), str(cfgd.get("gemini_voice") or ""),
            str(cfgd.get("live_model") or ""),
        )

    def _apply_voice_config(self) -> None:
        """Settings changed: push them into the voice engine, restarting it only when needed."""
        if self._closing:
            return
        cfgd = self.cfg.as_dict()
        try:
            self.voice.configure_silent(cfgd)
        except Exception:
            pass
        pref = self.voice.preferred_mode_for(cfgd)
        if self._voice_online:
            if pref == "off":
                self._stop_voice()
            elif self._sig(cfgd) != self._voice_signature:
                self._start_voice()
        self._refresh_voice_descriptions()
        self._sync_voice_ui()

    def _autostart_voice(self) -> None:
        if self._closing or self._voice_online:
            return
        cfgd = self.cfg.as_dict()
        if self.voice.preferred_mode_for(cfgd) == "off":
            return
        self._start_voice()

    def _start_voice(self) -> None:
        cfgd = self.cfg.as_dict()
        self._pending_send = ""
        mode = self.voice.preferred_mode_for(cfgd)
        if mode == "off":
            self._voice_line("Voice is off — add an API key in Settings to turn it on.", "warn")
            self._voice_online = False
            self._voice_state = "off"
            self._sync_voice_ui()
            return
        self._voice_signature = self._sig(cfgd)
        self._voice_online = True
        self._voice_mode = mode
        if mode == "live":
            self._voice_state = "connecting"
        self._sync_voice_ui()          # optimistic state until the engine reports back
        try:
            self.voice.start(cfgd)
        except Exception as exc:  # noqa: BLE001
            self._voice_online = False
            self._voice_state = "off"
            self._voice_line(f"Couldn't start voice: {exc}", "error")
        self._sync_voice_ui()

    def _stop_voice(self) -> None:
        self._live_bubble = None
        self._user_live_bubble = None
        self._pending_send = ""
        try:
            self.voice.stop()
        except Exception:
            pass
        self._voice_online = False
        self._voice_state = "off"
        self._voice_mode = "off"
        self._sync_voice_ui()

    def _on_voice_toggle(self) -> None:
        if self._voice_online:
            self._stop_voice()
        else:
            self._start_voice()

    def _on_listen_once(self) -> None:
        if not self._voice_online:
            self._start_voice()
            QTimer.singleShot(450, self.voice.listen_once)
            return
        self.voice.listen_once()

    def _on_quick_mic(self) -> None:
        self.show_page("voice")
        if not self._voice_online:
            self._start_voice()
            QTimer.singleShot(1100, self._listen_once_if_silent)
        else:
            self._listen_once_if_silent()

    def _listen_once_if_silent(self) -> None:
        if self._voice_online and self._voice_mode in ("silent", "local"):
            self.voice.listen_once()

    def _on_engine_changed(self, _idx: int) -> None:
        if self._loading:
            return
        val = str(self.engine_combo.currentData() or "auto")
        if val == str(self.cfg.get("voice_mode") or "auto"):
            return
        self.cfg.set("voice_mode", val)
        self._flash_saved()
        self._refresh_voice_descriptions()
        if val == "off":
            if self._voice_online:
                self._stop_voice()
            else:
                self._sync_voice_ui()
            return
        self._apply_voice_config()

    def _on_voice_send(self) -> None:
        text = self.voice_input.toPlainText().strip()
        if not text:
            return
        if not self._voice_online:
            pref = self.voice.preferred_mode_for(self.cfg.as_dict())
            if pref == "off":
                self._voice_line("Voice is off — add an API key in Settings, or type tasks on the Control page.", "warn")
                return
            self._start_voice()
            self.voice_input.setPlainText("")
            QTimer.singleShot(900, lambda t=text: self._voice_send_later(t))
            return
        if self.voice.send_text(text):
            self.voice_input.setPlainText("")
            self._pending_send = ""
        elif self._voice_mode == "live" and self._voice_state in ("connecting", "reconnecting"):
            # Live is still negotiating: hold the message and send it the moment it is ready.
            self._pending_send = text
            self._voice_line("Gemini Live is still connecting — your message will be sent as soon as it's ready.", "info")
        else:
            self._voice_line("Still connecting — try sending again in a second.", "info")

    def _flush_pending_send(self) -> None:
        """Send the message typed while Live was connecting, once the session is ready."""
        text, self._pending_send = self._pending_send, ""
        if not text or not self._voice_online or self._voice_mode != "live" or not self.voice.live_ready():
            return
        if self.voice_input.toPlainText().strip() == text:
            self.voice_input.setPlainText("")
        if not self.voice.send_text(text):
            self.voice_input.setPlainText(text)
            self._voice_line("Gemini Live dropped the session — press Send to try again.", "warn")

    def _voice_send_later(self, text: str) -> None:
        if not self._voice_online:
            self._voice_line("Voice didn't start — add or check your API key in Settings.", "warn")
            return
        if not self.voice.send_text(text):
            self._voice_line("Still connecting — press Send again in a second.", "info")

    # ========================================================================
    # Voice: events from the engine
    # ========================================================================
    def _on_voice_event(self, name: str, d: dict[str, Any]) -> None:
        if name == "state":
            st = str(d.get("state") or "off")
            mode = str(d.get("mode") or self.voice.mode or self._voice_mode or "off")
            if st == "off":
                self._voice_online = False
                self._voice_state = "off"
                self._voice_mode = "off"
                self._live_bubble = None
                self._user_live_bubble = None
                self._pending_send = ""
                if str(d.get("reason") or "") == "connect_failed":
                    self._voice_line(
                        "Couldn't reach Gemini Live. Use the Local voice or Silent fallback engine, or check your key and connection in Settings.",
                        "warn",
                    )
            else:
                self._voice_online = True
                self._voice_state = st
                modes = ("live", "silent", "local")
                self._voice_mode = mode if mode in modes else (self._voice_mode if self._voice_mode in modes else "silent")
                if self._voice_mode != "live":
                    self._pending_send = ""
            self._sync_voice_ui()
            if st in ("listening", "waiting") and self._pending_send:
                self._flush_pending_send()
        elif name == "user_text":
            text = str(d.get("text") or "")
            if d.get("final"):
                source = str(d.get("source") or "voice")
                meta = "You · typed" if source == "typed" else "You · voice"
                if self._user_live_bubble is not None and source != "typed":
                    # Reuse the bubble that was already streaming while you spoke.
                    self._user_live_bubble.set_text(text)
                    self._user_live_bubble.set_meta(meta)
                else:
                    self._voice_add(BubbleRow(text, "user", meta))
                self._user_live_bubble = None
            elif text:
                # Stream your spoken words as they are transcribed, so your bubble shows up
                # before the assistant's reply instead of jumping in after/among replies.
                if self._user_live_bubble is None:
                    self._user_live_bubble = BubbleRow(text, "user", "You · voice")
                    self._voice_add(self._user_live_bubble)
                else:
                    self._user_live_bubble.set_text(text)
        elif name == "assistant_delta":
            text = str(d.get("text") or "").strip()
            if text:
                if self._live_bubble is None:
                    self._live_bubble = BubbleRow(text, "assistant", "DeskPilot · live")
                    self._voice_add(self._live_bubble)
                else:
                    self._live_bubble.set_text(text)
        elif name == "assistant_text":
            text = str(d.get("text") or "").strip()
            meta = "DeskPilot · live" if self._voice_mode == "live" else "DeskPilot"
            if d.get("ack"):
                meta = f"DeskPilot · {self._voice_mode}" if self._voice_mode in ("live", "silent", "local") else "DeskPilot"
            if self._live_bubble is not None:
                if text:
                    self._live_bubble.set_text(text)
                    self._live_bubble.set_meta(meta + (" · interrupted" if d.get("interrupted") else ""))
                else:
                    self.voice_feed.remove(self._live_bubble)
                self._live_bubble = None
            elif text:
                self._voice_add(BubbleRow(text, "assistant", meta))
        elif name == "tool":
            tname = str(d.get("name") or "")
            task = str(d.get("task") or "")
            result = d.get("result") if isinstance(d.get("result"), dict) else {}
            if tname == "run_computer_task":
                if result.get("status") == "started":
                    self._voice_line(f"Voice started a computer task: “{task}”", "info")
                else:
                    self._voice_line(str(result.get("message") or "Couldn't start the task."), "warn")
            elif tname == "stop_computer_task":
                self._voice_line("Stopping the computer task.", "info")
        elif name == "info":
            self._voice_line(str(d.get("message") or ""), "info")
        elif name == "error":
            msg = str(d.get("message") or "")
            self._voice_line(msg, "error")
            if msg.startswith("Microphone unavailable"):
                # Mic is missing: the engine stays available for type-to-talk, but it isn't listening.
                self._voice_online = False
                self._voice_state = "off"
                self._sync_voice_ui()
        elif name == "fatal":
            self._voice_line(str(d.get("message") or "Voice stopped."), "error")
        elif name == "interrupted":
            self._voice_line("Interrupted — go ahead.", "info")
        elif name == "turn_complete":
            if self._live_bubble is not None:
                self._live_bubble.set_meta("DeskPilot · live")
                self._live_bubble = None
            if self._user_live_bubble is not None:
                # The turn ended without a final voice message (echo / dropped turn): remove
                # the provisional "You · voice" bubble.
                self.voice_feed.remove(self._user_live_bubble)
                self._user_live_bubble = None
        elif name == "task":
            task = str(d.get("task") or "").strip()
            if task:
                src = "live" if self.voice.mode == "live" else "voice"
                self.start_task(task, source=src)
        elif name == "level":
            try:
                db = float(d.get("db", -60.0))
            except (TypeError, ValueError):
                db = -60.0
            self.orb.set_level(db)
            self.level_meter.set_level(db)

    def _voice_add(self, w: QWidget) -> None:
        self._voice_has_messages = True
        self.voice_stack.setCurrentIndex(1)
        self.voice_feed.add(w)
        fade_in(w)

    def _voice_line(self, text: str, kind: str = "info") -> None:
        if not text:
            return
        self._voice_add(InfoLine(text, kind))

    def _on_speaking(self, on: bool) -> None:
        self._speaking = on

    # ========================================================================
    # Control page: tasks + feed
    # ========================================================================
    def _use_example(self, text: str) -> None:
        self.composer.setPlainText(text)
        self.composer.setFocus()
        cursor = self.composer.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        self.composer.setTextCursor(cursor)

    def _agent_emit(self, event: str, data: dict[str, Any]) -> None:
        self.bridge.event.emit(f"agent.{event}", dict(data or {}))

    def _on_actuator_action(self, kind: str, detail: dict[str, Any]) -> None:
        if kind == "click" and detail.get("x") is not None:
            self.bridge.event.emit("ripple", {"kind": "click", "x": detail.get("x"), "y": detail.get("y")})
        elif kind == "drag" and detail.get("x") is not None:
            self.bridge.event.emit("ripple", {"kind": "drag", "x": detail.get("x"), "y": detail.get("y")})

    def _on_ripple(self, d: dict[str, Any]) -> None:
        if not self._task_active.is_set():
            return
        if not self.cfg.get("show_overlay", True) or not self.cfg.get("show_ripple", True):
            return
        x, y = d.get("x"), d.get("y")
        if x is None or y is None:
            return
        try:
            self.overlay.ripple(float(x), float(y), str(d.get("kind") or "click"))
        except Exception:
            pass

    def _on_run_clicked(self) -> None:
        if self._task_active.is_set():
            self.stop_task()
            return
        text = self.composer.toPlainText().strip()
        if not text:
            self.composer.setFocus()
            return
        if self.start_task(text, source="typed"):
            self.composer.setPlainText("")

    def _ensure_feed(self) -> None:
        if not self._feed_has_items:
            self._feed_has_items = True
            self.feed_stack.setCurrentIndex(1)

    def _feed_add(self, w: QWidget, animate: bool = True) -> QWidget:
        self._ensure_feed()
        self.feed.add(w)
        if animate:
            fade_in(w)
        return w

    def _feed_info(self, text: str, kind: str = "info") -> None:
        self._feed_add(InfoLine(text, kind))

    def _feed_clear(self) -> None:
        self.feed.clear()
        self._feed_has_items = False
        self._step_cards.clear()
        self._current_step_card = None
        self.feed_stack.setCurrentIndex(0)
        self._reset_preview()

    def _reset_preview(self) -> None:
        self.preview.clear_image()
        self.preview_caption.setText("Idle")
        self.preview_sub.setText("The screenshot the agent is looking at appears here while it works.")
        self._last_step = 0

    def _provider_ready(self, cfgd: dict[str, Any]) -> tuple[LLMClient | None, str]:
        """Return (client, error_message)."""
        client = LLMClient(cfgd)
        try:
            client.validate()
        except LLMError as exc:
            return None, exc.message
        if not client.base_url:
            return None, "No API base URL set. Open Settings and pick a provider."
        prov = str(cfgd.get("provider") or "")
        preset = PROVIDERS.get(prov, PROVIDERS["custom"])
        base = client.base_url
        local = "localhost" in base or "127.0.0.1" in base
        if preset.get("needs_key") and not client.api_key and not local:
            return None, f"{preset.get('label') or prov} needs an API key. Add it in Settings, then press Test connection."
        cached = self._cached_models()
        model = str(cfgd.get("model") or "auto")
        if not client.native and not cached and (model in ("", "auto") or model.startswith("gemini-")):
            return None, "No model selected for this provider yet. Press Fetch models in Settings, then pick a model."
        return client, ""

    def _set_run_button(self, running: bool) -> None:
        if running:
            _set_btn(self.run_btn, "Stop", "danger", "stop")
            self.run_btn.setToolTip("Stop the task (or press Ctrl+Alt+Q)")
        else:
            _set_btn(self.run_btn, "Run", "primary", "play")
            self.run_btn.setToolTip("Start the task (Enter)")

    def start_task(self, task: str, source: str = "typed") -> bool:
        task = (task or "").strip()
        if not task:
            return False
        if self._task_active.is_set():
            self._feed_info("A task is already running — stop it first or wait for it to finish.", "warn")
            return False
        cfgd = self.cfg.as_dict()
        client, err = self._provider_ready(cfgd)
        if client is None:
            self._feed_info(err, "error")
            self.show_page("settings")
            self._set_conn_status(err, "error")
            return False
        resolved = self._resolved_summary()
        client.model = resolved.get("agent") or client.model
        if not client.model:
            self._feed_info("No agent model available. Press Fetch models in Settings.", "error")
            self.show_page("settings")
            return False

        self._task_active.set()
        self._task_source = source
        self._task_text = task
        self._pending_speak = ""
        self._current_step_card = None
        self._step_cards.clear()
        self._agent_status = "working"
        self._agent_status_text = "Starting…"
        self._last_step = 0
        self._dead_worker_ticks = 0
        self._worker = None
        try:
            self._set_run_button(True)

            label_txt = "You" if source == "typed" else ("You · voice" if source == "live" or self._voice_mode == "local" else "You · voice (silent)")
            self._feed_add(BubbleRow(task, "user", label_txt))
            self._feed_info(f"{'Computer task' if source == 'typed' else 'Voice task'} started · model {client.model} · up to {int(cfgd.get('max_steps', 25) or 25)} steps", "info")
            self.preview_caption.setText("Starting…")
            self.preview_sub.setText("Capturing the desktop for the first look…")
            if self.cfg.get("show_overlay", True):
                try:
                    self.overlay.activate()
                except Exception:
                    pass
            self._update_pill()

            settings = {
                "max_steps": int(cfgd.get("max_steps", 25) or 25),
                "screenshot_max_width": int(cfgd.get("screenshot_max_width", 1400) or 1400),
                "show_thoughts": True,
                "speak": bool(cfgd.get("speak_replies", False)),
                "pause_on_mouse": bool(cfgd.get("pause_on_mouse", True)),
                "mouse_speed": float(cfgd.get("mouse_speed", 0.2)),
                "type_speed": float(cfgd.get("type_speed", 0.25)),
            }
            self._worker = threading.Thread(target=self._run_worker, args=(task, source, client, settings), name="agent-worker", daemon=True)
            self._worker.start()
        except Exception as exc:  # noqa: BLE001 - a failed start must never leave the busy flag set
            log_error(f"start_task failed (task={task!r} source={source!r}):\n{traceback.format_exc()}")
            self._abort_task_start(f"Couldn't start the task: {exc}")
            return False
        return True

    def _abort_task_start(self, message: str) -> None:
        """Undo a partially started task so the app is immediately usable again."""
        self._task_active.clear()
        self._agent_status = "idle"
        self._agent_status_text = ""
        self._worker = None
        self._dead_worker_ticks = 0
        try:
            self._set_run_button(False)
        except Exception:
            pass
        try:
            self.overlay.deactivate()
        except Exception:
            pass
        try:
            self._feed_info(message, "error")
        except Exception:
            pass
        try:
            self._update_pill()
        except Exception:
            pass

    def _check_task_worker(self) -> None:
        """Safety net: clear the busy flag if a task's worker thread is gone but never reported back."""
        if self._closing or not self._task_active.is_set():
            self._dead_worker_ticks = 0
            return
        worker = self._worker
        if worker is not None and worker.is_alive():
            self._dead_worker_ticks = 0
            return
        self._dead_worker_ticks += 1
        if self._dead_worker_ticks < 2:
            return
        self._dead_worker_ticks = 0
        log_error(
            "Task worker ended without reporting back; clearing the busy flag. "
            f"task={self._task_text!r} source={self._task_source!r} steps={self._last_step}"
        )
        error_msg = "The task stopped unexpectedly before it could report back. Nothing is being controlled — please try again."
        try:
            self._feed_info(error_msg, "error")
        except Exception:
            pass
        self._on_agent_finished({
            "ok": False,
            "stopped": False,
            "message": "",
            "error": error_msg,
            "steps": self._last_step,
            "source": self._task_source,
            "task": self._task_text,
        })

    def _run_worker(self, task: str, source: str, client: LLMClient, settings: dict[str, Any]) -> None:
        payload: dict[str, Any] = {"ok": False, "message": "", "stopped": False, "takeover": False, "steps": 0, "error": "", "source": source, "task": task}
        try:
            runner = AgentRunner(client, self.actuator, self._agent_emit, settings)
            result = runner.run(task)
            payload.update({"ok": bool(result.ok), "message": str(result.message or ""), "stopped": bool(result.stopped),
                            "takeover": bool(result.takeover), "steps": int(result.steps or 0), "error": str(result.error or "")})
        except Exception as exc:  # noqa: BLE001 - always release the UI
            payload["error"] = f"Unexpected error: {exc}"
            traceback.print_exc()
        try:
            self.bridge.event.emit("agent.finished", payload)
        except Exception:
            pass

    def stop_task(self) -> None:
        was_running = self._task_active.is_set()
        self.actuator.request_stop()
        try:
            self.overlay.deactivate()
        except Exception:
            pass
        if not was_running:
            self._feed_info("Nothing is running right now.", "info")

    def _step_card(self, step: int, max_steps: int | None = None) -> StepCard:
        card = self._step_cards.get(step)
        if card is None:
            card = StepCard(step, max_steps)
            self._step_cards[step] = card
            self._feed_add(card)
        return card

    def _on_agent_event(self, name: str, d: dict[str, Any]) -> None:
        if not self._task_active.is_set():
            return
        if name == "status":
            state = str(d.get("state") or "thinking")
            text = str(d.get("text") or "")
            if state != "idle":
                self._agent_status = state
                self._agent_status_text = text or "Working…"
                self._update_pill()
        elif name == "step":
            step = int(d.get("step") or 1)
            max_steps = d.get("max_steps")
            self._last_step = step
            if self._current_step_card is not None:
                self._current_step_card.set_active(False)
            card = self._step_card(step, int(max_steps) if max_steps else None)
            card.set_active(True)
            self._current_step_card = card
            self.preview_caption.setText(f"Step {step}" + (f" of {max_steps}" if max_steps else ""))
        elif name == "thought":
            text = str(d.get("text") or "").strip()
            if text and self.cfg.get("show_thoughts", True):
                card = self._current_step_card or self._step_card(self._last_step or 1)
                card.set_thought(text)
        elif name == "action":
            step = int(d.get("step") or self._last_step or 1)
            card = self._current_step_card if self._current_step_card is not None and self._current_step_card.step == step else self._step_card(step)
            kind = str(d.get("kind") or "")
            lbl = str(d.get("label") or "")
            card.add_action(int(d.get("index") or 0), kind, lbl)
            # Keep the pill on "acting" for every action in the batch; the agent emits its own
            # "thinking / Checking the result" status once the last action of the step is done.
            if card.step == step:
                self._agent_status = "acting"
                self._agent_status_text = f"Step {step}: {lbl or kind or 'Acting…'}"
                self._update_pill()
        elif name == "action_done":
            step = int(d.get("step") or self._last_step or 1)
            card = self._step_cards.get(step)
            if card is not None:
                card.finish_action(int(d.get("index") or 0), bool(d.get("ok")), str(d.get("error") or ""))
        elif name == "screenshot":
            jpeg = d.get("jpeg") or b""
            if jpeg:
                try:
                    self.preview.set_jpeg(bytes(jpeg))
                except Exception:
                    pass
                self.preview_sub.setText(f"Desktop as DeskPilot sees it · step {self._last_step or 1} · {len(jpeg) // 1024} KB")
        elif name == "assistant":
            text = str(d.get("text") or "").strip()
            if text:
                self._feed_add(BubbleRow(text, "assistant", "DeskPilot"))
            self.preview_caption.setText("Finished" if not d.get("stopped") and not d.get("limit") else "Stopped")
        elif name == "speak":
            self._pending_speak = str(d.get("text") or "").strip()
        elif name == "warning":
            self._feed_info(str(d.get("message") or ""), "warn")
            if d.get("model_to"):
                self._on_model_switched(str(d.get("model_from") or ""), str(d.get("model_to") or ""))
        elif name == "error":
            self._feed_info(str(d.get("message") or "Something went wrong."), "error")
        elif name == "finished":
            self._on_agent_finished(d)

    def _on_model_switched(self, old: str, new: str) -> None:
        """The agent fell back to another model because the chosen one failed - keep the switch."""
        if not new or str(self.cfg.get("model") or "") == new:
            return
        try:
            self.cfg.set("model", new, save=True)
            with self._quiet():
                self._refresh_model_combos()
        except Exception as exc:  # noqa: BLE001
            log_error("Could not save the switched model", exc)

    def _on_agent_finished(self, d: dict[str, Any]) -> None:
        self._task_active.clear()
        self._agent_status = "idle"
        self._agent_status_text = ""
        self._set_run_button(False)
        if self._current_step_card is not None:
            self._current_step_card.set_active(False)
            self._current_step_card = None
        try:
            self.overlay.deactivate()
        except Exception:
            pass
        source = str(d.get("source") or "typed")
        ok = bool(d.get("ok"))
        stopped = bool(d.get("stopped"))
        msg = str(d.get("message") or "").strip()
        err = str(d.get("error") or "").strip()
        steps = int(d.get("steps") or 0)
        speak_text = self._pending_speak
        self._pending_speak = ""
        summary = msg if (ok and msg) else (err or msg or "The task failed.")
        if ok:
            self._feed_info(f"Task finished in {steps} step{'s' if steps != 1 else ''}.", "success")
            self.preview_caption.setText("Finished")
        elif stopped:
            self.preview_caption.setText("Stopped")
            self._feed_info("Task stopped before it finished. Nothing else will be touched.", "warn")
        else:
            self.preview_caption.setText("Needs attention")
        # ---- hand the outcome back to the voice engine -------------------------
        # Errors are never read aloud: a failed task is shown as a text line in the Voice feed.
        # Success summaries are still spoken as before.
        failed = (not ok) and (not stopped)
        error_text = (err or msg or "The task failed.").strip()
        if source == "live":
            status = "success" if ok else ("stopped" if stopped else "failed")
            if failed:
                self._voice_line(f"Task failed: {error_text}", "error")
                # Tell the model the task ended, but keep the error details out of its mouth:
                # they are already on screen as text and must not be spoken.
                self.voice.live_send_context(
                    f"[COMPUTER_TASK_RESULT] status=failed; steps={steps}; "
                    "The error details are already shown to the user as text on screen. Do NOT read, "
                    "repeat or describe the error aloud - reply with at most one short neutral sentence "
                    "like 'Sorry, that didn't work.' or stay silent."
                )
            else:
                self.voice.live_send_context(f"[COMPUTER_TASK_RESULT] status={status}; steps={steps}; message={summary[:700]}")
        elif source == "voice":
            if failed:
                if self._voice_online:
                    self._voice_line(f"Task failed: {error_text}", "error")
            elif self.cfg.get("speak_replies", True) and self._voice_online:
                if ok and speak_text:
                    self.voice.speak_text(speak_text)
                elif ok and msg:
                    self.voice.speak_text(msg)
        self._sync_voice_ui()

    def _update_pill(self) -> None:
        if self._task_active.is_set():
            if self._agent_status == "acting":
                text = self._agent_status_text or "Acting…"
                if len(text) > 34:
                    text = text[:33] + "…"
                self.pill.set_state("acting", text)
            else:
                text = self._agent_status_text or "Working…"
                if len(text) > 34:
                    text = text[:33] + "…"
                self.pill.set_state("working", text or "Working…")
            return
        if self._voice_online:
            st = self._voice_state
            if st == "speaking":
                self.pill.set_state("voice", "Speaking…")
            elif st == "thinking":
                self.pill.set_state("voice", "Thinking…")
            elif st == "transcribing":
                self.pill.set_state("voice", "Transcribing…")
            elif st in ("connecting", "reconnecting"):
                self.pill.set_state("warn", "Connecting…" if st == "connecting" else "Reconnecting…")
            else:
                self.pill.set_state("voice", "Listening" if self._voice_mode in ("silent", "local") else "Live")
            return
        self.pill.set_state("idle", "Ready")

    # ========================================================================
    # Event pump (main thread)
    # ========================================================================
    def _on_event(self, event: str, data: Any) -> None:
        if self._closing:
            return
        d = data if isinstance(data, dict) else {}
        try:
            if event.startswith("agent."):
                self._on_agent_event(event[6:], d)
            elif event.startswith("voice."):
                self._on_voice_event(event[6:], d)
            elif event == "ripple":
                self._on_ripple(d)
            elif event == "speaking":
                self._on_speaking(bool(d.get("on")))
            elif event == "hotkey":
                self._on_hotkey()
            elif event == "models.fetched":
                self._on_models_fetched(d)
            elif event == "models.tested":
                self._on_models_tested(d)
        except Exception:  # noqa: BLE001 - a UI handler must never kill the app
            traceback.print_exc()
            log_error(f"UI handler failed for event {event!r}:\n{traceback.format_exc()}")

    def _on_hotkey(self) -> None:
        was_task = self._task_active.is_set()
        was_voice = self._voice_online
        self.actuator.request_stop()
        if was_voice:
            self._stop_voice()
        if was_task or was_voice:
            self._feed_info(f"{HOTKEY_TEXT} pressed — everything stopped. Control is yours.", "stop")
        try:
            self.overlay.deactivate()
        except Exception:
            pass

    # ========================================================================
    # Theme
    # ========================================================================
    def _clear_theme_fade(self, fade: Any) -> None:
        if getattr(self, "_theme_fade", None) is fade:
            self._theme_fade = None

    def retheme(self, name: str, animate: bool = True) -> None:
        """Switch between the "dark" and "light" palettes and repaint every themed widget.

        When the window is on screen the change crossfades: a snapshot of the old theme
        is laid over the window and faded out while the new theme is already underneath.
        """
        name = name if name in ("dark", "light") else "dark"
        # Drop any fade still running from a previous switch.
        old_fade = getattr(self, "_theme_fade", None)
        if old_fade is not None:
            try:
                old_fade.stop()
                old_fade.deleteLater()
            except Exception:
                pass
            self._theme_fade = None
        snapshot = None
        if animate and T.theme_name() != name:
            try:
                if self.isVisible() and not self.isMinimized():
                    snapshot = self.grab()
            except Exception:
                snapshot = None
        app = QApplication.instance()
        if app is not None:
            T.apply_theme(app, name)
        else:
            T.set_theme(name)
        retheme_tree(self)
        try:
            self.setWindowIcon(T.logo_icon())
            T.style_window_frame(self)
        except Exception:
            pass
        overlay = getattr(self, "overlay", None)
        if overlay is not None:
            try:
                overlay.update()
            except Exception:
                pass
        self.update()
        if snapshot is not None:
            try:
                fade = ThemeFadeOverlay(self, snapshot)
                fade.destroyed.connect(lambda *_, f=fade: self._clear_theme_fade(f))
                self._theme_fade = fade
                fade.start()
            except Exception:
                self._theme_fade = None

    def _on_theme_changed(self, name: str) -> None:
        name = name if name in ("dark", "light") else "dark"
        if self._loading or name == T.theme_name():
            return
        self.retheme(name)
        self.cfg.set("theme", name, save=True)
        self._flash_saved()

    # ========================================================================
    # Pages, window state, shutdown
    # ========================================================================
    def show_page(self, name: str, save: bool = True) -> None:
        if name not in self._pages:
            name = "control"
        self._page = name
        self.stack.setCurrentWidget(self._pages[name])
        for n, b in self._nav.items():
            b.setChecked(n == name)
        if save and name != str(self.cfg.get("window_page") or ""):
            self.cfg.set("window_page", name, save=True)

    def current_page(self) -> str:
        return self._page

    def _restore_window(self) -> None:
        geo = str(self.cfg.get("window_geometry") or "")
        restored = False
        if geo:
            try:
                from PySide6.QtCore import QByteArray
                import base64
                restored = bool(self.restoreGeometry(QByteArray(base64.b64decode(geo.encode("ascii")))))
            except Exception:
                restored = False
        if not restored:
            self._center_on_screen()

    def _center_on_screen(self) -> None:
        try:
            app = QApplication.instance()
            screen = app.primaryScreen() if app is not None else None
            if screen is None:
                return
            g = screen.availableGeometry()
            w = min(1260, max(1000, g.width() - 80))
            h = min(830, max(660, g.height() - 80))
            self.resize(w, h)
            self.move(g.x() + (g.width() - w) // 2, g.y() + (g.height() - h) // 3)
        except Exception:
            pass

    def _save_window(self) -> None:
        try:
            from PySide6.QtCore import QByteArray
            import base64
            data = bytes(self.saveGeometry().toBase64()).decode("ascii")
            self.cfg.set("window_geometry", data, save=False)
        except Exception:
            pass
        self.cfg.set("window_page", self._page, save=False)
        self.cfg.save()

    def closeEvent(self, e) -> None:  # noqa: N802
        self.shutdown()
        super().closeEvent(e)

    def shutdown(self) -> None:
        if self._closing:
            return
        self._closing = True
        self._save_window()
        try:
            self.voice.stop(emit_state=False)
        except Exception:
            pass
        try:
            self.actuator.request_stop()
        except Exception:
            pass
        try:
            if self.hotkey is not None:
                self.hotkey.stop()
        except Exception:
            pass
        try:
            self.player.close()
        except Exception:
            pass
        try:
            self.clip_player.stop()
        except Exception:
            pass
        try:
            self.overlay.hide()
            self.overlay.deleteLater()
        except Exception:
            pass
        worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=1.2)
