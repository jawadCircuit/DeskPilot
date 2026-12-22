"""GUI test-suite for DeskPilot (offscreen; local mock servers only).

Run:  .venv\\Scripts\\python.exe tests\\test_gui.py
Shots: .venv\\Scripts\\python.exe tests\\test_gui.py --shots artifacts\\shots
       (uses the real Windows platform so system fonts render; the window is
        kept off-screen and never activates.)
"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("DESKPILOT_DATA_DIR", tempfile.mkdtemp(prefix="deskpilot_gui_test_"))

SHOTS_DIR: Path | None = None
for _i, _a in enumerate(sys.argv[1:]):
    if _a == "--shots" and _i + 2 <= len(sys.argv[1:]):
        SHOTS_DIR = Path(sys.argv[_i + 2]).resolve()
if SHOTS_DIR is not None:
    SHOTS_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.pop("QT_QPA_PLATFORM", None)          # real platform → real fonts
else:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image, ImageDraw  # noqa: E402
from PySide6.QtCore import QEventLoop, QPoint, Qt, QTimer  # noqa: E402
from PySide6.QtGui import QColor, QPainter, QPixmap, QTextCursor  # noqa: E402
from PySide6.QtWidgets import QApplication, QScrollArea  # noqa: E402

from tests.mock_services import GEMINI_KEY, OPENAI_KEY, MockHTTPServer, MockLiveServer  # noqa: E402
from app import agent as agent_mod, local_speech, vision, voice as voice_mod  # noqa: E402
from app.actuator import StopRequested  # noqa: E402
from app.config import Config  # noqa: E402
from app.ui import theme as T  # noqa: E402
from app.ui.main_window import MainWindow  # noqa: E402
from app.ui.overlay import ScreenOverlay, _Ripple  # noqa: E402
from app.ui.widgets import BubbleRow, InfoLine, StepCard  # noqa: E402
from app.voice import VoiceManager  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="deskpilot_gui_cfg_"))
_CFG_N = [0]


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def _make_jpeg() -> bytes:
    img = Image.new("RGB", (1280, 720), "#0E1628")
    d = ImageDraw.Draw(img)
    for y in range(720):
        t = y / 719.0
        d.line([(0, y), (1280, y)], fill=(int(14 + 10 * t), int(22 + 12 * t), int(40 + 22 * t)))
    d.rounded_rectangle([150, 100, 1130, 650], radius=18, fill="#F3F6FB", outline="#C9D4E6", width=2)
    d.rectangle([150, 100, 1130, 152], fill="#E3E9F3")
    for i, c in enumerate(("#F87171", "#FBBF24", "#34D399")):
        d.ellipse([174 + i * 26, 117, 190 + i * 26, 133], fill=c)
    d.text((470, 119), "Untitled - Notepad", fill="#334155")
    d.text((190, 190), "File   Edit   View", fill="#64748B")
    lines = ["Dear friend,", "", "The cursor glides in smooth little arcs,", "clicks exactly where it means to,", "and types like someone who cares.", "", "- DeskPilot"]
    y = 236
    for line in lines:
        d.text((200, y), line, fill="#1E293B")
        y += 34
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=86)
    return buf.getvalue()


GOOD_JPEG = _make_jpeg()


class FakeActuator:
    """In-memory actuator: never touches the real mouse/keyboard."""

    def __init__(self):
        self.stop_event = threading.Event()
        self.takeover_event = threading.Event()
        self.on_action = None
        self.pause_on_mouse = True
        self.mouse_speed = 0.5
        self.type_speed = 0.5
        self.calls: list[tuple] = []
        self.sessions = 0
        self.hook = None

    def begin_session(self):
        self.sessions += 1
        self.stop_event.clear()
        self.takeover_event.clear()

    def end_session(self):
        pass

    def arm_takeover(self):
        self.armed = True

    def disarm_takeover(self):
        self.armed = False

    def _act(self, *call):
        self.calls.append(call)
        if self.hook:
            self.hook(call)
        if self.stop_event.is_set():
            raise StopRequested()

    def smooth_move(self, x, y, duration=None, arc=True):
        self._act("move", round(x, 1), round(y, 1))

    def click(self, x=None, y=None, button="left", count=1, move=True):
        self._act("click", None if x is None else round(x, 1), None if y is None else round(y, 1), button, count)

    def drag(self, fx, fy, tx, ty, duration=None, button="left"):
        self._act("drag", round(fx, 1), round(fy, 1), round(tx, 1), round(ty, 1), button)

    def type_text(self, text):
        self._act("type", text)

    def press_keys(self, combo):
        self._act("key", combo)

    def scroll(self, amount, direction="down"):
        self._act("scroll", amount, direction)

    def request_stop(self):
        self.stop_event.set()


class FakeMic:
    instances: list["FakeMic"] = []

    def __init__(self, on_chunk, samplerate=16000, block_ms=40, device=None):
        self.on_chunk = on_chunk
        self.samplerate = samplerate
        self.stopped = False
        FakeMic.instances.append(self)

    def start(self):
        pass

    def stop(self):
        self.stopped = True

    def emit(self, pcm: bytes):
        if not self.stopped:
            self.on_chunk(pcm)


APP: QApplication | None = None


def pump(ms: int = 40) -> None:
    end = time.monotonic() + ms / 1000.0
    while True:
        if APP is not None:
            APP.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
        if time.monotonic() >= end:
            return
        time.sleep(0.004)


def wait_until(cond, timeout: float = 8.0, what: str = "condition"):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        pump(20)
        if cond():
            return True
    raise AssertionError(f"timeout waiting for {what}")


def shot(win: MainWindow, name: str) -> None:
    if SHOTS_DIR is None:
        return
    pump(120)
    pm = win.grab()
    path = SHOTS_DIR / f"{name}.png"
    assert pm.save(str(path)), f"could not save {path}"
    print(f"      shot {name}.png {pm.width()}x{pm.height()}")


def make_window(mock: MockHTTPServer, **over) -> tuple[MainWindow, FakeActuator, Config]:
    _CFG_N[0] += 1
    cfg = Config(path=TMP / f"cfg_{_CFG_N[0]}.json")
    values = {
        "provider": "custom", "base_url": mock.openai_base, "api_key": OPENAI_KEY, "native_gemini": False,
        "model": "auto", "live_model": "auto", "stt_model": "auto", "tts_model": "auto", "models_cache": [],
        "voice_mode": "auto", "gemini_voice": "Kore", "tts_voice": "alloy", "speak_replies": True,
        "wake_word_enabled": False, "wake_word": "Hey DeskPilot",
        "window_page": "control", "window_geometry": "", "max_steps": 12,
        "show_overlay": SHOTS_DIR is None, "show_ripple": SHOTS_DIR is None,
    }
    values.update(over)
    cfg.update(values, save=True)
    fake = FakeActuator()
    win = MainWindow(cfg=cfg, actuator=fake, autostart_voice=False, enable_hotkey=False)
    # Never make real sounds during tests.
    win.player.feed = lambda pcm, rate=24000: None              # type: ignore[method-assign]
    win.player.interrupt = lambda: None                          # type: ignore[method-assign]
    win.clip_player.play = lambda *a, **k: None                  # type: ignore[method-assign]
    win.clip_player.stop = lambda *a, **k: None                  # type: ignore[method-assign]
    if SHOTS_DIR is not None:
        win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    win.resize(1260, 830)
    win.show()
    pump(80)
    return win, fake, cfg


def close_window(win: MainWindow) -> None:
    try:
        win.shutdown()
    finally:
        win.hide()
        win.deleteLater()
        pump(40)


def wait_idle(win: MainWindow, timeout: float = 8.0) -> None:
    wait_until(lambda: not win._fetching and not win._testing, timeout, "network idle")


def _bubbles(feed) -> list[BubbleRow]:
    return [w for w in feed.items() if isinstance(w, BubbleRow)]


def _infos(feed) -> list[str]:
    return [w.text() for w in feed.items() if isinstance(w, InfoLine)]


def _steps(feed) -> list[StepCard]:
    return [w for w in feed.items() if isinstance(w, StepCard)]


def _step_json(thought: str, actions: list[dict], done: bool = False, **extra) -> str:
    obj = {"thought": thought, "actions": actions, "done": done}
    obj.update(extra)
    return json.dumps(obj)


# ----------------------------------------------------------------------------
# Group 1: window builds, pages switch, empty states
# ----------------------------------------------------------------------------
def test_window_basics() -> None:
    global APP
    APP = QApplication.instance() or QApplication(sys.argv[:1])
    APP.setFont(T.primary_font(13.0))
    T.apply_theme(APP)
    # No key at all: voice must be off and the UI must say so.
    _CFG_N[0] += 1
    cfg = Config(path=TMP / f"cfg_{_CFG_N[0]}.json")
    win = MainWindow(cfg=cfg, actuator=FakeActuator(), autostart_voice=False, enable_hotkey=False)
    win.player.feed = lambda pcm, rate=24000: None              # type: ignore[method-assign]
    win.player.interrupt = lambda: None                          # type: ignore[method-assign]
    if SHOTS_DIR is not None:
        win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    win.resize(1260, 830)
    win.show()
    pump(160)
    try:
        assert win.current_page() == "control"
        assert win.pill._text == "Ready", win.pill._text
        assert win._voice_online is False and win.voice.mode == "off"
        desc = win.engine_desc.text()
        assert "API key" in desc, desc
        # With no key voice is unavailable, so the Voice card says "Off" while the agent stays Ready.
        assert win.control_voice_pill._state == "idle" and win.control_voice_pill._text == "Off", win.control_voice_pill._text
        assert win.run_btn.text() == "Run"
        assert win.feed_stack.currentIndex() == 0 and not win.feed.items()
        assert win.voice.preferred_mode_for(win.cfg.as_dict()) == "off"
        shot(win, "control_empty")

        for page in ("voice", "settings", "help", "control"):
            win.show_page(page)
            pump(40)
            assert win.current_page() == page and win._nav[page].isChecked()
            assert win.stack.currentWidget() is win._pages[page]
        assert cfg.get("window_page") == "control"

        win.show_page("voice")
        pump(60)
        assert win.orb.state() == "off"
        assert "Add an API key" in win.orb_sub.text() or "off" in win.orb_sub.text().lower(), win.orb_sub.text()
        assert win.listen_btn.isEnabled() is False
        shot(win, "voice_empty")

        # Starting voice with no key must refuse, not crash or spin.
        win._on_voice_toggle()
        pump(80)
        assert win._voice_online is False
        assert any("API key" in t for t in _infos(win.voice_feed)), _infos(win.voice_feed)

        win.show_page("settings")
        pump(60)
        shot(win, "settings_empty")
        sa = win._pages["settings"].findChild(QScrollArea)
        assert sa is not None
        sa.verticalScrollBar().setValue(sa.verticalScrollBar().maximum())
        pump(80)
        shot(win, "settings_empty_bottom")

        win.show_page("help")
        pump(60)
        shot(win, "help")
    finally:
        close_window(win)


# ----------------------------------------------------------------------------
# Group 2: settings flow (fetch models, test connection, provider key recall)
# ----------------------------------------------------------------------------
def test_settings_and_models(mock: MockHTTPServer) -> None:
    st = mock.state
    st.openai_replies = ["pong"]
    win, fake, cfg = make_window(mock)
    try:
        wait_idle(win)
        # Auto-fetch at startup (singleShot 350 ms) must fill the cache.
        wait_until(lambda: win._cached_models(), 6, "auto-fetch models")
        cached = win._cached_models()
        assert "gpt-4o" in cached and "whisper-1" in cached, cached

        win.show_page("settings")
        pump(60)
        assert [win.model_combo.itemData(i) for i in range(win.model_combo.count())][0] == "auto"
        agent_opts = [win.model_combo.itemData(i) for i in range(win.model_combo.count())]
        assert "gpt-4o" in agent_opts and not any("embedding" in str(m) or "dall-e" in str(m) for m in agent_opts), agent_opts
        stt_opts = [win.stt_combo.itemData(i) for i in range(win.stt_combo.count())]
        tts_opts = [win.tts_combo.itemData(i) for i in range(win.tts_combo.count())]
        assert "whisper-1" in stt_opts, stt_opts
        assert "gpt-4o-mini-tts" in tts_opts or "tts-1" in tts_opts, tts_opts
        assert not win.live_combo.isEnabled()
        summary = win._resolved_summary()
        assert summary["agent"] == "gpt-4o" and summary["stt"] == "whisper-1", summary
        assert "gpt-4o" in win.models_note.text(), win.models_note.text()

        # Test connection worker -> status + feed line + saved agent model
        n0 = len(mock.find("/chat/completions"))
        win.test_btn.click()
        wait_until(lambda: not win._testing and win.conn_status.text().startswith("Connected"), 8, "test finished")
        pump(60)
        assert len(mock.find("/chat/completions")) == n0 + 1
        status = win.conn_status.text()
        assert status.startswith("Connected") and "gpt-4o" in status, status
        assert cfg.get("model") == "gpt-4o", cfg.get("model")
        assert any("Connected" in t for t in _infos(win.feed)), _infos(win.feed)
        shot(win, "settings_connected")
        sa = win._pages["settings"].findChild(QScrollArea)
        sa.verticalScrollBar().setValue(sa.verticalScrollBar().maximum())
        pump(80)
        shot(win, "settings_connected_bottom")
        sa.verticalScrollBar().setValue(0)
        pump(30)

        # Explicit model pick persists.
        idx = win.stt_combo.findData("whisper-1")
        win.stt_combo.setCurrentIndex(idx)
        pump(30)
        assert cfg.get("stt_model") == "whisper-1", cfg.get("stt_model")

        # Behaviour controls persist.
        win.mouse_slider.setValue(80)
        pump(20)
        assert abs(float(cfg.get("mouse_speed")) - 0.8) < 1e-6 and abs(fake.mouse_speed - 0.8) < 1e-6
        assert "Very silky" in win.mouse_hint.text()
        win.type_slider.setValue(15)
        pump(20)
        assert abs(float(cfg.get("type_speed")) - 0.15) < 1e-6 and "Fast" in win.type_hint.text(), win.type_hint.text()
        win.steps_spin.setValue(18)
        pump(20)
        assert cfg.get("max_steps") == 18
        # Toggle twice (screenshots run with ripples disabled, plain runs with them enabled).
        ripple0 = bool(cfg.get("show_ripple"))
        win.ripple_toggle.click()
        pump(20)
        assert cfg.get("show_ripple") is (not ripple0) and win.overlay.show_ripples is (not ripple0)
        win.ripple_toggle.click()
        pump(20)
        assert cfg.get("show_ripple") is ripple0 and win.overlay.show_ripples is ripple0

        # Switching providers remembers each key (encrypted) and does not leak plain keys to disk.
        raw = cfg.path.read_text(encoding="utf-8")
        assert OPENAI_KEY not in raw, "plain key must never be written to disk"
        win.provider_combo.setCurrentIndex(win.provider_combo.findData("gemini"))
        pump(250)
        assert cfg.get("provider") == "gemini" and cfg.api_key() == "" and cfg.get("native_gemini") is True
        assert cfg.get("models_cache") == [], cfg.get("models_cache")
        saved = cfg.get("saved_keys")
        assert "custom" in saved and "dpapi:" in saved["custom"], saved
        win.provider_combo.setCurrentIndex(win.provider_combo.findData("custom"))
        pump(250)
        assert cfg.get("provider") == "custom" and cfg.api_key() == OPENAI_KEY, cfg.api_key()
        assert cfg.get("native_gemini") is False

        # Editing the base URL validates it and auto-fetches models again.
        win.base_url_edit.setText("not-a-url")
        win.base_url_edit.editingFinished.emit()
        pump(40)
        assert win.base_url_edit.property("invalid") == "true"
        assert "http" in win.conn_status.text().lower()
        win.base_url_edit.setText(mock.openai_base)
        win.base_url_edit.editingFinished.emit()
        wait_until(lambda: len(win._cached_models()) > 0, 6, "refetch after base edit")
        assert win.base_url_edit.property("invalid") == "false"

        # Bad key -> friendly error, no traceback.
        win.key_edit.setText("sk-wrong")
        win.key_edit.editingFinished.emit()
        pump(250)
        wait_idle(win)
        win.fetch_btn.click()
        wait_until(lambda: not win._fetching and "rejected the API key" in win.conn_status.text(), 8, "fetch finished")
        pump(40)
        assert "rejected the API key" in win.conn_status.text(), win.conn_status.text()
        assert win._resolved_summary()["agent"] == "gpt-4o"  # cache unchanged

        # Model search: a provider listing many models gets a search box that filters the picker.
        edit = win._model_searches[win.model_combo]
        assert not edit.isVisible(), "a short model list needs no search box"
        saved_cache, saved_model = win.cfg.get("models_cache"), win.cfg.get("model")
        many = ["gpt-4o", "gpt-4o-mini", "meta/llama-3.3-70b:free", "nvidia/nemotron-3.5-lightning:free",
                "mistral/voxtral-small:free", "qwen/qwen3-vl-30b:free", "google/gemma-3-27b:free",
                "deepseek/deepseek-r1:free", "openai/gpt-oss-20b:free", "microsoft/phi-4:free", "z-ai/glm-4.5:free"]
        win.cfg.set("models_cache", many)
        win.cfg.set("model", "gpt-4o")
        win._refresh_model_combos()
        pump(40)
        assert edit.isVisible() and win.model_combo.count() == 12, win.model_combo.count()
        assert edit.placeholderText().startswith("Search models")

        # No match: Auto + the saved choice stay visible, a placeholder explains, nothing is saved.
        edit.setText("zzz-nothing")
        pump(30)
        opts = [win.model_combo.itemData(i) for i in range(win.model_combo.count())]
        assert opts[0] == "auto" and "gpt-4o" in opts and None in opts, opts
        win.model_combo.setCurrentIndex(opts.index(None))
        pump(30)
        assert win.cfg.get("model") == "gpt-4o" and win.model_combo.currentData() == "gpt-4o", win.cfg.get("model")

        # Typing filters by name; the picker previews the top match at once, Enter saves it.
        edit.setText("nemo")
        pump(30)
        opts = [win.model_combo.itemData(i) for i in range(win.model_combo.count())]
        assert opts == ["auto", "gpt-4o", "nvidia/nemotron-3.5-lightning:free"], opts
        assert win.model_combo.currentData() == "nvidia/nemotron-3.5-lightning:free"
        assert win.cfg.get("model") == "gpt-4o", "a preview must not change the saved model"
        edit.returnPressed.emit()
        pump(40)
        assert win.cfg.get("model") == "nvidia/nemotron-3.5-lightning:free", win.cfg.get("model")
        assert "nemotron-3.5-lightning" in win.models_note.text(), win.models_note.text()

        # Keywords ignore case and order: FREE shows every :free model, "free NEMO" narrows to one.
        edit.setText("FREE")
        pump(30)
        opts = [win.model_combo.itemData(i) for i in range(win.model_combo.count())]
        free_models = [m for m in many if m.lower().endswith(":free")]
        assert len(opts) == len(set(opts)) and opts[1] == "nvidia/nemotron-3.5-lightning:free", opts
        assert "gpt-4o" not in opts and None not in opts, opts
        assert set(opts[1:]) == set(free_models), opts
        edit.setText("free NEMO")
        pump(30)
        opts = [win.model_combo.itemData(i) for i in range(win.model_combo.count())]
        assert opts == ["auto", "nvidia/nemotron-3.5-lightning:free"], opts
        edit.setText("vl free")
        pump(30)
        assert win.model_combo.currentData() == "qwen/qwen3-vl-30b:free", win.model_combo.currentData()
        edit.returnPressed.emit()
        pump(40)
        assert win.cfg.get("model") == "qwen/qwen3-vl-30b:free", win.cfg.get("model")

        # Half-typed / slightly misspelled keywords still find models (letters in order).
        edit.setText("nmtrn")
        pump(30)
        opts = [win.model_combo.itemData(i) for i in range(win.model_combo.count())]
        assert opts == ["auto", "qwen/qwen3-vl-30b:free", "nvidia/nemotron-3.5-lightning:free"], opts
        edit.returnPressed.emit()
        pump(40)
        assert win.cfg.get("model") == "nvidia/nemotron-3.5-lightning:free", win.cfg.get("model")

        # Clearing the search shows the full list again with the choice kept.
        edit.clear()
        pump(30)
        assert win.model_combo.count() == 12 and win.model_combo.currentData() == "nvidia/nemotron-3.5-lightning:free"
        shot(win, "settings_model_search")

        # Restore the original cache for anything later.
        win.cfg.set("models_cache", saved_cache)
        win.cfg.set("model", saved_model)
        win._refresh_model_combos()
        pump(40)
        assert not edit.isVisible() and edit.text() == ""
    finally:
        close_window(win)


# ----------------------------------------------------------------------------
# Group 3: typed computer task through the Control page (OpenAI-compatible mock)
# ----------------------------------------------------------------------------
def test_typed_task_flow(mock: MockHTTPServer) -> None:
    st = mock.state
    win, fake, cfg = make_window(mock, pause_on_mouse=False)
    orig_capture = agent_mod.capture_screen
    agent_mod.capture_screen = lambda max_width=1400: vision.Capture(
        jpeg=GOOD_JPEG, width=1280, height=720, rect=(0, 0, 1280, 720))
    # Keep each action slow enough that the mid-run UI state ("Stop", active pill, rows
    # appearing while acting) can be observed deterministically.
    def slow(call):
        time.sleep(0.28 if SHOTS_DIR is not None else 0.12)
    fake.hook = slow
    try:
        wait_idle(win)
        wait_until(lambda: win._cached_models(), 6, "models fetched")
        win.cfg.set("model", "auto")

        st.openai_replies = [
            _step_json("Open Notepad from the Start menu, then type a short greeting.", [
                {"type": "click", "x": 500, "y": 500},
                {"type": "type", "text": "notepad"},
                {"type": "key", "keys": "enter"},
            ]),
            _step_json("Notepad is open. Resize the window a little and check the page.", [
                {"type": "drag", "from_x": 300, "from_y": 300, "to_x": 420, "to_y": 360},
                {"type": "scroll", "x": 500, "y": 500, "direction": "down", "amount": 3},
                {"type": "wait", "ms": 20},
            ]),
            _step_json("Click into the editor and type the poem.", [
                {"type": "click", "x": 420, "y": 380},
                {"type": "type", "text": "Roses are red, the cursor is sleek."},
                {"type": "key", "keys": "enter"},
                {"type": "type", "text": "It glides to the button I seek."},
            ]),
            _step_json("The poem is written.", [{"type": "done", "message": "I opened Notepad and wrote a two-line poem for you."}],
                       speak="All done. I opened Notepad and wrote your poem."),
        ]
        win.composer.setPlainText("Open Notepad and write a short poem")
        assert win.feed_stack.currentIndex() == 0
        win.run_btn.click()
        wait_until(lambda: win._task_active.is_set(), 3, "task start")
        wait_until(lambda: win._current_step_card is not None and win._agent_status == "acting" and
                   len(win._current_step_card._rows) >= 2, 6, "step 1 acting")
        assert win.run_btn.text() == "Stop"
        assert win.pill._state in ("working", "acting")
        shot(win, "control_running")

        wait_until(lambda: not win._task_active.is_set(), 20, "task finished")
        pump(120)

        steps = _steps(win.feed)
        assert [s.step for s in steps] == [1, 2, 3, 4], [s.step for s in steps]
        # Steps 1-3 list their actions; the final "done" step only carries the summary.
        expected_counts = [3, 3, 4, 0]
        for s, n in zip(steps, expected_counts):
            assert len(s._rows) == n, (s.step, len(s._rows))
            for i, row in enumerate(s._rows.values()):
                assert not row.state_icon.pixmap().isNull(), (s.step, i)
                assert row.label.property("done") != "failed", row.label.text()
            assert s.thought.isVisible(), s.step
        labels = [r.label.text() for s in steps for r in s._rows.values()]
        assert any("Click" in t for t in labels) and any('Type "notepad"' in t for t in labels), labels
        assert any("Drag" in t for t in labels) and any("Scroll" in t for t in labels), labels
        assert any("Press Enter" in t for t in labels), labels
        assert steps[0].count.text() == "1 / 12", steps[0].count.text()

        bubbles = _bubbles(win.feed)
        assert len(bubbles) == 2 and bubbles[0].role == "user" and bubbles[1].role == "assistant"
        assert bubbles[0].text() == "Open Notepad and write a short poem"
        assert bubbles[1].text() == "I opened Notepad and wrote a two-line poem for you.", bubbles[1].text()
        infos = _infos(win.feed)
        assert any("Task finished in 4 steps" in t for t in infos), infos
        assert not any("failed" in t.lower() or "error" in t.lower() for t in infos), infos

        # FakeActuator got the mapped physical coordinates and sequential actions.
        assert fake.sessions == 1
        assert ("type", "notepad") in fake.calls and ("key", "enter") in fake.calls, fake.calls
        assert ("click", 640.0, 360.0, "left", 1) in fake.calls, fake.calls
        assert ("scroll", 3, "down") in fake.calls, fake.calls
        assert ("type", "Roses are red, the cursor is sleek.") in fake.calls, fake.calls

        assert win.preview.has_image() is True
        assert win.preview_caption.text() == "Finished"
        assert win.pill._text == "Ready" and win.run_btn.text() == "Run"
        assert not win.overlay._timer.isActive() or win.overlay._banner_target == 0.0
        assert win._pending_speak == ""
        shot(win, "control_done")

        # Narrow window: nothing should overflow horizontally.
        if SHOTS_DIR is not None:
            win.resize(1000, 660)
            pump(160)
            shot(win, "control_done_min")
            win.show_page("voice", save=False)
            pump(120)
            shot(win, "voice_empty_min")
            win.show_page("control", save=False)
            win.resize(1260, 830)
            pump(120)

        # Stop button: a slow task is cancelled and the UI reports it cleanly.
        fake.hook = lambda call: time.sleep(0.35)
        st.openai_replies = [
            _step_json("Slowly move and click.", [{"type": "click", "x": 100, "y": 100}, {"type": "click", "x": 200, "y": 200},
                                                    {"type": "click", "x": 300, "y": 300}, {"type": "click", "x": 400, "y": 400}]),
            _step_json("Never reached.", [{"type": "done", "message": "nope"}]),
        ]
        win.composer.setPlainText("Do something slow")
        win.run_btn.click()
        wait_until(lambda: win._task_active.is_set(), 3, "slow task start")
        wait_until(lambda: win._agent_status == "acting", 5, "slow task acting")
        pump(120)
        win.stop_task()
        wait_until(lambda: not win._task_active.is_set(), 8, "slow task stopped")
        pump(80)
        steps = _steps(win.feed)
        last = steps[-1]
        assert last.step == 1 and last.thought.text() == "“Slowly move and click.”", (last.step, last.thought.text())
        # Stopped during the first action: that action is flagged, later ones are never emitted.
        assert len(last._rows) == 1 and last._rows[0].label.property("done") == "failed", last._rows
        assert win.preview_caption.text() == "Stopped"
        assert win.pill._text == "Ready" and win.run_btn.text() == "Run"
        assert any("stopped" in t.lower() or "cancel" in t.lower() or "took over" in t.lower() for t in _infos(win.feed)[2:]), _infos(win.feed)

        # A task started with no key configured must not spin up a worker.
        cfg.update({"api_key": "", "base_url": ""}, save=True)
        win.composer.setPlainText("Should not run")
        win.run_btn.click()
        pump(80)
        assert not win._task_active.is_set()
        assert win.current_page() == "settings"
        assert win.feed_stack.currentIndex() == 1
    finally:
        agent_mod.capture_screen = orig_capture
        close_window(win)


# ----------------------------------------------------------------------------
# Group 4: Gemini Live through the GUI (typed input + tool call → task → result)
# ----------------------------------------------------------------------------
def test_live_voice_flow(mock: MockHTTPServer) -> None:
    st = mock.state
    live = MockLiveServer().start()
    orig_ws = voice_mod.gemini_ws_url
    orig_mic = voice_mod.MicStream
    orig_capture = agent_mod.capture_screen
    voice_mod.gemini_ws_url = lambda base, key: orig_ws(live.ws_base, key)
    voice_mod.MicStream = FakeMic
    FakeMic.instances.clear()
    agent_mod.capture_screen = lambda max_width=1400: vision.Capture(
        jpeg=GOOD_JPEG, width=1280, height=720, rect=(0, 0, 1280, 720))
    win, fake, cfg = make_window(
        mock, provider="gemini", base_url=mock.gemini_base, api_key=GEMINI_KEY, native_gemini=True,
        model="auto", gemini_voice="Puck", pause_on_mouse=False, max_steps=8,
    )
    try:
        wait_idle(win)
        wait_until(lambda: win._cached_models(), 6, "gemini models fetched")
        resolved = win._resolved_summary()
        assert resolved["agent"] == "gemini-3.1-flash-lite" and resolved["live"] == "gemini-4-live", resolved
        assert win.voice.preferred_mode_for(cfg.as_dict()) == "live"
        win.show_page("voice")
        pump(60)
        assert win.orb.state() == "off" and win.engine_desc.text().startswith("Gemini Live"), win.engine_desc.text()

        win.voice_toggle_btn.click()
        wait_until(lambda: win.voice.live_connected() and win._voice_state == "listening", 10, "live connect")
        pump(100)
        assert live.setups and live.setups[0]["setup"]["model"] == "models/gemini-4-live", live.setups[:1]
        assert live.setups[0]["setup"]["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"] == "Puck"
        assert win._voice_online is True and win._voice_mode == "live"
        assert win.orb.state() == "listening" and win.orb_state.text() == "Listening — live"
        assert win.voice_toggle_btn.text() == "Stop voice"
        assert win.pill._state == "voice" and win.control_voice_pill._text == "Live"
        assert FakeMic.instances and not FakeMic.instances[-1].stopped

        # Typed message -> clientContent -> mock audio + transcription reply. The server also
        # echoes the typed text as inputTranscription and sends the reply on both channels
        # (modelTurn text part + outputTranscription): each must still show up exactly ONCE.
        live.echo_input_text = True
        live.duplicate_reply = True
        live.text_reply = "I am right here, fully live."
        win.voice_input.setPlainText("Hey Skydive, can you hear me?")
        win.voice_send_btn.click()
        wait_until(lambda: any(b.role == "assistant" and b.text() == live.text_reply for b in _bubbles(win.voice_feed)), 8, "live chat reply")
        pump(120)
        cc = live.client_contents[-1]
        assert cc["turns"][0]["parts"][0]["text"] == "Hey Skydive, can you hear me?", cc
        user_b = [b for b in _bubbles(win.voice_feed) if b.role == "user"]
        assert [b.text() for b in user_b] == ["Hey Skydive, can you hear me?"], [b.text() for b in user_b]
        assert "typed" in user_b[0]._meta.text(), user_b[0]._meta.text()
        ai_all = [b for b in _bubbles(win.voice_feed) if b.role == "assistant"]
        assert [b.text() for b in ai_all] == ["I am right here, fully live."], [b.text() for b in ai_all]
        ai = ai_all[-1]
        assert ai._meta.text().startswith("DeskPilot"), ai._meta.text()
        assert win.voice_stack.currentIndex() == 1
        shot(win, "voice_live_chat")
        live.duplicate_reply = False   # keep echo_input_text on: the tool-turn typed message is echoed too

        # Tool call from the Live model → real agent run → result sent back into the session.
        st.gemini_replies = [
            _step_json("Open Notepad and type the greeting.", [
                {"type": "click", "x": 500, "y": 500},
                {"type": "type", "text": "notepad"},
                {"type": "key", "keys": "enter"},
            ]),
            _step_json("Type hello into the editor.", [
                {"type": "type", "text": "hello"},
            ]),
            _step_json("Done.", [{"type": "done", "message": "I opened Notepad and typed hello."}],
                       speak="I opened Notepad and typed hello."),
        ]
        live.emit_tool_on_text = True
        live._tool_sent = False
        live.tool_task = "open notepad and type hello"
        live.text_replies = ["I opened Notepad and typed hello for you."]

        def _started_tasks() -> list[str]:
            # The "started" line stays in the feed, so it can't be missed even when the
            # (mocked, instant) task starts and finishes within a single event-loop pump.
            return [t for t in _infos(win.voice_feed) if "Voice started a computer task" in t]

        n_started = len(_started_tasks())
        win.voice_input.setPlainText("Open Notepad and type hello")
        win.voice_send_btn.click()
        wait_until(lambda: len(_started_tasks()) > n_started, 6, "live tool → task start")
        assert win._task_source == "live", win._task_source
        wait_until(lambda: any(tr["functionResponses"][0]["response"].get("status") == "started" for tr in live.tool_responses), 6, "toolResponse")
        wait_until(lambda: not win._task_active.is_set(), 20, "live task finished")
        wait_until(lambda: any(b.role == "assistant" and b.text() == "I opened Notepad and typed hello for you." for b in _bubbles(win.voice_feed)), 10, "live task result announced")
        pump(120)

        # Every typed message shows up exactly once as "You · typed" - never a second "You · voice"
        user_texts = [b.text() for b in _bubbles(win.voice_feed) if b.role == "user"]
        assert user_texts == ["Hey Skydive, can you hear me?", "Open Notepad and type hello"], user_texts
        assert all("typed" in b._meta.text() for b in _bubbles(win.voice_feed) if b.role == "user"), \
            [b._meta.text() for b in _bubbles(win.voice_feed) if b.role == "user"]
        ai_texts = [b.text() for b in _bubbles(win.voice_feed) if b.role == "assistant"]
        assert ai_texts.count("I opened Notepad and typed hello for you.") == 1, ai_texts

        steps = _steps(win.feed)
        assert [s.step for s in steps] == [1, 2, 3], [s.step for s in steps]
        assert ("type", "notepad") in fake.calls and ("type", "hello") in fake.calls, fake.calls
        assert any("Voice started a computer task" in t for t in _infos(win.voice_feed)), _infos(win.voice_feed)
        ctx = [c["turns"][0]["parts"][0]["text"] for c in live.client_contents if c["turns"][0]["parts"][0]["text"].startswith("[COMPUTER_TASK_RESULT]")]
        assert ctx and "status=success" in ctx[-1] and "steps=3" in ctx[-1], ctx
        assert win.pill._text in ("Live", "Listening"), win.pill._text
        shot(win, "voice_live_tool")

        # Spoken request with the REAL Gemini Live double acknowledgement: the server
        # transcribes your voice, says "Sure, opening Brave now." in the same turn as the
        # toolCall, then acknowledges AGAIN ("On it.") after the toolResponse. The feed must
        # show your voice bubble (streamed while you speak, BEFORE the reply), the ack once,
        # the task line, and later the result - no "On it." bubble, no second user bubble.
        def mic_unmuted() -> None:
            m = FakeMic.instances[-1]
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline and win.voice.player.speaking:
                pump(40)
            m.emit(b"\x00\x00" * 320)      # first chunk after playback: starts the echo tail
            time.sleep(voice_mod.ECHO_TAIL_S + 0.12)

        st.gemini_replies = [
            _step_json("Open Brave with the Run dialog.", [
                {"type": "key", "keys": "win+r"},
                {"type": "type", "text": "brave"},
                {"type": "key", "keys": "enter"},
            ]),
            _step_json("Done.", [{"type": "done", "message": "Opened Brave browser."}], speak="Opened Brave browser."),
        ]
        live.echo_input_text = False
        live.emit_tool_on_text = False
        live.emit_tool_on_audio = True
        live._tool_sent = False
        live.audio_chunks = 0
        live.ack_before_tool = True
        live.voice_transcript = "Hey, open Brave browser."
        live.tool_task = "open Brave browser"
        live.text_replies = ["Brave browser is open now."]
        n_tool = len(live.tool_responses)
        n_started = len(_started_tasks())
        mic_unmuted()
        mic = FakeMic.instances[-1]
        for _ in range(30):
            mic.emit(b"\x0b\x00" * 640)
            pump(60)
            if len(_started_tasks()) > n_started:
                break
        wait_until(lambda: len(_started_tasks()) > n_started, 6, "voice tool → task start")
        wait_until(lambda: len(live.tool_responses) > n_tool, 6, "double-ack toolResponse")
        wait_until(lambda: not win._task_active.is_set(), 20, "voice task finished")
        wait_until(lambda: any(b.role == "assistant" and b.text() == "Brave browser is open now." for b in _bubbles(win.voice_feed)), 10, "voice task result announced")
        pump(150)
        bubbles = _bubbles(win.voice_feed)
        user_b = [b for b in bubbles if b.role == "user"]
        assert [b.text() for b in user_b] == [
            "Hey Skydive, can you hear me?", "Open Notepad and type hello", "Hey, open Brave browser.",
        ], [b.text() for b in user_b]
        assert [b._meta.text() for b in user_b] == ["You · typed", "You · typed", "You · voice"], [b._meta.text() for b in user_b]
        ai_texts = [b.text() for b in bubbles if b.role == "assistant"]
        assert ai_texts.count("Sure, opening Brave now.") == 1, ai_texts
        assert "On it." not in ai_texts, ai_texts
        assert ai_texts.count("Brave browser is open now.") == 1, ai_texts
        # Your voice bubble streamed while you spoke, so it sits BEFORE the ack bubble.
        i_user = max(i for i, b in enumerate(bubbles) if b.role == "user")
        ack_b = [b for b in bubbles if b.role == "assistant" and b.text() == "Sure, opening Brave now."][0]
        assert i_user < bubbles.index(ack_b), [(b.role, b.text()) for b in bubbles]
        items = win.voice_feed.items()
        i_ack_feed = next(i for i, w in enumerate(items) if w is ack_b)
        i_task_line = next(i for i, w in enumerate(items) if isinstance(w, InfoLine) and "open Brave browser" in w.text())
        assert i_ack_feed < i_task_line, (i_ack_feed, i_task_line)
        shot(win, "voice_live_double_ack")
        live.ack_before_tool = False
        live.voice_transcript = ""
        live.emit_tool_on_audio = False

        # Control page shows the same task feed with live meta.
        win.show_page("control")
        pump(100)
        shot(win, "control_from_live")

        # Stop voice from the UI.
        win.show_page("voice")
        pump(40)
        win.voice_toggle_btn.click()
        wait_until(lambda: not win._voice_online and win.voice.mode == "off", 6, "voice stopped")
        pump(120)
        assert FakeMic.instances[-1].stopped
        assert win.orb.state() == "off" and win.voice_toggle_btn.text() == "Start voice"
        assert win.pill._text == "Ready"
    finally:
        voice_mod.gemini_ws_url = orig_ws
        voice_mod.MicStream = orig_mic
        agent_mod.capture_screen = orig_capture
        close_window(win)
        live.stop()


def test_live_connecting_queues_typed_message(mock: MockHTTPServer) -> None:
    """A message typed while Gemini Live is still connecting is held and sent automatically once
    the session is ready (instead of only saying 'Still connecting')."""
    live = MockLiveServer().start()
    live.setup_delay = 1.6
    orig_ws = voice_mod.gemini_ws_url
    orig_mic = voice_mod.MicStream
    voice_mod.gemini_ws_url = lambda base, key: orig_ws(live.ws_base, key)
    voice_mod.MicStream = FakeMic
    FakeMic.instances.clear()
    win, fake, cfg = make_window(
        mock, provider="gemini", base_url=mock.gemini_base, api_key=GEMINI_KEY, native_gemini=True,
        model="auto", voice_mode="live", live_model="auto",
    )
    try:
        wait_idle(win)
        wait_until(lambda: win._cached_models(), 6, "gemini models fetched")
        win.show_page("voice")
        pump(60)
        win.voice_toggle_btn.click()
        wait_until(lambda: win._voice_online and win._voice_state == "connecting", 4, "live connecting")
        pump(40)
        assert win.orb_state.text() == "Connecting to Gemini Live…", win.orb_state.text()
        # Type + Send before setup completes: the text stays in the box and is queued.
        win.voice_input.setPlainText("hello from the queue")
        win.voice_send_btn.click()
        pump(40)
        assert win._voice_state == "connecting", win._voice_state
        assert win.voice_input.toPlainText() == "hello from the queue", "the queued text must not be lost"
        assert any("still connecting" in t.lower() and "will be sent" in t.lower() for t in _infos(win.voice_feed)), _infos(win.voice_feed)
        assert not any(b.role == "user" for b in _bubbles(win.voice_feed)), "not sent before the session is ready"
        # Once Live is ready the queued message goes out by itself, exactly once.
        wait_until(lambda: win._voice_state == "listening" and win.voice.live_ready(), 8, "live ready")
        wait_until(lambda: any(b.role == "user" for b in _bubbles(win.voice_feed)), 6, "queued message sent")
        wait_until(lambda: any(b.role == "assistant" and b.text() == live.text_reply for b in _bubbles(win.voice_feed)), 8, "queued message answered")
        pump(150)
        assert win.voice_input.toPlainText() == "", win.voice_input.toPlainText()
        assert win._pending_send == ""
        user_b = [b for b in _bubbles(win.voice_feed) if b.role == "user"]
        assert [b.text() for b in user_b] == ["hello from the queue"], [b.text() for b in user_b]
        sent = [c["turns"][0]["parts"][0]["text"] for c in live.client_contents]
        assert sent == ["hello from the queue"], sent
        # Stop clears any held message.
        win.voice_toggle_btn.click()
        wait_until(lambda: not win._voice_online and win.voice.mode == "off", 6, "voice stopped")
        assert win._pending_send == ""
    finally:
        voice_mod.gemini_ws_url = orig_ws
        voice_mod.MicStream = orig_mic
        close_window(win)
        live.stop()


def test_voice_task_error_is_text_only(mock: MockHTTPServer) -> None:
    """A failed voice-started task is shown as a text line in the Voice feed - never read aloud:
    the local voice engine does not call TTS for the error (success summaries are still spoken),
    and Gemini Live is not handed the error details to narrate (only a neutral 'don't say it' note)."""
    st = mock.state
    # ---------- (a) local voice: router -> desktop task -> provider 503 on the screenshot ------
    orig_mic = voice_mod.MicStream
    orig_capture = agent_mod.capture_screen
    orig_local = {n: getattr(local_speech, n) for n in ("local_available", "stt_available", "tts_available", "voice_name", "transcribe", "synthesize_wav")}
    tts_calls: list[str] = []
    voice_mod.MicStream = FakeMic
    FakeMic.instances.clear()
    local_speech.local_available = lambda: True
    local_speech.stt_available = lambda: True
    local_speech.tts_available = lambda: True
    local_speech.voice_name = lambda: "Microsoft Zira Desktop"
    local_speech.transcribe = lambda wav, on_status=None: "please open notepad"
    def fake_synth(text, voice="auto"):
        tts_calls.append(text)
        return b"RIFF" + b"\x00" * 60
    local_speech.synthesize_wav = fake_synth
    agent_mod.capture_screen = lambda max_width=1400: vision.Capture(
        jpeg=GOOD_JPEG, width=1280, height=720, rect=(0, 0, 1280, 720))
    win, fake, cfg = make_window(mock, voice_mode="local", pause_on_mouse=False)
    # Complete clip playback immediately so each spoken turn finishes quickly.
    win.clip_player.play = lambda data, fmt, on_done=None: on_done and on_done()  # type: ignore[method-assign]
    try:
        wait_idle(win)
        wait_until(lambda: win._cached_models(), 6, "models fetched")
        win.show_page("voice")
        pump(60)
        win.voice_toggle_btn.click()
        wait_until(lambda: win._voice_online and win._voice_mode == "local" and win._voice_state == "listening", 8, "local listening")
        pump(100)

        # Router says "computer"; the agent's first screenshot step gets HTTP 503 from the provider.
        st.openai_replies = ['{"mode":"computer","reply":"On it.","task":"Open Notepad and type hello"}']
        st.chat_image_error_status = 503
        win.voice_input.setPlainText("Please open Notepad and type hello")
        win.voice_send_btn.click()

        def failed_lines() -> list[InfoLine]:
            return [w for w in win.voice_feed.items() if isinstance(w, InfoLine) and w.text().startswith("Task failed:")]

        wait_until(lambda: bool(failed_lines()) and not win._task_active.is_set(), 20, "task failure shown as text")
        pump(300)
        assert win._task_source == "voice", win._task_source
        infos = failed_lines()
        assert len(infos) == 1 and infos[0]._kind == "error", [(w.text(), w._kind) for w in infos]
        assert "503" in infos[0].text(), infos[0].text()
        # The error is TEXT ONLY: TTS said the acknowledgement, never the failure.
        assert "On it." in tts_calls, tts_calls
        assert not any(("task failed" in c.lower() or "503" in c or "screenshot" in c.lower() or "error" in c.lower()) for c in tts_calls), \
            f"the error must not be spoken: {tts_calls}"
        bubbles = _bubbles(win.voice_feed)
        assert not any("Task failed" in b.text() or "503" in b.text() for b in bubbles), [b.text() for b in bubbles]
        # The Control feed still shows the agent's error as text as well.
        assert any("503" in t for t in _infos(win.feed)), _infos(win.feed)[-4:]
        shot(win, "voice_task_error_text")

        # Success summaries are still spoken by the local engine (only failures became text-only).
        wait_until(lambda: win._voice_state == "listening" and not win._task_active.is_set(), 8, "local voice idle again")
        fake.hook = lambda call: time.sleep(0.15)
        st.chat_image_error_status = 0
        tts_calls.clear()
        st.openai_replies = [
            '{"mode":"computer","reply":"On it.","task":"Open Notepad and type hello again"}',
            _step_json("Type hello.", [{"type": "type", "text": "hello"}]),
            _step_json("Done.", [{"type": "done", "message": "Typed hello."}], speak="All done - typed hello."),
        ]
        win.voice_input.setPlainText("Please do it again")
        win.voice_send_btn.click()
        wait_until(lambda: win._task_active.is_set() or any("All done" in t for t in tts_calls), 8, "second voice task start")
        wait_until(lambda: not win._task_active.is_set() and any("All done" in t for t in tts_calls), 15, "success summary still spoken")
        assert len(failed_lines()) == 1, [w.text() for w in failed_lines()]   # only the first task's line
    finally:
        for n, v in orig_local.items():
            setattr(local_speech, n, v)
        voice_mod.MicStream = orig_mic
        agent_mod.capture_screen = orig_capture
        st.chat_image_error_status = 0
        st.openai_replies = []
        close_window(win)

    # ---------- (b) Gemini Live: the error is kept out of the model's context -----------------
    live = MockLiveServer().start()
    orig_ws = voice_mod.gemini_ws_url
    voice_mod.gemini_ws_url = lambda base, key: orig_ws(live.ws_base, key)
    voice_mod.MicStream = FakeMic
    agent_mod.capture_screen = lambda max_width=1400: vision.Capture(
        jpeg=GOOD_JPEG, width=1280, height=720, rect=(0, 0, 1280, 720))
    FakeMic.instances.clear()
    detail = "trace-marker-7319"      # provider detail that must never be echoed into the Live session
    win2, fake2, cfg2 = make_window(
        mock, provider="gemini", base_url=mock.gemini_base, api_key=GEMINI_KEY, native_gemini=True,
        model="auto", voice_mode="auto", gemini_voice="Puck", pause_on_mouse=False, max_steps=8,
    )
    try:
        wait_idle(win2)
        wait_until(lambda: win2._cached_models(), 6, "gemini models fetched")
        win2.show_page("voice")
        pump(60)
        win2.voice_toggle_btn.click()
        wait_until(lambda: win2.voice.live_connected() and win2._voice_state == "listening", 10, "live connect")
        pump(100)
        # The Live system prompt tells the model to never read error details aloud.
        sys_prompt = live.setups[0]["setup"]["systemInstruction"]["parts"][0]["text"]
        assert "NEVER read, list or describe the error aloud" in sys_prompt, sys_prompt[-600:]

        # The Live model asks for a desktop task; the agent's first step is rejected by the provider.
        live.emit_tool_on_text = True
        live._tool_sent = False
        live.tool_task = "open notepad and type hello"
        live.text_replies = ["Sorry, that didn't work."]
        st.gemini_fail = [(400, f"API key not valid ({detail}). Please pass a valid API key.")]
        n_ctx = len([c for c in live.client_contents if str(c["turns"][0]["parts"][0].get("text") or "").startswith("[COMPUTER_TASK_RESULT]")])
        n_started = len([t for t in _infos(win2.voice_feed) if "Voice started a computer task" in t])
        win2.voice_input.setPlainText("Open Notepad and type hello")
        win2.voice_send_btn.click()
        wait_until(lambda: len([t for t in _infos(win2.voice_feed) if "Voice started a computer task" in t]) > n_started, 6, "live tool → task start")
        assert win2._task_source == "live", win2._task_source

        def live_failed() -> list[InfoLine]:
            return [w for w in win2.voice_feed.items() if isinstance(w, InfoLine) and w.text().startswith("Task failed:")]

        wait_until(lambda: bool(live_failed()) and not win2._task_active.is_set(), 20, "live task failure shown as text")
        wake = [str(c["turns"][0]["parts"][0].get("text") or "") for c in live.client_contents
                if str(c["turns"][0]["parts"][0].get("text") or "").startswith("[COMPUTER_TASK_RESULT]")][n_ctx:]
        assert len(wake) == 1 and "status=failed" in wake[0] and "steps=1" in wake[0], wake
        assert detail not in wake[0] and "API key not valid" not in wake[0], f"error details leaked into the Live session: {wake[0]}"
        assert "already shown to the user as text" in wake[0] and "Do NOT read" in wake[0], wake[0]
        # The error is shown as text in the Voice feed...
        lf = live_failed()
        assert len(lf) == 1 and lf[0]._kind == "error" and detail in lf[0].text(), [(w.text(), w._kind) for w in lf]
        # ...the Live model only gives its neutral acknowledgement (or stays silent)...
        wait_until(lambda: any(b.role == "assistant" and b.text() == "Sorry, that didn't work." for b in _bubbles(win2.voice_feed)), 8, "neutral live reply")
        pump(150)
        ai_texts = [b.text() for b in _bubbles(win2.voice_feed) if b.role == "assistant"]
        assert ai_texts[-1] == "Sorry, that didn't work.", ai_texts
        assert not any(detail in t or "Task failed" in t or "API key" in t for t in ai_texts), ai_texts
        shot(win2, "voice_live_error_text")

        win2.voice_toggle_btn.click()
        wait_until(lambda: not win2._voice_online and win2.voice.mode == "off", 6, "live voice stopped")
    finally:
        st.gemini_fail = []
        voice_mod.gemini_ws_url = orig_ws
        voice_mod.MicStream = orig_mic
        agent_mod.capture_screen = orig_capture
        close_window(win2)
        live.stop()


# ----------------------------------------------------------------------------
# Group 5: silent fallback through the GUI (OpenAI-compatible mock) + hotkey
# ----------------------------------------------------------------------------
def test_silent_voice_and_hotkey(mock: MockHTTPServer) -> None:
    st = mock.state
    orig_mic = voice_mod.MicStream
    voice_mod.MicStream = FakeMic
    FakeMic.instances.clear()
    win, fake, cfg = make_window(mock, voice_mode="silent")
    try:
        wait_idle(win)
        wait_until(lambda: win._cached_models(), 6, "models fetched")
        assert win.voice.preferred_mode_for(cfg.as_dict()) == "silent"
        win.show_page("voice")
        pump(60)
        desc = win.engine_desc.text()
        assert desc.startswith("Silent fallback") and "whisper" in desc.lower(), desc
        assert win.orb_state.text() == "Voice is off" and "Silent fallback" in win.orb_sub.text(), win.orb_sub.text()

        win.voice_toggle_btn.click()
        wait_until(lambda: win._voice_online and win._voice_state == "listening" and win._voice_mode == "silent", 8, "silent listening")
        pump(80)
        assert win.orb.state() == "listening" and win.orb_state.text() == "Listening"
        assert win.voice_summary.text().startswith("Silent fallback")
        assert win.listen_btn.isEnabled()
        assert win.control_voice_pill._text == "Listening"

        # Type-to-talk: router JSON → reply → TTS endpoint.
        st.openai_replies = ['{"mode":"chat","reply":"Silent engine here, loud and clear.","task":""}']
        n_speech = len(mock.find("/audio/speech"))
        n_chat = len(mock.find("/chat/completions"))
        win.voice_input.setPlainText("Hello silent engine")
        win.voice_send_btn.click()
        wait_until(lambda: any(b.role == "assistant" and b.text() == "Silent engine here, loud and clear." for b in _bubbles(win.voice_feed)), 10, "silent reply")
        pump(120)
        assert len(mock.find("/chat/completions")) == n_chat + 1
        assert len(mock.find("/audio/speech")) == n_speech + 1, "reply should be spoken via /audio/speech"
        assert win.voice_input.toPlainText() == ""
        user = [b for b in _bubbles(win.voice_feed) if b.role == "user"][-1]
        assert user.text() == "Hello silent engine" and "typed" in user._meta.text().lower(), user._meta.text()
        reply = [b for b in _bubbles(win.voice_feed) if b.role == "assistant"][-1]
        assert reply._meta.text() == "DeskPilot", reply._meta.text()
        shot(win, "voice_silent")

        # Router "computer" mode: a spoken/typed request can start a desktop task.
        st.openai_replies = ['{"mode":"computer","reply":"On it.","task":"Open Notepad and type silent hello"}',
                             _step_json("Type silent hello.", [{"type": "type", "text": "silent hello"}]),
                             _step_json("Done.", [{"type": "done", "message": "Typed it."}], speak="Typed silent hello.")]
        n_speech = len(mock.find("/audio/speech"))
        win.voice_input.setPlainText("Please type silent hello in Notepad")
        win.voice_send_btn.click()
        wait_until(lambda: win._task_active.is_set(), 8, "silent router task start")
        assert win._task_source == "voice"
        wait_until(lambda: not win._task_active.is_set(), 15, "silent task finished")
        pump(250)
        assert ("type", "silent hello") in fake.calls, fake.calls
        assert any("Typed it." == b.text() for b in _bubbles(win.feed) if b.role == "assistant")
        acks = [b for b in _bubbles(win.voice_feed) if b.role == "assistant" and b.text().startswith("On it.")]
        assert acks and "Open Notepad and type silent hello" in acks[-1].text(), [b.text() for b in _bubbles(win.voice_feed)]
        assert any("Voice task started" in t for t in _infos(win.feed)), _infos(win.feed)
        # Both the acknowledgement and the task's spoken summary go through TTS.
        wait_until(lambda: len(mock.find("/audio/speech")) >= n_speech + 2, 6, "ack + task summary spoken")
        shot(win, "voice_silent_task")

        # Engine = Off stops voice immediately.
        win.engine_combo.setCurrentIndex(win.engine_combo.findData("off"))
        pump(300)
        assert cfg.get("voice_mode") == "off" and not win._voice_online
        assert win.orb_state.text() == "Voice is off"
        assert "off" in win.engine_desc.text().lower()
        # Back to the Silent fallback engine -> ready but not started.
        win.engine_combo.setCurrentIndex(win.engine_combo.findData("silent"))
        pump(120)
        assert cfg.get("voice_mode") == "silent" and not win._voice_online
        assert win.engine_desc.text().startswith("Silent fallback")

        # Start again, then the global hotkey event stops everything.
        win.voice_toggle_btn.click()
        wait_until(lambda: win._voice_online, 6, "voice restarted")
        pump(60)
        win.bridge.event.emit("hotkey", {})
        wait_until(lambda: not win._voice_online and win.voice.mode == "off", 6, "hotkey stop")
        pump(80)
        assert any("everything stopped" in t for t in _infos(win.feed)), _infos(win.feed)
        assert win.pill._text == "Ready" and win.orb.state() == "off"
    finally:
        voice_mod.MicStream = orig_mic
        close_window(win)


# ----------------------------------------------------------------------------
# Group 6: failed Gemini Live connect falls back to silent automatically
# ----------------------------------------------------------------------------
def test_live_connect_failure_falls_back(mock: MockHTTPServer) -> None:
    """Gemini Live can't connect: auto falls back to the free on-device speech layer (not paid cloud TTS)."""
    orig_ws = voice_mod.gemini_ws_url
    orig_mic = voice_mod.MicStream
    orig_local = {n: getattr(local_speech, n) for n in ("local_available", "stt_available", "tts_available", "voice_name", "transcribe", "synthesize_wav")}
    tts_calls: list[str] = []
    # Port 9 (discard) on localhost refuses immediately → LiveSession connect_failed.
    voice_mod.gemini_ws_url = lambda base, key: "ws://127.0.0.1:9/v1beta/models/gemini-4-live:didFail"
    voice_mod.MicStream = FakeMic
    FakeMic.instances.clear()
    local_speech.local_available = lambda: True
    local_speech.stt_available = lambda: True
    local_speech.tts_available = lambda: True
    local_speech.voice_name = lambda: "Microsoft Zira Desktop"
    local_speech.transcribe = lambda wav, on_status=None: "are you there"
    def fake_synth(text, voice="auto"):
        tts_calls.append(text)
        return b"RIFF" + b"\x00" * 60
    local_speech.synthesize_wav = fake_synth
    win, fake, cfg = make_window(
        mock, provider="gemini", base_url=mock.gemini_base, api_key=GEMINI_KEY, native_gemini=True,
        model="auto", voice_mode="auto",
    )
    # Complete clip playback immediately so the reply turn finishes (and no thread waits 120 s).
    win.clip_player.play = lambda data, fmt, on_done=None: on_done and on_done()  # type: ignore[method-assign]
    try:
        wait_idle(win)
        wait_until(lambda: win._cached_models(), 6, "gemini models fetched")
        win.show_page("voice")
        pump(40)
        assert win.voice.preferred_mode_for(cfg.as_dict()) == "live"
        win.voice_toggle_btn.click()
        wait_until(lambda: win._voice_online and win._voice_mode == "local" and win._voice_state == "listening", 10, "fallback to local")
        pump(120)
        infos = _infos(win.voice_feed)
        assert any("switching to local voice" in t.lower() for t in infos), infos
        assert win.orb.state() == "listening" and win.orb_state.text() == "Listening"
        assert win.voice_summary.text().startswith("Local voice"), win.voice_summary.text()
        assert win.voice_toggle_btn.text() == "Stop voice"
        assert "Local voice" in win.orb_sub.text(), win.orb_sub.text()
        # The fallback engine works: typed text gets a Gemini mock reply spoken on-device.
        n_speech = len(mock.find(":generateContent"))
        win.voice_input.setPlainText("Are you there?")
        win.voice_send_btn.click()
        wait_until(lambda: any(b.role == "assistant" and "Hello from mock Gemini" in b.text() for b in _bubbles(win.voice_feed)), 10, "fallback reply")
        wait_until(lambda: len(tts_calls) >= 1, 5, "local speech for the reply")
        pump(80)
        assert len(mock.find(":generateContent")) == n_speech + 1, "only the chat request, no cloud TTS/STT call"
        shot(win, "voice_fallback")

        win.voice_toggle_btn.click()
        wait_until(lambda: not win._voice_online and win.voice.mode == "off", 6, "fallback stopped")
        assert win.orb.state() == "off"
    finally:
        for n, v in orig_local.items():
            setattr(local_speech, n, v)
        voice_mod.gemini_ws_url = orig_ws
        voice_mod.MicStream = orig_mic
        close_window(win)


# ----------------------------------------------------------------------------
# Group 6b: auto picks the local voice for text-only providers + manual dropdown
# ----------------------------------------------------------------------------
def test_local_voice_auto(mock: MockHTTPServer) -> None:
    st = mock.state
    orig_mic = voice_mod.MicStream
    orig_local = {n: getattr(local_speech, n) for n in ("local_available", "stt_available", "tts_available", "voice_name", "transcribe", "synthesize_wav")}
    tts_calls: list[str] = []
    voice_mod.MicStream = FakeMic
    FakeMic.instances.clear()
    local_speech.local_available = lambda: True
    local_speech.stt_available = lambda: True
    local_speech.tts_available = lambda: True
    local_speech.voice_name = lambda: "Microsoft Zira Desktop"
    local_speech.transcribe = lambda wav, on_status=None: "hello local voice"
    def fake_synth(text, voice="auto"):
        tts_calls.append(text)
        return b"RIFF" + b"\x00" * 60
    local_speech.synthesize_wav = fake_synth
    win, fake, cfg = make_window(mock)      # custom OpenAI-compatible provider, voice_mode = auto
    # Complete clip playback immediately so the reply turn finishes (and no thread waits 120 s).
    win.clip_player.play = lambda data, fmt, on_done=None: on_done and on_done()  # type: ignore[method-assign]
    try:
        wait_idle(win)
        wait_until(lambda: win._cached_models(), 6, "models fetched")
        assert win.voice.preferred_mode_for(cfg.as_dict()) == "local", "text-only provider + auto => local speech"
        win.show_page("voice")
        pump(60)
        desc = win.engine_desc.text()
        assert desc.startswith("Local voice") and "on-device" in desc.lower(), desc
        assert win.engine_combo.currentData() == "auto"
        assert "Local voice" in win.orb_sub.text(), win.orb_sub.text()
        assert win.control_voice_pill._text == "Ready"

        win.voice_toggle_btn.click()
        wait_until(lambda: win._voice_online and win._voice_state == "listening" and win._voice_mode == "local", 8, "local listening")
        pump(100)
        assert win.orb.state() == "listening" and win.orb_state.text() == "Listening"
        assert win.voice_summary.text().startswith("Local voice"), win.voice_summary.text()
        assert win.listen_btn.isEnabled() and win.control_voice_pill._text == "Listening"
        assert win.pill._text == "Listening", win.pill._text

        # Type-to-talk: router JSON -> reply -> on-device TTS, zero cloud speech calls.
        st.openai_replies = ['{"mode":"chat","reply":"Local engine here, crystal clear.","task":""}']
        n_audio = len(mock.find("/audio/speech")) + len(mock.find("/audio/transcriptions"))
        n_chat = len(mock.find("/chat/completions"))
        win.voice_input.setPlainText("Hello local engine")
        win.voice_send_btn.click()
        wait_until(lambda: any(b.role == "assistant" and b.text() == "Local engine here, crystal clear." for b in _bubbles(win.voice_feed)), 10, "local reply")
        wait_until(lambda: len(tts_calls) >= 1, 5, "local TTS called")
        pump(100)
        assert len(mock.find("/chat/completions")) == n_chat + 1
        assert len(mock.find("/audio/speech")) + len(mock.find("/audio/transcriptions")) == n_audio, \
            "local engine must not call paid provider speech endpoints"
        assert "Local engine here, crystal clear." in tts_calls, tts_calls
        user = [b for b in _bubbles(win.voice_feed) if b.role == "user"][-1]
        assert user.text() == "Hello local engine" and "typed" in user._meta.text().lower(), user._meta.text()
        reply = [b for b in _bubbles(win.voice_feed) if b.role == "assistant"][-1]
        assert reply._meta.text() == "DeskPilot", reply._meta.text()
        wait_until(lambda: win.control_voice_pill._text == "Listening", 5, f"local pill back to Listening (state={win._voice_state!r}, pill={win.control_voice_pill._text!r})")
        shot(win, "voice_local")

        # Manual dropdown: Local -> Silent fallback (cloud speech) restarts the engine in that mode.
        win.engine_combo.setCurrentIndex(win.engine_combo.findData("silent"))
        wait_until(lambda: cfg.get("voice_mode") == "silent" and win._voice_online and win._voice_mode == "silent" and win._voice_state == "listening", 8, "switch to cloud silent")
        pump(100)
        assert win.engine_desc.text().startswith("Silent fallback"), win.engine_desc.text()
        tts_before = len(tts_calls)
        n_speech = len(mock.find("/audio/speech"))
        st.openai_replies = ['{"mode":"chat","reply":"Cloud voice here.","task":""}']
        win.voice_input.setPlainText("Hello cloud engine")
        win.voice_send_btn.click()
        wait_until(lambda: any(b.role == "assistant" and b.text() == "Cloud voice here." for b in _bubbles(win.voice_feed)), 10, "cloud reply")
        wait_until(lambda: len(mock.find("/audio/speech")) == n_speech + 1, 8, "cloud TTS called")
        assert len(tts_calls) == tts_before, "cloud silent mode must not use the local synth"

        # ...and back to Local voice explicitly.
        win.engine_combo.setCurrentIndex(win.engine_combo.findData("local"))
        wait_until(lambda: cfg.get("voice_mode") == "local" and win._voice_online and win._voice_mode == "local" and win._voice_state == "listening", 8, "switch back to local")
        pump(100)
        assert win.engine_desc.text().startswith("Local voice") and "on-device" in win.engine_desc.text().lower(), win.engine_desc.text()

        # Off stops voice immediately.
        win.engine_combo.setCurrentIndex(win.engine_combo.findData("off"))
        wait_until(lambda: cfg.get("voice_mode") == "off" and not win._voice_online, 6, "engine off")
        pump(80)
        assert win.orb_state.text() == "Voice is off"
    finally:
        for n, v in orig_local.items():
            setattr(local_speech, n, v)
        voice_mod.MicStream = orig_mic
        close_window(win)


# ----------------------------------------------------------------------------
# Group 7: overlay ripples + banner rendering
# ----------------------------------------------------------------------------
def test_overlay_render() -> None:
    ov = ScreenOverlay(show_ripples=True)
    try:
        ov.resize(960, 320)
        assert ov.show_ripples is True
        assert ov.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        flags = ov.windowFlags()
        assert flags & Qt.WindowType.WindowTransparentForInput
        assert flags & Qt.WindowType.WindowStaysOnTopHint
        # ripple() outside the show path so nothing is shown for real in shots mode.
        ov._geom_ok = True
        ov.show = lambda: None  # type: ignore[method-assign]
        ov.activate = lambda: None  # type: ignore[method-assign]
        ov.ripple(120.5, 80.25, "click")
        assert len(ov._ripples) == 1 and ov._ripples[0].kind == "click"
        ov.clear_ripples()
        assert not ov._ripples
        ov.show_ripples = False
        ov.ripple(10, 10, "click")
        assert not ov._ripples, "ripples disabled → nothing recorded"
        ov.show_ripples = True

        # Render a deterministic frame for visual review.
        if SHOTS_DIR is not None:
            now = time.monotonic()
            ov._banner_alpha = 1.0
            ov._banner_target = 1.0
            ov._ripples = [
                _Ripple(220, 200, now - 0.06, "click", 0.9),
                _Ripple(700, 170, now - 0.24, "drag", 0.9),
            ]
            pm = QPixmap(960, 320)
            pm.fill(QColor("#1C2740"))
            p = QPainter(pm)
            # stand-in "desktop" content behind the transparent overlay
            p.fillRect(80, 110, 330, 180, QColor("#F1F5FB"))
            p.fillRect(560, 110, 330, 180, QColor("#F1F5FB"))
            p.setPen(QColor("#94A3B8"))
            p.drawText(100, 135, "window behind the overlay")
            p.drawText(580, 135, "window behind the overlay")
            ov.render(p, QPoint(0, 0))
            p.end()
            path = SHOTS_DIR / "overlay.png"
            assert pm.save(str(path)), path
            print("      shot overlay.png 960x320")
    finally:
        ov.hide()
        ov.deleteLater()
        pump(20)


# ----------------------------------------------------------------------------
# Group 8: Dark / Light theme switch
# ----------------------------------------------------------------------------
def test_theme_switch() -> None:
    global APP
    APP = QApplication.instance() or QApplication(sys.argv[:1])
    T.apply_theme(APP, "dark")
    _CFG_N[0] += 1
    cfg = Config(path=TMP / f"cfg_{_CFG_N[0]}.json")
    win = MainWindow(cfg=cfg, actuator=FakeActuator(), autostart_voice=False, enable_hotkey=False)
    win.player.feed = lambda pcm, rate=24000: None              # type: ignore[method-assign]
    win.player.interrupt = lambda: None                          # type: ignore[method-assign]
    if SHOTS_DIR is not None:
        win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    win.resize(1260, 830)
    win.show()
    pump(120)
    try:
        assert T.theme_name() == "dark" and win.theme_switch.theme() == "dark"
        btn_dark, btn_light = win.theme_switch._btns["dark"], win.theme_switch._btns["light"]
        assert btn_dark.isChecked() and not btn_light.isChecked()
        assert T.ACCENT == "#FAFAFA" and T.BG == "#09090B"
        before = win.run_btn.icon().pixmap(17, 17).toImage()

        # Switch to the light theme: palette, stylesheet, config and every role-bound icon follow.
        # The change crossfades: a click-through snapshot of the old theme fades out on top.
        btn_light.click()
        fade = getattr(win, "_theme_fade", None)
        assert fade is not None and fade.isVisible(), "the old theme should crossfade out"
        assert fade.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        pump(200)
        assert T.theme_name() == "light" and T.is_light()
        assert T.ACCENT == "#111113" and T.BG == "#F3F3F4" and T.color("accent") == "#111113"
        assert cfg.get("theme") == "light"
        assert win.theme_switch.theme() == "light" and btn_light.isChecked() and not btn_dark.isChecked()
        after = win.run_btn.icon().pixmap(17, 17).toImage()
        assert before != after, "the primary button icon must be re-coloured for the light theme"
        assert APP.styleSheet() == T.build_qss() and "#F3F3F4" in APP.styleSheet()

        # Light-theme screenshots for visual review.
        win.show_page("control")
        pump(60)
        shot(win, "control_empty_light")
        win.show_page("settings")
        pump(60)
        shot(win, "settings_light")
        sa = win._pages["settings"].findChild(QScrollArea)
        assert sa is not None
        sa.verticalScrollBar().setValue(sa.verticalScrollBar().maximum())
        pump(80)
        shot(win, "settings_light_bottom")
        sa.verticalScrollBar().setValue(0)
        win.show_page("voice")
        pump(60)
        shot(win, "voice_empty_light")
        # An active voice state: accent disc + filled mic button in the light palette.
        win._voice_online, win._voice_state, win._voice_mode = True, "listening", "silent"
        win._sync_voice_ui()
        pump(120)
        assert win.quick_mic_btn.property("listening") == "true" and win.voice_toggle_btn.text() == "Stop voice"
        shot(win, "voice_listening_light")
        win._voice_online, win._voice_state, win._voice_mode = False, "off", "off"
        win._sync_voice_ui()
        win.show_page("help")
        pump(60)
        shot(win, "help_light")

        # The choice is stored, so a fresh Config sees it.
        assert Config(path=cfg.path).get("theme") == "light"

        # The fade is over by now (it paints nothing once its wall-clock time has passed).
        assert fade._alpha() == 0.0, "the old-theme fade should have finished"

        # And back to dark, with a fresh fade in the other direction.
        btn_dark.click()
        fade2 = getattr(win, "_theme_fade", None)
        assert fade2 is not None and fade2 is not fade and fade2.isVisible()
        pump(200)
        assert T.theme_name() == "dark" and not T.is_light()
        assert T.ACCENT == "#FAFAFA" and T.BG == "#09090B"
        assert cfg.get("theme") == "dark" and btn_dark.isChecked() and not btn_light.isChecked()
        again = win.run_btn.icon().pixmap(17, 17).toImage()
        assert again == before, "icons must return to their dark-theme colours"
        # Clicking the already-active option changes nothing.
        btn_dark.click()
        pump(40)
        assert T.theme_name() == "dark" and cfg.get("theme") == "dark"
    finally:
        win.retheme("dark")
        T.apply_theme(APP, "dark")
        close_window(win)


# ----------------------------------------------------------------------------
# Group 9: recovery from a stale single-instance lock
# ----------------------------------------------------------------------------
def test_stale_lock_recovery() -> None:
    from PySide6.QtCore import QLockFile
    from app import main as app_main

    lock_path = TMP / "deskpilot.lock"
    lock_path.unlink(missing_ok=True)
    # A lock left behind by a process that no longer exists (crashed / was killed).
    lock_path.write_text("999999\nDeskPilot\nSOMEHOST\n0\n", encoding="utf-8")
    assert app_main._lock_pid(lock_path) == 999999
    assert app_main._lock_pid(TMP / "missing.lock") is None
    assert app_main._pid_is_running(os.getpid()) is True
    assert app_main._pid_is_running(999999) is False

    lock = QLockFile(str(lock_path))
    lock.setStaleLockTime(0)
    assert not lock.tryLock(50), "a leftover lock file blocks the first attempt (this is what went wrong)"
    owner = app_main._lock_pid(lock_path)
    if owner is not None and not app_main._pid_is_running(owner):
        lock.removeStaleLockFile()
    assert lock.tryLock(50), "the stale lock must be cleared when its owner is gone"

    # A lock held by a live process is respected: no stealing from a running instance.
    other = QLockFile(str(TMP / "other.lock"))
    other.setStaleLockTime(0)
    assert other.tryLock(50)
    contend = QLockFile(str(TMP / "other.lock"))
    contend.setStaleLockTime(0)
    assert not contend.tryLock(50)
    assert app_main._pid_is_running(app_main._lock_pid(TMP / "other.lock")) is True
    other.unlock()
    lock.unlock()


# ----------------------------------------------------------------------------
# Group 10: a task can never leave the app stuck on "busy"
# ----------------------------------------------------------------------------
def test_task_lifecycle_safety(mock: MockHTTPServer) -> None:
    from app.config import data_dir

    st = mock.state
    win, fake, cfg = make_window(mock, pause_on_mouse=False)
    try:
        wait_idle(win)
        wait_until(lambda: win._cached_models(), 6, "models fetched")
        win.cfg.set("model", "gpt-4o")

        # ---- 1) start_task fails after the busy flag was set --------------------------------
        orig_pill = win._update_pill
        boom = {"armed": True}

        def flaky_pill():
            if boom["armed"]:
                boom["armed"] = False
                raise RuntimeError("simulated UI failure while starting")
            return orig_pill()

        win._update_pill = flaky_pill  # type: ignore[method-assign]
        ok = win.start_task("Open Notepad", source="live")
        win._update_pill = orig_pill  # type: ignore[method-assign]
        pump(40)
        assert ok is False, "start_task must report failure instead of pretending the task started"
        assert not win._task_active.is_set(), "busy flag left set after a failed start (the original bug)"
        assert win._worker is None
        assert win.run_btn.text() == "Run" and win.pill._state == "idle", (win.run_btn.text(), win.pill._text)
        infos = _infos(win.feed)
        assert any("Couldn't start the task" in t and "simulated UI failure" in t for t in infos), infos[-4:]
        log_text = (data_dir() / "error.log").read_text(encoding="utf-8") if (data_dir() / "error.log").exists() else ""
        assert "start_task failed" in log_text, "the failure must be written to error.log (windowed exe has no console)"

        # ...and the very next task starts and finishes normally (no restart needed).
        st.openai_replies = [_step_json("done", [{"type": "done", "message": "Hello there."}])]
        win.composer.setPlainText("Say hello")
        win.run_btn.click()
        wait_until(lambda: win._task_active.is_set(), 3, "second task start")
        wait_until(lambda: not win._task_active.is_set(), 10, "second task finish")
        pump(80)
        assert win.run_btn.text() == "Run" and win.pill._state == "idle"
        assert any("Hello there." in b.text() for b in _bubbles(win.feed)), [b.text() for b in _bubbles(win.feed)]

        # ---- 2) worker vanished without reporting back -> watchdog clears the flag -----------
        win._task_active.set()
        win._task_source = "live"
        win._task_text = "ghost task"
        win._worker = None
        win._dead_worker_ticks = 0
        win._set_run_button(True)
        win._check_task_worker()
        assert win._task_active.is_set(), "one tick must not clear the flag (the finished event may still be queued)"
        win._check_task_worker()
        pump(40)
        assert not win._task_active.is_set(), "watchdog must clear a stuck busy flag"
        assert win.run_btn.text() == "Run" and win.pill._state == "idle"
        assert any("stopped unexpectedly" in t for t in _infos(win.feed)), _infos(win.feed)[-3:]
        assert "without reporting back" in (data_dir() / "error.log").read_text(encoding="utf-8")

        # ---- 3) a live worker is never cleared by the watchdog ------------------------------
        st.openai_replies = [
            _step_json("waiting", [{"type": "wait", "ms": 400}]),
            _step_json("done", [{"type": "done", "message": "Waited."}]),
        ]
        win.composer.setPlainText("Wait a moment")
        win.run_btn.click()
        wait_until(lambda: win._task_active.is_set(), 3, "third task start")
        win._check_task_worker()
        win._check_task_worker()
        assert win._task_active.is_set() and win._worker is not None and win._worker.is_alive(), "watchdog cleared a live task"
        wait_until(lambda: not win._task_active.is_set(), 10, "third task finish")
        pump(60)
        assert any("Waited." in b.text() for b in _bubbles(win.feed))

        # ---- 4) voice "busy" is only reported while a task is genuinely running -------------
        assert win.voice.task_running() is False
        win._task_active.set()
        assert win.voice.task_running() is True
        win._task_active.clear()
    finally:
        try:
            win._update_pill = orig_pill  # type: ignore[method-assign]
        except Exception:
            pass
        close_window(win)


# ----------------------------------------------------------------------------
# Group 11: the API key is never echoed on screen; model auto-switch is saved
# ----------------------------------------------------------------------------
def test_key_never_shown_and_model_switch(mock: MockHTTPServer) -> None:
    from PySide6.QtWidgets import QLabel
    from test_core import GEMINI_KEY, OPENAI_KEY

    def leaked(win: MainWindow, key: str) -> list[str]:
        # Any distinctive chunk of the key (first/last/middle) showing up in a label is a leak.
        frags = [key, key[:8], key[6:14], key[-14:-6], key[-6:]]
        bad: list[str] = []
        for w in [win.chip_sub, win.key_hint_label] + list(win.findChildren(QLabel)):
            try:
                t = w.text()
            except Exception:
                continue
            if any(f and f in t for f in frags):
                bad.append(t)
        return bad

    win, fake, cfg = make_window(mock, pause_on_mouse=False)
    try:
        wait_idle(win)
        # OpenAI-compatible provider with a saved key
        assert win.chip_sub.text() == "Key saved · OpenAI-compatible", win.chip_sub.text()
        assert win.key_hint_label.text() == "API key saved — encrypted with Windows DPAPI for your account only.", win.key_hint_label.text()
        assert not leaked(win, OPENAI_KEY), leaked(win, OPENAI_KEY)
        assert not leaked(win, cfg.api_key()), leaked(win, cfg.api_key())
        assert win.chip_sub.toolTip() and "encrypted" in win.chip_sub.toolTip().lower()

        # ---- model auto-switch warning from the agent is persisted --------------------------
        win.cfg.set("model", "gemini-3.8-flash")
        win._refresh_model_combos()
        win._task_active.set()
        win._on_agent_event("warning", {
            "message": "gemini-3.8-flash isn't available (quota or rate limit reached) — switched to gemini-3.6-flash.",
            "model_from": "gemini-3.8-flash", "model_to": "gemini-3.6-flash",
        })
        pump(40)
        assert win.cfg.get("model") == "gemini-3.6-flash"
        assert Config(path=cfg.path).get("model") == "gemini-3.6-flash", "switched model must be saved to disk"
        assert win.model_combo.currentData() == "gemini-3.6-flash"
        assert win._task_active.is_set(), "a warning must not end the task"
        assert any("switched to gemini-3.6-flash" in t for t in _infos(win.feed)), _infos(win.feed)[-3:]
        win._task_active.clear()
    finally:
        close_window(win)

    # Native Gemini provider with a saved key
    win2, fake2, cfg2 = make_window(mock, provider="gemini", native_gemini=True, base_url=mock.gemini_base,
                                    api_key=GEMINI_KEY, voice_mode="silent")
    try:
        wait_idle(win2)
        assert win2.chip_sub.text() == "Key saved · native Gemini", win2.chip_sub.text()
        assert win2.chip_title.text() == "Google Gemini", win2.chip_title.text()
        assert "API key saved" in win2.key_hint_label.text() and "DPAPI" in win2.key_hint_label.text()
        bad = leaked(win2, GEMINI_KEY)
        assert not bad, f"API key fragment shown in the UI: {bad}"
    finally:
        close_window(win2)


# ----------------------------------------------------------------------------
# Group 15: message field grows with wrapped text (never hides what you type)
# ----------------------------------------------------------------------------
def test_composer_grows_with_text(mock: MockHTTPServer) -> None:
    win, _fake, _cfg = make_window(mock)
    try:
        for name, w, page, cap in (("voice", win.voice_input, "voice", 92), ("control", win.composer, "control", 96)):
            win.show_page(page)
            pump(120)
            assert w.height() == 46, f"{name}: idle field should be 46 px, got {w.height()}"
            assert w.verticalScrollBar().maximum() == 0, f"{name}: idle field must not scroll"
            assert not w.verticalScrollBar().isVisible(), f"{name}: idle field shows a stray scrollbar"
            # A message that wraps onto a second line: the field grows and still shows everything.
            text = ""
            for _ in range(60):
                text += "wrapping words here now "
                w.setPlainText(text)
                pump(20)
                if w.document().lastBlock().lineCount() >= 2:
                    break
            lines = w.document().lastBlock().lineCount()
            assert lines == 2, f"{name}: test text wrapped to {lines} lines instead of 2"
            h2 = w.height()
            assert 46 < h2 < cap, f"{name}: two wrapped lines should grow the field (got {h2} px, cap {cap})"
            assert w.verticalScrollBar().maximum() == 0, f"{name}: two wrapped lines should fit without scrolling"
            assert w._document_pixels() <= w.viewport().height(), f"{name}: wrapped text is taller than the visible field"
            shot(win, f"composer_{name}_wrapped")
            # A very long message caps the height and scrolls with the cursor instead of hiding it.
            w.setPlainText("many words that wrap over and over again " * 40)
            w.moveCursor(QTextCursor.MoveOperation.End)      # as if typed at the end
            pump(80)
            assert w.height() == cap, f"{name}: long text should cap at {cap} px, got {w.height()}"
            sb = w.verticalScrollBar()
            assert sb.maximum() > 0 and sb.value() > 0, f"{name}: long text should scroll to the cursor"
            assert sb.value() == sb.maximum(), f"{name}: the end being typed should be visible (scroll {sb.value()}/{sb.maximum()})"
            # Clearing after Send shrinks it back to one line with no leftover scrollbar...
            w.setPlainText("")
            pump(60)
            assert w.height() == 46 and w.verticalScrollBar().maximum() == 0, f"{name}: field should shrink back to 46 px after Send"
            assert not w.verticalScrollBar().isVisible(), f"{name}: stray scrollbar returned after clearing"
            # ...and the next message typed shows up again.
            w.setPlainText("typed after clearing")
            pump(40)
            assert w.height() == 46 and w.toPlainText() == "typed after clearing"
            w.setPlainText("")
            pump(40)
        # A narrower window wraps earlier, so the field must re-fit on resize.
        win.show_page("voice")
        pump(80)
        win.resize(1000, 760)
        pump(180)
        w = win.voice_input
        w.setPlainText("narrow window wrapping test " * 6)
        pump(80)
        assert w.document().lastBlock().lineCount() >= 2, "narrow-window text should wrap"
        assert w.height() > 46, f"narrow window: wrapped text should grow the field, got {w.height()}"
        assert w.height() == w._max_height or w._document_pixels() <= w.viewport().height(), "narrow window: typed text is cut off"
        w.setPlainText("")
        pump(60)
        assert w.height() == 46, f"narrow window: field should shrink back after clearing, got {w.height()}"
    finally:
        close_window(win)


# ----------------------------------------------------------------------------
def main() -> int:
    mock = MockHTTPServer().start()
    groups = [
        ("window basics + empty pages", lambda: test_window_basics()),
        ("settings, models, connection", lambda: test_settings_and_models(mock)),
        ("typed task flow (OpenAI-compatible)", lambda: test_typed_task_flow(mock)),
        ("Gemini Live voice + tool task", lambda: test_live_voice_flow(mock)),
        ("message typed while Live connects is queued + sent", lambda: test_live_connecting_queues_typed_message(mock)),
        ("voice task errors shown as text, never spoken", lambda: test_voice_task_error_is_text_only(mock)),
        ("silent voice + hotkey", lambda: test_silent_voice_and_hotkey(mock)),
        ("Live connect failure -> local voice fallback", lambda: test_live_connect_failure_falls_back(mock)),
        ("auto local voice for text-only providers + dropdown", lambda: test_local_voice_auto(mock)),
        ("overlay ripples + banner", lambda: test_overlay_render()),
        ("dark / light theme switch", lambda: test_theme_switch()),
        ("stale lock recovery", lambda: test_stale_lock_recovery()),
        ("task lifecycle safety (never stuck busy)", lambda: test_task_lifecycle_safety(mock)),
        ("API key never shown + model auto-switch saved", lambda: test_key_never_shown_and_model_switch(mock)),
        ("message field grows with wrapped text", lambda: test_composer_grows_with_text(mock)),
    ]
    passed = 0
    failed: list[tuple[str, str]] = []
    try:
        for name, fn in groups:
            t0 = time.monotonic()
            try:
                fn()
                passed += 1
                print(f"PASS  {name}  ({time.monotonic() - t0:.2f}s)", flush=True)
            except Exception as exc:  # noqa: BLE001
                tb = traceback.format_exc()
                failed.append((name, tb))
                print(f"FAIL  {name}  ({time.monotonic() - t0:.2f}s): {exc}", flush=True)
                print(tb, flush=True)
    finally:
        mock.stop()
    print(f"\n{passed}/{len(groups)} GUI test groups passed", flush=True)
    if SHOTS_DIR is not None:
        print(f"Screenshots: {SHOTS_DIR}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
