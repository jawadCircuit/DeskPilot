"""Help page content (static, built from small cards)."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QScrollArea, QVBoxLayout, QWidget

from . import theme as T
from .widgets import Card, PageHeader, bind_pixmap, hbox, label, vbox


def _step(num: int, title: str, body: str) -> QWidget:
    w = QWidget()
    h = hbox(w, (0, 0, 0, 0), 12)
    badge = QLabel(str(num))
    badge.setObjectName("stepBadge")
    badge.setFixedSize(26, 26)
    badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
    h.addWidget(badge, 0, Qt.AlignmentFlag.AlignTop)
    col = QWidget()
    v = vbox(col, (0, 0, 0, 0), 2)
    v.addWidget(label(title, "fieldLabel", wrap=True))
    v.addWidget(label(body, "fieldHint", wrap=True))
    h.addWidget(col, 1)
    return w


def _bullet(icon: str, color: str, title: str, body: str) -> QWidget:
    """A titled paragraph with an icon.  ``color`` is a palette role ("amber", "red"…) or hex."""
    w = QWidget()
    h = hbox(w, (0, 0, 0, 0), 10)
    ic = QLabel()
    bind_pixmap(ic, icon, color, 17)
    h.addWidget(ic, 0, Qt.AlignmentFlag.AlignTop)
    col = QWidget()
    v = vbox(col, (0, 0, 0, 0), 2)
    v.addWidget(label(title, "fieldLabel", wrap=True))
    v.addWidget(label(body, "fieldHint", wrap=True))
    h.addWidget(col, 1)
    return w


def build_help_page(parent: QWidget | None = None) -> QWidget:
    page = QWidget(parent)
    outer = vbox(page, (0, 0, 0, 0), 0)
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QScrollArea.Shape.NoFrame)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    inner = QWidget()
    v = vbox(inner, (0, 0, 14, 10), 14)

    v.addWidget(PageHeader("Help", "Quick start, safety and troubleshooting for DeskPilot."))

    # ---- Quick start -------------------------------------------------------
    card = Card()
    card.add_header("Quick start", "Three steps to a working copilot", icon="spark")
    card.lay.addWidget(_step(1, "Connect a provider",
                             "Open Settings, pick Google Gemini (recommended — it unlocks native vision, real-time Gemini Live voice and speech) "
                             "or any OpenAI-compatible provider, paste your API key and press Test connection. The key is stored encrypted with Windows DPAPI."))
    card.lay.addWidget(_step(2, "Give it a task",
                             "On the Control page, type what you want in plain English and press Enter — for example “Open Notepad and type a short poem”. "
                             "DeskPilot takes a screenshot, decides the next step, then glides the mouse, clicks and types. Several actions run per step, "
                             "and it checks the screen again after each one."))
    card.lay.addWidget(_step(3, "Or just talk",
                             "On the Voice page press Start voice and just talk. With a Gemini key DeskPilot speaks over a real-time Gemini Live "
                             "session; with any other provider it automatically switches to the free on-device voice: microphone → speech-to-text "
                             "(Vosk) → reply → Windows text-to-speech. The small recognition model downloads once the first time. “Listen once” is push-to-talk."))
    v.addWidget(card)

    # ---- Safety ------------------------------------------------------------
    card = Card()
    card.add_header("Staying in control", "DeskPilot is designed to hand control back instantly", icon="shield")
    card.lay.addWidget(_bullet("mouse", "accent_soft", "Move the mouse to take over",
                               "If the cursor drifts away from where DeskPilot put it (you touched the mouse), the current run pauses at once and control is yours."))
    card.lay.addWidget(_bullet("stop", "red", "Ctrl+Alt+Q stops everything",
                               "The global emergency hotkey works from any window. The Stop button on the Control page and the word “stop” in voice mode do the same."))
    card.lay.addWidget(_bullet("eye", "muted", "Watch the live view",
                               "Every screenshot the agent looks at is shown in the Live view card. Click ripples and a control banner on the desktop show what is happening; both can be turned off in Settings."))
    card.lay.addWidget(_bullet("alert", "amber", "Mind what it can reach",
                               "DeskPilot types and clicks like you would. Avoid running tasks that confirm payments, delete files or change account security unless you are watching."))
    v.addWidget(card)

    # ---- Voice modes -------------------------------------------------------
    card = Card()
    card.add_header("How voice works", "Three engines, one switch", icon="mic")
    card.lay.addWidget(_bullet("spark", "accent_soft", "Gemini Live",
                               "A single real-time WebSocket session to Gemini: you speak, it answers with natural speech and can call the computer-use tool to run "
                               "desktop tasks while you keep talking. Needs a Google AI Studio key with the native Gemini toggle on."))
    card.lay.addWidget(_bullet("wave", "accent_soft", "Local voice",
                               "Used automatically when Gemini Live isn't available (another provider, model retired, quota). Speech is transcribed on your PC with "
                               "Vosk, a small router decides whether to chat or start a computer task, and the reply is spoken by a Windows voice — nothing is sent to "
                               "the provider for speech. The recognition model downloads once (about 40 MB) on first use; the chat model still needs an API key."))
    card.lay.addWidget(_bullet("wave", "muted", "Silent fallback",
                               "Cloud speech through your provider, picked in the engine menu on the Voice page (or automatic if the on-device engine isn't available in "
                               "a build). Speech is transcribed, a small router decides whether to chat or start a computer task, and the reply is spoken if the provider "
                               "has a text-to-speech endpoint — otherwise you get text."))
    card.lay.addWidget(_bullet("keyboard", "dim", "Type to talk",
                               "The input under the transcript sends typed text through whichever voice engine is active, so you can use voice features without a microphone."))
    v.addWidget(card)

    # ---- Troubleshooting ---------------------------------------------------
    card = Card()
    card.add_header("Troubleshooting", "Common issues and quick fixes", icon="info")
    card.lay.addWidget(_bullet("key", "amber", "“Gemini needs a Google AI Studio API key”",
                               "Gemini keys start with “AIza”. Create one at aistudio.google.com/apikey and paste it under Settings → API key. "
                               "For other providers turn the native Gemini toggle off and paste that provider's key instead."))
    card.lay.addWidget(_bullet("refresh", "amber", "“model not found” or “no models”",
                               "Press Fetch models in Settings after changing provider, base URL or key, then pick a vision-capable model in the Models card. "
                               "Older or retired model names return 404 — the list always shows what your key can actually use."))
    card.lay.addWidget(_bullet("mic", "amber", "Voice doesn't hear me",
                               "Check Windows Settings → Privacy → Microphone and make sure a default input device exists. You can always keep using Type to talk; "
                               "the agent itself needs no microphone at all."))
    card.lay.addWidget(_bullet("speaker", "amber", "No sound from replies",
                               "In Local voice mode replies use a Windows voice — make sure one is installed under Windows Settings → Time & language → Speech. "
                               "In the Silent fallback, some OpenAI-compatible servers have no /audio/speech endpoint; DeskPilot detects this after a few tries and "
                               "silently keeps answering in text."))
    card.lay.addWidget(_bullet("info", "muted", "Where settings live",
                               "%APPDATA%\\DeskPilot\\config.json. The API key inside is encrypted for your Windows user only; deleting the file resets everything."))
    v.addWidget(card)

    v.addStretch(1)
    scroll.setWidget(inner)
    outer.addWidget(scroll)
    return page
