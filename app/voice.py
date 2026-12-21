"""Voice engines.

* LiveVoice   - Gemini Live API over WebSocket: real-time, interruptible speech in
                and out with function calling into the desktop agent.
* SilentVoice - works with ANY API key: microphone -> speech-to-text -> LLM/router
                -> optional text-to-speech; degrades to text-only ("silent") if the
                provider has no speech endpoints.
* VoiceManager - picks the right engine automatically and exposes one event API.
"""

from __future__ import annotations

import base64
import json
import math
import queue
import re
import ssl
import struct
import threading
import time
from collections import deque
from typing import Any, Callable
from urllib.parse import quote, urlparse

from . import audio_io, local_speech
from .audio_io import AudioUnavailable, ClipPlayer, MicStream, PcmPlayer, SpeechSegmenter
from .config import looks_like_gemini
from .llm import (
    GEMINI_LIVE_PREFS, LLMClient, LLMError, SpeechError, Turn,
    resolve_speech_models, synthesize_speech, transcribe_audio,
)

Emit = Callable[[str, dict[str, Any]], None]

# ----------------------------------------------------------------------------
# Voices
# ----------------------------------------------------------------------------
GEMINI_VOICES: list[tuple[str, str]] = [
    ("Kore", "Firm, confident - great default"),
    ("Zephyr", "Bright and energetic"),
    ("Puck", "Upbeat and playful"),
    ("Charon", "Informative and calm"),
    ("Fenrir", "Excitable and lively"),
    ("Leda", "Youthful and bright"),
    ("Orus", "Firm and assured"),
    ("Aoede", "Breezy and relaxed"),
    ("Callirrhoe", "Easy-going"),
    ("Autonoe", "Bright"),
    ("Enceladus", "Breathy"),
    ("Iapetus", "Clear"),
    ("Umbriel", "Easy-going"),
    ("Algieba", "Smooth and warm"),
    ("Despina", "Smooth"),
    ("Erinome", "Clear"),
    ("Algenib", "Gravelly"),
    ("Rasalgethi", "Informative"),
    ("Laomedeia", "Upbeat"),
    ("Achernar", "Soft"),
    ("Alnilam", "Firm"),
    ("Schedar", "Even"),
    ("Gacrux", "Mature"),
    ("Pulcherrima", "Forward"),
    ("Achird", "Friendly"),
    ("Zubenelgenubi", "Casual"),
    ("Vindemiatrix", "Gentle"),
    ("Sadachbia", "Lively"),
    ("Sadaltager", "Knowledgeable"),
    ("Sulafat", "Warm"),
]

OPENAI_VOICES: list[tuple[str, str]] = [
    ("alloy", "Balanced and neutral"),
    ("ash", "Warm and confident"),
    ("ballad", "Expressive and soft"),
    ("coral", "Friendly and upbeat"),
    ("echo", "Calm and steady"),
    ("fable", "Storyteller, British accent"),
    ("nova", "Bright and energetic"),
    ("onyx", "Deep and authoritative"),
    ("sage", "Calm and measured"),
    ("shimmer", "Soft and clear"),
    ("verse", "Natural and conversational"),
]

TTS_MODEL_HINTS = ("tts",)
STOP_PHRASES = {
    "stop", "stop it", "stop the agent", "stop the task", "cancel", "cancel it", "abort", "abort it",
    "halt", "pause", "pause the agent", "freeze", "wait", "stop stop", "stop now", "stand down",
    "روک", "رکو", "رک جاؤ", "بس", "اسٹاپ", "توقف", "توقف عن ذلك", "قف", "रुको", "रुक जाओ", "बंद करो",
}

LIVE_SYSTEM_PROMPT = """You are DeskPilot Voice, a friendly real-time voice copilot that controls the user's Windows computer.

You can chat naturally and you can operate the desktop with the run_computer_task tool (mouse, keyboard and screen, executed by a vision agent). Always speak in the same language the user uses with you. Keep spoken replies short and natural - one or two sentences unless the user asks for more.

WHEN TO USE run_computer_task:
- Call it whenever the user asks you to DO something on the computer: open or switch apps, search the web, play something, type or edit text, manage files, fill in forms, change settings, take notes, etc.
- Speak ONE very short acknowledgement (like "On it." / "Sure, one moment.") together with the tool call, and give the tool a complete, self-contained task in the user's language, including names, URLs, numbers, exact text to type and any detail the user mentioned earlier in the conversation.
- After the tool returns {"status":"started"}, the task has only STARTED, not finished. Do NOT reply to the tool result and do NOT acknowledge it again - you already acknowledged the request once. Stay silent and wait for the [COMPUTER_TASK_RESULT] message. NEVER say it is done, open, finished, or that anything happened on screen until [COMPUTER_TASK_RESULT] arrives.
- When you receive a message that starts with [COMPUTER_TASK_RESULT], briefly tell the user what happened in their language (success summary, or that you were stopped). Only say the task is complete when that message says status=success; otherwise do not claim it worked. If it says status=failed, the error details are shown to the user as text on screen: NEVER read, list or describe the error aloud - just acknowledge with one short neutral sentence (like "Sorry, that didn't work.") or stay silent. Do not call the tool again for the same request.
- If the user asks you to stop while a task is running, call stop_computer_task immediately and say "Stopped."
- For ordinary questions, explanations, definitions, small talk, or anything that does not need the computer, just answer directly WITHOUT calling any tool.
- Never claim you did something on the computer unless you actually called run_computer_task.
- If the user's request is ambiguous about what to do on screen and guessing could be harmful, ask one short clarifying question first."""

LIVE_TOOLS = [{
    "functionDeclarations": [
        {
            "name": "run_computer_task",
            "description": (
                "Start the desktop agent to carry out a task on the user's Windows computer using the mouse, keyboard "
                "and screenshots. Returns immediately with status 'started'; the final result arrives later as a "
                "[COMPUTER_TASK_RESULT] message. Pass a complete, self-contained instruction."
            ),
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "task": {"type": "STRING", "description": "Clear self-contained instruction for the desktop agent, including all details (names, text, URLs, numbers)."},
                },
                "required": ["task"],
            },
        },
        {
            "name": "stop_computer_task",
            "description": "Immediately stop the desktop agent and give the mouse and keyboard back to the user.",
            "parameters": {"type": "OBJECT", "properties": {}},
        },
    ],
}]

ROUTER_PROMPT = """You are the brain of a Windows desktop voice assistant. The user spoke a request (it was transcribed by speech-to-text, so it may contain small recognition errors - use common sense).

Decide how to handle it:
- "computer": the user wants something DONE on their computer (open/switch apps, browse, search online, play media, type or edit something, use files or folders, change settings, fill forms, take notes...).
- "chat": a question, explanation, small talk, math, advice, or anything you can answer right now without touching the computer. When in doubt between the two, choose "chat".

Reply with ONLY this JSON object:
{"mode":"chat" or "computer","reply":"short spoken reply (1-2 sentences) in the user's language","task":"self-contained instruction for the desktop agent (only for computer mode, else empty)"}

Rules:
- For "chat": "reply" is the actual answer - natural, concise, as if spoken aloud. No markdown, no lists, no emojis. Reply in the same language as the user.
- For "computer": "reply" is a very short acknowledgement ("On it.", "Sure, one moment.") and "task" restates the request as a complete, specific instruction (include exact names, text to type, URLs, numbers).
- If the user only said "stop"/"cancel" you will not be asked to route it.
- Never invent that something was done."""

STOP_TOKEN_RE = re.compile(r"[^\w\s]", re.UNICODE)


def _strip_for_match(text: str) -> str:
    return re.sub(r"\s+", " ", STOP_TOKEN_RE.sub(" ", (text or "").lower())).strip()


def is_stop_phrase(text: str) -> bool:
    t = _strip_for_match(text)
    if not t or len(t) > 40:
        return False
    return t in {_strip_for_match(p) for p in STOP_PHRASES}


# ----------------------------------------------------------------------------
# Wake word: voice stays quiet until it hears the phrase (e.g. "Hey DeskPilot")
# ----------------------------------------------------------------------------
DEFAULT_WAKE_WORD = "Hey DeskPilot"
# Leading words the phrase may be shortened by when spoken ("DeskPilot, open notepad" still wakes
# a "Hey DeskPilot" setup). Only tried when the configured phrase starts with one of them.
WAKE_PREFIXES = ("hey", "hi", "hello", "ok", "okay", "yo")
# After the wake word alone (no request in the same sentence), voice waits this long for a request.
WAKE_AWAKE_TIMEOUT_S = 10.0

_WAKE_WORD_RE = re.compile(r"\w+", re.UNICODE)


def wake_phrase(cfg: dict[str, Any]) -> str:
    return str((cfg or {}).get("wake_word") or "").strip() or DEFAULT_WAKE_WORD


def wake_gate_on(cfg: dict[str, Any]) -> bool:
    """Wake-word gate is retired: once voice is started it listens immediately.

    The wake helpers below stay for the VAD sensitivity tuning and dormant code paths, but
    nothing waits for a keyword any more (a stored ``wake_word_enabled: true`` is ignored).
    """
    return False


_WAKE_TAIL_STRIP = " \t\r\n,.!?;:-–—،"


def _wake_variants(wake: str | None) -> list[list[str]]:
    """Token lists that count as the wake phrase (with and without a leading "hey"/"ok"/...)."""
    wake_tokens = [m.group(0).lower() for m in _WAKE_WORD_RE.finditer(wake or DEFAULT_WAKE_WORD)]
    if not wake_tokens:
        return []
    variants = [wake_tokens]
    if len(wake_tokens) > 1 and wake_tokens[0] in WAKE_PREFIXES:
        variants.append(wake_tokens[1:])
    return variants


def _scan_wake(raw: str, variants: list[list[str]]) -> tuple[bool, str, bool]:
    """Find the first wake phrase in raw -> (found, text after it, matched at the very start)."""
    spans = [(m.start(), m.end(), m.group(0).lower()) for m in _WAKE_WORD_RE.finditer(raw)]
    for want in variants:
        target = "".join(want)
        for i in range(len(spans)):
            joined = ""
            ends: dict[int, int] = {}
            j = i
            while j < len(spans) and len(joined) < len(target):
                joined += spans[j][2]
                j += 1
                ends[len(joined)] = j
            if len(joined) >= len(target) and joined.startswith(target) and len(target) in ends:
                end = ends[len(target)]
                return True, raw[spans[end - 1][1]:], i == 0
    return False, "", False


def split_wake(text: str, wake: str | None = None) -> tuple[bool, str]:
    """Return (heard_wake_word, remaining_command) for a transcript.

    Matching ignores case and punctuation and tolerates spacing inside the phrase, so "hey desk
    pilot", "Hey, DeskPilot!" and "DeskPilot, open notepad" all wake a "Hey DeskPilot" setup.
    A repeated phrase ("Hey DeskPilot, hey DeskPilot") is peeled off too, so it is never mistaken
    for a request. The remainder keeps the speaker's original wording and casing.
    """
    raw = text or ""
    variants = _wake_variants(wake)
    if not variants:
        return True, raw.strip()
    found, rest, _ = _scan_wake(raw, variants)
    if not found:
        return False, ""
    rest = rest.lstrip(_WAKE_TAIL_STRIP).strip()
    while rest:
        again, after, at_start = _scan_wake(rest, variants)
        if not (again and at_start):
            break
        rest = after.lstrip(_WAKE_TAIL_STRIP).strip()
    return True, rest


def _make_wake_chime(rate: int = 24000) -> bytes:
    """A quiet two-note 'I'm listening' blip (pure Python, mono s16le, ~0.18 s)."""
    out = bytearray()
    fade = 0.012
    for freq, dur in ((880.0, 0.07), (1174.7, 0.11)):
        n = int(rate * dur)
        for i in range(n):
            tt = i / rate
            env = max(0.0, min(1.0, tt / fade, (dur - tt) / fade))
            out += struct.pack("<h", int(0.15 * 32767 * env * math.sin(2 * math.pi * freq * tt)))
    return bytes(out)


WAKE_CHIME_RATE = 24000
_WAKE_CHIME_PCM = _make_wake_chime(WAKE_CHIME_RATE)
# Sensitivity of the local voice detector that guards the wake word (and the silent engine).
# Quiet / low-gain microphones often deliver speech around -65..-50 dBFS, below the -44 dB floor
# the segmenter used to assume, so no utterance was ever cut and the wake word was never heard.
# A wake segmenter triggers just above the measured room tone, down to WAKE_VAD_MIN_DB.
WAKE_VAD_MIN_DB = -72.0
WAKE_VAD_MARGIN_DB = 8.0


def make_wake_segmenter(on_utterance: Callable[[bytes], None], **overrides: Any) -> SpeechSegmenter:
    """Speech segmenter tuned for wake-word listening (short utterances, sensitive VAD)."""
    params: dict[str, Any] = dict(
        on_utterance=on_utterance, max_utterance_s=8.0, silence_s=0.6,
        min_threshold_db=WAKE_VAD_MIN_DB, noise_margin_db=WAKE_VAD_MARGIN_DB,
    )
    params.update(overrides)
    return SpeechSegmenter(**params)


# ----------------------------------------------------------------------------
# Live session
# ----------------------------------------------------------------------------
def gemini_ws_url(base_url: str, api_key: str) -> str:
    base = (base_url or "https://generativelanguage.googleapis.com/v1beta").strip().rstrip("/")
    if base.endswith("/v1beta"):
        base = base[: -len("/v1beta")]
    elif base.endswith("/v1alpha"):
        base = base[: -len("/v1alpha")]
    if base.endswith("/openai"):
        base = base[: -len("/openai")]
    p = urlparse(base)
    scheme = "wss" if p.scheme == "https" else "ws"
    path = (p.path or "").rstrip("/")
    return (f"{scheme}://{p.netloc}{path}/ws/google.ai.generativelanguage.v1beta."
            f"GenerativeService.BidiGenerateContent?key={quote(api_key, safe='')}")


def _jget(d: Any, *names: str, default: Any = None) -> Any:
    """Fetch the first present key among camelCase / snake_case spellings."""
    if not isinstance(d, dict):
        return default
    for n in names:
        if n in d and d[n] is not None:
            return d[n]
    return default


# How long the mic stays closed after the assistant's audio finishes playing. Without this the
# speakers' own tail (the assistant's voice picked up by the mic) could be sent to Gemini as a new
# user turn, and the model would answer the same thing a second time.
ECHO_TAIL_S = 1.2
# A clientContent turn (typed text / task result) is normally answered within seconds; after
# this many seconds we stop expecting its reply so it can never block real speech bubbles.
PENDING_TURN_TTL_S = 20.0
# Live input is tagged by its source so the app knows what actually reached the model:
#   "typed"   - text the user typed (clientContent)
#   "context" - task results / system updates we inject (clientContent)
#   "voice"   - real microphone speech (realtimeInput audio)
#   "echo"    - the assistant's own voice coming back through the mic/speakers, transcribed by the
#               server as if the user had spoken. This is what used to cause the "double answer":
#               the reply was heard by the mic, sent to the model again as a new user turn, and
#               the model answered a second time. Echo turns are now detected and swallowed.
# After a reply, a voice transcription is treated as echo when it arrives while/just after the
# mic was closed for playback, or when its words match what the assistant just said.
VOICE_ECHO_WINDOW_S = 12.0
ECHO_MIC_GAP_S = 1.5
# Right after a computer task is started, the Live model tends to acknowledge it a second time
# ("Sure, opening Brave now." with the tool call, then "On it." after the tool result). The reply
# that follows a started task's toolResponse is therefore muted for a few seconds; the real outcome
# arrives later as [COMPUTER_TASK_RESULT].
POST_TOOL_ACK_MUTE_S = 6.0
# An acknowledgement delivered within this many seconds before a tool call counts as the task's
# first acknowledgement, so the follow-up reply after the tool result is muted as a duplicate.
ACK_RECENT_S = 8.0

# Connection budget for one Live session. A healthy connect finishes in about a second; these
# bounds make sure a server that accepts the socket but never finishes setup can't leave the UI
# on "Connecting to Gemini Live…" for minutes without feedback.
LIVE_OPEN_TIMEOUT_S = 6.0      # TCP + TLS + WebSocket handshake per attempt
LIVE_SETUP_TIMEOUT_S = 8.0     # wait for setupComplete after sending setup
LIVE_CONNECT_BUDGET_S = 32.0   # total time one _connect() call may spend trying
LIVE_CONNECT_ATTEMPTS = 2      # full setup first, then the minimal one


class LiveSession:
    """One Gemini Live conversation (own thread). Reconnects + resumes automatically."""

    def __init__(self, cfg: dict[str, Any], emit: Emit, player: PcmPlayer,
                 on_task: Callable[[str], dict[str, Any]] | None = None,
                 on_stop: Callable[[], None] | None = None,
                 model_candidates: list[str] | None = None):
        self.cfg = dict(cfg)
        self.emit = emit
        self.player = player
        self.on_task = on_task
        self.on_stop = on_stop
        self.api_key = str(cfg.get("api_key") or "")
        self.base_url = str(cfg.get("base_url") or "https://generativelanguage.googleapis.com/v1beta")
        self.voice = str(cfg.get("gemini_voice") or "Kore")
        self.barge_in = bool(cfg.get("live_barge_in", False))
        self.model_candidates = [m for m in (model_candidates or []) if m] or [str(cfg.get("live_model") or "gemini-3.8-live")]
        self.model = self.model_candidates[0]
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._ws = None
        self._ws_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._mic: MicStream | None = None
        self._handle: str | None = None
        self._speaking_until = 0.0
        self._echo_held = False
        self._user_buf = ""
        self._bot_buf = ""
        self._bot_src = ""
        # (kind, sent_text, monotonic_time) for every clientContent turn still waiting for its reply
        self._pending_turns: deque[tuple[str, str, float]] = deque()
        # Source tracking / echo guard (see the constants above).
        self._last_mic_send = 0.0
        self._last_bot_reply = ""
        self._last_bot_at = 0.0
        self._user_input_genuine = True   # False once a reply is out, until a real typed/voice/tool turn
        self._suppress_reply = False      # current model turn is an answer to echo/duplicate input
        self._echo_turn = False           # current voice input is the assistant's own voice coming back
        self._tool_called_in_turn = False
        # Second-ack guard for started computer tasks (see POST_TOOL_ACK_MUTE_S).
        self._mute_ack_until = 0.0
        self._last_genuine_content_at = 0.0   # last time an ack/reply was really shown or played
        self._last_send_error = ""
        self._model_failures = 0
        self._connected_once = False
        # Wake word (see the wake helpers below): while asleep the mic is only analysed locally
        # (speech segmentation + speech-to-text) and no audio is streamed to Gemini.
        self.wake_on = wake_gate_on(cfg)
        self._awake = False
        self._awake_until = 0.0
        self._wake_seg: SpeechSegmenter | None = None
        self._wake_q: "queue.Queue[bytes | None]" = queue.Queue()
        self._wake_thread: threading.Thread | None = None
        self._wake_stt_errors = 0
        self._wake_timer: threading.Timer | None = None
        self._wake_lock = threading.Lock()
        self._chime_playing = False   # the "I'm listening" blip is playing (not a real reply)
        self._chime_until = 0.0
        self._chime_token: object | None = None

    # -- lifecycle -----------------------------------------------------------
    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def ready(self) -> bool:
        return self._ready.is_set()

    def start(self) -> None:
        if self.running:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="gemini-live", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._close_ws()
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=3.0)
        self._thread = None
        self._stop_mic()
        self._stop_wake_listener()
        self._ready.clear()

    def _live_idle_state(self) -> str:
        """State shown while no request is being handled."""
        return "waiting" if (self.wake_on and not self._awake) else "listening"

    def _close_ws(self) -> None:
        with self._ws_lock:
            ws, self._ws = self._ws, None
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass

    def _start_mic(self) -> None:
        if self._mic is not None:
            return
        try:
            self._mic = MicStream(self._on_mic_chunk, samplerate=16000, block_ms=40)
            self._mic.start()
        except AudioUnavailable as exc:
            self._mic = None
            self.emit("error", {"message": f"Microphone unavailable: {exc}. You can still type to talk."})

    def _stop_mic(self) -> None:
        mic, self._mic = self._mic, None
        if mic is not None:
            try:
                mic.stop()
            except Exception:
                pass

    # -- outgoing ------------------------------------------------------------
    def _send_json(self, payload: dict[str, Any]) -> bool:
        ws = self._ws
        if ws is None:
            return False
        try:
            ws.send(json.dumps(payload))
            return True
        except Exception as exc:
            self._last_send_error = str(exc)
            return False

    def _on_mic_chunk(self, pcm: bytes) -> None:
        if self._stop.is_set() or not self._ready.is_set():
            return
        now = time.monotonic()
        speaking = bool(self.player.speaking)
        if speaking and self._chime_playing and now < self._chime_until:
            # The "I'm listening" blip: not a reply, so it needs no echo hold (the user may start
            # the request right away) and it is not sent back to Gemini as user audio.
            return
        if speaking:
            self._echo_held = True
        elif self._echo_held:
            # Playback just ended; hold the mic for a moment so the speaker tail isn't sent
            # back to Gemini as a brand-new user turn.
            self._echo_held = False
            self._speaking_until = now + ECHO_TAIL_S
        if self.wake_on and not self._awake:
            # Asleep: nothing goes to Gemini. The mic is only segmented and transcribed locally
            # so the wake word can be spotted without the model hearing (or answering) anything.
            seg = self._wake_seg
            if seg is not None and not speaking and now >= self._speaking_until:
                seg.feed(pcm)
            return
        if not self.barge_in and (speaking or now < self._speaking_until):
            return
        b64 = base64.b64encode(pcm).decode("ascii")
        if self._send_json({"realtimeInput": {"audio": {"data": b64, "mimeType": "audio/pcm;rate=16000"}}}):
            self._last_mic_send = now

    # -- wake word (asleep <-> awake) ------------------------------------------
    def _start_wake_listener(self) -> None:
        """Local VAD + speech-to-text used while asleep to spot the wake word."""
        self._stop_wake_listener()
        q: "queue.Queue[bytes | None]" = queue.Queue()
        self._wake_q = q
        self._wake_stt_errors = 0
        self._wake_seg = make_wake_segmenter(self._on_wake_utterance)
        # The worker keeps reading the queue it was started with, so a restart can never leave two
        # wake workers competing over the same queue.
        self._wake_thread = threading.Thread(target=self._wake_worker_loop, args=(q,), name="live-wake", daemon=True)
        self._wake_thread.start()

    def _stop_wake_listener(self) -> None:
        timer, self._wake_timer = self._wake_timer, None
        if timer is not None:
            timer.cancel()
        with self._wake_lock:
            self._awake = False
        self._wake_seg = None
        q, self._wake_q = self._wake_q, queue.Queue()
        try:
            q.put_nowait(None)
        except Exception:
            pass
        t, self._wake_thread = self._wake_thread, None
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.5)

    def _on_wake_utterance(self, wav: bytes) -> None:
        if self._stop.is_set() or self._awake:
            return
        try:
            self._wake_q.put_nowait(wav)
        except Exception:
            pass

    def _wake_worker_loop(self, q: "queue.Queue[bytes | None]") -> None:
        client = LLMClient(self.cfg)
        while not self._stop.is_set():
            try:
                wav = q.get(timeout=0.2)
            except queue.Empty:
                continue
            if wav is None:
                break
            if self._awake or self._stop.is_set() or not self._ready.is_set():
                continue
            phrase = wake_phrase(self.cfg)
            try:
                text = transcribe_audio(self.cfg, wav, client=client)
            except SpeechError as exc:
                self._wake_stt_errors += 1
                if self._wake_stt_errors in (1, 10, 50):
                    self.emit("error", {"message": f"Transcription failed while waiting for the wake word: {exc.message[:160]}"})
                continue
            except Exception:
                continue
            self._wake_stt_errors = 0
            text = (text or "").strip()
            if not text:
                continue
            # Any speech picked up while the reply was still playing is most likely the
            # assistant's own voice: never let it wake the session.
            if self.player.speaking or self._matches_bot(text):
                continue
            had_wake, rest = split_wake(text, phrase)
            if not had_wake:
                continue  # ordinary talk: ignore it, nothing was sent to Gemini
            self._wake_up()
            if rest:
                # "Hey DeskPilot, open notepad": one-shot wake + request.
                self._speaking_until = max(self._speaking_until, time.monotonic() + 0.35)  # skip the tail of that sentence
                self.send_text(rest, source="voice")
            else:
                # Wake word alone: a quiet blip confirms it heard you, then the next mic audio is
                # streamed to Gemini as usual.
                self._wake_chime()

    def _wake_chime(self) -> None:
        """Quiet 'I'm listening' blip for a bare wake word in live mode."""
        if self._stop.is_set() or self.barge_in or not self._awake:
            return  # with barge-in the mic stays open, so no sound is put into it
        now = time.monotonic()
        if now < self._speaking_until or self.player.speaking:
            return
        token = object()
        self._chime_token = token
        self._chime_playing = True
        self._chime_until = now + 0.8
        try:
            self.player.feed(_WAKE_CHIME_PCM, WAKE_CHIME_RATE)
        except Exception:
            self._chime_playing = False
            return

        # The player starts and stops speaking from its own thread: watch it so the blip's echo
        # protection ends with the sound, not later.
        def watch() -> None:
            started = False
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not self._stop.is_set():
                if self.player.speaking:
                    started = True
                elif started:
                    break
                time.sleep(0.01)
            if self._chime_token is token:
                self._chime_playing = False

        threading.Thread(target=watch, name="wake-chime", daemon=True).start()

    def _wake_up(self) -> None:
        now = time.monotonic()
        with self._wake_lock:
            self._awake = True
            self._awake_until = now + WAKE_AWAKE_TIMEOUT_S
        # The wake word is a genuine user turn: let the reply through, ignore old echo state.
        self._user_input_genuine = True
        self._suppress_reply = False
        self._echo_turn = False
        self._clear_ack_mute()
        self._user_buf = ""
        self._echo_held = False
        seg, self._wake_seg = self._wake_seg, None
        if seg is not None:
            seg.cancel()
        self.emit("state", {"state": "awake", "model": self.model, "voice": self.voice})

    def _sleep_wake(self) -> None:
        """Back to waiting for the wake word (the mic stops being streamed to Gemini)."""
        with self._wake_lock:
            was = self._awake
            self._awake = False
        if not was:
            return
        timer, self._wake_timer = self._wake_timer, None
        if timer is not None:
            timer.cancel()
        # Fresh segmenter so no half-heard sentence from before spills into the next wake.
        t = self._wake_thread
        if self.wake_on and not self._stop.is_set() and t is not None and t.is_alive():
            self._wake_seg = make_wake_segmenter(self._on_wake_utterance)
        self.emit("state", {"state": "waiting", "model": self.model, "voice": self.voice})

    def _expire_wake(self, now: float) -> None:
        """Called from the receive loop: sleep again after the wake word got no follow-up."""
        if not self.wake_on or not self._awake:
            return
        if self._pending_turns or self._user_buf.strip() or self.player.speaking:
            return
        if now >= self._awake_until:
            self._sleep_wake()

    def send_text(self, text: str, source: str = "typed") -> bool:
        text = (text or "").strip()
        if not text:
            return False
        if not self._ready.is_set():
            return False
        payload = {"clientContent": {"turns": [{"role": "user", "parts": [{"text": text}]}], "turnComplete": True}}
        # Typed text is a genuine user turn: allow the reply and clear any stale echo guard.
        self._user_input_genuine = True
        self._suppress_reply = False
        self._clear_ack_mute()
        # The bubble is emitted once, here. The turn is remembered so the server's own
        # transcription echo of this text is never shown as a second "You" message.
        self._pending_turns.append(("typed", text, time.monotonic()))
        if not self._send_json(payload):
            self._drop_last_pending_turn()
            return False
        self.emit("user_text", {"text": text, "final": True, "source": source})
        return True

    def send_context(self, text: str) -> bool:
        """Feed a system-ish update (e.g. agent result) without forcing the user's turn semantics."""
        if not self._ready.is_set():
            return False
        payload = {"clientContent": {"turns": [{"role": "user", "parts": [{"text": text}]}], "turnComplete": True}}
        self._user_input_genuine = True
        self._suppress_reply = False
        self._clear_ack_mute()
        if not self._send_json(payload):
            return False
        self._pending_turns.append(("context", text, time.monotonic()))
        return True

    # -- typed-turn / echo bookkeeping ----------------------------------------
    def _drop_last_pending_turn(self) -> None:
        try:
            self._pending_turns.pop()
        except IndexError:
            pass

    def _pop_pending_turn(self) -> tuple[str, str]:
        now = time.monotonic()
        while self._pending_turns and now - self._pending_turns[0][2] > PENDING_TURN_TTL_S:
            self._pending_turns.popleft()
        if not self._pending_turns:
            return "", ""
        kind, sent, _ts = self._pending_turns.popleft()
        return kind, sent

    @staticmethod
    def _norm_words(text: str) -> str:
        return re.sub(r"[^\w]+", " ", (text or "").lower()).strip()

    def _is_echo(self, kind: str, sent: str, spoken: str) -> bool:
        """True when `spoken` is only the server transcribing a turn we sent as text."""
        if not kind:
            return False
        if kind == "context":
            return True
        a, b = self._norm_words(sent), self._norm_words(spoken)
        if not a or not b:
            return False
        return a == b or f" {a} " in f" {b} " or f" {b} " in f" {a} "

    def _echo_by_time(self, now: float) -> bool:
        """True when no live microphone audio can account for an incoming voice transcription."""
        # With barge-in off the mic isn't streamed while the reply plays, so any "input" now is
        # the assistant's voice picked up by the mic/speakers.
        if not self.barge_in and (self.player.speaking or now < self._speaking_until):
            return True
        # No mic audio has reached the server for a while (mic was closed for playback): the
        # server is transcribing leftover echo rather than live speech.
        return (now - self._last_mic_send) > ECHO_MIC_GAP_S

    def _matches_bot(self, spoken: str) -> bool:
        """True when `spoken` repeats (part of) what the assistant just said."""
        a = self._norm_words(spoken)
        b = self._norm_words(self._last_bot_reply)
        if not a or not b or len(a) < 3:
            return False
        if a == b or f" {a} " in f" {b} " or f" {b} " in f" {a} ":
            return True
        # A partial transcription of the assistant's own reply
        return b.startswith(a)

    def _voice_is_echo(self, spoken: str, now: float) -> bool:
        """True when a finished voice transcription repeats the assistant's own last reply."""
        return (now - self._last_bot_at) < VOICE_ECHO_WINDOW_S and self._matches_bot(spoken)

    def _reply_blocked(self) -> bool:
        """True when the model turn in progress must not be shown/played (echo or duplicate ack)."""
        if self._suppress_reply or self._echo_turn:
            self._suppress_reply = True
            return True
        now = time.monotonic()
        if now < self._mute_ack_until:
            # The task was already acknowledged together with the tool call; a follow-up
            # "On it." after the tool result would be a second acknowledgement.
            self._suppress_reply = True
            return True
        # After a reply, while the mic is closed for playback (or was closed a moment ago), any
        # model output can only be an answer to the assistant's own voice coming back.
        if not self._user_input_genuine and not self._pending_turns and self._echo_by_time(now):
            self._suppress_reply = True
            return True
        return False

    def _clear_ack_mute(self) -> None:
        self._mute_ack_until = 0.0

    def _reset_turn_state(self) -> None:
        self._user_buf = ""
        self._bot_buf = ""
        self._bot_src = ""
        self._pending_turns.clear()
        self._last_mic_send = 0.0
        self._last_bot_reply = ""
        self._last_bot_at = 0.0
        self._user_input_genuine = True
        self._suppress_reply = False
        self._echo_turn = False
        self._tool_called_in_turn = False
        self._mute_ack_until = 0.0
        self._last_genuine_content_at = 0.0

    # -- setup ---------------------------------------------------------------
    def _setup_message(self, variant: int, handle: str | None) -> dict[str, Any]:
        setup: dict[str, Any] = {
            "model": f"models/{self.model}",
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": self.voice}}},
            },
            "systemInstruction": {"parts": [{"text": LIVE_SYSTEM_PROMPT}]},
            "tools": LIVE_TOOLS,
            "inputAudioTranscription": {},
            "outputAudioTranscription": {},
        }
        if variant == 0:
            setup["contextWindowCompression"] = {"slidingWindow": {}}
            setup["sessionResumption"] = {"handle": handle} if handle else {}
        return {"setup": setup}

    def _connect(self) -> bool:
        """Open the WebSocket and complete setup. Returns True when ready.

        Bounded in time and cancellable: each attempt caps the handshake and the wait for
        setupComplete, the whole call has a budget, and a stop request ends it at once (no new
        socket is opened after Stop, and no spurious error is emitted).
        """
        from websockets.exceptions import ConnectionClosed, InvalidStatus
        from websockets.sync.client import connect

        url = gemini_ws_url(self.base_url, self.api_key)
        parsed = urlparse(url)
        is_local = parsed.hostname in ("localhost", "127.0.0.1", "::1")
        last_err = ""
        budget_end = time.monotonic() + LIVE_CONNECT_BUDGET_S
        attempt = 0
        while attempt < LIVE_CONNECT_ATTEMPTS and not self._stop.is_set():
            remaining = budget_end - time.monotonic()
            if remaining < 2.0:
                break
            open_timeout = min(LIVE_OPEN_TIMEOUT_S, remaining)
            setup_timeout = min(LIVE_SETUP_TIMEOUT_S, max(1.0, remaining - open_timeout))
            variant = 0 if attempt == 0 else 1
            attempt += 1
            try:
                ws = connect(
                    url, open_timeout=open_timeout, close_timeout=3, max_size=32 * 1024 * 1024,
                    ping_interval=20, ping_timeout=20, proxy=None if is_local else True,
                )
            except InvalidStatus as exc:
                status = getattr(getattr(exc, "response", None), "status_code", 0)
                body = ""
                try:
                    body = bytes(exc.response.body or b"")[:600].decode("utf-8", "replace")
                except Exception:
                    body = ""
                detail = self._extract_error_from_text(body) or str(exc)
                if not self._stop.is_set():
                    self.emit("error", {"message": self._friendly_ws_error(status, detail)})
                return False
            except ssl.SSLError as exc:
                if not self._stop.is_set():
                    self.emit("error", {"message": f"Secure connection to Gemini Live failed: {exc}"})
                return False
            except OSError as exc:
                if not self._stop.is_set():
                    self.emit("error", {"message": f"Couldn't reach Gemini Live: {exc}"})
                return False
            except Exception as exc:  # noqa: BLE001
                if not self._stop.is_set():
                    self.emit("error", {"message": f"Gemini Live connection error: {type(exc).__name__}: {exc}"})
                return False
            try:
                if self._stop.is_set():
                    return False
                with self._ws_lock:
                    self._ws = ws
                ws.send(json.dumps(self._setup_message(variant, self._handle)))
                # Wait for setupComplete (or an early close / error message).
                deadline = time.monotonic() + setup_timeout
                while time.monotonic() < deadline and not self._stop.is_set():
                    try:
                        raw = ws.recv(timeout=0.25)
                    except TimeoutError:
                        continue
                    except (ConnectionClosed, OSError) as exc:
                        last_err = f"Connection closed during setup ({exc})"
                        break
                    msg = self._decode(raw)
                    if msg is None:
                        continue
                    if "setupComplete" in msg or "setup_complete" in msg:
                        self._ready.set()
                        self._model_failures = 0
                        return True
                    if "error" in msg:
                        last_err = self._error_text(msg)
                        break
                    # Some servers push early serverContent; ignore while setting up.
            except (ConnectionClosed, OSError) as exc:
                last_err = f"Connection lost during setup ({exc})"
            finally:
                if not self._ready.is_set():
                    self._safe_close(ws)
            if self._stop.is_set():
                return False
            last_err = last_err or "Live session setup did not complete."
            if self._looks_like_model_problem(last_err):
                self._model_failures += 1
                if self._model_failures >= len(self.model_candidates):
                    self.emit("fatal", {"message": f"Gemini Live refused every candidate model: {last_err}", "kind": "model"})
                    self._stop.set()
                    return False
                if self._next_model():
                    attempt -= 1  # trying another model doesn't use up a connection attempt
                    continue
            if variant == 0 and attempt < LIVE_CONNECT_ATTEMPTS and (budget_end - time.monotonic()) > 2.0:
                self.emit("info", {"message": f"Gemini Live didn't finish setting up ({last_err[:100]}) - retrying once with a minimal setup…"})
                continue
            self.emit("error", {"message": f"Gemini Live setup failed: {last_err}"})
            return False
        if not self._stop.is_set():
            self.emit("error", {"message": f"Gemini Live setup failed: {last_err or 'Live session setup did not complete.'}"})
        return False

    def _next_model(self) -> bool:
        try:
            idx = self.model_candidates.index(self.model)
        except ValueError:
            idx = -1
        if idx + 1 < len(self.model_candidates):
            self.model = self.model_candidates[idx + 1]
            self.emit("info", {"message": f"Trying Live model {self.model}…"})
            return True
        return False

    def _looks_like_model_problem(self, text: str) -> bool:
        t = (text or "").lower()
        return any(k in t for k in ("not found", "is not supported", "unsupported", "does not support", "unknown model", "invalid model", "not available"))

    def _safe_close(self, ws) -> None:
        if ws is None:
            return
        with self._ws_lock:
            if self._ws is ws:
                self._ws = None
        try:
            ws.close()
        except Exception:
            pass

    def _friendly_ws_error(self, status: int, detail: str) -> str:
        d = (detail or "").lower()
        if status in (401, 403) or "api key" in d or "permission" in d:
            return f"Gemini Live rejected the API key (HTTP {status}). Check the key in Settings. {detail[:180]}".strip()
        if status == 404:
            return f"Live model '{self.model}' isn't available for this key (HTTP 404). Pick another Live model in Settings."
        if status == 429:
            return "Gemini Live quota or rate limit reached (HTTP 429). Try again shortly or switch to the silent fallback."
        return f"Gemini Live connection failed (HTTP {status}). {detail[:200]}".strip()

    # -- receive -------------------------------------------------------------
    def _decode(self, raw: Any) -> dict[str, Any] | None:
        try:
            if isinstance(raw, (bytes, bytearray)):
                raw = raw.decode("utf-8", "replace")
            obj = json.loads(raw)
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None

    def _error_text(self, msg: dict[str, Any]) -> str:
        err = msg.get("error")
        if isinstance(err, dict):
            return str(err.get("message") or err.get("status") or err)
        return str(err or msg)

    def _extract_error_from_text(self, text: str) -> str:
        try:
            obj = json.loads(text)
            if isinstance(obj, dict) and "error" in obj:
                return self._error_text(obj)
        except Exception:
            pass
        return text.strip()

    def _run(self) -> None:
        self._reset_turn_state()
        self.emit("state", {"state": "connecting", "model": self.model, "voice": self.voice})
        if not self._connect():
            self._ready.clear()
            if not self._stop.is_set():
                self.emit("state", {"state": "off", "reason": "connect_failed"})
            return
        self._connected_once = True
        self._awake = False
        if self.wake_on:
            self._start_wake_listener()
        self.emit("state", {"state": self._live_idle_state(), "model": self.model, "voice": self.voice})
        self._start_mic()
        self._receive_loop()
        self._stop_mic()
        self._stop_wake_listener()
        self._ready.clear()
        if not self._stop.is_set():
            # The live session ended and could not be resumed (not a user stop): fall back.
            self.emit("state", {"state": "off", "reason": "connect_failed"})

    def _receive_loop(self) -> None:
        from websockets.exceptions import ConnectionClosed

        reconnects = 0
        while not self._stop.is_set():
            ws = self._ws
            if ws is None:
                break
            last_rx = time.monotonic()
            try:
                while not self._stop.is_set():
                    try:
                        raw = ws.recv(timeout=0.25)
                    except TimeoutError:
                        now = time.monotonic()
                        if now - last_rx > 120:
                            self.emit("info", {"message": "Live connection looked idle - reconnecting."})
                            break
                        self._expire_wake(now)
                        continue
                    last_rx = time.monotonic()
                    msg = self._decode(raw)
                    if msg is not None:
                        self._handle_message(msg)
                    self._expire_wake(time.monotonic())
            except ConnectionClosed as exc:
                self._on_closed(exc)
            except Exception as exc:  # noqa: BLE001
                self.emit("error", {"message": f"Live connection error: {exc}"})
            self._safe_close(ws)
            self._ready.clear()
            if self._stop.is_set():
                break
            reconnects += 1
            if reconnects > 4:
                self.emit("error", {"message": "Gemini Live kept disconnecting. Switched off - try again or use the silent fallback."})
                self.emit("state", {"state": "off", "reason": "unstable"})
                self._stop.set()
                break
            self.emit("state", {"state": "reconnecting", "model": self.model})
            time.sleep(min(2.0, 0.5 * reconnects))
            if self._connect():
                reconnects = 0
                self.emit("state", {"state": self._live_idle_state(), "model": self.model, "voice": self.voice})
            else:
                break  # stopped, or the session couldn't be resumed: let _run report it
        self._ready.clear()

    def _on_closed(self, exc: Any) -> None:
        rcvd = getattr(exc, "rcvd", None)
        code = getattr(rcvd, "code", None)
        reason = str(getattr(rcvd, "reason", "") or "")
        if code in (1000, 1001, None) and self._stop.is_set():
            return  # normal shutdown
        if code == 1000 and not self._stop.is_set():
            self.emit("info", {"message": "Live session ended (goAway / turn limit) - resuming…"})
            return
        reason_txt = self._extract_error_from_text(reason) if reason else ""
        self.emit("error", {"message": f"Gemini Live closed the session (code {code}). {reason_txt[:220]}".strip()})

    def _handle_message(self, msg: dict[str, Any]) -> None:
        if "error" in msg:
            self.emit("error", {"message": f"Gemini Live error: {self._error_text(msg)[:260]}"})
            return
        if "goAway" in msg or "go_away" in msg:
            left = _jget(msg.get("goAway") or msg.get("go_away") or {}, "timeLeft", "time_left", default="")
            self.emit("info", {"message": f"Live session will rotate soon ({left or 'shortly'})."})
            return
        sru = _jget(msg, "sessionResumptionUpdate", "session_resumption_update")
        if isinstance(sru, dict):
            handle = _jget(sru, "newHandle", "new_handle")
            if handle:
                self._handle = str(handle)
            return
        tc = _jget(msg, "toolCall", "tool_call")
        if isinstance(tc, dict):
            self._handle_tool_call(tc)
            return
        tcc = _jget(msg, "toolCallCancellation", "tool_call_cancellation")
        if isinstance(tcc, dict):
            ids = set(str(i) for i in (tcc.get("ids") or _jget(tcc, "function_ids", "functionIds") or []))
            self.emit("info", {"message": "A pending action was cancelled."})
            del ids
            return
        sc = _jget(msg, "serverContent", "server_content")
        if isinstance(sc, dict):
            self._handle_server_content(sc)

    def _handle_server_content(self, sc: dict[str, Any]) -> None:
        # Audio + text parts
        turn = _jget(sc, "modelTurn", "model_turn")
        if isinstance(turn, dict):
            for part in turn.get("parts") or []:
                if not isinstance(part, dict):
                    continue
                if part.get("thought") is True:
                    continue  # internal reasoning audio/text is not for the user
                inline = _jget(part, "inlineData", "inline_data")
                if isinstance(inline, dict) and inline.get("data"):
                    mime = str(_jget(inline, "mimeType", "mime_type", default="audio/pcm;rate=24000"))
                    if "audio" in mime.lower() or "l16" in mime.lower() or "pcm" in mime.lower():
                        m = re.search(r"rate=(\d+)", mime)
                        rate = int(m.group(1)) if m else 24000
                        if self._reply_blocked():
                            continue  # answering echo / duplicate ack: stay silent
                        try:
                            self.player.feed(base64.b64decode(inline["data"]), rate)
                            self._echo_held = True
                            self._last_genuine_content_at = time.monotonic()
                        except Exception:
                            pass
                txt = part.get("text")
                if isinstance(txt, str) and txt and not part.get("thought"):
                    if not self._reply_blocked():
                        self._append_bot_text(txt, "turn")

        it = _jget(sc, "inputTranscription", "input_transcription")
        if isinstance(it, dict) and it.get("text"):
            piece = str(it.get("text"))
            self._user_buf += piece
            now = time.monotonic()
            if self._pending_turns:
                pass  # echo of a typed/context turn - not live speech
            elif not self._echo_turn and (self._echo_by_time(now) or self._matches_bot(self._user_buf)):
                # Source detection: this "voice" input is the assistant's own reply coming back
                # through the mic. Swallow it and mute the answer it would trigger.
                self._echo_turn = True
                self._suppress_reply = True
            elif not self._echo_turn:
                self._user_input_genuine = True   # real microphone speech
                self._clear_ack_mute()
                if self.wake_on:
                    self._awake_until = now + WAKE_AWAKE_TIMEOUT_S   # speaking: stay awake
                self.emit("user_text", {"text": self._user_buf, "final": False, "delta": piece})

        ot = _jget(sc, "outputTranscription", "output_transcription")
        if isinstance(ot, dict) and ot.get("text"):
            if not self._reply_blocked():
                self._append_bot_text(str(ot.get("text")), "transcript")

        if _jget(sc, "interrupted", default=False):
            self.player.interrupt()
            if self._bot_buf.strip() and not self._reply_blocked():
                self.emit("assistant_text", {"text": self._bot_buf.strip(), "final": True, "interrupted": True})
            self._bot_buf = ""
            self._bot_src = ""
            self.emit("interrupted", {})

        if _jget(sc, "turnComplete", "turn_complete", default=False):
            self._finish_turn()
        if _jget(sc, "generationComplete", "generation_complete", default=False):
            pass

    def _finish_turn(self) -> None:
        kind, sent = self._pop_pending_turn()
        spoken = self._user_buf.strip()
        self._user_buf = ""
        now = time.monotonic()
        reply = self._bot_buf.strip()
        echo_turn = self._echo_turn
        drop_reply = self._suppress_reply or echo_turn
        self._suppress_reply = False
        self._echo_turn = False
        self._bot_buf = ""
        self._bot_src = ""
        # Your own words are shown unless this "voice" input was echo: the assistant's own reply
        # coming back through the mic (self-echo), or a typed/context turn transcribed back by
        # the server. Muting a duplicate reply never hides what you actually said.
        if spoken and not echo_turn and not self._is_echo(kind, sent, spoken):
            if self._voice_is_echo(spoken, now):
                drop_reply = True   # the whole turn was the assistant's own voice: drop its reply too
            else:
                self.emit("user_text", {"text": spoken, "final": True, "source": "voice"})
        if reply and not drop_reply:
            self.emit("assistant_text", {"text": reply, "final": True})
            # Remember what the assistant said so a transcription of its own voice can be
            # recognised. From now on, until a real typed/voice/tool turn arrives, any model
            # output is an echo answer and is ignored.
            self._last_bot_reply = reply
            self._last_bot_at = now
            if not self._tool_called_in_turn:
                self._user_input_genuine = False
        elif drop_reply:
            # Nothing genuine is pending any more: stay closed to echo until a real turn arrives.
            self._user_input_genuine = False
        self._tool_called_in_turn = False
        self.emit("turn_complete", {})
        if self.wake_on:
            # The request has been answered: go back to waiting for the wake word (once the
            # reply audio has finished playing, so the orb doesn't flip while it still talks).
            if self.player.speaking:
                self._awake_until = time.monotonic()
            else:
                self._sleep_wake()

    def _append_bot_text(self, piece: str, source: str = "transcript") -> None:
        if not piece:
            return
        if not self._bot_src:
            self._bot_src = source
        elif self._bot_src != source:
            # The same reply can arrive on two channels (modelTurn text parts and the output
            # transcription). Keep only the first one for this turn so the bubble doesn't read
            # "Sure, launching Brave now.Sure, launching Brave now."
            return
        self._bot_buf += piece
        self._last_genuine_content_at = time.monotonic()
        self.emit("assistant_delta", {"text": self._bot_buf})

    # -- tools ---------------------------------------------------------------
    def _handle_tool_call(self, tc: dict[str, Any]) -> None:
        calls = _jget(tc, "functionCalls", "function_calls") or []
        responses: list[dict[str, Any]] = []
        started_task = False
        ack = ""
        if calls:
            # A tool call is always a genuine response to the user's request, never echo.
            self._user_input_genuine = True
            self._suppress_reply = False
            self._echo_turn = False
            self._tool_called_in_turn = True
            self._clear_ack_mute()
            # The model usually speaks its acknowledgement together with the tool call
            # ("Sure, opening Brave now."). Close that bubble now, before the task line, so the
            # feed keeps the order: your request, the ack, then "Voice started a computer task".
            ack = self._bot_buf.strip()
            if ack:
                self._bot_buf = ""
                self._bot_src = ""
                self._last_bot_reply = ack
                self._last_bot_at = time.monotonic()
                self.emit("assistant_text", {"text": ack, "final": True})
        for call in calls:
            if not isinstance(call, dict):
                continue
            cid = str(call.get("id") or "")
            name = str(call.get("name") or "")
            args = call.get("args") or {}
            if not isinstance(args, dict):
                args = {}
            result: dict[str, Any] = {}
            if name == "run_computer_task":
                task = str(args.get("task") or "").strip()
                if not task:
                    result = {"status": "error", "message": "No task was provided."}
                elif self.on_task is None:
                    result = {"status": "error", "message": "The desktop agent is not available."}
                else:
                    try:
                        result = self.on_task(task) or {"status": "started"}
                    except Exception as exc:  # noqa: BLE001
                        result = {"status": "error", "message": str(exc)}
                if str(result.get("status") or "") == "started":
                    started_task = True
                self.emit("tool", {"name": name, "task": task, "result": result})
            elif name == "stop_computer_task":
                if self.on_stop is not None:
                    try:
                        self.on_stop()
                    except Exception:
                        pass
                result = {"status": "stopping"}
                self.emit("tool", {"name": name, "result": result})
            else:
                result = {"status": "error", "message": f"Unknown tool: {name}"}
            responses.append({"id": cid, "name": name, "response": result})
        if responses:
            self._send_json({"toolResponse": {"functionResponses": responses}})
        if started_task:
            now = time.monotonic()
            # If the model already acknowledged the request (with the tool call, or just before
            # it), the turn that follows the tool result is only a redundant second ack ("On it.")
            # and is muted. The real outcome arrives later as [COMPUTER_TASK_RESULT], and any
            # genuine typed/voice/tool input clears the mute immediately.
            if ack or (now - self._last_genuine_content_at) < ACK_RECENT_S:
                self._mute_ack_until = now + POST_TOOL_ACK_MUTE_S


def _is_local_base(base_url: str) -> bool:
    """True for a server on this PC (Ollama, LM Studio, local mocks) that may need no API key."""
    base = (base_url or "").lower()
    return "localhost" in base or "127.0.0.1" in base or "[::1]" in base


# ----------------------------------------------------------------------------
# Silent fallback voice (works with any API key)
# ----------------------------------------------------------------------------
class SilentVoice:
    """Mic -> VAD -> STT -> router -> (Chat reply | desktop task) -> TTS.

    Friendly to every provider: if TTS or STT endpoints are missing it simply
    keeps running in text-only ("silent") mode instead of failing.
    """

    def __init__(self, cfg: dict[str, Any], emit: Emit, player: PcmPlayer, clip_player: ClipPlayer,
                 task_running: Callable[[], bool] | None = None,
                 on_stop: Callable[[], None] | None = None,
                 on_task: Callable[[str], None] | None = None,
                 speak_enabled: Callable[[], bool] | None = None,
                 engine: str = "silent"):
        self.cfg = dict(cfg)
        # "silent" = speech through the provider's API; "local" = Vosk + Windows SAPI on this PC.
        self.engine = "local" if engine == "local" else "silent"
        self.mode = self.engine
        self.emit = emit
        self.player = player
        self.clip_player = clip_player
        self.task_running = task_running or (lambda: False)
        self.on_stop = on_stop or (lambda: None)
        self.on_task = on_task or (lambda task: None)
        self.speak_enabled = speak_enabled or (lambda: bool(self.cfg.get("speak_replies", True)))
        self.client = LLMClient(cfg)
        self._mic: MicStream | None = None
        self._segmenter: SpeechSegmenter | None = None
        self._queue: "queue.Queue[bytes | None]" = queue.Queue()
        self._worker: threading.Thread | None = None
        self._stop = threading.Event()
        self._running = False
        self._requesting = threading.Event()
        self._tts_ok: bool | None = None     # None = untested, False = disabled for this session
        self._stt_errors = 0
        self._tts_errors = 0
        self._speaking = False
        self._stt_model = ""
        self._tts_model = ""
        self._voice = "Kore" if self.client.native else "alloy"
        self._warned_text_only = False
        # Wake word: while asleep (default) ordinary speech is ignored; the wake phrase wakes voice.
        self._awake = False
        self._awake_until = 0.0
        self._wake_timer: threading.Timer | None = None
        self._ptt = False
        self._ptt_until = 0.0

    # -- lifecycle -----------------------------------------------------------
    @property
    def running(self) -> bool:
        return self._running

    def configure(self, cfg: dict[str, Any]) -> None:
        """Apply new settings (takes effect on the next utterance)."""
        old_phrase = wake_phrase(self.cfg)
        self.cfg = dict(cfg)
        self.client = LLMClient(cfg)
        self._voice = str(cfg.get("gemini_voice") if self.client.native else cfg.get("tts_voice") or "alloy")
        if self._voice in ("auto", "", "None"):
            self._voice = "Kore" if self.client.native else "alloy"
        if not wake_gate_on(self.cfg) or wake_phrase(self.cfg) != old_phrase:
            self._awake = False

    def _idle_state(self) -> str:
        """State shown while no utterance is being handled."""
        return "listening" if (not wake_gate_on(self.cfg) or self._awake) else "waiting"

    def _arm_wake_timer(self) -> None:
        old, self._wake_timer = self._wake_timer, None
        if old is not None:
            old.cancel()
        t = threading.Timer(WAKE_AWAKE_TIMEOUT_S, self._wake_timeout)
        t.daemon = True
        self._wake_timer = t
        t.start()

    def _wake_timeout(self) -> None:
        # Nothing was said after the wake word: go back to waiting for it.
        if self._stop.is_set() or not self._awake or self._requesting.is_set() or self._speaking or self.player.speaking:
            return
        if time.monotonic() < self._awake_until:
            return
        self._awake = False
        self.emit("state", {"state": self._idle_state(), "mode": self.mode})

    def start(self) -> None:
        if self._running:
            return
        if self.engine == "local":
            # Local voice only needs the chat model: a key for cloud providers, nothing for a
            # keyless server on this PC (Ollama, LM Studio).
            if not self.client.native and not self.client.api_key and not _is_local_base(self.client.base_url):
                self.emit("error", {"message": "Local voice needs an API key for the chat model. Add one in Settings."})
                return
        elif not self.client.native and not self.client.api_key:
            self.emit("error", {"message": "Silent voice needs an API key for transcription. Add one in Settings."})
            return
        self._stop.clear()
        self._awake = False
        self._ptt = False
        try:
            self._segmenter = SpeechSegmenter(
                on_speech_start=lambda: self.emit("vad", {"state": "speech"}),
                on_level=self._on_level,
                on_utterance=self._on_utterance,
                # Same sensitive VAD as the live wake gate: quiet microphones must still register.
                min_threshold_db=WAKE_VAD_MIN_DB, noise_margin_db=WAKE_VAD_MARGIN_DB,
            )
            self._mic = MicStream(self._on_mic_chunk, samplerate=16000, block_ms=20)
            self._mic.start()
        except AudioUnavailable as exc:
            self._mic = None
            self._running = False
            self._stop.set()
            self.emit("error", {"message": f"Microphone unavailable: {exc}. You can still type to talk."})
            return
        self._running = True
        self._queue = queue.Queue()
        self._worker = threading.Thread(target=self._worker_loop, name="silent-voice", daemon=True)
        self._worker.start()
        self.emit("state", {"state": self._idle_state(), "mode": self.mode})

    def stop(self) -> None:
        self._stop.set()
        self._running = False
        timer, self._wake_timer = self._wake_timer, None
        if timer is not None:
            timer.cancel()
        self._awake = False
        self._ptt = False
        mic, self._mic = self._mic, None
        if mic is not None:
            try:
                mic.stop()
            except Exception:
                pass
        try:
            self._queue.put_nowait(None)
        except Exception:
            pass
        w = self._worker
        if w is not None and w.is_alive() and w is not threading.current_thread():
            w.join(timeout=1.0)
        self._worker = None
        self.player.interrupt()
        self.clip_player.stop()
        self.emit("state", {"state": "off", "mode": self.mode})

    def listen_once(self) -> None:
        """Push-to-talk: capture the next utterance even if it's quiet."""
        if not self._running or self._segmenter is None:
            return
        if self._requesting.is_set() or self.player.speaking or self._speaking:
            return
        # An explicit push-to-talk doesn't need the wake word: the next sentence is the request.
        self._ptt = True
        self._ptt_until = time.monotonic() + 15.0
        self._segmenter.arm(15.0)
        self.emit("state", {"state": "listening_once", "mode": self.mode})

    def cancel_listen(self) -> None:
        self._ptt = False
        if self._segmenter is not None:
            self._segmenter.cancel()
        if not self._requesting.is_set() and not self._speaking:
            self.emit("state", {"state": self._idle_state(), "mode": self.mode})

    # -- audio callbacks -----------------------------------------------------
    def _on_mic_chunk(self, pcm: bytes) -> None:
        seg = self._segmenter
        if seg is None or not self._running:
            return
        # Don't transcribe our own voice coming back through the speakers.
        if self.player.speaking or self._speaking or self._requesting.is_set():
            return
        seg.feed(pcm)

    def _on_level(self, db: float) -> None:
        self.emit("level", {"db": db})

    def _on_utterance(self, wav: bytes) -> None:
        if self._stop.is_set():
            return
        if not self._requesting.is_set() and not self._speaking and not self.task_running():
            self._queue.put(wav)

    # -- worker --------------------------------------------------------------
    def _worker_loop(self) -> None:
        while not self._stop.is_set():
            try:
                wav = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if wav is None:
                break
            try:
                self._process(wav)
            except Exception as exc:  # noqa: BLE001
                self.emit("error", {"message": f"Voice error: {exc}"})
                self.emit("state", {"state": self._idle_state(), "mode": self.mode})

    def _echoless_chime(self) -> None:
        """Quiet 'I'm listening' blip when voice wakes up; the mic gate is held while it plays."""
        if self._stop.is_set():
            return
        self._speaking = True
        try:
            self.player.feed(_WAKE_CHIME_PCM, WAKE_CHIME_RATE)
            self.player.wait_idle(1.0)
        except Exception:
            pass
        finally:
            self._speaking = False

    def _process(self, wav: bytes) -> None:
        self._requesting.set()
        gated = wake_gate_on(self.cfg)
        asleep = gated and not self._awake and not (self._ptt and time.monotonic() < self._ptt_until)
        self._ptt = False
        stay_awake = False
        phrase = wake_phrase(self.cfg)
        try:
            if not asleep:
                self.emit("vad", {"state": "thinking"})
                self.emit("state", {"state": "transcribing", "mode": self.mode})
            if self.engine == "local":
                models = {"stt": "Vosk (on-device)", "tts": "Windows speech"}
            else:
                models = resolve_speech_models(self.cfg, self.client)
            self._stt_model, self._tts_model = models["stt"], models["tts"]
            try:
                if self.engine == "local":
                    text = local_speech.transcribe(wav, on_status=self._local_status)
                else:
                    text = transcribe_audio(self.cfg, wav, client=self.client)
            except (SpeechError, local_speech.LocalSpeechError) as exc:
                self._stt_errors += 1
                msg = getattr(exc, "message", None) or str(exc)
                if asleep:
                    # Keep quiet about background talk; only mention repeated failures.
                    if self._stt_errors in (1, 10, 50):
                        self.emit("error", {"message": f"Transcription failed while waiting for the wake word: {msg[:160]}"})
                else:
                    hint = ""
                    if self.engine == "local":
                        hint = " You can pick another engine in Settings > Voice."
                    elif not self.client.native and self._stt_errors >= 1:
                        hint = (" Tip: add a Gemini key under Settings > Voice, or use a provider with Whisper "
                                "(OpenAI, Groq, OpenRouter).")
                    self.emit("error", {"message": f"Transcription failed: {msg}{hint}"})
                return
            text = (text or "").strip()
            if not text:
                if not asleep:
                    self.emit("info", {"message": "I didn't catch any speech."})
                return

            if asleep:
                # While asleep the only command that still works is "stop" for a running task.
                if self.task_running() and is_stop_phrase(text):
                    self.emit("user_text", {"text": text, "final": True, "source": "voice"})
                    self.on_stop()
                    self.emit("assistant_text", {"text": "Stopped.", "final": True})
                    self._speak("Stopped.")
                    return
                had_wake, rest = split_wake(text, phrase)
                if not had_wake:
                    return  # ordinary talk, not meant for DeskPilot: stay quiet
                if not rest:
                    # Wake word on its own: wake up, then wait for the request.
                    self._awake = True
                    self._awake_until = time.monotonic() + WAKE_AWAKE_TIMEOUT_S
                    stay_awake = True
                    self.emit("state", {"state": "awake", "mode": self.mode})
                    self._echoless_chime()
                    return
                text = rest  # "Hey DeskPilot, open notepad" -> run the request straight away

            self.emit("user_text", {"text": text, "final": True, "source": "voice"})

            # A stop command while the desktop agent is working -> stop immediately.
            if self.task_running() and is_stop_phrase(text):
                self.on_stop()
                self.emit("assistant_text", {"text": "Stopped.", "final": True})
                self._speak("Stopped.")
                return
            if self.task_running():
                # One task at a time: ignore new requests while the agent is busy.
                self.emit("info", {"message": "I'm still working on the current task - say 'stop' to cancel it first."})
                return

            self.emit("state", {"state": "thinking", "mode": self.mode})
            decision = self._route(text)
            mode = decision.get("mode", "chat")
            reply = str(decision.get("reply") or "").strip()
            task = str(decision.get("task") or "").strip()

            if mode == "computer" and task:
                ack = reply or "On it."
                self.emit("assistant_text", {"text": ack + f"\n\n→ {task}", "final": True, "ack": True})
                self._speak(ack)
                self.on_task(task)
                return

            if not reply:
                reply = "Sorry, I'm not sure how to answer that."
            self.emit("assistant_text", {"text": reply, "final": True})
            self._speak(reply)
        finally:
            self._requesting.clear()
            if not self._stop.is_set():
                if not gated:
                    self.emit("state", {"state": "listening", "mode": self.mode})
                elif stay_awake:
                    # Just woken by the wake word alone: stay awake briefly for the request.
                    self._arm_wake_timer()
                else:
                    # One request handled (or background talk ignored): back to waiting for the wake word.
                    self._awake = False
                    self.emit("state", {"state": "waiting", "mode": self.mode})

    def _route(self, text: str) -> dict[str, Any]:
        raw = self.client.complete(
            [Turn(role="user", text=f"User said: \"{text}\"")],
            system=ROUTER_PROMPT, json_mode=True, max_output_tokens=700, timeout=(10, 60),
        )
        from .actions import extract_json
        obj = extract_json(raw)
        if not isinstance(obj, dict):
            # Fall back to treating the whole text as a chat answer.
            return {"mode": "chat", "reply": raw.strip()[:600] or "Sorry, I didn't get that.", "task": ""}
        mode = str(obj.get("mode") or "chat").lower()
        if mode not in ("chat", "computer"):
            mode = "chat"
        return {"mode": mode, "reply": str(obj.get("reply") or "").strip(), "task": str(obj.get("task") or "").strip()}

    def _local_status(self, message: str) -> None:
        """Progress notes from the on-device speech layer (e.g. the one-time model download)."""
        self.emit("info", {"message": message})

    # -- speech output -------------------------------------------------------
    def speak_text(self, text: str, block: bool = False) -> None:
        if not text.strip() or self._stop.is_set():
            return
        if block:
            self._speaking = True
            try:
                self._speak(text)
                self.player.wait_idle(60.0)
                time.sleep(0.2)
            finally:
                self._speaking = False
        else:
            threading.Thread(target=self._speak_async, args=(text,), name="silent-tts", daemon=True).start()

    def _speak_async(self, text: str) -> None:
        if self._speaking:
            return
        self._speaking = True
        try:
            self._speak(text)
        finally:
            self._speaking = False

    def _speak(self, text: str) -> None:
        text = (text or "").strip()
        if not text or not self.speak_enabled() or self._tts_ok is False:
            return
        clean = _tts_clean(text)
        if not clean:
            return
        self.emit("state", {"state": "speaking", "mode": self.mode})
        # Let the microphone gate settle before audio starts.
        time.sleep(0.05)
        if self.engine == "local":
            self._speak_local(clean[:3500])
            return
        try:
            data, fmt = synthesize_speech(self.cfg, clean[:3500], self._voice, client=self.client)
            self._tts_ok = True
        except (SpeechError, LLMError) as exc:
            self._tts_errors += 1
            if self._tts_ok is None or self._tts_errors >= 3:
                self._tts_ok = False
                if not self._warned_text_only:
                    self._warned_text_only = True
                    self.emit("info", {"message": "Speech output isn't available on this provider - staying silent and replying in text. " + exc.message[:140]})
            return
        if self._stop.is_set():
            return
        if fmt.startswith("pcm:"):
            rate = int(fmt.split(":", 1)[1] or 24000)
            self.player.interrupt()
            self.player.feed(data, rate)
            self.player.wait_idle(120.0)
            time.sleep(0.25)   # tiny tail so the mic doesn't clip the last syllable
        elif fmt == "wav":
            self.player.interrupt()
            done = threading.Event()
            self.clip_player.play(data, "wav", on_done=done.set)
            done.wait(120.0)
            time.sleep(0.25)
        else:
            self.player.interrupt()
            done = threading.Event()
            self.clip_player.play(data, "mp3", on_done=done.set)
            done.wait(120.0)
            time.sleep(0.25)

    def _speak_local(self, text: str) -> None:
        """Speak through the Windows speech voices on this PC - no network, no charges."""
        if not local_speech.tts_available():
            self._tts_ok = False
            if not self._warned_text_only:
                self._warned_text_only = True
                self.emit("info", {"message": "Windows speech voices aren't available here - staying silent and replying in text."})
            return
        try:
            data = local_speech.synthesize_wav(text)
            self._tts_ok = True
        except local_speech.LocalSpeechError as exc:
            # Local synthesis failures are usually persistent (no Windows voices, blocked
            # PowerShell), so degrade to text-only right away instead of retrying every turn.
            self._tts_errors += 1
            self._tts_ok = False
            if not self._warned_text_only:
                self._warned_text_only = True
                self.emit("info", {"message": "Local speech output isn't available - staying silent and replying in text. " + str(exc)[:140]})
            return
        if self._stop.is_set():
            return
        self.player.interrupt()
        done = threading.Event()
        self.clip_player.play(data, "wav", on_done=done.set)
        done.wait(120.0)
        time.sleep(0.25)   # tiny tail so the mic doesn't clip the last syllable


def _tts_clean(text: str) -> str:
    t = re.sub(r"```.*?```", " ", text, flags=re.S)
    t = re.sub(r"[*_#`>]+", "", t)
    t = re.sub(r"https?://\S+", "the link", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


# ----------------------------------------------------------------------------
# VoiceManager: chooses Live / Silent / Off automatically
# ----------------------------------------------------------------------------
class VoiceManager:
    """One front door for voice. Events: state, user_text, user_delta, assistant_delta,
    assistant_text, level, vad, tool, info, error, fatal, turn_complete."""

    def __init__(self, emit: Emit, player: PcmPlayer, clip_player: ClipPlayer,
                 on_task: Callable[[str], None] | None = None,
                 on_stop: Callable[[], None] | None = None,
                 task_running: Callable[[], bool] | None = None,
                 speak_enabled: Callable[[], bool] | None = None):
        self.emit = emit
        self.player = player
        self.clip_player = clip_player
        self.on_task = on_task or (lambda task: None)
        self.on_stop = on_stop or (lambda: None)
        self.task_running = task_running or (lambda: False)
        self.speak_enabled = speak_enabled or (lambda: True)
        self.mode = "off"          # off | live | silent (cloud speech) | local (on-device speech)
        self.preferred = "auto"    # auto | live | silent | local | off
        self._live: LiveSession | None = None
        self._silent: SilentVoice | None = None
        self._cfg: dict[str, Any] = {}
        self._speaking_time = 0.0

    # -- helpers -------------------------------------------------------------
    @property
    def running(self) -> bool:
        return self.mode in ("live", "silent", "local")

    def live_ready(self) -> bool:
        return self._live is not None and self._live.ready

    def live_connected(self) -> bool:
        return self._live is not None and self._live.running and self._live.ready

    def live_model(self) -> str:
        return self._live.model if self._live is not None else ""

    def preferred_mode_for(self, cfg: dict[str, Any]) -> str:
        """Decide which engine to use given the settings. Never raises."""
        pref = str(cfg.get("voice_mode") or "auto").lower()
        if pref == "off":
            return "off"
        key = str(cfg.get("api_key") or "").strip()
        base = str(cfg.get("base_url") or "")
        local_base = _is_local_base(base)
        # The chat model is usable with an API key, or with no key at all on a local server
        # such as Ollama / LM Studio. On-device speech itself never needs a key.
        can_chat = bool(key) or local_base
        # Native Live needs a key (a local Gemini-compatible test server is allowed without one).
        native_ok = bool(cfg.get("native_gemini")) and can_chat and looks_like_gemini(key, base)
        local_ok = local_speech.local_available()
        if pref == "silent":
            return "silent"
        if pref == "local":
            # On-device speech only replaces STT/TTS; the chat model still has to be reachable.
            return "local" if (local_ok and can_chat) else "off"
        if pref == "live":
            if native_ok:
                return "live"
            return "local" if (local_ok and can_chat) else "silent"
        # auto: native real-time voice wins (never slowed down); otherwise prefer the free
        # on-device speech layer and only fall back to the provider's paid speech endpoints
        # when it isn't available in this build.
        if native_ok:
            return "live"
        if can_chat:
            return "local" if local_ok else "silent"
        return "off"

    def describe(self, cfg: dict[str, Any]) -> tuple[str, str]:
        """Return (mode, human text) describing what voice will do with these settings."""
        mode = self.preferred_mode_for(cfg)
        wake = f'say "{wake_phrase(cfg)}" to wake' if wake_gate_on(cfg) else ""
        if mode == "live":
            if wake:
                return "live", f"Gemini Live - {wake}, then speak (or type)"
            return "live", "Gemini Live - real-time voice, tap to talk or just speak"
        if mode == "local":
            tts_name = local_speech.voice_name() if local_speech.tts_available() else ""
            out_voice = f"{tts_name} (Windows speech)" if tts_name else ("Windows speech" if local_speech.tts_available() else "text only")
            return "local", f"Local voice - mic → Vosk (on-device) → reply ({out_voice}, nothing sent to the provider)"
        if mode == "silent":
            client = LLMClient(cfg)
            cached = cfg.get("models_cache") or []
            r = resolve_speech_models(cfg, client)
            stt = r["stt"]
            tts = r["tts"]
            has_key = bool(str(cfg.get("api_key") or "").strip())
            if client.native or has_key:
                if wake:
                    return "silent", f"Silent fallback - {wake} · mic → {stt} → reply ({tts} voice or text)"
                return "silent", f"Silent fallback - mic → {stt} → reply ({tts} voice or text)"
            return "off", "Add an API key in Settings to enable voice"
        pref = str(cfg.get("voice_mode") or "auto").lower()
        if pref == "local" and not local_speech.local_available():
            return "off", "Local voice isn't available in this build - pick another engine in Settings"
        if not str(cfg.get("api_key") or "").strip() and not _is_local_base(str(cfg.get("base_url") or "")) and pref != "off":
            return "off", "Add an API key in Settings to enable voice"
        return "off", "Voice is off"

    # -- lifecycle -----------------------------------------------------------
    def start(self, cfg: dict[str, Any], force_mode: str | None = None) -> str:
        self.stop(emit_state=False)
        self._cfg = dict(cfg)
        mode = force_mode or self.preferred_mode_for(cfg)
        if mode == "live":
            self._start_live(cfg)
        elif mode in ("silent", "local"):
            self._start_silent(cfg, mode)
        else:
            self.mode = "off"
            self.emit("state", {"state": "off", "mode": "off"})
        return self.mode

    def _live_candidates(self, cfg: dict[str, Any]) -> list[str]:
        client = LLMClient(cfg)
        cached = [m for m in (cfg.get("models_cache") or []) if "live" in m.lower()]
        chosen = str(cfg.get("live_model") or "auto")
        cands: list[str] = []
        if chosen and chosen != "auto":
            cands.append(chosen)
        elif cached:
            for p in GEMINI_LIVE_PREFS:
                if p in cached and p not in cands:
                    cands.append(p)
        for p in GEMINI_LIVE_PREFS:
            if p not in cands:
                cands.append(p)
        # Resolved model first if configured to auto and we have no cache
        r = resolve_speech_models(cfg, client)["live"] if client.native else ""
        if chosen == "auto" and r and r not in cands:
            cands.insert(0, r)
        elif chosen == "auto" and r and r in cands:
            cands.remove(r)
            cands.insert(0, r)
        return cands[:5]

    def _start_live(self, cfg: dict[str, Any]) -> None:
        self.mode = "live"
        cands = self._live_candidates(cfg)

        def on_live_task(task: str) -> dict[str, Any]:
            if self.task_running():
                return {"status": "busy", "message": "A computer task is already running. Wait for it or stop it first."}
            self.on_task(task)
            return {
                "status": "started",
                "message": (
                    "The task is running in the background; it is NOT finished yet. You already acknowledged "
                    "the request: do NOT reply or acknowledge again (no second 'On it'). Stay silent and wait "
                    "for [COMPUTER_TASK_RESULT]. Do not tell the user it is done."
                ),
            }

        session = LiveSession(cfg, self._relay, self.player, on_task=on_live_task,
                              on_stop=self.on_stop, model_candidates=cands)

        def relay_with_fallback(event: str, data: dict[str, Any]) -> None:
            if self._live is not session:
                return  # a stopped or superseded session must never touch the current state
            if event == "fatal" and data.get("kind") == "model":
                self._fallback_from_live(str(data.get("message") or "Live model unavailable"))
                return
            if event == "state" and data.get("state") == "off" and data.get("reason") in ("connect_failed", "unstable"):
                self._fallback_from_live(
                    "couldn't connect" if data.get("reason") == "connect_failed" else "the Live session kept disconnecting"
                )
                return
            self._relay(event, data)

        session.emit = relay_with_fallback
        self._live = session
        session.start()

    def _fallback_from_live(self, reason: str) -> None:
        """Live couldn't start (model/key/quota): switch to on-device speech when available, else cloud silent."""
        cfg = self._cfg
        fallback = "local" if local_speech.local_available() else "silent"
        label = "local voice" if fallback == "local" else "the silent fallback"
        self.emit("info", {"message": f"Gemini Live unavailable ({reason[:120]}) - switching to {label}."})
        live, self._live = self._live, None
        if live is not None:
            threading.Thread(target=live.stop, daemon=True).start()
        if not looks_like_gemini(str(cfg.get("api_key") or ""), str(cfg.get("base_url") or "")):
            self.mode = "off"
            self.emit("state", {"state": "off", "mode": "off"})
            return
        self._start_silent(cfg, fallback)

    def _start_silent(self, cfg: dict[str, Any], engine: str = "silent") -> None:
        engine = "local" if engine == "local" else "silent"
        self.mode = engine
        sv = SilentVoice(cfg, self._relay, self.player, self.clip_player,
                         task_running=self.task_running, on_stop=self.on_stop,
                         on_task=self.on_task, speak_enabled=self.speak_enabled, engine=engine)
        self._silent = sv
        sv.start()

    def stop(self, emit_state: bool = True) -> None:
        live, self._live = self._live, None
        silent, self._silent = self._silent, None
        if live is not None:
            try:
                live.stop()
            except Exception:
                pass
        if silent is not None:
            try:
                silent.stop()
            except Exception:
                pass
        try:
            self.player.interrupt()
            self.clip_player.stop()
        except Exception:
            pass
        self.mode = "off"
        if emit_state:
            self.emit("state", {"state": "off", "mode": "off"})

    def _relay(self, event: str, data: dict[str, Any]) -> None:
        if event == "state":
            st = data.get("state")
            if st == "speaking":
                self._speaking_time = time.monotonic()
            self.emit("state", {**data, "mode": data.get("mode", self.mode)})
            return
        self.emit(event, data)

    # -- input ---------------------------------------------------------------
    def send_text(self, text: str) -> bool:
        """Type-to-talk. Live sends it into the conversation; silent routes it like speech."""
        text = (text or "").strip()
        if not text:
            return False
        if self.mode == "live" and self._live is not None:
            if self._live.send_text(text):
                return True
            self.emit("error", {"message": "Live session isn't ready yet - try again in a second."})
            return False
        if self.mode in ("silent", "local") and self._silent is not None:
            sv = self._silent
            if sv.task_running():
                if is_stop_phrase(text):
                    self.on_stop()
                    self.emit("assistant_text", {"text": "Stopped.", "final": True})
                    return True
                self.emit("info", {"message": "Still working on the current task - say 'stop' to cancel it first."})
                return True
            self.emit("user_text", {"text": text, "final": True, "source": "typed"})
            threading.Thread(target=self._silent_text_turn, args=(sv, text), name="silent-text-turn", daemon=True).start()
            return True
        return False

    def _silent_text_turn(self, sv: SilentVoice, text: str) -> None:
        sv._requesting.set()
        try:
            sv.emit("state", {"state": "thinking", "mode": sv.mode})
            try:
                decision = sv._route(text)
            except LLMError as exc:
                self.emit("error", {"message": exc.message})
                return
            mode = decision.get("mode", "chat")
            reply = str(decision.get("reply") or "").strip()
            task = str(decision.get("task") or "").strip()
            if mode == "computer" and task:
                ack = reply or "On it."
                self.emit("assistant_text", {"text": ack + f"\n\n→ {task}", "final": True, "ack": True})
                sv._speak(ack)
                self.on_task(task)
                return
            if not reply:
                reply = "Sorry, I'm not sure how to answer that."
            self.emit("assistant_text", {"text": reply, "final": True})
            sv._speak(reply)
        finally:
            sv._requesting.clear()
            if sv.running:
                self.emit("state", {"state": sv._idle_state(), "mode": sv.mode})

    def listen_once(self) -> None:
        if self.mode in ("silent", "local") and self._silent is not None:
            self._silent.listen_once()

    def cancel_listen(self) -> None:
        if self.mode in ("silent", "local") and self._silent is not None:
            self._silent.cancel_listen()

    def live_send_context(self, text: str) -> bool:
        if self.mode == "live" and self._live is not None:
            return self._live.send_context(text)
        return False

    def speak_text(self, text: str) -> None:
        """Speak text via TTS when the silent/local engine is active (no-op otherwise)."""
        if self.mode in ("silent", "local") and self._silent is not None:
            self._silent.speak_text(text)

    def configure_silent(self, cfg: dict[str, Any]) -> None:
        self._cfg = dict(cfg)
        if self._silent is not None:
            self._silent.configure(cfg)
