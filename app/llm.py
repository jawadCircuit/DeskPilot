"""LLM access layer: native Gemini REST + any OpenAI-compatible server.

No SDK dependencies - just requests - so the exe stays small and every
provider that speaks /chat/completions works.
"""

from __future__ import annotations

import base64
import json
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import requests
from requests.adapters import HTTPAdapter

from .config import GEMINI_BASE, looks_like_gemini

USER_AGENT = "DeskPilot/1.0 (+Windows desktop copilot)"

_SHARED_SESSION: requests.Session | None = None
_SHARED_SESSION_LOCK = threading.Lock()


def get_shared_session() -> requests.Session:
    """One keep-alive connection pool shared by every LLMClient in the app.

    A fresh LLMClient used to come with a cold requests.Session, so the first request of
    every task paid for a new TCP + TLS handshake. Reusing a pooled session keeps the
    connection to Gemini warm between steps and between tasks.
    """
    global _SHARED_SESSION
    if _SHARED_SESSION is None:
        with _SHARED_SESSION_LOCK:
            if _SHARED_SESSION is None:
                sess = requests.Session()
                sess.headers.update({"User-Agent": USER_AGENT})
                adapter = HTTPAdapter(pool_connections=8, pool_maxsize=8)
                sess.mount("https://", adapter)
                sess.mount("http://", adapter)
                _SHARED_SESSION = sess
    return _SHARED_SESSION


class LLMError(Exception):
    def __init__(self, message: str, status: int | None = None, code: str | None = None, timed_out: bool = False):
        super().__init__(message)
        self.message = message
        self.status = status
        self.code = code
        self.timed_out = bool(timed_out)

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.message


@dataclass
class Turn:
    role: str                      # "user" | "assistant"
    text: str = ""
    images: list[bytes] = field(default_factory=list)  # JPEG bytes


# ----------------------------------------------------------------------------
# Model catalog preferences / auto-selection
# ----------------------------------------------------------------------------
# Ordered for speed. Measured with the same screenshot on a real key (Dec 2026):
#   gemini-flash-lite-latest / gemini-3.1-flash-lite / gemini-3.5-flash-lite ... 1-2.5 s per step
#   gemini-3.6-flash / gemini-3.5-flash ...................................... 16 s, sometimes 60-100 s+
#   gemini-3.8-flash / gemini-3.7-flash ...................................... 45-93 s, often out of quota (429)
# A computer-use step must come back in a couple of seconds, so the "lite" Flash models come first
# and the heavier flash models are only used when no lite model exists for the key.
GEMINI_AGENT_PREFS = [
    "gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-flash-lite-latest",
    "gemini-3.6-flash", "gemini-3.5-flash", "gemini-3.8-flash", "gemini-3.7-flash",
    "gemini-3-flash-preview", "gemini-flash-latest", "gemini-2.5-flash", "gemini-2.5-pro",
]

# A slow model is as bad as a broken one: if the chosen model hasn't answered within this many
# seconds the client abandons it and switches to the next candidate (a lite model answers in ~1-2 s).
PRIMARY_STEP_READ_TIMEOUT = 14.0
FALLBACK_STEP_READ_TIMEOUT = 12.0
GEMINI_LIVE_PREFS = [
    "gemini-4-live", "gemini-3.8-live", "gemini-3.1-flash-live-preview",
    "gemini-2.5-flash-native-audio-preview-12-2025", "gemini-live-2.5-flash-native-audio",
    "gemini-2.5-flash-native-audio-preview", "gemini-live-1", "gemini-2.0-flash-live-001",
]
GEMINI_TTS_PREFS = [
    "gemini-3.8-flash-tts", "gemini-3.5-flash-tts", "gemini-3.1-flash-tts-preview",
    "gemini-2.5-flash-preview-tts", "gemini-2.5-flash-tts", "gemini-2.5-pro-preview-tts",
]
GEMINI_STT_PREFS = ["gemini-3.5-transcribe", "gemini-transcribe-1", "gemini-3.5-transcribe-live"]
OPENAI_TTS_PREFS = ["gpt-4o-mini-tts", "tts-1-hd", "tts-1", "gemini-3.8-flash-tts", "tts"]
OPENAI_STT_PREFS = ["whisper-1", "gpt-4o-transcribe", "gpt-4o-mini-transcribe", "whisper-large-v3", "whisper-large-v3-turbo"]

_BAD_AGENT_TOKENS = (
    "embed", "tts", "audio", "image", "dall-e", "whisper", "transcribe", "moderation",
    "realtime", "live", "veo", "imagen", "sora", "video", "rerank", "ocr", "guard",
    "computer-use", "deep-research", "robotics", "translate", "codex", "aqa", "learnlm",
)


def _norm_ids(names: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for n in names:
        n = str(n or "").strip()
        if n.startswith("models/"):
            n = n[len("models/"):]
        if n and n not in seen:
            seen.add(n)
            out.append(n)
    return out


def _score_general(name: str) -> float:
    base = name.lower().split("/")[-1]
    if any(t in base for t in _BAD_AGENT_TOKENS):
        return -1000.0
    s = 0.0
    if "flash" in base:
        s += 5
    if base.startswith(("gpt-5", "gpt-6", "gpt-7")) or "gpt-5." in base:
        s += 6
    if "gpt-4.1" in base or "gpt-4o" in base:
        s += 4
    if "sonnet" in base:
        s += 5
    if "opus" in base:
        s += 3
    if "haiku" in base:
        s += 1
    if any(t in base for t in ("llama", "qwen", "mistral", "deepseek", "kimi", "glm", "grok", "pixtral")):
        s += 2
    for tiny in ("lite", "mini", "nano", "small", "tiny", "flash-lite"):
        if tiny in base:
            s -= 1.5
    if any(t in base for t in ("preview", "-exp", "beta")):
        s -= 0.5
    if "latest" in base:
        s += 0.5
    m = re.search(r"(\d+(?:\.\d+)?)", base)
    if m:
        try:
            s += min(float(m.group(1)), 9.0) * 0.15
        except ValueError:
            pass
    if re.search(r"20\d{2}[-_]?\d{2}[-_]?\d{2}|-\d{4}$", base):
        s -= 0.7  # dated snapshot
    return s


def _first_pref(avail: list[str], prefs: list[str]) -> str | None:
    avail_set = set(avail)
    for p in prefs:
        if p in avail_set:
            return p
    return None


def _best_scored(avail: list[str], exclude_tokens: tuple[str, ...] = ()) -> str | None:
    best, best_s = None, 0.5
    for n in avail:
        low = n.lower()
        if any(t in low for t in exclude_tokens):
            continue
        s = _score_general(n)
        if s > best_s:
            best, best_s = n, s
    return best


def _pick_contains(avail: list[str], must: tuple[str, ...], prefs: list[str], exclude: tuple[str, ...] = ()) -> str | None:
    p = _first_pref(avail, prefs)
    if p:
        return p
    cands = [n for n in avail if all(m in n.lower() for m in must) and not any(x in n.lower() for x in exclude)]
    if not cands:
        return None
    cands.sort(key=lambda n: (_score_general(n), -len(n)), reverse=True)
    return cands[0]


def _gemini_live_auto(avail_live: list[str], avail_all: list[str]) -> str | None:
    p = _first_pref(avail_live, GEMINI_LIVE_PREFS)
    if p:
        return p
    cands = [
        n for n in (avail_live or avail_all)
        if "live" in n.lower() and ("bidi" in n.lower() or n in avail_live)
        and not any(x in n.lower() for x in ("translate", "transcribe", "avatar", "duplex", "extended-thinking", "image", "tts"))
    ]
    if cands:
        cands.sort(key=lambda n: (_score_general(n), -len(n)), reverse=True)
        return cands[0]
    return _first_pref(GEMINI_LIVE_PREFS, GEMINI_LIVE_PREFS)


def resolve_models(models: dict[str, list[str]], cfg: dict[str, Any], strict_agent: bool = False) -> dict[str, str]:
    """Work out which concrete model ids to use for agent / live / stt / tts."""
    native = bool(cfg.get("native_gemini"))
    all_ids = models.get("all") or []
    gen_ids = models.get("generate") or all_ids
    live_ids = models.get("live") or []
    resolved: dict[str, str] = {}

    # ---- agent (vision) model
    cfg_model = (cfg.get("model") or "").strip()
    if cfg_model and cfg_model != "auto":
        if not (strict_agent and all_ids and cfg_model not in all_ids):
            resolved["agent"] = cfg_model
        else:
            cfg_model = ""
    if not resolved.get("agent"):
        if native:
            auto = _first_pref(gen_ids or all_ids, GEMINI_AGENT_PREFS) or _best_scored(gen_ids or all_ids)
        else:
            auto = _best_scored(gen_ids or all_ids)
        resolved["agent"] = auto or (gen_ids or all_ids or ["gemini-3.8-flash"])[0]

    # ---- live voice model (Gemini only)
    cfg_live = (cfg.get("live_model") or "auto").strip()
    if cfg_live and cfg_live != "auto":
        resolved["live"] = cfg_live
    elif native:
        resolved["live"] = _gemini_live_auto(live_ids, all_ids) or "gemini-3.8-live"
    else:
        resolved["live"] = ""

    # ---- transcription model
    cfg_stt = (cfg.get("stt_model") or "auto").strip()
    if cfg_stt and cfg_stt != "auto":
        resolved["stt"] = cfg_stt
    elif native:
        resolved["stt"] = _first_pref(all_ids, GEMINI_STT_PREFS) or resolved["agent"]
    else:
        resolved["stt"] = (
            _first_pref(all_ids, OPENAI_STT_PREFS)
            or _pick_contains(all_ids, ("whisper",), OPENAI_STT_PREFS, ("large-v3-turbo", "distil"))
            or "whisper-1"
        )

    # ---- speech synthesis model
    cfg_tts = (cfg.get("tts_model") or "auto").strip()
    if cfg_tts and cfg_tts != "auto":
        resolved["tts"] = cfg_tts
    elif native:
        resolved["tts"] = _pick_contains(all_ids, ("tts",), GEMINI_TTS_PREFS, ("lite", "preview-tts")) or _pick_contains(all_ids, ("tts",), GEMINI_TTS_PREFS) or "gemini-3.8-flash-tts"
    else:
        resolved["tts"] = _first_pref(all_ids, OPENAI_TTS_PREFS) or (
            _pick_contains(all_ids, ("tts",), OPENAI_TTS_PREFS) or "tts-1"
        )
    return resolved


# ----------------------------------------------------------------------------
# Error helper
# ----------------------------------------------------------------------------
def _short(text: str, n: int = 240) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text if len(text) <= n else text[: n - 1] + "…"


_NO_FAST_THINKING = (
    "pro", "tts", "image", "audio", "live", "transcribe", "embedding", "veo", "imagen", "vision",
    "computer-use", "robotics", "deep-research", "learnlm", "aqa", "guard", "lite",
)


def _gemini_thinking_config(model: str) -> dict[str, Any] | None:
    """Extra generationConfig that turns off hidden 'thinking' for Gemini Flash models.

    Gemini 3.x / 2.5 Flash otherwise reason for tens of seconds before every reply, which made
    each computer-use step take ~90 s. Pro, 'lite' and specialised models are left untouched
    (lite models are already fast and reject a zero budget). If a model rejects the option the
    client retries without it, so this is always safe to send.
    """
    m = (model or "").strip().lower().split("/")[-1]
    if not m.startswith("gemini-") or "flash" not in m:
        return None
    if any(t in m for t in _NO_FAST_THINKING):
        return None
    return {"thinkingBudget": 0}


_MEDIA_RES_SKIP = (
    "pro", "tts", "image", "audio", "live", "transcribe", "embedding", "veo", "imagen",
    "robotics", "computer-use", "deep-research", "learnlm", "aqa", "guard",
)


def _gemini_media_resolution(model: str) -> str | None:
    """Ask Gemini Flash to read screenshots at MEDIUM media resolution.

    Measured with the same screenshot on a real key (Dec 2026): default image tokens ~1971,
    MEDIUM ~1398 and roughly 0.5-1 s faster per step. LOW was faster still (~1135 tokens)
    but misread small taskbar icons, so MEDIUM is the safe middle. Pro / TTS / special models
    are left untouched, and if a model rejects the field the client retries without it.
    """
    m = (model or "").strip().lower().split("/")[-1]
    if not m.startswith("gemini-") or "flash" not in m:
        return None
    if any(t in m for t in _MEDIA_RES_SKIP):
        return None
    return "MEDIA_RESOLUTION_MEDIUM"


_FALLBACK_BAD = (
    "tts", "image", "audio", "live", "transcribe", "embedding", "veo", "imagen", "robotics",
    "computer-use", "deep-research", "learnlm", "aqa", "guard", "nano-banana", "lyria", "genie",
    "antigravity", "omni", "decision", "translate", "native-audio",
)


def _gemini_fallback_candidates(cache: list[str], current: str) -> list[str]:
    """Alternative Gemini chat models (from the user's own fetched model list) to try when the
    chosen model is rate-limited / quota-exhausted / overloaded / gone."""
    cur = (current or "").strip().lower().split("/")[-1]
    avail: list[str] = []
    for name in cache or []:
        n = str(name or "").strip()
        low = n.lower().split("/")[-1]
        if not low.startswith("gemini-") or "flash" not in low or low == cur or n in avail:
            continue
        if any(t in low for t in _FALLBACK_BAD):
            continue
        avail.append(n)
    out: list[str] = []
    for p in GEMINI_AGENT_PREFS:
        if p in avail and p not in out:
            out.append(p)
    for n in avail:
        if n not in out:
            out.append(n)
    return out[:4]


def _friendly_http_error(resp: requests.Response, label: str) -> LLMError:
    status = resp.status_code
    detail, code = "", None
    try:
        data = resp.json()
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict):
                detail = str(err.get("message") or "")
                code = err.get("status") or err.get("code") or err.get("type")
                if isinstance(code, int):
                    code = None
            elif isinstance(err, str):
                detail = err
            detail = detail or str(data.get("message") or data.get("detail") or "")
            code = code or data.get("code")
    except Exception:
        detail = resp.text or ""
    detail_s = _short(detail)
    low = (detail_s + " " + str(code or "")).lower()
    if status in (401, 403) or "api key not valid" in low or "api_key_invalid" in low or "invalid api key" in low or "incorrect api key" in low or "unauthorized" in low:
        msg = f"{label} rejected the API key (HTTP {status}). Check the key in Settings."
    elif status == 404 or "not found" in low and "model" in low:
        msg = f"{label}: model not found (HTTP {status}). Refresh the model list in Settings."
    elif status == 429 or "quota" in low or "rate limit" in low or "resource_exhausted" in low:
        msg = f"{label}: rate limit or quota reached (HTTP {status}). Wait a moment or pick another model/key."
    elif status == 400 and ("location" in low and "not supported" in low):
        msg = f"{label}: this model isn't available in your region."
    elif status >= 500:
        msg = f"{label}: server error (HTTP {status}). Try again in a moment."
    else:
        msg = f"{label} error (HTTP {status})."
    if detail_s:
        msg += f"  {detail_s}"
    return LLMError(msg, status=status, code=str(code) if code else None)


# ----------------------------------------------------------------------------
# Client
# ----------------------------------------------------------------------------
class LLMClient:
    """Thin stateless client built from a settings snapshot."""

    def __init__(self, cfg: dict[str, Any]):
        self.base_url = str(cfg.get("base_url") or "").strip().rstrip("/")
        self.api_key = str(cfg.get("api_key") or "").strip()
        self.native = bool(cfg.get("native_gemini")) and bool(self.base_url)
        self.model = str(cfg.get("model") or "").strip()
        self.live_model = str(cfg.get("live_model") or "auto").strip()
        self.stt_model = str(cfg.get("stt_model") or "auto").strip()
        self.tts_model = str(cfg.get("tts_model") or "auto").strip()
        self.strict_agent = False
        self.models_cache = [str(m) for m in (cfg.get("models_cache") or [])]
        # Set to (old_model, new_model, reason) when complete() had to switch models.
        self.last_fallback: tuple[str, str, str] | None = None
        self.session = get_shared_session()

    # -- construction helpers ------------------------------------------------
    @property
    def kind(self) -> str:
        return "Gemini" if self.native else "API"

    @property
    def label(self) -> str:
        return "Gemini" if self.native else "Provider"

    def validate(self) -> None:
        if not self.base_url:
            raise LLMError("No API base URL set. Open Settings and pick a provider.")
        if self.native:
            if not looks_like_gemini(self.api_key, self.base_url):
                raise LLMError("Gemini needs a Google AI Studio API key. Add it in Settings, or switch to an OpenAI-compatible provider.")
        elif not self.api_key and "localhost" not in self.base_url and "127.0.0.1" not in self.base_url:
            # Some self-hosted servers need no key; cloud ones will answer 401 with a clear message.
            pass

    # -- low level -----------------------------------------------------------
    def _gemini_headers(self) -> dict[str, str]:
        return {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}

    def _openai_headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def _gemini_generate(self, model: str, body: dict[str, Any], timeout: tuple[float, float]) -> dict[str, Any]:
        url = f"{self.base_url}/models/{model}:generateContent"
        attempts = 2
        resp = None
        for attempt in range(attempts):
            try:
                resp = self.session.post(url, headers=self._gemini_headers(), json=body, timeout=timeout)
            except requests.Timeout:
                raise LLMError("Gemini took too long to respond (timeout). Try again.", timed_out=True)
            except requests.ConnectionError:
                raise LLMError("Couldn't reach Gemini. Check your internet connection.")
            except requests.RequestException as exc:
                raise LLMError(f"Network error talking to Gemini: {_short(str(exc), 120)}")
            # 5xx (e.g. 503 "high demand") is usually a momentary blip: wait a beat and try once more.
            if resp.status_code >= 500 and attempt + 1 < attempts:
                time.sleep(1.2)
                continue
            break
        assert resp is not None
        if resp.status_code >= 400:
            raise _friendly_http_error(resp, "Gemini")
        try:
            return resp.json()
        except ValueError:
            raise LLMError("Gemini returned a response that wasn't JSON.")

    def _openai_chat(self, body: dict[str, Any], timeout: tuple[float, float]) -> dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        try:
            resp = self.session.post(url, headers=self._openai_headers(), json=body, timeout=timeout)
        except requests.Timeout:
            raise LLMError("The provider took too long to respond (timeout). Try again.")
        except requests.ConnectionError:
            raise LLMError(f"Couldn't connect to {self.base_url}. Is the server running and the base URL right?")
        except requests.RequestException as exc:
            raise LLMError(f"Network error: {_short(str(exc), 120)}")
        if resp.status_code >= 400:
            raise _friendly_http_error(resp, "Provider")
        try:
            return resp.json()
        except ValueError:
            raise LLMError("The provider returned a response that wasn't JSON (is the base URL an OpenAI-compatible /v1 endpoint?).")

    # -- chat ----------------------------------------------------------------
    def complete(
        self,
        turns: list[Turn],
        system: str | None = None,
        json_mode: bool = False,
        max_output_tokens: int | None = None,
        timeout: tuple[float, float] = (15, 150),
    ) -> str:
        self.validate()
        if not self.model:
            raise LLMError("No model selected. Open Settings and refresh the model list.")
        if not self.native:
            return self._complete_openai(turns, system, json_mode, max_output_tokens, timeout)
        try:
            connect_t, read_t = float(timeout[0]), float(timeout[1])
        except Exception:  # noqa: BLE001
            connect_t, read_t = 15.0, 150.0
        # Cap the wait for a single step: a model that needs half a minute is useless for gui control.
        try:
            return self._complete_gemini(turns, system, json_mode, max_output_tokens,
                                         (connect_t, min(read_t, PRIMARY_STEP_READ_TIMEOUT)))
        except LLMError as exc:
            if exc.status not in (404, 429, 500, 503) and not exc.timed_out:
                raise
            # The chosen model is rate-limited / out of quota / overloaded / gone / too slow.
            # Rather than failing the user's task, move on to the next known-good Gemini Flash
            # model and stay on it for the rest of this session.
            alt_timeout = (connect_t, min(read_t, FALLBACK_STEP_READ_TIMEOUT))
            for alt in _gemini_fallback_candidates(self.models_cache, self.model):
                try:
                    out = self._complete_gemini(turns, system, json_mode, max_output_tokens, alt_timeout, model=alt)
                except LLMError:
                    continue
                if exc.timed_out:
                    reason = "too slow"
                else:
                    reason = {404: "model not available", 429: "quota or rate limit reached"}.get(
                        int(exc.status or 0), "server busy")
                self.last_fallback = (self.model, alt, reason)
                self.model = alt
                return out
            raise

    def _complete_gemini(self, turns: list[Turn], system: str | None, json_mode: bool, max_tokens: int | None, timeout,
                         model: str | None = None) -> str:
        model = model or self.model
        contents: list[dict[str, Any]] = []
        for t in turns:
            parts: list[dict[str, Any]] = []
            if t.text:
                parts.append({"text": t.text})
            for img in t.images:
                parts.append({"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(img).decode("ascii")}})
            if not parts:
                continue
            contents.append({"role": "user" if t.role == "user" else "model", "parts": parts})
        if not contents:
            raise LLMError("Nothing to send to the model.")
        def build(thinking: dict[str, Any] | None, want_json: bool, media: str | None) -> dict[str, Any]:
            body: dict[str, Any] = {"contents": contents}
            if system:
                body["systemInstruction"] = {"parts": [{"text": system}]}
            gen_cfg: dict[str, Any] = {}
            if want_json:
                gen_cfg["responseMimeType"] = "application/json"
            if max_tokens:
                gen_cfg["maxOutputTokens"] = int(max_tokens)
            if thinking:
                gen_cfg["thinkingConfig"] = dict(thinking)
            if media:
                gen_cfg["mediaResolution"] = media
            if gen_cfg:
                body["generationConfig"] = gen_cfg
            return body

        # Try the fastest configuration first; on HTTP 400 drop optional extras one by one
        # (mediaResolution, then thinkingConfig, then responseMimeType) because some
        # models/endpoints reject them. Gemini often answers with a generic "invalid argument",
        # so the retry chain is what makes sending these options always safe.
        thinking = _gemini_thinking_config(model)
        media = _gemini_media_resolution(model) if any(t.images for t in turns) else None
        th: dict[str, Any] | None = thinking
        want_json: bool = bool(json_mode)
        res: str | None = media
        attempts: list[tuple[dict[str, Any] | None, bool, str | None]] = [(th, want_json, res)]
        while True:
            if res:
                res = None
            elif th:
                th = None
            elif want_json:
                want_json = False
            else:
                break
            attempts.append((th, want_json, res))
        data: dict[str, Any] | None = None
        for idx, (th, want_json, res) in enumerate(attempts):
            try:
                data = self._gemini_generate(model, build(th, want_json, res), timeout)
                break
            except LLMError as exc:
                nxt = attempts[idx + 1] if idx + 1 < len(attempts) else None
                if exc.status != 400 or nxt is None:
                    raise
                low = (exc.message or "").lower()
                # Key / billing / permission problems are never fixed by dropping extras.
                if "api key" in low or "rejected" in low or "quota" in low or "billing" in low:
                    raise
                drops_media = bool(res) and not nxt[2]
                drops_json = want_json and not nxt[1]
                drops_thinking = bool(th) and not nxt[0]
                about_media = "media" in low or "resolution" in low or "invalid argument" in low
                about_json = any(k in low for k in ("mimetype", "mime_type", "json", "response", "invalid argument"))
                about_thinking = any(k in low for k in ("thinking", "thought", "budget", "reasoning", "reason", "invalid argument"))
                if not ((drops_media and about_media) or (drops_json and about_json) or (drops_thinking and about_thinking)):
                    raise
                continue
        if data is None:
            raise LLMError("Gemini returned no response.")
        return _gemini_text_from_response(data)

    def _complete_openai(self, turns: list[Turn], system: str | None, json_mode: bool, max_tokens: int | None, timeout) -> str:
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        for t in turns:
            if t.images and t.role == "user":
                content: list[dict[str, Any]] = []
                if t.text:
                    content.append({"type": "text", "text": t.text})
                for img in t.images:
                    content.append({
                        "type": "image_url",
                        "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(img).decode("ascii")},
                    })
                messages.append({"role": "user", "content": content})
            else:
                messages.append({"role": t.role, "content": t.text})
        body: dict[str, Any] = {"model": self.model, "messages": messages}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if max_tokens:
            body["max_tokens"] = int(max_tokens)
        # Reasoning models (e.g. free "thinking" models on gateways) otherwise spend the whole
        # output budget thinking - slow voice turns, or finish_reason=length with no answer at
        # all. Ask them to answer directly; endpoints/models that reject the field get a
        # transparent retry without it (and we remember, so later calls skip it), same as
        # response_format below.
        if not getattr(self, "_no_reasoning_effort", False):
            body["reasoning_effort"] = "none"
        has_images = any(t.images for t in turns if t.role == "user")
        data: dict[str, Any] | None = None
        for _ in range(3):
            try:
                data = self._openai_chat(body, timeout)
                break
            except LLMError as exc:
                low = str(exc).lower()
                # Many text-only models just answer "400 Bad Request" (or 422) when a screenshot
                # is attached: nothing about reasoning/JSON/fields to retry - explain the real cause.
                about_images = any(k in low for k in ("image", "vision", "modal", "screenshot", "multi"))
                if has_images and exc.status in (400, 422) and not about_images:
                    hint = (" The selected model may be text-only - computer tasks send screenshots and need a vision-capable "
                            "model. Pick one under Settings > Models (e.g. a name containing 'vl' or 'vision').")
                    raise LLMError((exc.message or f"Provider error (HTTP {exc.status}).") + hint, status=exc.status, code=exc.code)
                if has_images and exc.status in (500, 502, 503, 504):
                    # The provider broke while handling the screenshot (free vision models are often overloaded
                    # upstream). Text-only chat with the same model can still work.
                    hint = (". The provider failed while handling the screenshot, not your key or settings - free vision "
                            "models are often overloaded upstream. Wait a moment and retry, pick another vision-capable "
                            "model in Settings > Models, or use a Gemini key. Text-only chat still works with this model.")
                    raise LLMError((exc.message or f"Provider error (HTTP {exc.status}).") + hint, status=exc.status, code=exc.code)
                if exc.status != 400:
                    raise
                generic = any(k in low for k in ("unsupported", "not supported", "unknown", "unrecognized", "extra")) and not about_images
                if "reasoning_effort" in body and ("reasoning" in low or "effort" in low or generic):
                    body.pop("reasoning_effort")
                    self._no_reasoning_effort = True
                    continue
                if "response_format" in body and ("response_format" in low or "json" in low or generic):
                    body.pop("response_format")
                    continue
                raise
        if data is None:
            raise LLMError("The provider rejected the request.")
        return _openai_text_from_response(data)

    # -- model listing -------------------------------------------------------
    def list_models(self) -> dict[str, list[str]]:
        """Return {'all': [...], 'generate': [...], 'live': [...]} for the provider."""
        self.validate()
        if self.native:
            return self._list_models_gemini()
        return self._list_models_openai()

    def _list_models_gemini(self) -> dict[str, list[str]]:
        ids: list[str] = []
        generate: list[str] = []
        live: list[str] = []
        page_token = ""
        for _ in range(8):
            params: dict[str, Any] = {"pageSize": 1000}
            if page_token:
                params["pageToken"] = page_token
            try:
                resp = self.session.get(f"{self.base_url}/models", headers=self._gemini_headers(), params=params, timeout=(15, 40))
            except requests.RequestException as exc:
                raise LLMError(f"Couldn't reach Gemini to list models: {_short(str(exc), 100)}")
            if resp.status_code >= 400:
                raise _friendly_http_error(resp, "Gemini")
            try:
                data = resp.json()
            except ValueError:
                raise LLMError("Gemini returned an unexpected model list.")
            for m in data.get("models") or []:
                name = str(m.get("name") or "").replace("models/", "")
                if not name:
                    continue
                methods = [str(x) for x in (m.get("supportedGenerationMethods") or [])]
                ids.append(name)
                if not methods or "generateContent" in methods:
                    generate.append(name)
                if "bidiGenerateContent" in methods or "bidiGenerateContentConstrained" in methods:
                    live.append(name)
            page_token = str(data.get("nextPageToken") or "")
            if not page_token:
                break
        all_ids = _norm_ids(ids)
        return {"all": all_ids, "generate": _norm_ids(generate), "live": _norm_ids(live)}

    def _list_models_openai(self) -> dict[str, list[str]]:
        try:
            resp = self.session.get(f"{self.base_url}/models", headers=self._openai_headers(), timeout=(15, 40))
        except requests.RequestException as exc:
            raise LLMError(f"Couldn't reach {self.base_url} to list models: {_short(str(exc), 100)}")
        if resp.status_code >= 400:
            raise _friendly_http_error(resp, "Provider")
        try:
            data = resp.json()
        except ValueError:
            raise LLMError("The /models endpoint didn't return JSON. Check the base URL (it should end in /v1 or similar).")
        items = data.get("data") if isinstance(data, dict) else data
        if items is None and isinstance(data, dict):
            items = data.get("models")
        ids: list[str] = []
        for m in items or []:
            if isinstance(m, dict):
                ids.append(str(m.get("id") or m.get("name") or ""))
            elif isinstance(m, str):
                ids.append(m)
        all_ids = _norm_ids(ids)
        if not all_ids:
            raise LLMError("The provider returned an empty model list. Pick a model manually or try another provider.")
        return {"all": all_ids, "generate": all_ids, "live": []}

    # -- connection test -----------------------------------------------------
    def test_connection(self, want_models: bool = True) -> dict[str, Any]:
        """Checks key, model list and a tiny completion. Returns a report dict."""
        t0 = time.perf_counter()
        models = self.list_models() if want_models else {"all": [], "generate": [], "live": []}
        resolved = resolve_models(models, {
            "native_gemini": self.native, "model": self.model, "live_model": self.live_model,
            "stt_model": self.stt_model, "tts_model": self.tts_model,
        }, strict_agent=bool(models.get("all")))
        self.model = resolved["agent"]
        reply = self.complete(
            [Turn(role="user", text="Reply with the single word: pong")],
            system="You are a connectivity check. Answer with one word.",
            max_output_tokens=16,
            timeout=(10, 45),
        )
        elapsed = time.perf_counter() - t0
        return {
            "ok": True, "latency": elapsed, "reply": _short(reply, 40), "models": models,
            "resolved": resolved, "kind": self.kind,
        }

    # -- persisted resolved config helper ------------------------------------
    def resolved(self, models: dict[str, list[str]] | None = None, strict_agent: bool = True) -> dict[str, str]:
        if models is None:
            cached = {"all": [], "generate": [], "live": []}
        else:
            cached = models
        return resolve_models(cached, {
            "native_gemini": self.native, "model": self.model, "live_model": self.live_model,
            "stt_model": self.stt_model, "tts_model": self.tts_model,
        }, strict_agent=strict_agent and bool(cached.get("all", [])))


# ----------------------------------------------------------------------------
# Response text extraction
# ----------------------------------------------------------------------------
def _gemini_text_from_response(data: dict[str, Any]) -> str:
    if not isinstance(data, dict):
        return ""
    fb = data.get("promptFeedback") or {}
    if fb.get("blockReason"):
        raise LLMError(f"Gemini blocked the prompt ({fb.get('blockReason')}). Try rephrasing.")
    cands = data.get("candidates") or []
    if not cands:
        raise LLMError("Gemini returned no answer (empty response).")
    cand = cands[0] or {}
    content = cand.get("content") or {}
    texts: list[str] = []
    for part in content.get("parts") or []:
        if not isinstance(part, dict):
            continue
        if part.get("thought") is True:
            continue
        if "text" in part:
            texts.append(str(part.get("text") or ""))
    text = "".join(texts).strip()
    if not text:
        reason = str(cand.get("finishReason") or "")
        if reason in ("MAX_TOKENS",):
            raise LLMError("Gemini ran out of output tokens before answering. Try a shorter instruction or a lighter model.")
        if reason in ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST"):
            raise LLMError(f"Gemini refused to answer (finish reason: {reason}).")
        if reason == "RECITATION":
            raise LLMError("Gemini stopped: recitation detected. Try rephrasing.")
        raise LLMError(f"Gemini returned an empty answer (finish reason: {reason or 'unknown'}).")
    return text


def _openai_text_from_response(data: dict[str, Any]) -> str:
    if not isinstance(data, dict):
        return ""
    if isinstance(data.get("error"), (dict, str)):
        err = data["error"]
        msg = err.get("message") if isinstance(err, dict) else str(err)
        raise LLMError(f"Provider error: {_short(str(msg), 240)}")
    choices = data.get("choices") or []
    if not choices:
        raise LLMError("The provider returned no choices. Is this an OpenAI-compatible chat endpoint?")
    ch = choices[0] or {}
    msg = ch.get("message") or {}
    content = msg.get("content")
    if isinstance(content, list):
        texts = []
        for p in content:
            if isinstance(p, dict):
                texts.append(str(p.get("text") or p.get("content") or ""))
            elif isinstance(p, str):
                texts.append(p)
        text = "".join(texts)
    elif content is None:
        text = ""
    else:
        text = str(content)
    text = text.strip()
    if not text:
        finish = str(ch.get("finish_reason") or "")
        if finish == "length":
            raise LLMError("The model hit its output limit before answering (thinking/reasoning models can spend it all before replying). Try another model or a shorter instruction.")
        if finish == "content_filter":
            raise LLMError("The provider's content filter blocked the answer.")
        # Some reasoning models only return reasoning text.
        reasoning = msg.get("reasoning_content") or msg.get("reasoning")
        if isinstance(reasoning, str) and reasoning.strip():
            raise LLMError("The model returned only reasoning and no answer. Try another model (it may not support vision/chat properly).")
        raise LLMError(f"The model returned an empty answer (finish reason: {finish or 'unknown'}).")
    return text


# ----------------------------------------------------------------------------
# Speech (TTS / STT) - REST based
# ----------------------------------------------------------------------------
class SpeechError(LLMError):
    pass


def _speech_client(cfg: dict[str, Any]) -> LLMClient:
    c = cfg.get("client")
    if isinstance(c, LLMClient):
        return c
    return LLMClient(cfg)


def resolve_speech_models(cfg: dict[str, Any], client: LLMClient | None = None) -> dict[str, str]:
    c = client or _speech_client(cfg)
    cached = cfg.get("models_cache") or []
    models = {"all": list(cached), "generate": list(cached), "live": []}
    r = resolve_models(models, {
        "native_gemini": c.native, "model": c.model or "auto", "live_model": c.live_model,
        "stt_model": c.stt_model, "tts_model": c.tts_model,
    })
    if not c.native and not cached:
        # Without a cached list, prefer common OpenAI-compatible defaults.
        if c.stt_model in ("", "auto"):
            r["stt"] = "whisper-1"
        if c.tts_model in ("", "auto"):
            r["tts"] = "tts-1"
    return r


def synthesize_speech(cfg: dict[str, Any], text: str, voice: str, client: LLMClient | None = None) -> tuple[bytes, str]:
    """Return (audio_bytes, fmt) where fmt is 'pcm' (24 kHz s16le), 'wav' or 'mp3'."""
    text = (text or "").strip()
    if not text:
        raise SpeechError("Nothing to say.")
    c = client or _speech_client(cfg)
    c.validate()
    models = resolve_speech_models(cfg, c)
    tts_model = models["tts"]
    if c.native:
        body = {
            "contents": [{"role": "user", "parts": [{"text": (
                "Say the following in a warm, natural, conversational voice, exactly as written: " + text
            )}]}],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice or "Kore"}}},
            },
        }
        try:
            data = c._gemini_generate(tts_model, body, (15, 120))
        except LLMError as exc:
            raise SpeechError(exc.message, exc.status, exc.code)
        pcm, rate = _gemini_audio_from_response(data)
        return pcm, f"pcm:{rate}"
    body = {"model": tts_model, "input": text, "voice": voice or "alloy", "response_format": "pcm"}
    try:
        resp = c.session.post(f"{c.base_url}/audio/speech", headers=c._openai_headers(), json=body, timeout=(15, 120))
        if resp.status_code >= 400:
            base = _friendly_http_error(resp, "Provider TTS")
            raise SpeechError(base.message, base.status, base.code)
    except requests.RequestException as exc:
        raise SpeechError(f"Couldn't reach the speech endpoint: {_short(str(exc), 100)}")
    data = resp.content or b""
    if not data:
        raise SpeechError("The speech endpoint returned no audio.")
    return data, _sniff_audio_format(data, resp.headers.get("Content-Type", ""))


def _sniff_audio_format(data: bytes, content_type: str) -> str:
    ct = (content_type or "").lower()
    if data[:4] == b"RIFF":
        return "wav"
    if data[:3] == b"ID3" or (len(data) > 1 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0):
        return "mp3"
    if "mpeg" in ct or "mp3" in ct:
        return "mp3"
    if "wav" in ct:
        return "wav"
    if "pcm" in ct or "octet-stream" in ct or not ct:
        m = re.search(r"rate=(\d+)", ct)
        return f"pcm:{m.group(1) if m else 24000}"
    return f"pcm:24000"


def _gemini_audio_from_response(data: dict[str, Any]) -> tuple[bytes, int]:
    cands = data.get("candidates") or []
    if not cands:
        raise SpeechError("Gemini TTS returned no audio.")
    parts = ((cands[0] or {}).get("content") or {}).get("parts") or []
    chunks: list[bytes] = []
    rate = 24000
    mime = ""
    for p in parts:
        if not isinstance(p, dict):
            continue
        inline = p.get("inlineData") or p.get("inline_data")
        if isinstance(inline, dict) and inline.get("data"):
            chunks.append(base64.b64decode(inline["data"]))
            mime = str(inline.get("mimeType") or inline.get("mime_type") or mime)
    if not chunks:
        raise SpeechError("Gemini TTS returned no audio data (the model may not be a TTS model).")
    m = re.search(r"rate=(\d+)", mime)
    if m:
        rate = int(m.group(1))
    elif "wav" in mime.lower() or "l16" not in mime.lower():
        rate = 24000
    return b"".join(chunks), rate


def transcribe_audio(cfg: dict[str, Any], wav_bytes: bytes, client: LLMClient | None = None, language: str | None = None) -> str:
    """Transcribe a WAV recording using the configured API key."""
    if not wav_bytes:
        raise SpeechError("Empty recording.")
    c = client or _speech_client(cfg)
    c.validate()
    if c.native:
        model = resolve_speech_models(cfg, c)["stt"]
        prompt = ("Transcribe the speech in this audio exactly as spoken. Reply with only the transcript text, "
                  "no quotes, no notes. If there is no speech, reply with an empty string.")
        if language:
            prompt += f" The audio is in language code: {language}."
        body = {
            "contents": [{"role": "user", "parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": "audio/wav", "data": base64.b64encode(wav_bytes).decode("ascii")}},
            ]}],
            "generationConfig": {"responseMimeType": "text/plain"},
        }
        try:
            data = c._gemini_generate(model, body, (15, 120))
            text = _gemini_text_from_response(data)
        except LLMError as exc:
            raise SpeechError(exc.message, exc.status, exc.code)
        return _clean_transcript(text)
    model = resolve_speech_models(cfg, c)["stt"]
    headers = {"Authorization": f"Bearer {c.api_key}"} if c.api_key else {}
    try:
        resp = c.session.post(
            f"{c.base_url}/audio/transcriptions", headers=headers,
            files={"file": ("speech.wav", wav_bytes, "audio/wav")},
            data={"model": model, "response_format": "json"},
            timeout=(15, 120),
        )
    except requests.RequestException as exc:
        raise SpeechError(f"Couldn't reach the transcription endpoint: {_short(str(exc), 100)}")
    if resp.status_code >= 400:
        base = _friendly_http_error(resp, "Transcription")
        raise SpeechError(base.message + " (If this provider has no /audio/transcriptions endpoint, add a Gemini key for voice or use a Whisper-capable provider.)", base.status, base.code)
    try:
        data = resp.json()
        text = str(data.get("text") or "") if isinstance(data, dict) else str(data)
    except ValueError:
        text = resp.text or ""
    return _clean_transcript(text)


def _clean_transcript(text: str) -> str:
    t = (text or "").strip()
    if len(t) >= 2 and t[0] in "\"'" and t[-1] == t[0]:
        t = t[1:-1].strip()
    return t
