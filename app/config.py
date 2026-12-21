"""Persistent settings + Windows DPAPI secret storage.

Settings live in %APPDATA%/DeskPilot/config.json.  The API key is encrypted
with the current Windows user's DPAPI credentials, so the config file alone
never exposes it.  (Set DESKPILOT_DATA_DIR to relocate the data directory.)

On first use the settings are carried over from the old %APPDATA%/SkydiveAlt
folder if it exists, and keys protected with the old app's DPAPI entropy still
decrypt.
"""

from __future__ import annotations

import base64
import copy
import ctypes
import json
import os
import shutil
import sys
import threading
from ctypes import wintypes
from pathlib import Path
from typing import Any

APP_NAME = "DeskPilot"
LEGACY_APP_NAME = "SkydiveAlt"

# ----------------------------------------------------------------------------
# Provider presets
# ----------------------------------------------------------------------------
GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"

PROVIDERS: dict[str, dict[str, Any]] = {
    "gemini": {
        "label": "Google Gemini",
        "hint": "Recommended. Native Gemini API: vision, real-time voice (Live) and speech.",
        "base_url": GEMINI_BASE,
        "native": True,
        "agent_model": "gemini-3.8-flash",
        "needs_key": True,
        "key_url": "https://aistudio.google.com/apikey",
    },
    "openai": {
        "label": "OpenAI",
        "hint": "Official OpenAI API. Any vision-capable chat model works.",
        "base_url": "https://api.openai.com/v1",
        "native": False,
        "agent_model": "",
        "needs_key": True,
        "key_url": "https://platform.openai.com/api-keys",
    },
    "openrouter": {
        "label": "OpenRouter",
        "hint": "One key for hundreds of models (pick a vision-capable one).",
        "base_url": "https://openrouter.ai/api/v1",
        "native": False,
        "agent_model": "",
        "needs_key": True,
        "key_url": "https://openrouter.ai/keys",
    },
    "groq": {
        "label": "Groq",
        "hint": "Very fast inference. Pick a vision model from the list.",
        "base_url": "https://api.groq.com/openai/v1",
        "native": False,
        "agent_model": "",
        "needs_key": True,
        "key_url": "https://console.groq.com/keys",
    },
    "ollama": {
        "label": "Ollama (local)",
        "hint": "Runs on your PC. Needs a vision model, e.g. qwen2.5vl or llama3.2-vision.",
        "base_url": "http://localhost:11434/v1",
        "native": False,
        "agent_model": "",
        "needs_key": False,
        "key_url": "",
    },
    "lmstudio": {
        "label": "LM Studio (local)",
        "hint": "Local OpenAI-compatible server started from LM Studio.",
        "base_url": "http://localhost:1234/v1",
        "native": False,
        "agent_model": "",
        "needs_key": False,
        "key_url": "",
    },
    "custom": {
        "label": "Custom (OpenAI-compatible)",
        "hint": "Any server that speaks /chat/completions, e.g. vLLM, LiteLLM, Together, Fireworks.",
        "base_url": "",
        "native": False,
        "agent_model": "",
        "needs_key": False,
        "key_url": "",
    },
}

DEFAULT_CONFIG: dict[str, Any] = {
    "provider": "gemini",
    "base_url": GEMINI_BASE,
    "api_key": "",            # stored DPAPI-encrypted ("dpapi:...") on disk
    "saved_keys": {},         # provider -> DPAPI-encrypted key, so switching providers doesn't lose keys
    "native_gemini": True,
    "model": "gemini-3.8-flash",
    "live_model": "auto",
    "stt_model": "auto",
    "tts_model": "auto",
    "tts_voice": "auto",
    "models_cache": [],       # last fetched model ids for the current provider/base
    "voice_mode": "auto",     # auto | live | local | silent | off
    "wake_word_enabled": False,          # retired: voice listens immediately after Start voice
    "wake_word": "Hey DeskPilot",        # kept for config compatibility
    "gemini_voice": "Kore",
    "speak_replies": True,
    "mouse_speed": 0.2,       # 0 = instant, 1 = very silky
    "type_speed": 0.25,       # 0 = fast, 1 = human-like
    "theme": "dark",          # dark | light
    "config_version": 2,
    "max_steps": 25,
    "pause_on_mouse": True,
    "show_overlay": True,
    "show_ripple": True,
    "screenshot_max_width": 1400,
    "show_thoughts": True,
    "window_geometry": "",
    "window_page": "control",
    "onboarded": False,
}

# Version 1 shipped with slower motion defaults; configs saved by it hold those
# values explicitly.  Bump CONFIG_VERSION whenever defaults change so existing
# installs pick up the new feel instead of being stuck on the old numbers.
CONFIG_VERSION = 2
_V1_DEFAULT_REMAP = {
    "mouse_speed": (0.55, 0.2),
    "type_speed": (0.5, 0.25),
}
THEMES = ("dark", "light")

# ----------------------------------------------------------------------------
# DPAPI helpers (ctypes only, no pywin32 dependency)
# ----------------------------------------------------------------------------


class _DataBlob(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]


def _blob_in(data: bytes):
    buf = ctypes.create_string_buffer(data, len(data))
    return _DataBlob(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char))), buf


def _blob_out_bytes(blob: _DataBlob) -> bytes:
    try:
        return ctypes.string_at(blob.pbData, blob.cbData)
    finally:
        ctypes.windll.kernel32.LocalFree(blob.pbData)


_DPAPI_ENTROPY = b"DeskPilot.config.v1"
# Blobs saved by the app under its old name use a different entropy value.
_LEGACY_DPAPI_ENTROPIES = (b"SkydiveAlt.config.v1",)


def _dpapi_protect(plain: bytes) -> bytes:
    crypt32 = ctypes.windll.crypt32
    blob_in, _buf = _blob_in(plain)
    blob_out = _DataBlob()
    entropy, _ebuf = _blob_in(_DPAPI_ENTROPY)
    ok = crypt32.CryptProtectData(
        ctypes.byref(blob_in), "DeskPilot API key", ctypes.byref(entropy),
        None, None, 0x1, ctypes.byref(blob_out),
    )
    if not ok:
        raise OSError("CryptProtectData failed")
    return _blob_out_bytes(blob_out)


def _dpapi_unprotect(cipher: bytes) -> bytes:
    crypt32 = ctypes.windll.crypt32
    last_error: Exception | None = None
    for entropy_bytes in (_DPAPI_ENTROPY, *_LEGACY_DPAPI_ENTROPIES):
        blob_in, _buf = _blob_in(cipher)
        blob_out = _DataBlob()
        entropy, _ebuf = _blob_in(entropy_bytes)
        ok = crypt32.CryptUnprotectData(
            ctypes.byref(blob_in), None, ctypes.byref(entropy),
            None, None, 0x1, ctypes.byref(blob_out),
        )
        if ok:
            return _blob_out_bytes(blob_out)
        last_error = OSError("CryptUnprotectData failed")
    raise last_error or OSError("CryptUnprotectData failed")


def encrypt_secret(plain: str) -> str:
    """Encrypt an API key for storage. Empty stays empty."""
    if not plain:
        return ""
    try:
        return "dpapi:" + base64.b64encode(_dpapi_protect(plain.encode("utf-8"))).decode("ascii")
    except Exception:
        # Non-Windows or restricted environment: obfuscate only (still not plain).
        return "b64:" + base64.b64encode(plain.encode("utf-8")).decode("ascii")


def decrypt_secret(stored: str) -> str:
    if not stored:
        return ""
    try:
        if stored.startswith("dpapi:"):
            return _dpapi_unprotect(base64.b64decode(stored[6:])).decode("utf-8")
        if stored.startswith("b64:"):
            return base64.b64decode(stored[4:]).decode("utf-8")
    except Exception:
        return ""
    return stored  # tolerate hand-edited plain keys


# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------


def _migrate_legacy_dir(new_dir: Path, base: Path) -> None:
    """One-time copy of the old SkydiveAlt settings into the DeskPilot data folder (never raises)."""
    try:
        legacy = base / LEGACY_APP_NAME
        if not legacy.is_dir() or legacy.resolve() == new_dir.resolve():
            return
        if (new_dir / "config.json").exists() or not (legacy / "config.json").exists():
            return
        new_dir.mkdir(parents=True, exist_ok=True)
        for item in legacy.iterdir():
            if not item.is_file() or item.name.endswith(".lock") or item.name == "error.log":
                continue
            target = new_dir / item.name
            if not target.exists():
                shutil.copy2(item, target)
    except Exception:
        pass


def data_dir() -> Path:
    override = os.environ.get("DESKPILOT_DATA_DIR") or os.environ.get("SKYDIVEALT_DATA_DIR")
    if override:
        d = Path(override)
    else:
        base = Path(os.environ.get("APPDATA") or str(Path.home()))
        d = base / APP_NAME
        _migrate_legacy_dir(d, base)
    d.mkdir(parents=True, exist_ok=True)
    return d


def log_error(text: str) -> None:
    """Append a timestamped note/traceback to error.log in the data dir (never raises)."""
    try:
        import datetime

        with (data_dir() / "error.log").open("a", encoding="utf-8") as fh:
            fh.write(f"\n[{datetime.datetime.now().isoformat(timespec='seconds')}]\n{text}\n")
    except Exception:
        pass


def resource_dir() -> Path:
    """Directory holding bundled resources (works in source and in PyInstaller)."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)  # type: ignore[attr-defined]
    return Path(__file__).resolve().parent.parent


class Config:
    def __init__(self, path: Path | None = None):
        self.path = path or (data_dir() / "config.json")
        self._lock = threading.RLock()
        self._data: dict[str, Any] = copy.deepcopy(DEFAULT_CONFIG)
        self._stored_key = ""      # encrypted form as on disk
        self.load()

    # -- persistence ---------------------------------------------------------
    def load(self) -> None:
        with self._lock:
            data = copy.deepcopy(DEFAULT_CONFIG)
            stored_key = ""
            raw: dict[str, Any] | None = None
            migrated = False
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    raw = loaded
                    for k, v in raw.items():
                        if k in data:
                            data[k] = v
                    if not isinstance(data.get("saved_keys"), dict):
                        data["saved_keys"] = {}
                    stored_key = str(raw.get("api_key", "") or "")
            except FileNotFoundError:
                pass
            except Exception:
                # Corrupt config: keep a backup, start from defaults.
                try:
                    self.path.replace(self.path.with_suffix(".corrupt.json"))
                except Exception:
                    pass
            if raw is not None:
                try:
                    version = int(raw.get("config_version") or 1)
                except (TypeError, ValueError):
                    version = 1
                if version < CONFIG_VERSION:
                    for key, (old, new) in _V1_DEFAULT_REMAP.items():
                        try:
                            if key in raw and abs(float(raw[key]) - old) < 1e-6:
                                data[key] = new
                        except (TypeError, ValueError):
                            pass
                    data["config_version"] = CONFIG_VERSION
                    migrated = True
            if str(data.get("theme") or "dark") not in THEMES:
                data["theme"] = "dark"
            self._data = data
            self._stored_key = stored_key
            if migrated:
                self.save()

    def save(self) -> None:
        with self._lock:
            out = dict(self._data)
            out["api_key"] = self._stored_key
            out["saved_keys"] = dict(self._data.get("saved_keys") or {})
            tmp = self.path.with_suffix(".tmp")
            try:
                tmp.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
                os.replace(tmp, self.path)
            except Exception:
                pass

    # -- accessors -----------------------------------------------------------
    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            if key == "api_key":
                return decrypt_secret(self._stored_key)
            return self._data.get(key, default)

    def set(self, key: str, value: Any, save: bool = True) -> None:
        with self._lock:
            if key == "api_key":
                if value == self.api_key():
                    return
                self._stored_key = encrypt_secret(str(value or "").strip())
            else:
                self._data[key] = value
            if save:
                self.save()

    def update(self, values: dict[str, Any], save: bool = True) -> None:
        with self._lock:
            for k, v in values.items():
                self.set(k, v, save=False)
            if save:
                self.save()

    def api_key(self) -> str:
        with self._lock:
            return decrypt_secret(self._stored_key)

    def has_api_key(self) -> bool:
        return bool(self.api_key())

    def as_dict(self) -> dict[str, Any]:
        with self._lock:
            d = dict(self._data)
            d["api_key"] = self.api_key()
            return d


def key_hint(key: str) -> str:
    """Return a masked hint for display, never the full key."""
    key = (key or "").strip()
    if not key:
        return ""
    if len(key) <= 8:
        return "•" * len(key)
    return f"{key[:4]}…{key[-4:]}"


def looks_like_gemini(key: str, base_url: str) -> bool:
    base = (base_url or "").lower()
    if "generativelanguage.googleapis.com" in base:
        return True
    return (key or "").strip().startswith("AIza")
