"""On-device speech layer for text-only chat models.

* STT: Vosk (small English model, ~40 MB, downloaded once on first use and cached
  under the DeskPilot data folder).  Nothing is uploaded to a provider.
* TTS: the voices that ship with Windows, through System.Speech (SAPI).  Audio is
  written to a temporary WAV and played by the normal clip player, so Stop and
  interruption keep working exactly as with cloud speech.

Heavy work is deliberately lazy: importing this module never imports Vosk, starts
PowerShell, or touches the network, so Gemini Live and cloud speech are unaffected.
"""

from __future__ import annotations

import importlib.util
import io
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import wave
import zipfile
from pathlib import Path
from typing import Any, Callable

VOSK_MODEL_NAME = "vosk-model-small-en-us-0.15"
VOSK_MODEL_URL = f"https://alphacephei.com/vosk/models/{VOSK_MODEL_NAME}.zip"
VOSK_MODEL_SIZE_MB = 40

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_model_lock = threading.Lock()
_model: Any = None
_model_path: str = ""
_voice_name_cache: str | None = None
_voice_name_done = False


class LocalSpeechError(Exception):
    """On-device STT/TTS failed; the message is safe to show to the user."""


# ----------------------------------------------------------------------------
# Availability + paths
# ----------------------------------------------------------------------------
def stt_available() -> bool:
    """True when the Vosk package is importable (the model itself downloads on demand)."""
    try:
        return importlib.util.find_spec("vosk") is not None
    except (ImportError, ValueError):
        return False


def tts_available() -> bool:
    """True when Windows speech synthesis (PowerShell + System.Speech) is present."""
    if sys.platform != "win32":
        return False
    return bool(_powershell_exe())


def local_available() -> bool:
    return stt_available()


def _powershell_exe() -> str:
    exe = shutil.which("powershell") or shutil.which("powershell.exe")
    if exe:
        return exe
    root = os.environ.get("SystemRoot") or r"C:\Windows"
    candidate = Path(root) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    return str(candidate) if candidate.exists() else ""


def models_root() -> Path:
    """Where local speech models live. Override with DESKPILOT_MODEL_DIR."""
    override = (os.environ.get("DESKPILOT_MODEL_DIR") or "").strip()
    if override:
        return Path(override).expanduser()
    from .config import data_dir
    return data_dir() / "models"


def model_dir() -> Path:
    """Directory of the installed Vosk model. Override with DESKPILOT_VOSK_MODEL."""
    explicit = (os.environ.get("DESKPILOT_VOSK_MODEL") or "").strip()
    if explicit:
        return Path(explicit).expanduser()
    return models_root() / VOSK_MODEL_NAME


def model_installed() -> bool:
    d = model_dir()
    return (d / "am").is_dir() and (d / "conf").is_dir() and (d / "graph").is_dir()


def _safe_cache_clear() -> None:
    """Forget the loaded model and cached voice name (used by tests)."""
    global _model, _model_path, _voice_name_cache, _voice_name_done
    with _model_lock:
        _model = None
        _model_path = ""
    _voice_name_cache = None
    _voice_name_done = False


# ----------------------------------------------------------------------------
# STT (Vosk)
# ----------------------------------------------------------------------------
def ensure_model(on_status: Callable[[str], None] | None = None) -> Path:
    """Download + unpack the Vosk model once. Returns its directory."""
    target = model_dir()
    if model_installed():
        return target
    root = models_root()
    root.mkdir(parents=True, exist_ok=True)
    with _model_lock:
        if model_installed():
            return target
        import requests

        part = root / f"{VOSK_MODEL_NAME}.zip.part"
        if on_status:
            on_status(f"Downloading the local speech model once ({VOSK_MODEL_SIZE_MB} MB) - this only happens the first time.")
        try:
            with requests.get(VOSK_MODEL_URL, stream=True, timeout=(15, 120)) as resp:
                if resp.status_code >= 400:
                    raise LocalSpeechError(f"The local speech model download failed (HTTP {resp.status_code}).")
                with open(part, "wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1 << 18):
                        if chunk:
                            fh.write(chunk)
        except LocalSpeechError:
            part.unlink(missing_ok=True)
            raise
        except Exception as exc:  # noqa: BLE001
            part.unlink(missing_ok=True)
            raise LocalSpeechError(
                f"Couldn't download the local speech model ({str(exc)[:90]}). Check your connection and try again."
            ) from exc
        tmp = Path(tempfile.mkdtemp(prefix="deskpilot-model-", dir=str(root)))
        try:
            try:
                with zipfile.ZipFile(part) as zf:
                    zf.extractall(tmp)
            except Exception as exc:  # noqa: BLE001
                raise LocalSpeechError(f"The downloaded local speech model was damaged ({str(exc)[:80]}).") from exc
            found = tmp / VOSK_MODEL_NAME
            if not found.is_dir():
                dirs = [p for p in tmp.iterdir() if p.is_dir()]
                found = dirs[0] if dirs else found
            if not (found / "am").is_dir():
                raise LocalSpeechError("The downloaded local speech model is incomplete.")
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                shutil.rmtree(target, ignore_errors=True)
            shutil.move(str(found), str(target))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
            part.unlink(missing_ok=True)
    return target


def _load_model() -> Any:
    global _model, _model_path
    path = ensure_model()
    with _model_lock:
        if _model is not None and _model_path == str(path):
            return _model
        try:
            import vosk
        except Exception as exc:  # noqa: BLE001
            raise LocalSpeechError("Local speech recognition isn't installed in this build.") from exc
        try:
            vosk.SetLogLevel(-1)
            _model = vosk.Model(str(path))
            _model_path = str(path)
        except Exception as exc:  # noqa: BLE001
            raise LocalSpeechError(f"Couldn't load the local speech model ({str(exc)[:100]}).") from exc
        return _model


def _wav_to_pcm16(wav_bytes: bytes) -> tuple[bytes, int]:
    """Return (mono 16-bit PCM frames, sample rate) from a PCM WAV file."""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            channels = wf.getnchannels()
            width = wf.getsampwidth()
            rate = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
    except Exception as exc:  # noqa: BLE001
        raise LocalSpeechError(f"The recording couldn't be read ({str(exc)[:80]}).") from exc
    if not frames or rate <= 0:
        raise LocalSpeechError("Empty recording.")
    if width != 2:
        raise LocalSpeechError("Unsupported recording format.")
    if channels > 1:
        import numpy as np
        arr = np.frombuffer(frames, dtype="<i2")
        usable = (len(arr) // channels) * channels
        arr = arr[:usable].reshape(-1, channels).astype("float32").mean(axis=1)
        frames = arr.astype("<i2").tobytes()
    return frames, rate


def transcribe(wav_bytes: bytes, on_status: Callable[[str], None] | None = None) -> str:
    """Transcribe mono/stereo 16-bit PCM WAV bytes on-device. Returns plain text."""
    if not wav_bytes:
        raise LocalSpeechError("Empty recording.")
    frames, rate = _wav_to_pcm16(wav_bytes)
    model = _load_model()
    try:
        import json as _json
        import vosk
        rec = vosk.KaldiRecognizer(model, rate)
        pieces: list[str] = []
        step = max(2, (rate // 10) * 2)     # ~100 ms, aligned to 16-bit samples
        for i in range(0, len(frames), step):
            chunk = frames[i:i + step]
            if rec.AcceptWaveform(chunk):
                pieces.append(str(_json.loads(rec.Result()).get("text") or ""))
        pieces.append(str(_json.loads(rec.FinalResult()).get("text") or ""))
    except LocalSpeechError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise LocalSpeechError(f"On-device transcription failed ({str(exc)[:100]}).") from exc
    return " ".join(p for p in pieces if p).strip()


# ----------------------------------------------------------------------------
# TTS (Windows SAPI via PowerShell)
# ----------------------------------------------------------------------------
_PS_TTS = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
try { [Console]::InputEncoding = [System.Text.Encoding]::UTF8 } catch {}
$text = [Console]::In.ReadToEnd()
if ([string]::IsNullOrWhiteSpace($text)) { exit 2 }
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$want = $env:DESKPILOT_TTS_VOICE
if ($want -and $want -ne 'auto') { try { $synth.SelectVoice($want) } catch {} }
$synth.SetOutputToWaveFile($env:DESKPILOT_TTS_WAV)
$synth.Speak($text)
$synth.Dispose()
"""

_PS_VOICE_NAME = (
    "Add-Type -AssemblyName System.Speech; "
    "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
    "[Console]::Out.Write($s.Voice.Name); $s.Dispose()"
)


def voice_name() -> str:
    """Name of the Windows voice that will speak (cached; '' when unavailable)."""
    global _voice_name_cache, _voice_name_done
    if _voice_name_done:
        return _voice_name_cache or ""
    name = ""
    exe = _powershell_exe()
    if sys.platform == "win32" and exe:
        try:
            proc = subprocess.run(
                [exe, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", _PS_VOICE_NAME],
                capture_output=True, timeout=15, creationflags=_CREATE_NO_WINDOW,
            )
            name = proc.stdout.decode("utf-8", "ignore").strip()
        except Exception:  # noqa: BLE001
            name = ""
    _voice_name_cache = name or None
    _voice_name_done = True
    return name


def self_check() -> str:
    """Packaging check for `DeskPilot --self-test`: Vosk loads and, if the model is already
    installed, a round trip (Windows voice -> WAV -> Vosk transcript) really works."""
    if not stt_available():
        return "FAIL: vosk is not importable"
    if not model_installed():
        return "ok (model not downloaded yet - downloads on first use)"
    try:
        wav = synthesize_wav("DeskPilot local speech check.")
        text = transcribe(wav)
    except LocalSpeechError as exc:
        return f"FAIL: {exc}"
    if not text:
        return "FAIL: empty transcript"
    return f"ok (Windows voice -> Vosk: {text[:48]!r})"


def synthesize_wav(text: str, voice: str = "auto", timeout: float = 45.0) -> bytes:
    """Render `text` to WAV bytes using the Windows speech synthesizer."""
    text = (text or "").strip()
    if not text:
        raise LocalSpeechError("Nothing to say.")
    exe = _powershell_exe()
    if sys.platform != "win32" or not exe:
        raise LocalSpeechError("Windows speech synthesis isn't available on this system.")
    fd, path = tempfile.mkstemp(prefix="deskpilot-tts-", suffix=".wav")
    os.close(fd)
    env = dict(os.environ)
    env["DESKPILOT_TTS_WAV"] = path
    env["DESKPILOT_TTS_VOICE"] = voice or "auto"
    try:
        try:
            proc = subprocess.run(
                [exe, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", _PS_TTS],
                input=text.encode("utf-8"), capture_output=True, timeout=timeout, env=env,
                creationflags=_CREATE_NO_WINDOW,
            )
        except subprocess.TimeoutExpired as exc:
            raise LocalSpeechError("Windows speech synthesis timed out.") from exc
        except Exception as exc:  # noqa: BLE001
            raise LocalSpeechError(f"Windows speech synthesis couldn't start ({str(exc)[:90]}).") from exc
        try:
            data = Path(path).read_bytes()
        except OSError:
            data = b""
        if proc.returncode != 0 or len(data) <= 44 or data[:4] != b"RIFF":
            detail = (proc.stderr or b"").decode("utf-8", "ignore").strip().splitlines()
            hint = detail[-1][:120] if detail else f"exit code {proc.returncode}"
            raise LocalSpeechError(f"Windows speech synthesis failed ({hint}).")
        return data
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
