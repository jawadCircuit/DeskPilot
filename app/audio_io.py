"""Low-level audio helpers: PCM playback, microphone capture, VAD, WAV encoding.

All optional: if sounddevice/PortAudio or a microphone is missing the app keeps
working in silent (text-only) mode.
"""

from __future__ import annotations

import io
import math
import os
import subprocess
import tempfile
import threading
import time
import wave
from collections import deque
from typing import Callable

try:
    import numpy as np
    import sounddevice as sd
    _SD_IMPORT_ERROR = ""
except Exception as _exc:  # pragma: no cover - depends on host audio stack
    np = None  # type: ignore[assignment]
    sd = None  # type: ignore[assignment]
    _SD_IMPORT_ERROR = f"{type(_exc).__name__}: {_exc}"


class AudioUnavailable(Exception):
    pass


def audio_backend_error() -> str:
    return _SD_IMPORT_ERROR


def has_audio() -> bool:
    if sd is None:
        return False
    try:
        devs = sd.query_devices()
        return any(d.get("max_input_channels", 0) > 0 for d in devs) or any(d.get("max_output_channels", 0) > 0 for d in devs)
    except Exception:
        return False


def list_audio_devices() -> list[tuple[int, str, int, int]]:
    out: list[tuple[int, str, int, int]] = []
    if sd is None:
        return out
    try:
        for i, d in enumerate(sd.query_devices()):
            out.append((i, str(d.get("name", "")), int(d.get("max_input_channels", 0)), int(d.get("max_output_channels", 0))))
    except Exception:
        pass
    return out


def pcm16_to_wav(pcm: bytes, rate: int = 16000, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


def wav_to_pcm16(wav_bytes: bytes) -> tuple[bytes, int, int]:
    """Return (pcm_s16le_bytes, rate, channels)."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        ch, width, rate = w.getnchannels(), w.getsampwidth(), w.getframerate()
        frames = w.readframes(w.getnframes())
    if width != 2:
        raise AudioUnavailable(f"Unsupported WAV sample width: {width * 8}-bit")
    return frames, rate, ch


# ----------------------------------------------------------------------------
# PCM player (streaming, interruptible)
# ----------------------------------------------------------------------------
class PcmPlayer:
    """Plays mono s16le PCM chunks as they arrive; supports barge-in (interrupt)."""

    def __init__(self, on_speaking: Callable[[bool], None] | None = None):
        self.on_speaking = on_speaking
        self._cv = threading.Condition()
        self._chunks: deque[tuple[int, bytes]] = deque()
        self._gen = 0
        self._closed = False
        self._thread: threading.Thread | None = None
        self._rate = 24000
        self._stream = None
        self._stream_rate = 0
        self._speaking = False
        self._busy = False
        self._error = ""
        self.volume = 1.0

    # -- public --------------------------------------------------------------
    def feed(self, pcm: bytes, rate: int = 24000) -> None:
        if not pcm:
            return
        with self._cv:
            if self._closed:
                return
            self._chunks.append((int(rate), pcm))
            self._ensure_thread()
            self._cv.notify()

    def interrupt(self) -> None:
        """Drop everything queued and silence the output immediately."""
        with self._cv:
            self._gen += 1
            self._chunks.clear()
            stream = self._stream
            self._cv.notify_all()
        if stream is not None:
            try:
                stream.abort()
            except Exception:
                pass

    def wait_idle(self, timeout: float = 60.0) -> bool:
        end = time.perf_counter() + timeout
        with self._cv:
            while (self._chunks or self._busy) and not self._closed:
                remain = end - time.perf_counter()
                if remain <= 0:
                    return False
                self._cv.wait(min(0.1, remain))
            return not self._chunks and not self._busy

    @property
    def speaking(self) -> bool:
        return self._speaking

    @property
    def error(self) -> str:
        return self._error

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._cv.notify_all()
        self._close_stream()
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.0)
        self._thread = None

    # -- internals -----------------------------------------------------------
    def _ensure_thread(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._closed = False
            self._thread = threading.Thread(target=self._run, name="pcm-player", daemon=True)
            self._thread.start()

    def _set_speaking(self, value: bool) -> None:
        if value != self._speaking:
            self._speaking = value
            cb = self.on_speaking
            if cb is not None:
                try:
                    cb(value)
                except Exception:
                    pass

    def _close_stream(self) -> None:
        st, self._stream = self._stream, None
        self._stream_rate = 0
        if st is not None:
            try:
                st.stop()
            except Exception:
                pass
            try:
                st.close()
            except Exception:
                pass

    def _open_stream(self, rate: int):
        if sd is None:
            raise AudioUnavailable(_SD_IMPORT_ERROR or "sounddevice is not available")
        self._close_stream()
        st = sd.RawOutputStream(samplerate=rate, channels=1, dtype="int16", blocksize=0, latency="low")
        st.start()
        self._stream = st
        self._stream_rate = rate
        return st

    def _run(self) -> None:
        try:
            while True:
                with self._cv:
                    while not self._chunks and not self._closed:
                        self._busy = False
                        self._cv.notify_all()
                        self._set_speaking(False)
                        self._cv.wait(0.25)
                    if self._closed:
                        break
                    rate, pcm = self._chunks.popleft()
                    gen = self._gen
                    self._busy = True
                if not pcm:
                    continue
                try:
                    if self._stream is None or self._stream_rate != rate:
                        self._open_stream(rate)
                    st = self._stream
                except Exception as exc:  # device error: drop audio, keep silent
                    self._error = str(exc)
                    with self._cv:
                        self._chunks.clear()
                        self._busy = False
                        self._cv.notify_all()
                    self._set_speaking(False)
                    continue

                self._set_speaking(True)
                frame_bytes = max(2, int(rate * 0.04) * 2)  # 40 ms
                try:
                    for off in range(0, len(pcm), frame_bytes):
                        with self._cv:
                            if self._gen != gen or self._closed:
                                break
                        chunk = pcm[off:off + frame_bytes]
                        if self.volume != 1.0:
                            chunk = _scale_pcm16(chunk, self.volume)
                        st.write(chunk)
                except Exception as exc:
                    self._error = str(exc)
                    self._close_stream()
                    with self._cv:
                        self._chunks.clear()
                finally:
                    with self._cv:
                        self._busy = False
                        if not self._chunks:
                            self._set_speaking(False)
                        self._cv.notify_all()
        finally:
            self._close_stream()
            self._busy = False
            self._set_speaking(False)


def _scale_pcm16(pcm: bytes, volume: float) -> bytes:
    if np is None:
        return pcm
    arr = np.frombuffer(pcm[: len(pcm) - (len(pcm) % 2)], dtype="<i2").astype("float32") * volume
    return np.clip(arr, -32768, 32767).astype("<i2").tobytes()


# ----------------------------------------------------------------------------
# Microphone capture
# ----------------------------------------------------------------------------
class MicStream:
    """Continuous microphone capture in 16 kHz mono s16le, delivered as chunks."""

    def __init__(self, on_chunk: Callable[[bytes], None], samplerate: int = 16000, block_ms: int = 40,
                 device: int | None = None):
        self.on_chunk = on_chunk
        self.samplerate = samplerate
        self.block_frames = max(160, int(samplerate * block_ms / 1000))
        self.device = device
        self._stream = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._running = False
        self._error = ""
        self._suspended = False

    @property
    def running(self) -> bool:
        return self._running

    @property
    def error(self) -> str:
        return self._error

    def start(self) -> None:
        if self._running:
            return
        if sd is None:
            raise AudioUnavailable(_SD_IMPORT_ERROR or "sounddevice is not available")
        self._stop.clear()
        self._error = ""
        try:
            self._stream = sd.RawInputStream(
                samplerate=self.samplerate, channels=1, dtype="int16",
                blocksize=self.block_frames, device=self.device,
            )
            self._stream.start()
        except Exception as exc:
            self._stream = None
            self._error = str(exc)
            raise AudioUnavailable(f"Couldn't open the microphone: {exc}")
        self._running = True
        self._thread = threading.Thread(target=self._run, name="mic-capture", daemon=True)
        self._thread.start()

    def suspend(self, value: bool) -> None:
        """Temporarily stop delivering chunks (used while the app speaks, live mode barge-in keeps going)."""
        self._suspended = value

    def _run(self) -> None:
        n = self.block_frames
        try:
            while not self._stop.is_set():
                try:
                    data, _overflow = self._stream.read(n)
                except Exception as exc:
                    self._error = str(exc)
                    break
                if self._stop.is_set():
                    break
                if self._suspended:
                    continue
                try:
                    self.on_chunk(bytes(data))
                except Exception:
                    pass
        finally:
            self._running = False
            self._close()

    def _close(self) -> None:
        st, self._stream = self._stream, None
        if st is not None:
            try:
                st.stop()
            except Exception:
                pass
            try:
                st.close()
            except Exception:
                pass

    def stop(self) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.0)
        self._thread = None
        self._close()
        self._running = False


# ----------------------------------------------------------------------------
# Voice activity detection / speech segmentation (for the silent fallback)
# ----------------------------------------------------------------------------
class SpeechSegmenter:
    """Turns a 16 kHz PCM chunk stream into complete utterances (WAV bytes).

    Works with any API key: energy-based VAD with an adaptive noise floor.

    The trigger level is always ``noise floor + noise_margin_db``, never below ``min_threshold_db``.
    Lower ``min_threshold_db`` (and the margin) for quiet microphones: the default -44 dB floor
    used to sit above the speech level of low-gain mics, so those never produced an utterance.
    The floor also tracks the room *during* a recording (slowly), so steady background noise
    above the starting estimate can't lock the detector into endless max-length chunks.
    """

    def __init__(self, on_speech_start: Callable[[], None] | None = None,
                 on_level: Callable[[float], None] | None = None,
                 on_utterance: Callable[[bytes], None] | None = None,
                 max_utterance_s: float = 25.0, silence_s: float = 0.85, preroll_ms: int = 260,
                 min_threshold_db: float = -60.0, noise_margin_db: float = 10.0,
                 noise_min_db: float = -85.0, noise_max_db: float = -24.0, speech_chunks: int = 3):
        self.on_speech_start = on_speech_start
        self.on_level = on_level
        self.on_utterance = on_utterance
        self.max_bytes = int(16000 * 2 * max_utterance_s)
        self.silence_limit = silence_s
        self.min_threshold_db = float(min_threshold_db)
        self.noise_margin_db = float(noise_margin_db)
        self.noise_min_db = float(noise_min_db)
        self.noise_max_db = float(noise_max_db)
        self.speech_chunks = max(1, int(speech_chunks))
        self._preroll: deque[bytes] = deque()
        self._preroll_bytes = 0
        self._preroll_max = int(16000 * 2 * preroll_ms / 1000)
        self._recording = False
        self._buf = bytearray()
        self._silence = 0.0
        self._voiced = 0
        self._noise_db = -58.0
        self._manual_until = 0.0      # push-to-talk deadline (monotonic)
        self._enabled = True
        self._last_level_t = 0.0

    def threshold_db(self) -> float:
        """Current speech trigger level in dBFS."""
        return max(self._noise_db + self.noise_margin_db, self.min_threshold_db)

    def set_enabled(self, value: bool) -> None:
        self._enabled = value
        if not value:
            self._reset()

    def _reset(self) -> None:
        self._recording = False
        self._buf = bytearray()
        self._silence = 0.0
        self._voiced = 0
        self._preroll.clear()
        self._preroll_bytes = 0

    def cancel(self) -> None:
        self._manual_until = 0.0
        self._reset()

    def arm(self, max_seconds: float = 15.0) -> None:
        """Force listening for the next utterance (push-to-talk / click)."""
        self._reset()
        self._manual_until = time.monotonic() + max_seconds

    # ------------------------------------------------------------------
    def feed(self, chunk: bytes) -> None:
        if not self._enabled or not chunk:
            return
        # keep even number of bytes
        if len(chunk) % 2:
            chunk = chunk[:-1]
        if not chunk:
            return
        duration = len(chunk) / (16000 * 2.0)
        db = _rms_db(chunk)
        now = time.monotonic()
        if now - self._last_level_t > 0.05:
            self._last_level_t = now
            if self.on_level is not None:
                try:
                    self.on_level(db)
                except Exception:
                    pass

        manual = now < self._manual_until
        threshold = self.threshold_db()
        if manual:
            threshold = min(threshold, -50.0)
        voiced = db > threshold

        # Track the room tone all the time. Rising is fast while idle (a loud room raises the bar
        # within a few chunks) but slow once a recording has been going for a while, and falling is
        # quick, so speech never drags the floor up to its own level while steady noise can't
        # freeze the detector.
        gap = db - self._noise_db
        if db <= -99.0:
            self._noise_db -= 2.0                        # digitally silent chunk: let the floor sink
        elif not voiced:
            self._noise_db += gap * (0.05 if self._recording else 0.03)
        elif not self._recording:
            self._noise_db += gap * 0.05
        elif len(self._buf) >= 64000:                    # voiced, recording for 2 s or more
            self._noise_db += gap * 0.008
        self._noise_db = min(self.noise_max_db, max(self.noise_min_db, self._noise_db))

        if not self._recording:
            if not voiced:
                self._preroll.append(chunk)
                self._preroll_bytes += len(chunk)
                while self._preroll_bytes > self._preroll_max and self._preroll:
                    self._preroll_bytes -= len(self._preroll.popleft())
                self._voiced = 0
                return
            self._voiced += 1
            if self._voiced >= (1 if manual else self.speech_chunks):
                self._recording = True
                self._buf = bytearray(b"".join(self._preroll))
                self._preroll.clear()
                self._preroll_bytes = 0
                self._silence = 0.0
                self._buf.extend(chunk)
                if self.on_speech_start is not None:
                    try:
                        self.on_speech_start()
                    except Exception:
                        pass
            return

        # currently recording
        self._buf.extend(chunk)
        if voiced:
            self._silence = 0.0
        else:
            self._silence += duration
        limit_reached = len(self._buf) >= self.max_bytes
        if self._silence >= self.silence_limit or limit_reached:
            if len(self._buf) >= 3200:  # at least 0.1 s of audio
                wav = pcm16_to_wav(bytes(self._buf), 16000, 1)
                self._reset()
                if self.on_utterance is not None:
                    try:
                        self.on_utterance(wav)
                    except Exception:
                        pass
            else:
                self._reset()


def _rms_db(pcm: bytes) -> float:
    if np is not None:
        arr = np.frombuffer(pcm, dtype="<i2").astype("float32")
        if arr.size == 0:
            return -90.0
        rms = float(np.sqrt(np.mean(arr * arr))) / 32768.0
    else:  # pure python fallback
        n = len(pcm) // 2
        if n == 0:
            return -90.0
        total = 0.0
        for i in range(0, n * 2, 2):
            v = int.from_bytes(pcm[i:i + 2], "little", signed=True) / 32768.0
            total += v * v
        rms = math.sqrt(total / n)
    return 20.0 * math.log10(max(rms, 1e-6))


# ----------------------------------------------------------------------------
# One-shot clips (wav / mp3) for OpenAI-compatible TTS responses
# ----------------------------------------------------------------------------
class ClipPlayer:
    """Plays a WAV/MP3 clip in the background; stop() silences it."""

    def __init__(self):
        self._proc = None
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def play(self, data: bytes, fmt: str, on_done: Callable[[], None] | None = None) -> None:
        self.stop()
        t = threading.Thread(target=self._play, args=(data, fmt, on_done), name="clip-player", daemon=True)
        self._thread = t
        t.start()

    def _play(self, data: bytes, fmt: str, on_done) -> None:
        try:
            if fmt == "wav":
                self._play_wav(data)
            else:
                self._play_with_mci(data, ".mp3" if fmt == "mp3" else ".bin")
        except Exception:
            pass
        finally:
            if on_done is not None:
                try:
                    on_done()
                except Exception:
                    pass

    def _play_wav(self, data: bytes) -> None:
        if sd is None or np is None:
            raise AudioUnavailable("sounddevice missing")
        pcm, rate, ch = wav_to_pcm16(data)
        arr = np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768.0
        if ch > 1:
            arr = arr.reshape(-1, ch).mean(axis=1)
        sd.play(arr, rate)
        sd.wait()

    def _play_with_mci(self, data: bytes, suffix: str) -> None:
        """Fallback player using Windows' built-in media control interface."""
        fd, path = tempfile.mkstemp(prefix="deskpilot_", suffix=suffix)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            alias = "deskpilotclip"
            self._mci(f'open "{path}" type mpegvideo alias {alias}')
            with self._lock:
                self._mci_playing = alias
            self._mci(f"play {alias} wait")
            self._mci(f"close {alias}")
        finally:
            try:
                os.remove(path)
            except OSError:
                pass

    def _mci(self, command: str) -> None:
        import ctypes
        buf = ctypes.create_unicode_buffer(256)
        ctypes.windll.winmm.mciSendStringW(command, buf, 255, None)

    def stop(self) -> None:
        try:
            if sd is not None:
                sd.stop()
        except Exception:
            pass
        try:
            import ctypes
            ctypes.windll.winmm.mciSendStringW("stop deskpilotclip", None, 0, None)
            ctypes.windll.winmm.mciSendStringW("close deskpilotclip", None, 0, None)
        except Exception:
            pass
        p = self._proc
        if p is not None:
            try:
                p.kill()
            except Exception:
                pass
            self._proc = None
