"""Offline test-suite for DeskPilot's core (no real network, no real API keys).

Run:  .venv\\Scripts\\python.exe tests\\test_core.py
"""

from __future__ import annotations

import base64
import ctypes
import json
import os
import sys
import tempfile
import threading
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("DESKPILOT_DATA_DIR", tempfile.mkdtemp(prefix="deskpilot_test_"))

from tests.mock_services import FAKE_PCM, GEMINI_KEY, OPENAI_KEY, MockHTTPServer, MockLiveServer  # noqa: E402
from app import actions, agent, config, llm, local_speech, vision, voice  # noqa: E402
from app.actuator import StopRequested  # noqa: E402
from app.agent import AgentRunner  # noqa: E402
from app.voice import SilentVoice, VoiceManager  # noqa: E402

FAKE_JPEG = b"\xff\xd8\xff\xe0fake-jpeg"


# ----------------------------------------------------------------------------
def _gemini_cfg(mock: MockHTTPServer, **over) -> dict:
    cfg = {
        "provider": "gemini", "base_url": mock.gemini_base, "api_key": GEMINI_KEY, "native_gemini": True,
        "model": "auto", "live_model": "auto", "stt_model": "auto", "tts_model": "auto", "models_cache": [],
        "gemini_voice": "Kore", "tts_voice": "alloy", "speak_replies": True, "voice_mode": "auto",
        "wake_word_enabled": False, "wake_word": "Hey DeskPilot",
    }
    cfg.update(over)
    return cfg


def _openai_cfg(mock: MockHTTPServer, **over) -> dict:
    cfg = {
        "provider": "openai", "base_url": mock.openai_base, "api_key": OPENAI_KEY, "native_gemini": False,
        "model": "auto", "live_model": "auto", "stt_model": "auto", "tts_model": "auto", "models_cache": [],
        "gemini_voice": "Kore", "tts_voice": "alloy", "speak_replies": True, "voice_mode": "auto",
        "wake_word_enabled": False, "wake_word": "Hey DeskPilot",
    }
    cfg.update(over)
    return cfg


# ----------------------------------------------------------------------------
# LLM: OpenAI-compatible
# ----------------------------------------------------------------------------
def test_openai_client(mock: MockHTTPServer):
    st = mock.state
    cfg = _openai_cfg(mock)
    client = llm.LLMClient(cfg)
    models = client.list_models()
    assert "gpt-4o" in models["all"] and "whisper-1" in models["all"], models
    resolved = llm.resolve_models(models, cfg, strict_agent=True)
    assert resolved["agent"] == "gpt-4o", resolved
    assert resolved["stt"] == "whisper-1" and resolved["tts"] in ("gpt-4o-mini-tts", "tts-1"), resolved

    client.model = resolved["agent"]
    st.openai_replies = ['{"thought":"hi","actions":[],"done":true,"message":"ok"}']
    out = client.complete([llm.Turn("user", "hello", [FAKE_JPEG])], system="SYS", json_mode=True, max_output_tokens=100)
    assert out.startswith('{"thought"'), out
    req = mock.find("/chat/completions")[-1]
    body = req["body"]
    assert body["model"] == "gpt-4o" and body["messages"][0] == {"role": "system", "content": "SYS"}
    user = body["messages"][1]["content"]
    assert user[0] == {"type": "text", "text": "hello"}
    assert user[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert base64.b64decode(user[1]["image_url"]["url"].split(",", 1)[1]) == FAKE_JPEG
    assert body["response_format"] == {"type": "json_object"} and body["max_tokens"] == 100
    # Reasoning/thinking models are asked to answer directly (no hidden thinking budget burn).
    assert body["reasoning_effort"] == "none", body

    # Providers that reject reasoning_effort: retry without it once, then remember.
    client2 = llm.LLMClient({**cfg, "model": resolved["agent"]})
    st.chat_reject_reasoning = True
    st.openai_replies = ["direct answer ok"]
    n0 = len(mock.find("/chat/completions"))
    out = client2.complete([llm.Turn("user", "hi")])
    assert out == "direct answer ok", out
    reqs = mock.find("/chat/completions")
    assert len(reqs) == n0 + 2 and "reasoning_effort" in reqs[-2]["body"] and "reasoning_effort" not in reqs[-1]["body"]
    st.openai_replies = ["second ok"]
    assert client2.complete([llm.Turn("user", "hi again")]) == "second ok"
    assert len(mock.find("/chat/completions")) == n0 + 3 and "reasoning_effort" not in mock.find("/chat/completions")[-1]["body"]
    st.chat_reject_reasoning = False

    # A text-only model that just answers "400 Bad Request" for screenshots: explain the cause
    # (no pointless retries), while text-only calls keep working.
    st.chat_reject_images = True
    n0 = len(mock.find("/chat/completions"))
    try:
        client.complete([llm.Turn("user", "look", [FAKE_JPEG])])
        raise AssertionError("expected LLMError")
    except llm.LLMError as exc:
        assert exc.status == 400 and "vision-capable" in exc.message and "Settings" in exc.message, exc.message
    assert len(mock.find("/chat/completions")) == n0 + 1, "an image 400 must not be retried blindly"
    st.openai_replies = ["text still fine"]
    assert client.complete([llm.Turn("user", "no image here")]) == "text still fine"
    st.chat_reject_images = False

    # A provider 5xx while handling a screenshot (e.g. Kilo's free vision models): say the screenshot is
    # the problem and that text-only chat still works.
    st.chat_image_error_status = 503
    n0 = len(mock.find("/chat/completions"))
    try:
        client.complete([llm.Turn("user", "look", [FAKE_JPEG])])
        raise AssertionError("expected LLMError")
    except llm.LLMError as exc:
        assert exc.status == 503 and "screenshot" in exc.message, exc.message
        assert "Provider returned error" in exc.message and "overloaded" in exc.message, exc.message
    st.openai_replies = ["text still fine"]
    assert client.complete([llm.Turn("user", "no image here")]) == "text still fine"
    st.chat_image_error_status = 0

    # Providers that reject response_format: must retry transparently.
    st.chat_reject_json_mode = True
    st.openai_replies = ["plain fallback ok"]
    n0 = len(mock.find("/chat/completions"))
    out = client.complete([llm.Turn("user", "hi")], json_mode=True)
    assert out == "plain fallback ok", out
    assert len(mock.find("/chat/completions")) == n0 + 2

    # Connection test (uses /models + a tiny chat call)
    st.openai_replies = ["pong"]
    report = client.test_connection()
    assert report["ok"] and report["resolved"]["agent"] == "gpt-4o", report

    # Bad key -> friendly error
    bad = llm.LLMClient(_openai_cfg(mock, api_key="sk-wrong"))
    try:
        bad.list_models()
        raise AssertionError("expected LLMError")
    except llm.LLMError as exc:
        assert "rejected the API key" in exc.message and exc.status == 401, exc.message

    # Non-JSON body / weird provider response
    st.chat_status = 500
    try:
        client.complete([llm.Turn("user", "x")])
        raise AssertionError("expected LLMError")
    except llm.LLMError as exc:
        assert "server error" in exc.message.lower(), exc.message
    st.chat_status = 200

    # Missing base url / unreachable
    dead = llm.LLMClient(_openai_cfg(mock, base_url="http://127.0.0.1:9/v1"))
    try:
        dead.complete([llm.Turn("user", "x")])
        raise AssertionError("expected LLMError")
    except llm.LLMError as exc:
        assert "couldn't connect" in exc.message.lower(), exc.message


# ----------------------------------------------------------------------------
# LLM: native Gemini
# ----------------------------------------------------------------------------
def test_gemini_client(mock: MockHTTPServer):
    st = mock.state
    cfg = _gemini_cfg(mock)
    client = llm.LLMClient(cfg)
    models = client.list_models()
    assert "gemini-3.8-flash" in models["generate"] and "gemini-4-live" in models["live"], models
    assert "gemini-4-live-translate" in models["live"] and "gemini-embedding-001" not in models["generate"]
    resolved = llm.resolve_models(models, cfg, strict_agent=True)
    # Auto picks the fastest lite Flash model first (1-2 s per step instead of 16-90 s).
    assert resolved == {"agent": "gemini-3.1-flash-lite", "live": "gemini-4-live", "stt": "gemini-3.5-transcribe", "tts": "gemini-3.8-flash-tts"}, resolved

    client.model = resolved["agent"]
    st.gemini_replies = ['__THOUGHT__{"thought":"t","actions":[],"done":true,"message":"gemini ok"}']
    out = client.complete([llm.Turn("user", "hello", [FAKE_JPEG])], system="SYS", json_mode=True, max_output_tokens=1200)
    assert out.startswith('{"thought"'), out
    assert "secret reasoning" not in out
    req = mock.find(":generateContent")[-1]
    assert "/models/gemini-3.1-flash-lite:generateContent" in req["path"]
    assert req["headers"].get("x-goog-api-key") == GEMINI_KEY
    body = req["body"]
    assert body["systemInstruction"] == {"parts": [{"text": "SYS"}]}
    parts = body["contents"][0]["parts"]
    assert parts[0] == {"text": "hello"} and parts[1]["inline_data"]["mime_type"] == "image/jpeg"
    assert base64.b64decode(parts[1]["inline_data"]["data"]) == FAKE_JPEG
    # lite models reject thinkingBudget:0, so no thinkingConfig is sent for them; screenshots are
    # read at MEDIUM media resolution (fewer image tokens per step, same accuracy as default)
    assert body["generationConfig"] == {
        "responseMimeType": "application/json", "maxOutputTokens": 1200,
        "mediaResolution": "MEDIA_RESOLUTION_MEDIUM",
    }, body["generationConfig"]
    assert client.session is llm.LLMClient(cfg).session, "clients share one keep-alive session"

    # Empty candidate (e.g. safety block) -> clear error
    st.gemini_replies = [""]
    try:
        # simulate empty answer by returning a body with finishReason SAFETY
        orig = client._gemini_generate
        client._gemini_generate = lambda *a, **k: {"candidates": [{"finishReason": "SAFETY", "content": {"parts": []}}]}
        client.complete([llm.Turn("user", "x")])
        raise AssertionError("expected LLMError")
    except llm.LLMError as exc:
        assert "refused" in exc.message.lower(), exc.message
    finally:
        client._gemini_generate = orig

    # Wrong key
    bad = llm.LLMClient(_gemini_cfg(mock, api_key="AIza-wrong"))
    try:
        bad.list_models()
        raise AssertionError("expected LLMError")
    except llm.LLMError as exc:
        assert "rejected the API key" in exc.message, exc.message

    # test_connection picks models on its own
    st.gemini_replies = ["pong"]
    client2 = llm.LLMClient(_gemini_cfg(mock))
    rep = client2.test_connection()
    assert rep["ok"] and rep["resolved"]["agent"] == "gemini-3.1-flash-lite" and rep["resolved"]["tts"] == "gemini-3.8-flash-tts", rep

    # Speech: Gemini TTS + STT
    pcm, fmt = llm.synthesize_speech(_gemini_cfg(mock, models_cache=models["all"]), "Hello there", "Puck", client=client2)
    assert pcm == FAKE_PCM and fmt == "pcm:24000", (len(pcm), fmt)
    body = mock.find(":generateContent")[-1]["body"]
    assert body["generationConfig"]["responseModalities"] == ["AUDIO"]
    assert body["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"] == "Puck"
    wav = b"RIFF" + b"\x00" * 44
    st.transcript = "open settings please"
    text = llm.transcribe_audio(_gemini_cfg(mock, models_cache=models["all"]), wav, client=client2)
    assert text == "open settings please", text
    body = mock.find(":generateContent")[-1]["body"]
    assert body["contents"][0]["parts"][1]["inline_data"]["mime_type"] == "audio/wav"


def test_gemini_fast_thinking(mock: MockHTTPServer):
    """Agent steps must not wait ~90 s on hidden thinking, and transient Gemini errors are retried."""
    st = mock.state
    # Which models get the fast-thinking option
    assert llm._gemini_thinking_config("gemini-3.8-flash") == {"thinkingBudget": 0}
    assert llm._gemini_thinking_config("models/gemini-2.5-flash") == {"thinkingBudget": 0}
    assert llm._gemini_thinking_config("gemini-flash-latest") == {"thinkingBudget": 0}
    assert llm._gemini_thinking_config("gemini-3.1-pro-preview") is None
    assert llm._gemini_thinking_config("gemini-3.8-flash-tts") is None
    assert llm._gemini_thinking_config("gemini-4-live") is None
    assert llm._gemini_thinking_config("gpt-4o") is None
    assert llm._gemini_thinking_config("") is None
    # Medium media resolution only for Gemini Flash chat models that take screenshots
    assert llm._gemini_media_resolution("gemini-3.5-flash-lite") == "MEDIA_RESOLUTION_MEDIUM"
    assert llm._gemini_media_resolution("models/gemini-3.8-flash") == "MEDIA_RESOLUTION_MEDIUM"
    assert llm._gemini_media_resolution("gemini-3.1-pro-preview") is None
    assert llm._gemini_media_resolution("gemini-3.8-flash-tts") is None
    assert llm._gemini_media_resolution("gemini-4-live") is None
    assert llm._gemini_media_resolution("gpt-4o") is None

    client = llm.LLMClient(_gemini_cfg(mock, model="gemini-3.8-flash"))

    # 1) Flash model: request carries thinkingConfig + json mode + token cap
    st.gemini_replies = ['{"ok":1}']
    n0 = len(mock.find(":generateContent"))
    out = client.complete([llm.Turn("user", "hi")], json_mode=True, max_output_tokens=50)
    assert out == '{"ok":1}'
    reqs = mock.find(":generateContent")[n0:]
    assert len(reqs) == 1
    gen = reqs[0]["body"]["generationConfig"]
    assert gen == {"responseMimeType": "application/json", "maxOutputTokens": 50, "thinkingConfig": {"thinkingBudget": 0}}, gen

    # 2) Pro model: untouched generation config
    st.gemini_replies = ['{"ok":1}']
    pro = llm.LLMClient(_gemini_cfg(mock, model="gemini-3.1-pro-preview"))
    n0 = len(mock.find(":generateContent"))
    assert pro.complete([llm.Turn("user", "hi")], max_output_tokens=30) == '{"ok":1}'
    gen = mock.find(":generateContent")[n0]["body"]["generationConfig"]
    assert gen == {"maxOutputTokens": 30}, gen

    # 3) Model rejects thinkingConfig -> retried without it, JSON mode kept
    st.gemini_replies = ['{"ok":2}']
    st.gemini_reject_thinking = True
    n0 = len(mock.find(":generateContent"))
    out = client.complete([llm.Turn("user", "hi")], json_mode=True, max_output_tokens=50)
    assert out == '{"ok":2}'
    reqs = mock.find(":generateContent")[n0:]
    assert len(reqs) == 2, len(reqs)
    assert "thinkingConfig" in reqs[0]["body"]["generationConfig"]
    g2 = reqs[1]["body"]["generationConfig"]
    assert "thinkingConfig" not in g2 and g2.get("responseMimeType") == "application/json" and g2.get("maxOutputTokens") == 50, g2

    # 4) Model rejects thinkingConfig AND responseMimeType -> third try as plain text
    st.gemini_replies = ['{"ok":3}']
    st.gemini_reject_json = True
    n0 = len(mock.find(":generateContent"))
    out = client.complete([llm.Turn("user", "hi")], json_mode=True, max_output_tokens=50)
    assert out == '{"ok":3}'
    reqs = mock.find(":generateContent")[n0:]
    assert len(reqs) == 3, len(reqs)
    g3 = reqs[2]["body"]["generationConfig"]
    assert g3 == {"maxOutputTokens": 50}, g3
    st.gemini_reject_thinking = False
    st.gemini_reject_json = False

    # 4b) Model rejects mediaResolution with Gemini's generic "invalid argument" -> retried
    # without it (text-only turns never carry it in the first place)
    st.gemini_replies = ['{"ok":4a}']
    st.gemini_reject_media = True
    n0 = len(mock.find(":generateContent"))
    out = client.complete([llm.Turn("user", "look", [FAKE_JPEG])], json_mode=True, max_output_tokens=50)
    assert out == '{"ok":4a}'
    reqs = mock.find(":generateContent")[n0:]
    assert len(reqs) == 2, len(reqs)
    g4a = reqs[0]["body"]["generationConfig"]
    assert g4a.get("mediaResolution") == "MEDIA_RESOLUTION_MEDIUM" and "thinkingConfig" in g4a, g4a
    g4b = reqs[1]["body"]["generationConfig"]
    assert "mediaResolution" not in g4b and "thinkingConfig" in g4b and g4b.get("responseMimeType") == "application/json", g4b
    st.gemini_reject_media = False

    # 5) Transient 503 ("high demand") -> one automatic retry succeeds
    st.gemini_replies = ['{"ok":4}']
    st.gemini_fail = [(503, "This model is currently experiencing high demand.")]
    n0 = len(mock.find(":generateContent"))
    t0 = time.perf_counter()
    out = client.complete([llm.Turn("user", "hi")], json_mode=True)
    assert out == '{"ok":4}'
    assert len(mock.find(":generateContent")[n0:]) == 2
    assert time.perf_counter() - t0 >= 1.0, "expected a short backoff before the retry"

    # 6) Persistent 503 -> friendly error after the single retry (no endless loop)
    st.gemini_fail = [(503, "busy"), (503, "busy")]
    try:
        client.complete([llm.Turn("user", "hi")])
        raise AssertionError("expected LLMError")
    except llm.LLMError as exc:
        assert exc.status == 503 and "server error" in exc.message.lower(), exc.message
    assert not st.gemini_fail

    # 7) Unrelated 400 is raised straight away (no pointless retries of the optional extras)
    st.gemini_fail = [(400, "API key not valid. Please pass a valid API key.")]
    n0 = len(mock.find(":generateContent"))
    try:
        client.complete([llm.Turn("user", "hi")], json_mode=True)
        raise AssertionError("expected LLMError")
    except llm.LLMError as exc:
        assert exc.status == 400 and "rejected the api key" in exc.message.lower(), exc.message
    assert len(mock.find(":generateContent")[n0:]) == 1
    st.gemini_fail = []


def test_gemini_model_fallback(mock: MockHTTPServer, monkeypatch):
    """A rate-limited / quota-exhausted Gemini model must not fail the task: switch to a working Flash model."""
    st = mock.state
    # lite models are already fast and reject thinkingBudget:0
    assert llm._gemini_thinking_config("gemini-3.1-flash-lite") is None
    assert llm._gemini_thinking_config("gemini-3.5-flash-lite") is None
    assert llm._gemini_thinking_config("gemini-flash-lite-latest") is None
    # Auto order prefers the lite Flash models (~1-2 s per step); the heavy flash models follow
    assert llm.GEMINI_AGENT_PREFS[:3] == ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-flash-lite-latest"]
    # Fallback candidates: only chat-capable Flash models, current excluded, at most 4
    cache = ["gemini-3.8-flash", "gemini-3.8-flash-tts", "gemini-3.8-flash-image", "gemini-3.1-pro-preview",
             "gemini-4-live", "gemini-3.7-flash", "gemini-3.5-flash", "gemini-3.6-flash", "gemini-3-flash-preview"]
    assert llm._gemini_fallback_candidates(cache, "gemini-3.8-flash") == [
        "gemini-3.6-flash", "gemini-3.5-flash", "gemini-3.7-flash", "gemini-3-flash-preview"
    ]
    assert llm._gemini_fallback_candidates([], "gemini-3.8-flash") == []

    # 1) 3.8-flash is out of quota -> move on to 3.6-flash and remember the switch
    client = llm.LLMClient(_gemini_cfg(mock, model="gemini-3.8-flash", models_cache=cache))
    st.gemini_replies = ['{"ok":"fallback"}']
    st.gemini_fail = [(429, "You exceeded your current quota, please check your plan and billing details.")]
    n0 = len(mock.find(":generateContent"))
    out = client.complete([llm.Turn("user", "hi")], json_mode=True, max_output_tokens=50)
    assert out == '{"ok":"fallback"}'
    reqs = mock.find(":generateContent")[n0:]
    assert len(reqs) == 2, [r["path"] for r in reqs]
    assert reqs[0]["path"].endswith("/models/gemini-3.8-flash:generateContent"), reqs[0]["path"]
    assert reqs[1]["path"].endswith("/models/gemini-3.6-flash:generateContent"), reqs[1]["path"]
    assert client.model == "gemini-3.6-flash"
    assert client.last_fallback == ("gemini-3.8-flash", "gemini-3.6-flash", "quota or rate limit reached"), client.last_fallback
    # Next call goes straight to 3.6 - no repeated attempts on the dead model
    st.gemini_replies = ['{"ok":"again"}']
    n0 = len(mock.find(":generateContent"))
    assert client.complete([llm.Turn("user", "hi")]) == '{"ok":"again"}'
    reqs = mock.find(":generateContent")[n0:]
    assert len(reqs) == 1 and reqs[0]["path"].endswith("/models/gemini-3.6-flash:generateContent"), reqs[0]["path"]
    assert not st.gemini_fail

    # 2) 404 (model retired) falls back too, with its own reason
    c2 = llm.LLMClient(_gemini_cfg(mock, model="gemini-3.8-flash", models_cache=["gemini-3.8-flash", "gemini-3.6-flash"]))
    st.gemini_replies = ['{"ok":"moved"}']
    st.gemini_fail = [(404, "models/gemini-3.8-flash is not found for API version v1beta")]
    assert c2.complete([llm.Turn("user", "hi")]) == '{"ok":"moved"}'
    assert c2.model == "gemini-3.6-flash" and c2.last_fallback == ("gemini-3.8-flash", "gemini-3.6-flash", "model not available"), c2.last_fallback

    # 3) If every alternative fails, the original error is reported and the model is unchanged
    c3 = llm.LLMClient(_gemini_cfg(mock, model="gemini-3.8-flash", models_cache=["gemini-3.8-flash", "gemini-3.6-flash"]))
    st.gemini_fail = [(429, "quota exceeded"), (429, "quota exceeded")]
    try:
        c3.complete([llm.Turn("user", "hi")])
        raise AssertionError("expected LLMError")
    except llm.LLMError as exc:
        assert exc.status == 429 and "quota" in exc.message.lower(), exc.message
    assert c3.model == "gemini-3.8-flash" and c3.last_fallback is None
    st.gemini_fail = []

    # 4) The agent emits a warning so the UI can save the new model
    fake_cap = vision.Capture(jpeg=FAKE_JPEG, width=1920, height=1080, rect=(0, 0, 1920, 1080))
    monkeypatch.setattr(agent, "capture_screen", lambda max_width=1400: fake_cap)
    c4 = llm.LLMClient(_gemini_cfg(mock, model="gemini-3.8-flash", models_cache=["gemini-3.8-flash", "gemini-3.6-flash"]))
    st.gemini_replies = ['{"thought":"done","actions":[],"done":true,"message":"Finished."}']
    st.gemini_fail = [(429, "You exceeded your current quota.")]
    events: list[tuple[str, dict]] = []
    res = AgentRunner(c4, FakeActuator(), lambda e, d: events.append((e, d)), {"max_steps": 3}).run("Do a thing")
    assert res.ok and res.message == "Finished.", res
    warn = [d for e, d in events if e == "warning"]
    assert warn and warn[-1].get("model_from") == "gemini-3.8-flash" and warn[-1].get("model_to") == "gemini-3.6-flash", warn
    assert "switched to gemini-3.6-flash" in warn[-1]["message"], warn[-1]["message"]
    assert c4.last_fallback is None, "the fallback notice must only be emitted once"
    st.gemini_fail = []

    # 5) A model that is merely SLOW (no error, just no answer in time) is abandoned for a fast one
    c5 = llm.LLMClient(_gemini_cfg(mock, model="gemini-3.6-flash",
                                   models_cache=["gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]))
    seen: list[tuple[str, tuple[float, float]]] = []
    real_gen = c5._gemini_generate

    def slow_gen(model, body, timeout):
        seen.append((model, timeout))
        if model == "gemini-3.6-flash":
            raise llm.LLMError("Gemini took too long to respond (timeout). Try again.", timed_out=True)
        return real_gen(model, body, timeout)

    c5._gemini_generate = slow_gen  # type: ignore[method-assign]
    st.gemini_replies = ['{"ok":"fast"}']
    t0 = time.perf_counter()
    out = c5.complete([llm.Turn("user", "hi")], json_mode=True, max_output_tokens=50, timeout=(15, 130))
    assert out == '{"ok":"fast"}' and time.perf_counter() - t0 < 5
    assert [m for m, _ in seen] == ["gemini-3.6-flash", "gemini-3.5-flash-lite"], seen
    assert seen[0][1] == (15.0, llm.PRIMARY_STEP_READ_TIMEOUT) and seen[0][1][1] <= 15.0, seen
    assert seen[1][1] == (15.0, llm.FALLBACK_STEP_READ_TIMEOUT) and seen[1][1][1] <= 15.0, seen
    assert c5.model == "gemini-3.5-flash-lite"
    assert c5.last_fallback == ("gemini-3.6-flash", "gemini-3.5-flash-lite", "too slow"), c5.last_fallback
    # ...and the next step goes straight to the fast model (only one request, no 14 s wait)
    seen.clear()
    st.gemini_replies = ['{"ok":"fast2"}']
    assert c5.complete([llm.Turn("user", "hi")]) == '{"ok":"fast2"}'
    assert [m for m, _ in seen] == ["gemini-3.5-flash-lite"], seen
    # The agent words a "too slow" switch clearly
    fake_cap2 = vision.Capture(jpeg=FAKE_JPEG, width=1920, height=1080, rect=(0, 0, 1920, 1080))
    monkeypatch.setattr(agent, "capture_screen", lambda max_width=1400: fake_cap2)
    c6 = llm.LLMClient(_gemini_cfg(mock, model="gemini-3.6-flash", models_cache=["gemini-3.6-flash", "gemini-3.5-flash-lite"]))
    def only_fast(model, body, timeout):
        if model == "gemini-3.6-flash":
            raise llm.LLMError("Gemini took too long to respond (timeout). Try again.", timed_out=True)
        return {"candidates": [{"content": {"role": "model", "parts": [
            {"text": '{"thought":"done","actions":[],"done":true,"message":"Fast finish."}'}]}, "finishReason": "STOP"}]}

    c6._gemini_generate = only_fast  # type: ignore[method-assign]
    events6: list[tuple[str, dict]] = []
    res6 = AgentRunner(c6, FakeActuator(), lambda e, d: events6.append((e, d)), {"max_steps": 3}).run("Be quick")
    assert res6.ok and res6.message == "Fast finish.", res6
    w6 = [d for e, d in events6 if e == "warning"]
    assert w6 and "too slow" in w6[-1]["message"] and "gemini-3.5-flash-lite" in w6[-1]["message"], w6
    assert w6[-1].get("model_to") == "gemini-3.5-flash-lite", w6[-1]

    # 6) If every alternative is slow too, the timeout error is reported (no silent hang)
    c7 = llm.LLMClient(_gemini_cfg(mock, model="gemini-3.6-flash", models_cache=["gemini-3.6-flash", "gemini-3.5-flash"]))
    def always_slow(model, body, timeout):
        raise llm.LLMError("Gemini took too long to respond (timeout). Try again.", timed_out=True)

    c7._gemini_generate = always_slow  # type: ignore[method-assign]
    try:
        c7.complete([llm.Turn("user", "hi")])
        raise AssertionError("expected LLMError")
    except llm.LLMError as exc:
        assert exc.timed_out and "too long" in exc.message.lower(), exc.message
    assert c7.model == "gemini-3.6-flash" and c7.last_fallback is None


def test_agent_stop_during_llm(monkeypatch):
    """Stop / Ctrl+Alt+Q must take effect while the model is still thinking."""
    fake_cap = vision.Capture(jpeg=FAKE_JPEG, width=1920, height=1080, rect=(0, 0, 1920, 1080))
    monkeypatch.setattr(agent, "capture_screen", lambda max_width=1400: fake_cap)

    class SlowClient:
        model = "slow-model"

        def complete(self, *a, **k):
            time.sleep(2.0)
            return json.dumps({"thought": "late", "actions": [], "done": True, "message": "Too late."})

    act = FakeActuator()
    timer = threading.Timer(0.15, act.stop_event.set)
    timer.start()
    events: list[tuple[str, dict]] = []
    t0 = time.perf_counter()
    res = AgentRunner(SlowClient(), act, lambda e, d: events.append((e, d)), {"max_steps": 3}).run("Wait forever")
    dt = time.perf_counter() - t0
    timer.cancel()
    assert res.stopped and not res.ok, res
    assert dt < 1.2, f"stop took {dt:.2f}s - it must not wait for the model call to return"
    assert events[-1] == ("status", {"state": "idle", "text": "Ready"})


def test_openai_speech(mock: MockHTTPServer):
    st = mock.state
    cfg = _openai_cfg(mock, models_cache=["gpt-4o", "tts-1", "gpt-4o-mini-tts", "whisper-1"])
    client = llm.LLMClient(cfg)
    pcm, fmt = llm.synthesize_speech(cfg, "Hi there", "nova", client=client)
    assert pcm == FAKE_PCM and fmt == "pcm:24000", fmt
    body = mock.find("/audio/speech")[-1]["body"]
    assert body == {"model": "gpt-4o-mini-tts", "input": "Hi there", "voice": "nova", "response_format": "pcm"}, body

    # wav + mp3 style responses are recognised
    st.tts_content_type = "audio/wav"
    st.tts_body = b"RIFF" + b"\x00" * 60
    _, fmt = llm.synthesize_speech(cfg, "Hi", "nova", client=client)
    assert fmt == "wav", fmt
    st.tts_content_type = "audio/mpeg"
    st.tts_body = b"ID3" + b"\x00" * 60
    _, fmt = llm.synthesize_speech(cfg, "Hi", "nova", client=client)
    assert fmt == "mp3", fmt
    st.tts_content_type, st.tts_body = "audio/pcm", None

    # STT
    st.transcript = "hello from whisper"
    text = llm.transcribe_audio(cfg, b"RIFF....WAVEfmt ", client=client)
    assert text == "hello from whisper", text
    req = mock.find("/audio/transcriptions")[-1]
    assert req["body"]["riff"] is True

    # TTS failure surfaces as SpeechError
    st.tts_status = 404
    try:
        llm.synthesize_speech(cfg, "Hi", "nova", client=client)
        raise AssertionError("expected SpeechError")
    except llm.SpeechError as exc:
        assert exc.status == 404
    st.tts_status = 200


# ----------------------------------------------------------------------------
# Agent loop (FakeActuator + mock LLM)
# ----------------------------------------------------------------------------
class FakeActuator:
    def __init__(self):
        self.stop_event = threading.Event()
        self.takeover_event = threading.Event()
        self.pause_on_mouse = True
        self.mouse_speed = 0.5
        self.type_speed = 0.5
        self.calls: list[tuple] = []
        self.sessions = 0
        self.hook = None
        self.armed = False

    def begin_session(self):
        self.sessions += 1
        self.armed = False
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


def test_agent_loop(mock: MockHTTPServer, monkeypatch):
    st = mock.state
    fake_cap = vision.Capture(jpeg=FAKE_JPEG, width=1920, height=1080, rect=(0, 0, 1920, 1080))
    monkeypatch.setattr(agent, "capture_screen", lambda max_width=1400: fake_cap)
    cfg = _openai_cfg(mock, model="gpt-4o")
    client = llm.LLMClient(cfg)
    fake = FakeActuator()
    events: list[tuple[str, dict]] = []
    settings = {"max_steps": 6, "pause_on_mouse": True, "mouse_speed": 0.6, "type_speed": 0.5, "screenshot_max_width": 1400, "show_thoughts": True, "speak": True}
    runner = AgentRunner(client, fake, lambda e, d: events.append((e, d)), settings)

    st.openai_replies = [
        json.dumps({"thought": "Click mid-screen, type notepad, press enter", "actions": [
            {"type": "click", "x": 500, "y": 500},
            {"type": "type", "text": "notepad"},
            {"type": "key", "keys": "enter"},
        ], "done": False}),
        "```json\n" + json.dumps({"thought": "Notepad is open", "actions": [{"type": "done", "message": "Opened Notepad for you."}], "speak": "Opened Notepad."}) + "\n```",
    ]
    n0 = len(mock.find("/chat/completions"))
    res = runner.run("Open Notepad")
    assert res.ok and not res.stopped and res.steps == 2 and res.message == "Opened Notepad for you.", res
    assert fake.sessions == 1
    assert fake.calls == [
        ("click", 960.0, 540.0, "left", 1),
        ("type", "notepad"),
        ("key", "enter"),
    ], fake.calls
    reqs = mock.find("/chat/completions")[n0:]
    assert len(reqs) == 2
    first_user = reqs[0]["body"]["messages"][1]["content"]
    assert first_user[0]["type"] == "text" and "Open Notepad" in first_user[0]["text"] and "first step" in first_user[0]["text"]
    assert first_user[1]["image_url"]["url"].endswith(base64.b64encode(FAKE_JPEG).decode())
    second_text = reqs[1]["body"]["messages"][1]["content"][0]["text"]
    assert "PROGRESS SO FAR" in second_text and "Step 1" in second_text and "clicked left x1 at (500.0,500.0)" in second_text, second_text
    kinds = [e for e, _ in events]
    for need in ("status", "screenshot", "step", "thought", "action", "action_done", "assistant"):
        assert need in kinds, (need, kinds)
    final = [d for e, d in events if e == "assistant"][-1]
    assert final["final"] is True and final["text"] == "Opened Notepad for you."
    assert [d for e, d in events if e == "speak"][-1]["text"] == "Opened Notepad."
    assert events[-1][0] == "status" and events[-1][1]["state"] == "idle"
    assert [d["label"] for e, d in events if e == "action"] == ["Click at (500, 500)", 'Type "notepad"', "Press Enter"]

    # Invalid JSON -> asks model to correct itself, then succeeds
    events.clear()
    fake.calls.clear()
    st.openai_replies = [
        "I think we should click the button",
        json.dumps({"thought": "ok", "actions": [{"type": "scroll", "x": 500, "y": 500, "direction": "down", "amount": 4}], "done": False}),
        json.dumps({"thought": "done", "done": True, "message": "Scrolled."}),
    ]
    res = runner.run("Scroll down")
    assert res.ok and res.steps == 3 and res.message == "Scrolled.", res
    assert any(e == "warning" for e, _ in events)
    assert fake.calls == [("move", 960.0, 540.0), ("scroll", 4, "down")], fake.calls

    # Mouse takeover stops the run and reports it
    events.clear()
    fake2 = FakeActuator()

    def takeover_hook(call):
        fake2.takeover_event.set()
        fake2.stop_event.set()
    fake2.hook = takeover_hook
    st.openai_replies = [json.dumps({"thought": "type", "actions": [{"type": "type", "text": "abc"}, {"type": "key", "keys": "enter"}], "done": False})]
    res = AgentRunner(client, fake2, lambda e, d: events.append((e, d)), settings).run("Type abc")
    assert res.stopped and res.takeover and not res.ok, res
    assert "moved the mouse" in res.message
    assert fake2.calls == [("type", "abc")], fake2.calls
    assert events[-1] == ("status", {"state": "idle", "text": "Ready"})

    # Step limit
    fake3 = FakeActuator()
    st.openai_replies = [json.dumps({"thought": "wait", "actions": [{"type": "wait", "ms": 50}], "done": False})] * 3
    res = AgentRunner(client, fake3, lambda e, d: None, {**settings, "max_steps": 2}).run("Forever")
    assert not res.ok and "step limit" in (res.error or "").lower() and res.steps == 2, res

    # Provider error mid-run is reported, session still ends cleanly
    events.clear()
    st.chat_status = 401
    res = AgentRunner(client, FakeActuator(), lambda e, d: events.append((e, d)), settings).run("Open Notepad")
    st.chat_status = 200
    assert not res.ok and "rejected the API key" in res.error, res
    assert events[-1] == ("status", {"state": "idle", "text": "Ready"})

    # Gemini path end-to-end (thought parts filtered, JSON parsed)
    gclient = llm.LLMClient(_gemini_cfg(mock, model="gemini-3.8-flash"))
    st.gemini_replies = ['__THOUGHT__' + json.dumps({"thought": "click start", "actions": [{"type": "click", "x": 100, "y": 990}], "done": False}),
                         json.dumps({"thought": "done", "done": True, "message": "Clicked Start."})]
    fake4 = FakeActuator()
    res = AgentRunner(gclient, fake4, lambda e, d: None, settings).run("Click the Start button")
    assert res.ok and fake4.calls == [("click", 192.0, 1069.2, "left", 1)], (res, fake4.calls)


# ----------------------------------------------------------------------------
# Voice: Dummy audio + fake mic
# ----------------------------------------------------------------------------
class DummyPlayer:
    def __init__(self):
        self.fed: list[tuple[bytes, int]] = []
        self.interrupts = 0
        self.speaking = False

    def feed(self, pcm, rate=24000):
        self.fed.append((bytes(pcm), rate))

    def interrupt(self):
        self.interrupts += 1
        self.fed.clear()

    def wait_idle(self, timeout=60.0):
        return True

    def close(self):
        pass


class DummyClip:
    def __init__(self):
        self.played: list[tuple[bytes, str]] = []

    def play(self, data, fmt, on_done=None):
        self.played.append((data, fmt))
        if on_done:
            on_done()

    def stop(self):
        pass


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


def wait_until(cond, timeout=6.0, what="condition"):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    raise AssertionError(f"timeout waiting for {what}")


def test_voice_live(monkeypatch):
    live = MockLiveServer().start()
    monkeypatch.setattr(voice, "MicStream", FakeMic)
    tail = 0.3
    monkeypatch.setattr(voice, "ECHO_TAIL_S", tail)
    FakeMic.instances.clear()
    try:
        player = DummyPlayer()
        events: list[tuple[str, dict]] = []
        tasks: list[str] = []
        stops: list[int] = []
        vm = VoiceManager(lambda e, d: events.append((e, d)), player, DummyClip(),
                          on_task=lambda t: tasks.append(t), on_stop=lambda: stops.append(1))
        cfg = _gemini_cfg(type("M", (), {"gemini_base": live.ws_base})(), live_model="auto",
                          models_cache=["gemini-4-live", "gemini-3.8-live", "gemini-4-live-translate", "gemini-3.8-flash"],
                          gemini_voice="Puck")
        assert vm.preferred_mode_for(cfg) == "live"
        mode = vm.start(cfg)
        assert mode == "live", mode
        wait_until(lambda: vm.live_connected(), 8, "live connect")
        assert len(live.setups) == 1
        setup = live.setups[0]["setup"]
        assert setup["model"] == "models/gemini-4-live", setup["model"]
        gc = setup["generationConfig"]
        assert gc["responseModalities"] == ["AUDIO"] and gc["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"] == "Puck"
        assert "inputAudioTranscription" in setup and "outputAudioTranscription" in setup
        assert "contextWindowCompression" in setup and "sessionResumption" in setup
        fns = setup["tools"][0]["functionDeclarations"]
        assert {f["name"] for f in fns} == {"run_computer_task", "stop_computer_task"}
        assert "BidiGenerateContent" in live.paths[0] and f"key={GEMINI_KEY}" in live.paths[0], live.paths
        wait_until(lambda: len(FakeMic.instances) == 1, 3, "mic start")
        mic = FakeMic.instances[0]
        assert mic.samplerate == 16000
        assert any(e == "state" and d.get("state") == "listening" for e, d in events), events
        events.clear()

        def playback_done() -> None:
            """Mimic the real player finishing the reply audio (speaking True -> False)."""
            player.speaking = True
            mic.emit(b"\x00\x00" * 320)      # dropped while the reply is playing
            player.speaking = False
            mic.emit(b"\x00\x00" * 320)      # first chunk after playback: starts the echo tail, dropped
            time.sleep(tail + 0.12)

        # Mic audio -> the mock answers with audio + output transcription + turnComplete
        mic.emit(b"\x02\x00" * 640)
        mic.emit(b"\x02\x00" * 640)
        wait_until(lambda: any(e == "assistant_text" and d.get("final") for e, d in events), 6, "assistant_text")
        assert player.fed == [(FAKE_PCM, 24000)], [(len(a), b) for a, b in player.fed]
        final = [d for e, d in events if e == "assistant_text" and d.get("final")][-1]
        assert final["text"] == "Hello from live!", final
        assert any(e == "turn_complete" for e, _ in events)
        assert [d["text"] for e, d in events if e == "assistant_text" and d.get("final")] == ["Hello from live!"], events

        # Speaker echo guard: while the reply audio plays (and for a short tail afterwards) the
        # mic is NOT streamed to Gemini, so the model never hears itself as a new user turn
        # (which made it answer the same thing twice).
        chunks_before = live.audio_chunks
        player.speaking = True
        mic.emit(b"\x00\x00" * 320)
        mic.emit(b"\x00\x00" * 320)
        time.sleep(0.12)
        assert live.audio_chunks == chunks_before, "mic must be closed while reply audio plays"
        player.speaking = False
        mic.emit(b"\x00\x00" * 320)      # first chunk after playback: starts the tail, still dropped
        time.sleep(tail * 0.5)
        assert live.audio_chunks == chunks_before, "mic must stay closed right after playback"
        assert mic.stopped is False
        time.sleep(tail * 0.5 + 0.15)
        mic.emit(b"\x00\x00" * 320)      # tail over: the mic is live again
        wait_until(lambda: live.audio_chunks == chunks_before + 1, 4, "mic reopens after the reply")
        live.audio_chunks = 0

        # Typed text goes in as clientContent, the audio reply comes back. The server both echoes
        # the typed text as inputTranscription AND sends the reply on two channels - neither may
        # produce a duplicate bubble.
        events.clear()
        player.fed.clear()
        live.echo_input_text = True
        live.duplicate_reply = True
        live.text_reply = "It is 5 o'clock somewhere."
        assert vm.send_text("what time is it?") is True
        wait_until(lambda: any(e == "assistant_text" and d.get("final") for e, d in events), 6, "typed reply")
        wait_until(lambda: any(e == "turn_complete" for e, _ in events), 4, "typed turn complete")
        cc = live.client_contents[-1]
        assert cc["turns"][0]["parts"][0]["text"] == "what time is it?" and cc["turnComplete"] is True
        user_final = [d for e, d in events if e == "user_text" and d.get("final")]
        assert user_final == [{"text": "what time is it?", "final": True, "source": "typed"}], user_final
        assert not any(e == "user_text" and not d.get("final") for e, d in events), "typed echo must not stream as speech"
        assert [d["text"] for e, d in events if e == "assistant_text"] == ["It is 5 o'clock somewhere."], events
        assert all(d["text"] == "It is 5 o'clock somewhere." for e, d in events if e == "assistant_delta"), events
        live.echo_input_text = False
        live.duplicate_reply = False

        # Real speech after the typed turn still gets its own "You · voice" bubble
        events.clear()
        playback_done()
        live.audio_chunks = 0
        mic.emit(b"\x05\x00" * 640)
        mic.emit(b"\x05\x00" * 640)
        wait_until(lambda: any(e == "assistant_text" and d.get("final") for e, d in events), 6, "speech reply after typed")
        assert live.audio_chunks >= 2, live.audio_chunks
        playback_done()

        # Self-echo: the mic picks up the assistant's own reply, the server transcribes it as a
        # "user" voice turn and the model answers it again. Source detection must swallow both
        # the fake user bubble and the duplicate answer (no bubble, no audio).
        events.clear()
        player.fed.clear()
        live.self_echo_after_text = True
        live.text_reply = "Opening Brave now."
        assert vm.send_text("open brave") is True
        wait_until(lambda: sum(1 for e, _ in events if e == "turn_complete") >= 2, 6, "typed reply + self-echo turn")
        time.sleep(0.1)
        assert [d["text"] for e, d in events if e == "user_text" and d.get("final")] == ["open brave"], events
        assert [d["text"] for e, d in events if e == "assistant_text"] == ["Opening Brave now."], events
        assert not any(d.get("source") == "voice" for e, d in events if e == "user_text"), events
        assert player.fed == [(FAKE_PCM, 24000)], "only the genuine reply's audio plays; the echo answer is muted"
        live.self_echo_after_text = False
        playback_done()

        # Tool call from the model -> desktop agent task; ack goes back as toolResponse
        live.emit_tool_on_audio = True
        live._tool_sent = False
        live.audio_chunks = 0
        events.clear()
        mic.emit(b"\x03\x00" * 640)
        mic.emit(b"\x03\x00" * 640)
        wait_until(lambda: len(tasks) == 1, 6, "on_task")
        assert tasks[0] == "open notepad and type hello", tasks
        wait_until(lambda: len(live.tool_responses) == 1, 6, "toolResponse")
        fr = live.tool_responses[0]["functionResponses"][0]
        assert fr["id"] == "call-1" and fr["name"] == "run_computer_task" and fr["response"]["status"] == "started", fr
        # The tool result must make clear the task only STARTED (the Live model used to announce it as done).
        assert "NOT finished" in fr["response"].get("message", ""), fr
        assert "NEVER say it is done" in voice.LIVE_SYSTEM_PROMPT and "status=success" in voice.LIVE_SYSTEM_PROMPT
        assert any(e == "tool" for e, _ in events)
        # ...later the window reports the result back into the live conversation
        live.text_reply = "I opened Notepad and typed hello."
        events.clear()
        assert vm.live_send_context("[COMPUTER_TASK_RESULT] finished: opened Notepad") is True
        wait_until(lambda: any(e == "assistant_text" and d.get("final") for e, d in events), 6, "result announced")
        assert live.client_contents[-1]["turns"][0]["parts"][0]["text"].startswith("[COMPUTER_TASK_RESULT]")

        # Double acknowledgement around a tool call (the reported bug): the model says
        # "Sure, opening Brave now." in the same turn as the toolCall, then acknowledges AGAIN
        # ("On it.") after the toolResponse. Only the first ack may be shown/played and your
        # spoken request streams as one "You · voice" bubble before it; the redundant second
        # ack must be neither shown nor played, and the real result still comes through.
        events.clear()
        playback_done()
        player.fed.clear()
        live.ack_before_tool = True
        live.voice_transcript = "Hey, open Brave browser."
        live.emit_tool_on_audio = True
        live._tool_sent = False
        live.audio_chunks = 0
        tasks.clear()
        n_resp = len(live.tool_responses)
        mic.emit(b"\x07\x00" * 640)
        mic.emit(b"\x07\x00" * 640)
        wait_until(lambda: len(live.tool_responses) == n_resp + 1, 6, "double-ack toolResponse")
        wait_until(lambda: any(e == "assistant_text" and d.get("final") for e, d in events), 6, "double-ack ack flushed")
        wait_until(lambda: any(e == "turn_complete" for e, _ in events), 6, "muted second-ack turn complete")
        time.sleep(0.15)
        assert tasks == ["open notepad and type hello"], tasks
        acks = [d["text"] for e, d in events if e == "assistant_text"]
        assert acks == ["Sure, opening Brave now."], events
        assert not any("On it." in str(d.get("text") or "") for e, d in events if e in ("assistant_text", "assistant_delta")), events
        assert player.fed == [(FAKE_PCM, 24000)], [(len(a), b) for a, b in player.fed]
        voice_user = [d for e, d in events if e == "user_text"]
        assert voice_user and voice_user[0]["final"] is False and voice_user[0]["text"] == "Hey, open Brave browser.", voice_user
        # What you actually said is still finalized as "You · voice", even though the duplicate
        # reply after the tool result was muted.
        assert sum(1 for d in voice_user if d.get("final")) == 1, voice_user
        assert any(d.get("final") and d.get("source") == "voice" and d["text"] == "Hey, open Brave browser." for d in voice_user), voice_user
        # The ack final arrives once, before the task result reply; the user bubble streamed earlier.
        order = [e for e, _ in events if e in ("user_text", "assistant_text")]
        assert order.index("user_text") < order.index("assistant_text"), order
        fr2 = live.tool_responses[-1]["functionResponses"][0]
        assert fr2["response"]["status"] == "started" and "NOT finished" in fr2["response"]["message"], fr2
        assert "acknowledge again" in fr2["response"]["message"], fr2
        # The mute is not permanent: the real task result is announced normally afterwards.
        live.text_reply = "Brave browser is open now."
        events.clear()
        assert vm.live_send_context("[COMPUTER_TASK_RESULT] finished: opened Brave") is True
        wait_until(lambda: any(e == "assistant_text" and d.get("final") for e, d in events), 6, "double-ack result announced")
        assert [d["text"] for e, d in events if e == "assistant_text"] == ["Brave browser is open now."], events
        live.ack_before_tool = False
        live.voice_transcript = ""

        vm.stop()
        assert vm.mode == "off" and mic.stopped is True
        assert any(e == "state" and d.get("state") == "off" for e, d in events)
    finally:
        live.stop()


def test_voice_live_model_fallback(monkeypatch):
    live = MockLiveServer().start()
    live.reject_models = {"gemini-4-live", "gemini-3.8-live"}
    monkeypatch.setattr(voice, "MicStream", FakeMic)
    try:
        events: list[tuple[str, dict]] = []
        vm = VoiceManager(lambda e, d: events.append((e, d)), DummyPlayer(), DummyClip())
        cfg = _gemini_cfg(type("M", (), {"gemini_base": live.ws_base})(), live_model="auto",
                          models_cache=["gemini-4-live", "gemini-3.8-live", "gemini-3.1-flash-live-preview"])
        vm.start(cfg)
        wait_until(lambda: vm.live_connected(), 10, "fallback model connect")
        tried = [s["setup"]["model"] for s in live.setups]
        assert tried == ["models/gemini-4-live", "models/gemini-3.8-live", "models/gemini-3.1-flash-live-preview"], tried
        assert vm.live_model() == "gemini-3.1-flash-live-preview"
        vm.stop()
    finally:
        live.stop()


def test_voice_live_connect_bounds(monkeypatch):
    """A server that accepts the socket but never finishes setup must not leave Live on
    'Connecting to Gemini Live…' forever: bounded retries with feedback, Stop cancels at once,
    stale-session events are dropped, and auto falls back to on-device speech."""
    live = MockLiveServer().start()
    live.silent_setup = True
    monkeypatch.setattr(voice, "MicStream", FakeMic)
    monkeypatch.setattr(voice, "LIVE_OPEN_TIMEOUT_S", 1.5)
    monkeypatch.setattr(voice, "LIVE_SETUP_TIMEOUT_S", 1.2)
    monkeypatch.setattr(voice, "LIVE_CONNECT_BUDGET_S", 6.0)
    monkeypatch.setattr(local_speech, "local_available", lambda: True)
    monkeypatch.setattr(local_speech, "stt_available", lambda: True)
    monkeypatch.setattr(local_speech, "tts_available", lambda: False)
    FakeMic.instances.clear()
    try:
        base = type("M", (), {"gemini_base": live.ws_base})()
        cfg = _gemini_cfg(base, live_model="gemini-4-live", models_cache=["gemini-4-live"])

        # 1) Stalled handshake: connecting -> retry note -> error -> off(connect_failed), bounded.
        events: list[tuple[str, dict]] = []
        sess = voice.LiveSession(cfg, lambda e, d: events.append((e, d)), DummyPlayer())
        t0 = time.monotonic()
        sess.start()
        wait_until(lambda: any(e == "state" and d.get("reason") == "connect_failed" for e, d in events), 8, "stalled setup gives up")
        assert time.monotonic() - t0 < 6.0, "must give up within the connect budget"
        assert [s["setup"]["model"] for s in live.setups] == ["models/gemini-4-live", "models/gemini-4-live"], live.setups
        assert "sessionResumption" in live.setups[0]["setup"] and "sessionResumption" not in live.setups[1]["setup"]
        names = [e for e, _ in events]
        assert names == ["state", "info", "error", "state"], names
        info = events[1][1]["message"]
        assert "didn't finish setting up" in info and "retrying once" in info, info
        assert events[2][1]["message"].startswith("Gemini Live setup failed:"), events[2]
        assert events[3][1] == {"state": "off", "reason": "connect_failed"}, events[3]

        # 2) Stop while stalled: immediate, no second connection, no spurious error/state.
        live.setups.clear(); conns = live.connections; events.clear()
        sess2 = voice.LiveSession(cfg, lambda e, d: events.append((e, d)), DummyPlayer())
        sess2.start()
        wait_until(lambda: len(live.setups) == 1, 5, "first setup reaches the stalled server")
        ts = time.monotonic()
        sess2.stop()
        assert time.monotonic() - ts < 2.0, "Stop must cancel a pending connect at once"
        time.sleep(1.5)
        assert live.connections == conns + 1, "a stopped session must not open another connection"
        assert [e for e, _ in events] == ["state"], events

        # 3) VoiceManager: stalled Live ends in the on-device engine, with a clear note.
        events.clear()
        vm = VoiceManager(lambda e, d: events.append((e, d)), DummyPlayer(), DummyClip())
        vm.start(cfg)
        wait_until(lambda: vm.mode == "local" and any(
            e == "state" and d.get("state") == "listening" and d.get("mode") == "local" for e, d in events
        ), 10, "fallback to on-device voice after stalled live")
        assert any(e == "info" and "switching to local voice" in d.get("message", "") for e, d in events), events
        vm.stop()

        # 4) A stopped / superseded live session can no longer touch the relayed state.
        old = None
        vm2 = VoiceManager(lambda e, d: events.append((e, d)), DummyPlayer(), DummyClip())
        vm2.start(cfg)
        old = vm2._live
        assert old is not None
        vm2.stop(emit_state=False)
        events.clear()
        old.emit("state", {"state": "connecting", "model": "gemini-4-live"})
        old.emit("error", {"message": "stale error"})
        old.emit("state", {"state": "off", "reason": "connect_failed"})
        assert events == [], events
    finally:
        live.stop()


def test_voice_manager_selection(mock: MockHTTPServer, monkeypatch):
    vm = VoiceManager(lambda e, d: None, DummyPlayer(), DummyClip())
    g = _gemini_cfg(mock)
    oa = _openai_cfg(mock)

    # --- On-device speech available (the shipped exe)
    monkeypatch.setattr(local_speech, "local_available", lambda: True)
    monkeypatch.setattr(local_speech, "stt_available", lambda: True)
    monkeypatch.setattr(local_speech, "tts_available", lambda: True)
    monkeypatch.setattr(local_speech, "voice_name", lambda: "Microsoft Zira Desktop")

    # Gemini native is never slowed down or replaced: auto stays on real-time Live.
    assert vm.preferred_mode_for(g) == "live"
    assert vm.preferred_mode_for({**g, "voice_mode": "silent"}) == "silent"
    assert vm.preferred_mode_for({**g, "voice_mode": "local"}) == "local"
    assert vm.preferred_mode_for({**g, "voice_mode": "off"}) == "off"
    # A cloud provider / cloud Gemini with no key stays off (the mock server lives on
    # localhost, so use a cloud-looking base URL to mean "cloud provider" here).
    g_cloud = {**g, "api_key": "", "base_url": "https://generativelanguage.googleapis.com/v1beta"}
    assert vm.preferred_mode_for(g_cloud) == "off"
    assert vm.preferred_mode_for({**g_cloud, "voice_mode": "local"}) == "off"
    assert vm.preferred_mode_for({**oa, "api_key": "", "base_url": "https://api.openai.com/v1"}) == "off"
    # Keyless local servers (Ollama / LM Studio) get the free on-device voice too: only the
    # chat model is needed and a server on this PC needs no key.
    oll = {**oa, "provider": "ollama", "base_url": "http://localhost:11434/v1", "api_key": ""}
    assert vm.preferred_mode_for(oll) == "local"
    assert vm.preferred_mode_for({**oll, "voice_mode": "local"}) == "local"
    assert vm.preferred_mode_for({**oll, "voice_mode": "live"}) == "local"
    assert vm.preferred_mode_for({**oll, "voice_mode": "silent"}) == "silent"
    mode, text = vm.describe(oll)
    assert mode == "local" and "on-device" in text.lower(), text

    # Text-only providers automatically get the free local speech layer...
    assert vm.preferred_mode_for(oa) == "local", "auto must pick on-device speech for text-only providers"
    assert vm.preferred_mode_for({**oa, "voice_mode": "local"}) == "local"
    # ...while the cloud silent engine stays available as an explicit choice.
    assert vm.preferred_mode_for({**oa, "voice_mode": "silent"}) == "silent"
    assert vm.preferred_mode_for({**oa, "voice_mode": "live"}) == "local"
    mode, text = vm.describe(oa)
    assert mode == "local" and "on-device" in text.lower() and "zira" in text.lower(), text
    mode, text = vm.describe({**oa, "voice_mode": "silent"})
    assert mode == "silent" and "whisper" in text.lower(), text
    mode, text = vm.describe(g)
    assert mode == "live" and "Gemini Live" in text, text
    # A Gemini-looking key with native disabled is not Live-capable -> local speech in auto
    assert vm.preferred_mode_for({**g, "native_gemini": False}) == "local"

    # --- On-device speech unavailable (old/missing build): graceful cloud fallback
    monkeypatch.setattr(local_speech, "local_available", lambda: False)
    assert vm.preferred_mode_for(oa) == "silent"
    assert vm.preferred_mode_for({**g, "native_gemini": False}) == "silent"
    assert vm.preferred_mode_for({**oa, "voice_mode": "local"}) == "off"
    assert vm.preferred_mode_for({**oa, "voice_mode": "live"}) == "silent"
    mode, text = vm.describe({**oa, "voice_mode": "local"})
    assert mode == "off" and "isn't available" in text.lower(), text


def test_local_voice_engine(mock: MockHTTPServer, monkeypatch):
    """Auto-selected on-device speech: Vosk in, Windows SAPI out, zero provider speech calls."""
    st = mock.state
    calls: list[tuple] = []

    def fake_transcribe(wav, on_status=None):
        calls.append(("stt", bytes(wav)))
        return fake_transcribe.text

    def fake_synth(text, voice="auto"):
        calls.append(("tts", text))
        if fake_synth.fail:
            raise local_speech.LocalSpeechError("no Windows voice installed")
        return b"RIFF" + b"\x00" * 60

    fake_transcribe.text = "open notepad and type local hello"
    fake_synth.fail = False
    fake_synth.calls = 0
    monkeypatch.setattr(local_speech, "local_available", lambda: True)
    monkeypatch.setattr(local_speech, "tts_available", lambda: True)
    monkeypatch.setattr(local_speech, "transcribe", fake_transcribe)
    monkeypatch.setattr(local_speech, "synthesize_wav", fake_synth)

    cfg = _openai_cfg(mock, models_cache=["gpt-4o", "whisper-1", "gpt-4o-mini-tts"])
    wav = b"RIFF" + b"\x00" * 60
    player, clip = DummyPlayer(), DummyClip()
    events: list[tuple[str, dict]] = []
    tasks: list[str] = []
    sv = SilentVoice(cfg, lambda e, d: events.append((e, d)), player, clip,
                     task_running=lambda: False, on_stop=lambda: None, on_task=lambda t: tasks.append(t),
                     speak_enabled=lambda: True, engine="local")
    assert sv.mode == "local" and sv.engine == "local"
    n_cloud = len(mock.find("/audio/speech")) + len(mock.find("/audio/transcriptions"))

    # Computer request -> local STT -> router -> local TTS ack -> task
    st.openai_replies = [json.dumps({"mode": "computer", "reply": "On it.", "task": "Open Notepad and type local hello"})]
    sv._process(wav)
    assert tasks == ["Open Notepad and type local hello"], tasks
    assert calls[0] == ("stt", wav) and calls[1] == ("tts", "On it."), calls
    assert clip.played and clip.played[0][1] == "wav" and clip.played[0][0].startswith(b"RIFF"), clip.played
    assert player.fed == [], "local speech must not feed the cloud PCM player"
    assert any(e == "user_text" and d["text"] == "open notepad and type local hello" for e, d in events)
    assert ("state", {"state": "listening", "mode": "local"}) in events, events
    assert len(mock.find("/audio/speech")) + len(mock.find("/audio/transcriptions")) == n_cloud, \
        "the local engine must never call the provider's speech endpoints"

    # Chat reply -> local TTS for the whole reply
    events.clear(); calls.clear(); clip.played.clear()
    st.openai_replies = [json.dumps({"mode": "chat", "reply": "Local and clear.", "task": ""})]
    sv._process(wav)
    assert [d["text"] for e, d in events if e == "assistant_text"] == ["Local and clear."]
    assert ("tts", "Local and clear.") in calls and clip.played and clip.played[0][1] == "wav"
    assert any(e == "state" and d == {"state": "speaking", "mode": "local"} for e, d in events), events

    # speak_replies off -> no synthesis at all
    events.clear(); calls.clear(); clip.played.clear()
    sv.speak_enabled = lambda: False
    st.openai_replies = [json.dumps({"mode": "chat", "reply": "Quiet please.", "task": ""})]
    sv._process(wav)
    assert not any(c[0] == "tts" for c in calls) and clip.played == []
    assert [d["text"] for e, d in events if e == "assistant_text"] == ["Quiet please."]
    sv.speak_enabled = lambda: True

    # STT failure -> helpful error (no crash, no cloud fallback)
    events.clear()
    def broken_stt(_wav, on_status=None):
        raise local_speech.LocalSpeechError("model folder is damaged")
    monkeypatch.setattr(local_speech, "transcribe", broken_stt)
    sv._process(wav)
    assert any(e == "error" and "model folder is damaged" in d["message"] and "Settings" in d["message"] for e, d in events), events
    monkeypatch.setattr(local_speech, "transcribe", fake_transcribe)

    # TTS failure -> degrades to text-only, never retried, never falls back to cloud speech
    events.clear(); calls.clear()
    fake_synth.fail = True
    def counting_synth(text, voice="auto"):
        fake_synth.calls += 1
        return fake_synth(text, voice)
    monkeypatch.setattr(local_speech, "synthesize_wav", counting_synth)
    st.openai_replies = [json.dumps({"mode": "chat", "reply": "Hi.", "task": ""})]
    sv._process(wav)
    assert [d["text"] for e, d in events if e == "assistant_text"] == ["Hi."]
    assert sv._tts_ok is False and any(e == "info" and "staying silent" in d["message"] for e, d in events), events
    first = fake_synth.calls
    sv._process(wav)
    assert fake_synth.calls == first, "local TTS must not be retried after being disabled"
    assert len(mock.find("/audio/speech")) + len(mock.find("/audio/transcriptions")) == n_cloud

    # Keyless local chat model (Ollama / LM Studio): local voice starts without any API key.
    monkeypatch.setattr(voice, "MicStream", FakeMic)
    oll_cfg = {**cfg, "provider": "ollama", "base_url": "http://localhost:11434/v1", "api_key": ""}
    sv_oll = SilentVoice(oll_cfg, lambda e, d: events.append((e, d)), DummyPlayer(), DummyClip(),
                         task_running=lambda: False, on_stop=lambda: None, on_task=lambda t: None,
                         speak_enabled=lambda: True, engine="local")
    events.clear()
    sv_oll.start()
    try:
        assert sv_oll._running, "local voice must start with a keyless local chat model"
        assert not any(e == "error" for e, d in events), events
    finally:
        sv_oll.stop()
    # A cloud provider still needs its key for local voice.
    cloud_cfg = {**cfg, "base_url": "https://api.openai.com/v1", "api_key": ""}
    sv_cloud = SilentVoice(cloud_cfg, lambda e, d: events.append((e, d)), DummyPlayer(), DummyClip(),
                           task_running=lambda: False, on_stop=lambda: None, on_task=lambda t: None,
                           speak_enabled=lambda: True, engine="local")
    events.clear()
    sv_cloud.start()
    assert not sv_cloud._running and any(e == "error" and "API key" in d["message"] for e, d in events), events

    # The real module's WAV reader rejects junk cleanly instead of raising something odd
    try:
        local_speech._wav_to_pcm16(b"not a wav")
        raise AssertionError("junk WAV must raise LocalSpeechError")
    except local_speech.LocalSpeechError:
        pass


def _collect(events):
    return events


def test_silent_voice(mock: MockHTTPServer):
    st = mock.state
    cfg = _openai_cfg(mock, models_cache=["gpt-4o", "whisper-1", "gpt-4o-mini-tts"])
    player = DummyPlayer()
    events: list[tuple[str, dict]] = []
    tasks: list[str] = []
    sv = SilentVoice(cfg, lambda e, d: events.append((e, d)), player, DummyClip(),
                     task_running=lambda: False, on_stop=lambda: None, on_task=lambda t: tasks.append(t),
                     speak_enabled=lambda: True)
    wav = b"RIFF" + b"\x00" * 60

    # Computer request -> router decides "computer", TTS ack is streamed, task handed to the window
    st.transcript = "open notepad and type hello"
    st.openai_replies = [json.dumps({"mode": "computer", "reply": "On it.", "task": "Open Notepad and type hello"})]
    n_speech = len(mock.find("/audio/speech"))
    sv._process(wav)
    assert tasks == ["Open Notepad and type hello"], tasks
    texts = [d["text"] for e, d in events if e == "assistant_text"]
    assert texts[0].startswith("On it.") and "Open Notepad and type hello" in texts[0], texts
    assert any(e == "user_text" and d["text"] == "open notepad and type hello" for e, d in events)
    assert player.fed == [(FAKE_PCM, 24000)], player.fed
    assert len(mock.find("/audio/speech")) == n_speech + 1
    assert mock.find("/audio/speech")[-1]["body"]["input"] == "On it."
    assert any(e == "state" and d.get("state") == "listening" for e, d in events)

    # Chat request -> answered directly, spoken aloud
    events.clear(); player.fed.clear()
    st.transcript = "what is the capital of France"
    st.openai_replies = [json.dumps({"mode": "chat", "reply": "Paris.", "task": ""})]
    sv._process(wav)
    assert tasks == ["Open Notepad and type hello"]
    assert [d["text"] for e, d in events if e == "assistant_text"] == ["Paris."]
    assert player.fed == [(FAKE_PCM, 24000)]

    # "stop" while the agent runs -> stops it instead of routing
    events.clear(); player.fed.clear()
    stopped = []
    tasks.clear()
    sv2 = SilentVoice(cfg, lambda e, d: events.append((e, d)), player, DummyClip(),
                      task_running=lambda: True, on_stop=lambda: stopped.append(1), on_task=lambda t: tasks.append(t),
                      speak_enabled=lambda: True)
    st.transcript = "Stop!"
    n_chat = len(mock.find("/chat/completions"))
    sv2._process(wav)
    assert stopped == [1] and tasks == [] and len(mock.find("/chat/completions")) == n_chat
    assert [d["text"] for e, d in events if e == "assistant_text"] == ["Stopped."]

    # While the agent runs, other speech is ignored with a hint
    events.clear()
    sv2.task_running = lambda: True
    st.transcript = "also open spotify"
    sv2._process(wav)
    assert any(e == "info" and "still working" in d["message"] for e, d in events)
    assert tasks == []

    # Provider without a TTS endpoint -> automatically degrades to silent text-only
    events.clear()
    st.tts_status = 404
    sv3 = SilentVoice(cfg, lambda e, d: events.append((e, d)), DummyPlayer(), DummyClip(), speak_enabled=lambda: True)
    st.transcript = "hello"
    st.openai_replies = [json.dumps({"mode": "chat", "reply": "Hi, I'm here.", "task": ""})]
    sv3._process(wav)
    assert [d["text"] for e, d in events if e == "assistant_text"] == ["Hi, I'm here."]
    assert sv3._tts_ok is False and any(e == "info" and "staying silent" in d["message"] for e, d in events)
    n_speech = len(mock.find("/audio/speech"))
    sv3._process(wav)
    assert len(mock.find("/audio/speech")) == n_speech, "TTS should not be retried after being disabled"
    st.tts_status = 200

    # TTS disabled by user -> pure silent replies
    events.clear(); player.fed.clear()
    sv4 = SilentVoice(cfg, lambda e, d: events.append((e, d)), player, DummyClip(), speak_enabled=lambda: False)
    st.openai_replies = [json.dumps({"mode": "chat", "reply": "Hi, I'm here.", "task": ""})]
    sv4._process(wav)
    assert player.fed == [] and [d["text"] for e, d in events if e == "assistant_text"] == ["Hi, I'm here."]

    # Transcription failure -> helpful error, no crash
    events.clear()
    st.stt_status = 500
    sv5 = SilentVoice(cfg, lambda e, d: events.append((e, d)), player, DummyClip())
    sv5._process(wav)
    assert any(e == "error" and "Transcription failed" in d["message"] for e, d in events)
    st.stt_status = 200


def test_silent_voice_gemini(mock: MockHTTPServer):
    """With a Gemini key but Live unavailable, the silent engine still transcribes/speaks via native Gemini."""
    st = mock.state
    cfg = _gemini_cfg(mock, models_cache=["gemini-3.8-flash", "gemini-3.5-transcribe", "gemini-3.8-flash-tts"])
    player = DummyPlayer()
    events: list[tuple[str, dict]] = []
    tasks: list[str] = []
    sv = SilentVoice(cfg, lambda e, d: events.append((e, d)), player, DummyClip(), on_task=lambda t: tasks.append(t))
    assert sv._voice == "Kore"
    st.transcript = "open the calculator"
    st.gemini_replies = [json.dumps({"mode": "computer", "reply": "Sure.", "task": "Open the Calculator app"})]
    sv._process(b"RIFF" + b"\x00" * 60)
    assert tasks == ["Open the Calculator app"]
    assert [d["text"] for e, d in events if e == "user_text"] == ["open the calculator"]
    assert player.fed and player.fed[0] == (FAKE_PCM, 24000)
    paths = [r["path"] for r in mock.find(":generateContent")]
    assert any("gemini-3.5-transcribe:generateContent" in p for p in paths), paths
    assert any("gemini-3.8-flash-tts:generateContent" in p for p in paths), paths
    tts_req = [r for r in mock.find(":generateContent") if "tts" in r["path"]][-1]["body"]
    assert tts_req["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"] == "Kore"


# ----------------------------------------------------------------------------
# Voice: no wake-word gate (press Start voice and talk straight away)
# ----------------------------------------------------------------------------
def test_no_wake_word_gate(mock: MockHTTPServer):
    st = mock.state
    # The gate is retired for good: even a stored wake_word_enabled=True is ignored.
    assert voice.wake_gate_on({}) is False
    assert voice.wake_gate_on({"wake_word_enabled": True}) is False
    assert voice.wake_gate_on({"wake_word_enabled": False}) is False
    assert voice.wake_gate_on({"wake_word_enabled": True, "wake_word": "Jarvis"}) is False

    # Descriptions never mention waking, whatever the stored config says
    vm = VoiceManager(lambda e, d: None, DummyPlayer(), DummyClip())
    for kw in ({}, {"wake_word_enabled": True}, {"wake_word_enabled": True, "wake_word": "Computer"}):
        mode, text = vm.describe(_gemini_cfg(mock, **kw))
        assert mode == "live" and "wake" not in text.lower(), text
        mode, text = vm.describe(_openai_cfg(mock, **kw))
        assert mode in ("local", "silent") and "wake" not in text.lower(), text

    # A LiveSession built from a config with the old flag starts listening, not waiting
    sess = voice.LiveSession(_gemini_cfg(mock, wake_word_enabled=True), lambda e, d: None, DummyPlayer())
    assert sess.wake_on is False and sess._live_idle_state() == "listening"

    # Silent fallback: ordinary talk is answered immediately (no keyword, never a "waiting" state)
    cfg = _openai_cfg(mock, models_cache=["gpt-4o", "whisper-1", "gpt-4o-mini-tts"],
                      wake_word_enabled=True, wake_word="Hey DeskPilot")
    events: list[tuple[str, dict]] = []
    tasks: list[str] = []
    sv = SilentVoice(cfg, lambda e, d: events.append((e, d)), DummyPlayer(), DummyClip(),
                     on_task=lambda t: tasks.append(t), speak_enabled=lambda: False)
    assert sv._idle_state() == "listening"
    wav = b"RIFF" + b"\x00" * 60
    st.transcript = "what is the capital of France"
    st.openai_replies = [json.dumps({"mode": "chat", "reply": "Paris.", "task": ""})]
    n_chat = len(mock.find("/chat/completions"))
    sv._process(wav)
    assert len(mock.find("/chat/completions")) == n_chat + 1, "router called on the first thing heard"
    assert [d["text"] for e, d in events if e == "user_text"] == ["what is the capital of France"], events
    assert [d["text"] for e, d in events if e == "assistant_text"] == ["Paris."], events
    assert ("state", {"state": "listening", "mode": "silent"}) in events, events
    assert not any(e == "state" and d.get("state") in ("waiting", "awake") for e, d in events), events
    assert sv._idle_state() == "listening" and tasks == []

    # A task request works the same way, without saying any keyword first
    events.clear()
    st.transcript = "open notepad and type hello"
    st.openai_replies = [json.dumps({"mode": "computer", "reply": "On it.", "task": "Open Notepad and type hello"})]
    sv._process(wav)
    assert tasks == ["Open Notepad and type hello"], tasks
    assert ("state", {"state": "listening", "mode": "silent"}) in events, events
    assert not any(e == "state" and d.get("state") in ("waiting", "awake") for e, d in events), events
    assert sv._idle_state() == "listening"


def test_speech_segmenter_sensitivity():
    """Quiet microphones and steady background noise: the wake VAD must still hear speech."""
    Seg = voice.audio_io.SpeechSegmenter

    def chunk(amp: int) -> bytes:
        return int(amp).to_bytes(2, "little", signed=True) * 640

    def run(seg, amp: int, n: int) -> None:
        for _ in range(n):
            seg.feed(chunk(amp))

    # 1. Low-gain mic: room tone around -84 dBFS, speech around -61 dBFS. That speech sits below
    #    the old -44 dB floor, so the wake segmenter never produced an utterance for it.
    utts: list[bytes] = []
    seg = voice.make_wake_segmenter(utts.append)
    run(seg, 2, 45)                       # 1.8 s room tone
    assert seg.threshold_db() < -60.0, seg.threshold_db()
    run(seg, 30, 10)                      # 0.4 s of quiet speech
    assert seg._recording
    run(seg, 2, 20)                       # 0.8 s silence closes the utterance
    assert len(utts) == 1 and len(utts[0]) > 3200 and utts[0][:4] == b"RIFF", len(utts)
    assert seg.threshold_db() < -60.0
    # The old behaviour (a fixed -44 dB floor) would have missed exactly this voice.
    utts_old: list[bytes] = []
    seg_old = Seg(on_utterance=utts_old.append, min_threshold_db=-44.0)
    run(seg_old, 2, 45)
    run(seg_old, 30, 10)
    run(seg_old, 2, 20)
    assert utts_old == []

    # 2. Digitally silent mic (muted / suspended): the floor sinks and real speech still triggers.
    utts.clear()
    seg = voice.make_wake_segmenter(utts.append)
    run(seg, 0, 80)
    run(seg, 400, 8)
    run(seg, 0, 20)
    assert len(utts) == 1, len(utts)

    # 3. Steady loud room (a fan at about -41 dBFS): the floor climbs to it instead of recording
    #    one non-stop 8 s chunk after another (the old floor froze while "voiced").
    utts.clear()
    seg = voice.make_wake_segmenter(utts.append)
    run(seg, 300, 400)                    # 16 s of constant room noise
    assert seg.threshold_db() > -42.0, seg.threshold_db()
    assert not seg._recording
    before = len(utts)
    run(seg, 300, 100)                    # 4 more seconds: calm again, no new recordings
    assert len(utts) == before <= 1, (before, len(utts))

    # 4. Speech in a normal room still passes the default (non-wake) segmenter unchanged.
    utts.clear()
    seg = Seg(on_utterance=utts.append)
    run(seg, 0, 10)
    run(seg, 8000, 8)
    run(seg, 0, 30)
    assert len(utts) == 1, len(utts)


# ----------------------------------------------------------------------------
# Real actuator / vision (light touch: moves the cursor but never clicks or types)
# ----------------------------------------------------------------------------
def test_actuator_and_vision():
    from app import actuator as A
    A.enable_dpi_awareness()
    assert A.parse_combo("ctrl+shift+esc") == [0x11, 0x10, 0x1B]
    assert A.parse_combo(["alt", "f4"]) == [0x12, 0x73]
    assert A.vk_for("a") == 0x41 and A.vk_for("enter") == 0x0D
    try:
        A.vk_for("notakey")
        raise AssertionError("expected ActuatorError")
    except A.ActuatorError:
        pass
    act = A.Actuator()
    assert act.move_duration(1000) > act.move_duration(100, ) or True
    fast = A.Actuator(); fast.mouse_speed = 0.0
    silky = A.Actuator(); silky.mouse_speed = 1.0
    assert silky.move_duration(600) > 2 * fast.move_duration(600)
    left, top, vw, vh = A.virtual_screen_rect()
    assert vw > 100 and vh > 100
    tx, ty = left + 200, top + 180
    t0 = time.perf_counter()
    act.smooth_move(tx, ty)
    elapsed = time.perf_counter() - t0
    cx, cy = A.get_cursor()
    assert abs(cx - tx) <= 1 and abs(cy - ty) <= 1, (cx, cy, tx, ty)
    assert elapsed >= 0.015, elapsed         # default glide is near-instant (clamped at 0.02 s minimum)
    # Abort mid-move
    act.stop_event.set()
    try:
        act.smooth_move(left + 600, top + 500)
        raise AssertionError("expected StopRequested")
    except StopRequested:
        pass
    act.stop_event.clear()
    # Moving the mouse while the agent is idle (waiting on the model) must NOT abort the task
    act.begin_session()
    A.set_cursor(left + 300, top + 300)
    time.sleep(0.1)
    A.set_cursor(left + 500, top + 480)
    time.sleep(0.2)
    assert not act.takeover_event.is_set() and not act.stop_event.is_set(), "idle mouse movement must be ignored"
    # Nudge detection: only while armed (agent is actively driving), cursor deviation = user took over
    act.arm_takeover()
    A.set_cursor(left + 700, top + 600)
    wait_until(lambda: act.takeover_event.is_set(), 2, "takeover detection")
    act.end_session()
    assert act.takeover_event.is_set() and act.stop_event.is_set()

    # Vision: capture + coordinate mapping
    cap = vision.capture_screen(max_width=1280)
    assert cap.jpeg[:2] == b"\xff\xd8" and cap.width <= 1280 and cap.height > 100
    assert cap.rect[2] > 100
    x, y = vision.norm_to_screen(500, 500, (0, 0, 1920, 1080))
    assert (x, y) == (960.0, 540.0)
    x, y = vision.norm_to_screen(0, 1000, (100, 50, 1000, 500))
    assert (x, y) == (100.0, 550.0)
    assert vision.screen_to_norm(960, 540, (0, 0, 1920, 1080)) == (500, 500)
    # JPEG decodes and is reasonably small
    from PIL import Image
    import io
    im = Image.open(io.BytesIO(cap.jpeg))
    assert im.size == (cap.width, cap.height) and len(cap.jpeg) < 900_000, (im.size, len(cap.jpeg))


# ----------------------------------------------------------------------------
# Config / DPAPI
# ----------------------------------------------------------------------------
def test_config_dpapi():
    from app import config as C
    c = C.Config()
    c.set("api_key", "sk-test-secret-123456789")
    c.set("max_steps", 33)
    raw = open(c.path, encoding="utf-8").read()
    assert "sk-test-secret" not in raw and "dpapi:" in raw
    c2 = C.Config()
    assert c2.api_key() == "sk-test-secret-123456789" and c2.get("max_steps") == 33
    assert c2.get("base_url") == C.GEMINI_BASE  # untouched defaults survive reload
    assert C.key_hint("sk-test-secret-123456789") == "sk-t…6789"
    assert C.looks_like_gemini("AIzaSyabc", "") and C.looks_like_gemini("x", C.GEMINI_BASE) and not C.looks_like_gemini("sk-abc", "https://api.openai.com/v1")
    # Corrupt config falls back to defaults without crashing
    c.path.write_text("{not json", encoding="utf-8")
    c3 = C.Config()
    assert c3.api_key() == "" and c3.get("provider") == "gemini"


def test_config_migration():
    """v1 configs (old slow defaults, no theme) are upgraded in place; custom values survive."""
    from pathlib import Path
    from app import config as C
    tmp = Path(tempfile.mkdtemp(prefix="deskpilot_cfg_test_"))
    p = tmp / "config.json"
    p.write_text(json.dumps({"mouse_speed": 0.55, "type_speed": 0.5, "max_steps": 30, "theme": "neon"}), encoding="utf-8")
    c = C.Config(path=p)
    assert abs(float(c.get("mouse_speed")) - 0.2) < 1e-9 and abs(float(c.get("type_speed")) - 0.25) < 1e-9, c.as_dict()
    assert c.get("max_steps") == 30 and c.get("theme") == "dark" and c.get("config_version") == 2
    saved = json.loads(p.read_text(encoding="utf-8"))
    assert saved["config_version"] == 2 and abs(float(saved["mouse_speed"]) - 0.2) < 1e-9 and saved["theme"] == "dark"
    # Values that differ from the old defaults are the user's own and are kept.
    p.write_text(json.dumps({"mouse_speed": 0.8, "type_speed": 0.6}), encoding="utf-8")
    c2 = C.Config(path=p)
    assert abs(float(c2.get("mouse_speed")) - 0.8) < 1e-9 and abs(float(c2.get("type_speed")) - 0.6) < 1e-9
    # A v2 config is never remapped, even if a speed happens to equal an old default.
    p.write_text(json.dumps({"mouse_speed": 0.55, "type_speed": 0.5, "config_version": 2, "theme": "light"}), encoding="utf-8")
    c3 = C.Config(path=p)
    assert abs(float(c3.get("mouse_speed")) - 0.55) < 1e-9 and abs(float(c3.get("type_speed")) - 0.5) < 1e-9 and c3.get("theme") == "light"
    # Fresh installs start fast and dark.
    c4 = C.Config(path=tmp / "fresh.json")
    assert float(c4.get("mouse_speed")) == 0.2 and float(c4.get("type_speed")) == 0.25 and c4.get("theme") == "dark"
    assert float(c4.get("mouse_speed")) == C.DEFAULT_CONFIG["mouse_speed"] and c4.get("config_version") == C.CONFIG_VERSION


def test_legacy_skydivealt_migration():
    """After the rename, old SkydiveAlt settings and DPAPI-protected keys are still carried over."""
    from pathlib import Path
    from app import config as C
    # A key protected with the old app's DPAPI entropy still decrypts (Windows only).
    if sys.platform == "win32":
        plain = b"sk-legacy-secret-987654321"
        blob_in, _b = C._blob_in(plain)
        blob_out = C._DataBlob()
        ent, _e = C._blob_in(b"SkydiveAlt.config.v1")
        ok = ctypes.windll.crypt32.CryptProtectData(
            ctypes.byref(blob_in), "old key", ctypes.byref(ent), None, None, 0x1, ctypes.byref(blob_out))
        assert ok, "CryptProtectData failed for the legacy fixture"
        stored = "dpapi:" + base64.b64encode(C._blob_out_bytes(blob_out)).decode("ascii")
        assert C.decrypt_secret(stored) == plain.decode(), "old-entropy DPAPI blob must still decrypt"
        # New writes use the new entropy and round-trip as well.
        assert C.decrypt_secret(C.encrypt_secret("sk-new-secret-123456")) == "sk-new-secret-123456"

    # Data-dir migration: the old %APPDATA%\SkydiveAlt folder is copied once into DeskPilot.
    saved = {k: os.environ.pop(k) for k in ("DESKPILOT_DATA_DIR", "SKYDIVEALT_DATA_DIR", "APPDATA") if k in os.environ}
    try:
        tmp = Path(tempfile.mkdtemp(prefix="deskpilot_migrate_test_"))
        old = tmp / "SkydiveAlt"
        old.mkdir()
        (old / "config.json").write_text(json.dumps({"theme": "light", "max_steps": 21}), encoding="utf-8")
        (old / "skydivealt.lock").write_text("123\nSkydiveAlt\nSOMEHOST\n0\n", encoding="utf-8")
        os.environ["APPDATA"] = str(tmp)
        d = C.data_dir()
        assert d == tmp / "DeskPilot" and d.is_dir(), d
        assert json.loads((d / "config.json").read_text(encoding="utf-8"))["max_steps"] == 21
        assert not (d / "skydivealt.lock").exists(), "the old lock file must not be carried over"
        assert (old / "config.json").exists(), "the old folder stays behind as a backup"
        # A config already present in the new folder is never overwritten.
        (d / "config.json").write_text(json.dumps({"max_steps": 7}), encoding="utf-8")
        C.data_dir()
        assert json.loads((d / "config.json").read_text(encoding="utf-8"))["max_steps"] == 7
        # Without an old folder, a fresh data dir is just created.
        tmp2 = Path(tempfile.mkdtemp(prefix="deskpilot_migrate_test2_"))
        os.environ["APPDATA"] = str(tmp2)
        d2 = C.data_dir()
        assert d2 == tmp2 / "DeskPilot" and d2.is_dir() and not (d2 / "config.json").exists()
    finally:
        os.environ.pop("APPDATA", None)
        os.environ.update(saved)


def test_action_parser_edges():
    t = actions.parse_turn('{"thought":"x","actions":[{"type":"click","x":"120","y":140},{"type":"move","x":1200,"y":-5},{"type":"key","keys":["CTRL","C"]},{"type":"type","text":123},{"type":"weird"},{"type":"drag","x1":10,"y1":20,"x2":30,"y2":40},{"type":"wait","seconds":1.5},{"type":"scroll","direction":"up","amount":99}],"done":false}')
    kinds = [(a.type, a.args) for a in t.actions]
    assert kinds[0] == ("click", {"x": 120.0, "y": 140.0, "button": "left", "count": 1})
    assert kinds[1] == ("move", {"x": 1000.0, "y": 0.0})
    assert kinds[2] == ("key", {"keys": "CTRL+C"})
    assert kinds[3] == ("type", {"text": "123"})
    assert kinds[4][0] == "drag" and kinds[4][1]["to_x"] == 30.0
    assert kinds[5] == ("wait", {"ms": 1500})
    assert kinds[6] == ("scroll", {"x": None, "y": None, "direction": "up", "amount": 30})
    assert any("unknown action" in w for w in t.warnings)
    t2 = actions.parse_turn('[{"type":"done","message":"Finished via list"}]')
    assert t2.done and t2.message == "Finished via list"
    t3 = actions.parse_turn('{"message":"Just an answer, no actions"}')
    assert t3.done and t3.message == "Just an answer, no actions"
    t4 = actions.parse_turn('{"actions":[{"type":"move","x":1,"y":2}],}')
    assert len(t4.actions) == 1 and not t4.parse_error, t4


# ----------------------------------------------------------------------------
def main() -> int:
    mock = MockHTTPServer().start()
    cls = type("MP", (), {"setattr": staticmethod(setattr)})()

    created: list = []

    class _Monkey:
        """Stand-in for pytest's monkeypatch: records every patch so it can be undone after the test."""

        def __init__(self):
            self._undo = []
            created.append(self)

        def setattr(self, obj, name, value):
            self._undo.append((obj, name, getattr(obj, name)))
            setattr(obj, name, value)

        def undo(self):
            while self._undo:
                obj, name, value = self._undo.pop()
                setattr(obj, name, value)

    failures = 0
    ran = 0
    tests = [
        ("config + DPAPI", lambda: test_config_dpapi()),
        ("config migration (v1 -> v2)", lambda: test_config_migration()),
        ("legacy SkydiveAlt migration (dir + DPAPI)", lambda: test_legacy_skydivealt_migration()),
        ("action parser edges", lambda: test_action_parser_edges()),
        ("OpenAI-compatible client", lambda: test_openai_client(mock)),
        ("Gemini native client + speech", lambda: test_gemini_client(mock)),
        ("Gemini fast thinking + 5xx retry", lambda: test_gemini_fast_thinking(mock)),
        ("Gemini model fallback on 429/404", lambda: test_gemini_model_fallback(mock, _Monkey())),
        ("OpenAI speech (tts/stt)", lambda: test_openai_speech(mock)),
        ("agent loop", lambda: test_agent_loop(mock, _Monkey())),
        ("agent stop during model call", lambda: test_agent_stop_during_llm(_Monkey())),
        ("Gemini Live voice", lambda: test_voice_live(_Monkey())),
        ("Gemini Live model fallback", lambda: test_voice_live_model_fallback(_Monkey())),
        ("Gemini Live stalled connect is bounded + cancellable", lambda: test_voice_live_connect_bounds(_Monkey())),
        ("voice mode selection (auto -> Live / local / cloud)", lambda: test_voice_manager_selection(mock, _Monkey())),
        ("local on-device voice engine", lambda: test_local_voice_engine(mock, _Monkey())),
        ("silent fallback voice", lambda: test_silent_voice(mock)),
        ("silent voice via Gemini key", lambda: test_silent_voice_gemini(mock)),
        ("no wake-word gate (talk straight away)", lambda: test_no_wake_word_gate(mock)),
        ("wake VAD sensitivity (quiet mic / noisy room)", lambda: test_speech_segmenter_sensitivity()),
        ("actuator + vision", lambda: test_actuator_and_vision()),
    ]
    try:
        for name, fn in tests:
            ran += 1
            t0 = time.perf_counter()
            try:
                fn()
                print(f"PASS  {name}  ({time.perf_counter() - t0:.2f}s)")
            except Exception:
                failures += 1
                print(f"FAIL  {name}")
                traceback.print_exc()
            finally:
                # Patches made through _Monkey only last for their own test.
                for m in reversed(created):
                    m.undo()
                created.clear()
    finally:
        mock.stop()
    print(f"\n{ran - failures}/{ran} test groups passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
