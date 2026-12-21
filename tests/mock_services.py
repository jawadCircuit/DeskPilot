"""Local mock services for offline tests: OpenAI-compatible + Gemini REST + Gemini Live WS."""

from __future__ import annotations

import base64
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

OPENAI_KEY = "test-openai-key"
GEMINI_KEY = "AIza-test-gemini-key"

OPENAI_MODELS = ["gpt-4o", "gpt-4o-mini-tts", "tts-1", "whisper-1", "text-embedding-3-large", "dall-e-3", "gpt-4o-audio-preview"]
GEMINI_MODELS = {
    "gemini-3.8-flash": ["generateContent", "countTokens"],
    "gemini-3.1-flash-lite": ["generateContent"],
    "gemini-3.8-flash-image": ["generateContent"],
    "gemini-3.8-flash-tts": ["generateContent"],
    "gemini-3.5-transcribe": ["generateContent"],
    "gemini-embedding-001": ["embedContent"],
    "gemini-3-flash-preview": ["generateContent", "countTokens"],
    "gemini-3.7-flash": ["generateContent", "countTokens"],
    "gemini-4-live": ["bidiGenerateContent", "generateContent"],
    "gemini-3.8-live": ["bidiGenerateContent"],
    "gemini-4-live-translate": ["bidiGenerateContent"],
}

FAKE_PCM = b"\x01\x00" * 480  # 20 ms of silence-ish at 24 kHz


class MockState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.requests: list[dict[str, Any]] = []
        self.openai_replies: list[str] = []
        self.gemini_replies: list[str] = []
        self.transcript = "open notepad and type hello"
        self.tts_status = 200
        self.tts_body: bytes | None = None
        self.tts_content_type = "audio/pcm"
        self.stt_status = 200
        self.stt_reply: str | None = None
        self.chat_status = 200
        self.chat_error: dict[str, Any] | None = None
        self.chat_reject_json_mode = False
        self.chat_reject_reasoning = False   # 400 when reasoning_effort is sent
        self.chat_reject_images = False      # 400 "Bad Request" when a message carries an image
        self.chat_image_error_status = 0     # e.g. 503 "Provider returned error" when a message carries an image
        self.require_key = True
        # Gemini generateContent fault injection
        self.gemini_fail: list[tuple[int, str]] = []   # queued (status, message) errors returned before success
        self.gemini_reject_thinking = False            # 400 when thinkingConfig is sent
        self.gemini_reject_json = False                # 400 when responseMimeType is sent
        self.gemini_reject_media = False               # 400 (generic message) when mediaResolution is sent

    def pop(self, kind: str, default: str) -> str:
        with self.lock:
            q = self.openai_replies if kind == "openai" else self.gemini_replies
            return q.pop(0) if q else default


class _Handler(BaseHTTPRequestHandler):
    state: MockState = None  # type: ignore[assignment]
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:  # silence
        pass

    # -- io helpers ----------------------------------------------------------
    def _body(self) -> bytes:
        n = int(self.headers.get("Content-Length", "0") or 0)
        return self.rfile.read(n) if n else b""

    def _json(self, code: int, obj: Any) -> None:
        data = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _bytes(self, code: int, data: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _record(self, body: bytes = b"", js: Any = None) -> None:
        with self.state.lock:
            self.state.requests.append({
                "method": self.command, "path": self.path, "headers": dict(self.headers),
                "body": js if js is not None else body[:400],
            })

    def _google_error(self, code: int, message: str, status: str) -> None:
        self._json(code, {"error": {"code": code, "message": message, "status": status}})

    # -- GET -----------------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802
        self._record()
        path = self.path.split("?")[0]
        st = self.state
        if path == "/v1/models":
            if st.require_key and self.headers.get("Authorization") != f"Bearer {OPENAI_KEY}":
                self._json(401, {"error": {"message": "Incorrect API key provided", "type": "invalid_request_error"}})
                return
            self._json(200, {"object": "list", "data": [{"id": m, "object": "model"} for m in OPENAI_MODELS]})
            return
        if path == "/v1beta/models":
            if st.require_key and self.headers.get("x-goog-api-key") != GEMINI_KEY:
                self._google_error(400, "API key not valid. Please pass a valid API key.", "INVALID_ARGUMENT")
                return
            models = []
            for name, methods in GEMINI_MODELS.items():
                models.append({"name": f"models/{name}", "displayName": name, "supportedGenerationMethods": methods})
            self._json(200, {"models": models})
            return
        self._json(404, {"error": {"message": f"no route {path}"}})

    # -- POST ----------------------------------------------------------------
    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?")[0]
        raw = self._body()
        st = self.state
        try:
            js = json.loads(raw.decode("utf-8")) if raw and self.headers.get("Content-Type", "").startswith("application/json") else None
        except Exception:
            js = None

        if path == "/v1/chat/completions":
            self._record(raw, js if js is not None else {"_raw_len": len(raw)})
            if st.require_key and self.headers.get("Authorization") != f"Bearer {OPENAI_KEY}":
                self._json(401, {"error": {"message": "Incorrect API key provided: sk-***", "type": "invalid_request_error"}})
                return
            if isinstance(js, dict) and "image_url" in json.dumps(js.get("messages") or []):
                if st.chat_reject_images:
                    self._json(400, {"error": {"message": "Bad Request", "type": "AI_APICallError"}})
                    return
                if st.chat_image_error_status:
                    self._json(st.chat_image_error_status, {"error": {"message": "Provider returned error"}})
                    return
            if st.chat_reject_reasoning and isinstance(js, dict) and "reasoning_effort" in js:
                self._json(400, {"error": {"message": "Unsupported parameter: 'reasoning_effort' is not supported with this model."}})
                return
            if st.chat_reject_json_mode and isinstance(js, dict) and "response_format" in js:
                st.chat_reject_json_mode = False
                self._json(400, {"error": {"message": "response_format is not supported with this model"}})
                return
            if st.chat_status != 200:
                self._json(st.chat_status, st.chat_error or {"error": {"message": "mock chat failure"}})
                return
            content = st.pop("openai", '{"mode":"chat","reply":"Hello from the mock.","task":""}')
            if content.startswith("__RAW__"):
                # Simulate a response that's not JSON (for testing tolerant parsing).
                self._bytes(200, content[7:].encode(), "text/plain")
                return
            self._json(200, {
                "id": "chatcmpl-mock", "object": "chat.completion", "model": (js or {}).get("model", "mock"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            })
            return

        if path == "/v1/audio/transcriptions":
            self._record(js={"_multipart": True, "riff": b"RIFF" in raw, "len": len(raw)})
            if st.require_key and self.headers.get("Authorization") != f"Bearer {OPENAI_KEY}":
                self._json(401, {"error": {"message": "Incorrect API key provided"}})
                return
            if st.stt_status != 200:
                self._json(st.stt_status, {"error": {"message": "mock stt failure"}})
                return
            self._json(200, {"text": st.stt_reply if st.stt_reply is not None else st.transcript})
            return

        if path == "/v1/audio/speech":
            self._record(raw, js)
            if st.require_key and self.headers.get("Authorization") != f"Bearer {OPENAI_KEY}":
                self._json(401, {"error": {"message": "Incorrect API key provided"}})
                return
            if st.tts_status != 200:
                self._json(st.tts_status, {"error": {"message": "mock tts failure: no speech endpoint"}})
                return
            self._bytes(200, st.tts_body if st.tts_body is not None else FAKE_PCM, st.tts_content_type)
            return

        if path.startswith("/v1beta/models/") and path.endswith(":generateContent"):
            self._record(raw, js)
            if st.require_key and self.headers.get("x-goog-api-key") != GEMINI_KEY:
                self._google_error(400, "API key not valid. Please pass a valid API key.", "INVALID_ARGUMENT")
                return
            model = path[len("/v1beta/models/"):-len(":generateContent")]
            gen = (js or {}).get("generationConfig") if isinstance(js, dict) else None
            gen = gen if isinstance(gen, dict) else {}
            if st.gemini_fail:
                with st.lock:
                    code, msg = st.gemini_fail.pop(0) if st.gemini_fail else (200, "")
                if code != 200:
                    self._google_error(code, msg, "UNAVAILABLE" if code >= 500 else "INVALID_ARGUMENT")
                    return
            if st.gemini_reject_thinking and "thinkingConfig" in gen:
                self._google_error(400, "thinkingBudget is not supported for this model.", "INVALID_ARGUMENT")
                return
            if st.gemini_reject_json and "responseMimeType" in gen:
                self._google_error(400, "responseMimeType is not supported for this model.", "INVALID_ARGUMENT")
                return
            if st.gemini_reject_media and "mediaResolution" in gen:
                # Real Gemini answers unknown fields with this generic text.
                self._google_error(400, "Request contains an invalid argument.", "INVALID_ARGUMENT")
                return
            if "tts" in model:
                self._json(200, {"candidates": [{"content": {"role": "model", "parts": [
                    {"inlineData": {"mimeType": "audio/L16;codec=pcm;rate=24000", "data": base64.b64encode(FAKE_PCM).decode()}}
                ]}, "finishReason": "STOP"}]})
                return
            if "transcribe" in model:
                self._json(200, {"candidates": [{"content": {"role": "model", "parts": [{"text": st.transcript}]}, "finishReason": "STOP"}]})
                return
            content = st.pop("gemini", '{"mode":"chat","reply":"Hello from mock Gemini.","task":""}')
            parts = []
            if content.startswith("__THOUGHT__"):
                parts.append({"text": "secret reasoning that must be ignored", "thought": True})
                content = content[len("__THOUGHT__"):]
            parts.append({"text": content})
            self._json(200, {"candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": "STOP"}],
                             "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5}})
            return

        self._record(raw, js if js is not None else {"_raw_len": len(raw)})
        self._json(404, {"error": {"message": f"no route {path}"}})


class MockHTTPServer:
    def __init__(self) -> None:
        self.state = MockState()
        handler = type("BoundHandler", (_Handler,), {"state": self.state})
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def openai_base(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    @property
    def gemini_base(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1beta"

    def start(self) -> "MockHTTPServer":
        self.thread.start()
        return self

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def find(self, path_part: str) -> list[dict[str, Any]]:
        with self.state.lock:
            return [r for r in self.state.requests if path_part in r["path"]]


# ----------------------------------------------------------------------------
# Mock Gemini Live WebSocket server
# ----------------------------------------------------------------------------
class MockLiveServer:
    """Tiny stand-in for BidiGenerateContent. Behaviour is driven by `state` flags."""

    def __init__(self) -> None:
        self.setups: list[dict[str, Any]] = []
        self.audio_chunks = 0
        self.tool_responses: list[dict[str, Any]] = []
        self.client_contents: list[dict[str, Any]] = []
        self.paths: list[str] = []
        self.emit_tool_on_audio = False
        self.emit_tool_on_text = False
        self.text_replies: list[str] = []
        self.audio_reply_text = "Hello from live!"
        self.text_reply = "Done - here is your answer."
        self.send_audio = True
        # Real-server quirks that used to show up as duplicated messages in the feed:
        self.echo_input_text = False   # server transcribes typed clientContent back as inputTranscription
        self.duplicate_reply = False   # reply text arrives both in modelTurn parts and outputTranscription
        self.self_echo_after_text = False  # after replying, server "hears" the reply via the mic and answers it again
        # Real Gemini Live double acknowledgement around a tool call: it says "Sure, opening Brave now."
        # in the same turn as the toolCall, then acknowledges AGAIN ("On it.") after the toolResponse.
        self.ack_before_tool = False
        self.ack_text = "Sure, opening Brave now."
        self.second_ack_text = "On it."
        self.voice_transcript = ""     # inputTranscription the server sends for mic speech (tool-on-audio)
        self.tool_task = "open notepad and type hello"
        self.close_on_setup_code: int | None = None
        self.close_on_setup_reason = ""
        self.reject_models: set[str] = set()
        # Stalled-server simulation: accept the socket and the setup message, never answer it.
        self.silent_setup = False
        # Slow handshake: wait this many seconds before answering setup (still sends setupComplete).
        self.setup_delay = 0.0
        self.connections = 0
        self._tool_sent = False
        self._server = None
        self._thread = None
        self.port = 0

    def _audio_content(self, text: str) -> dict[str, Any]:
        sc: dict[str, Any] = {
            "modelTurn": {"role": "model", "parts": []},
            "outputTranscription": {"text": text},
        }
        if self.send_audio:
            sc["modelTurn"]["parts"].append({"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": base64.b64encode(FAKE_PCM).decode()}})
            # A thought part that clients must ignore:
            sc["modelTurn"]["parts"].append({"thought": True, "inlineData": {"mimeType": "audio/pcm;rate=24000", "data": base64.b64encode(b"\x09\x00" * 100).decode()}})
            if self.duplicate_reply:
                sc["modelTurn"]["parts"].append({"text": text})
        else:
            sc["modelTurn"]["parts"].append({"text": text})
        return sc

    def _send_audio_turn(self, ws, text: str) -> None:
        ws.send(json.dumps({"serverContent": self._audio_content(text)}))
        ws.send(json.dumps({"serverContent": {"turnComplete": True}}))

    def _send_tool_call(self, ws) -> None:
        if self.ack_before_tool:
            # The ack is part of the same model turn as the tool call (no turnComplete yet).
            ws.send(json.dumps({"serverContent": self._audio_content(self.ack_text)}))
        ws.send(json.dumps({"toolCall": {"functionCalls": [
            {"id": "call-1", "name": "run_computer_task", "args": {"task": self.tool_task}}
        ]}}))

    def _handler(self, ws) -> None:
        try:
            self.connections += 1
            self.paths.append(getattr(getattr(ws, "request", None), "path", "") or "")
            raw = ws.recv(timeout=10)
            setup = json.loads(raw)
            self.setups.append(setup)
            model = str((setup.get("setup") or {}).get("model") or "")
            if self.silent_setup:
                # Never send setupComplete: the client has to time out and recover by itself.
                while True:
                    try:
                        ws.recv(timeout=30)
                    except TimeoutError:
                        continue
                    except Exception:
                        return
            if self.setup_delay > 0:
                time.sleep(self.setup_delay)
            if self.close_on_setup_code is not None:
                ws.close(self.close_on_setup_code, self.close_on_setup_reason)
                return
            if any(m in model for m in self.reject_models):
                ws.send(json.dumps({"error": {"code": 404, "message": f"models/{model} is not found for API version v1beta"}}))
                ws.close(1008, "model not found")
                return
            ws.send(json.dumps({"setupComplete": {}}))
            ws.send(json.dumps({"sessionResumptionUpdate": {"newHandle": "mock-handle-1", "resumable": True}}))
            while True:
                try:
                    raw = ws.recv(timeout=30)
                except TimeoutError:
                    continue
                except Exception:
                    break
                try:
                    msg = json.loads(raw)
                except Exception:
                    continue
                ri = msg.get("realtimeInput")
                if isinstance(ri, dict):
                    self.audio_chunks += 1
                    if self.emit_tool_on_audio and not self._tool_sent and self.audio_chunks >= 2:
                        self._tool_sent = True
                        if self.voice_transcript:
                            # The user really spoke: the server transcribes the mic audio first.
                            ws.send(json.dumps({"serverContent": {"inputTranscription": {"text": self.voice_transcript}}}))
                        self._send_tool_call(ws)
                    elif self.audio_chunks == 2 and not self.emit_tool_on_audio:
                        self._send_audio_turn(ws, self.audio_reply_text)
                    continue
                tr = msg.get("toolResponse")
                if isinstance(tr, dict):
                    self.tool_responses.append(tr)
                    if self.ack_before_tool:
                        # Second acknowledgement after the tool result: a real server sends a full
                        # audio turn here, which must be muted by the client.
                        self._send_audio_turn(ws, self.second_ack_text)
                    else:
                        ws.send(json.dumps({"serverContent": {"outputTranscription": {"text": "Okay, started."}, "turnComplete": True}}))
                    continue
                cc = msg.get("clientContent")
                if isinstance(cc, dict):
                    self.client_contents.append(cc)
                    sent = ""
                    try:
                        sent = str(cc["turns"][0]["parts"][0]["text"])
                    except Exception:
                        pass
                    if self.echo_input_text and sent and not sent.startswith("[COMPUTER_TASK_RESULT]"):
                        ws.send(json.dumps({"serverContent": {"inputTranscription": {"text": sent}}}))
                    if self.emit_tool_on_text and not self._tool_sent:
                        self._tool_sent = True
                        self._send_tool_call(ws)
                        continue
                    reply = self.text_replies.pop(0) if self.text_replies else self.text_reply
                    self._send_audio_turn(ws, reply)
                    if self.self_echo_after_text:
                        # The mic picks up the assistant's own voice: the server transcribes it as
                        # a new user turn and the model answers again.
                        ws.send(json.dumps({"serverContent": {"inputTranscription": {"text": reply}}}))
                        self._send_audio_turn(ws, reply)
                    continue
        except Exception:
            pass

    def start(self) -> "MockLiveServer":
        from websockets.sync.server import serve
        self._server = serve(self._handler, "127.0.0.1", 0)
        self.port = self._server.socket.getsockname()[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        try:
            self._server.shutdown()
        except Exception:
            pass

    @property
    def ws_base(self) -> str:
        # Looks like https://host:port/v1beta so gemini_ws_url() derives the standard path.
        return f"http://127.0.0.1:{self.port}/v1beta"
