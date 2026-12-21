"""The computer-use agent loop: screenshot -> vision model -> actions -> repeat."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

from .actuator import Actuator, ActuatorError, StopRequested
from .actions import Action, parse_turn
from .llm import LLMClient, LLMError, Turn
from .vision import Capture, capture_screen, norm_to_screen

Emit = Callable[[str, dict[str, Any]], None]

SYSTEM_PROMPT = """You are DeskPilot, an AI agent that operates a Windows desktop for the user. You see a screenshot of the whole desktop and control the mouse and keyboard.

COORDINATES: always use a 0-1000 grid relative to the screenshot. x=0 is the left edge, x=1000 the right edge, y=0 is the top edge, y=1000 the bottom edge. NEVER output pixel coordinates. Examples: the centre of the screen is x=500, y=500; a button a quarter from the left near the top is x=250, y=90. The white crosshair in the screenshot marks the current mouse position.

Reply with ONE JSON object and nothing else:
{"thought": "short sentence: what you see and what you will do", "actions": [...], "done": false, "message": "", "speak": ""}

Actions you can use:
- {"type":"move","x":400,"y":300}  glide the mouse to a point
- {"type":"click","x":400,"y":300,"button":"left","count":1}  move then click (button: left, right or middle; count 2 = double-click; omit x,y to click where the cursor already is)
- {"type":"drag","from_x":300,"from_y":300,"to_x":600,"to_y":500}  press, drag and release
- {"type":"type","text":"hello"}  type text into the focused field (newlines with \\n are supported)
- {"type":"key","keys":"ctrl+l"}  press a key or shortcut: "enter", "esc", "tab", "ctrl+c", "alt+tab", "win+r", "f5", "up" ...
- {"type":"scroll","x":500,"y":500,"direction":"down","amount":4}  scroll the wheel at a point (direction: up/down/left/right, amount 1-30)
- {"type":"wait","ms":800}  wait for the interface to catch up
- {"type":"done","message":"short summary for the user"}  the task is finished or cannot be done

HOW TO WORK:
- Fast: when the next steps are predictable, put 1-5 actions in "actions" in order (for example click a search box, type text, press enter, wait). Everything in one reply runs before you see the next screenshot. When an action launches or opens something (enter on a search, opening an app or a URL), add a short {"type":"wait","ms":700} at the end of the SAME reply so the screen can settle. Never send a reply whose only action is a wait or a move - always do the next useful step in the same reply.
- Careful: when you are unsure what is on screen or what a click will do, send a single action, then look at the new screenshot you receive afterwards.
- The screenshot always shows the desktop BEFORE your actions in this reply. You receive a fresh screenshot after every reply.
- If an action failed or nothing changed, do not repeat it - try another way (keyboard shortcut, scrolling, Start menu search, another element).
- To open an app: press the Windows key ("win"), type the app name, press "enter". To open a website: "win+r", type the URL, press "enter".
- If a dialog or popup blocks you, handle it first (press "esc" or "enter", or click its button).
- Never do destructive, irreversible or costly things (deleting files, purchases, sending messages to real people, changing system settings) unless the user explicitly asked for it.
- When the task is complete, or truly impossible, reply with done=true and a concise "message" for the user. Put a short natural spoken line in "speak" (one sentence), or leave it empty.
- Keep "thought" under 25 words. Output only the JSON object - no markdown, no commentary."""


@dataclass
class AgentResult:
    ok: bool = False
    message: str = ""
    stopped: bool = False
    takeover: bool = False
    steps: int = 0
    error: str = ""


def _fmt_keys(keys: str) -> str:
    parts = [p.strip() for p in str(keys).replace(" ", "").split("+") if p]
    pretty = []
    for p in parts:
        low = p.lower()
        if low in ("ctrl", "control"):
            pretty.append("Ctrl")
        elif low == "shift":
            pretty.append("Shift")
        elif low in ("alt", "menu"):
            pretty.append("Alt")
        elif low in ("win", "cmd", "meta"):
            pretty.append("Win")
        elif low in ("enter", "return"):
            pretty.append("Enter")
        elif low in ("esc", "escape"):
            pretty.append("Esc")
        else:
            pretty.append(p.upper() if len(p) == 1 else p.capitalize())
    return "+".join(pretty)


def describe_action(a: Action) -> str:
    d = a.args
    if a.type == "move":
        return f"Move to ({d['x']:.0f}, {d['y']:.0f})"
    if a.type == "click":
        who = {"left": "Click", "right": "Right-click", "middle": "Middle-click"}.get(d.get("button", "left"), "Click")
        if d.get("count", 1) == 2:
            who = "Double-click"
        elif d.get("count", 1) == 3:
            who = "Triple-click"
        where = f" at ({d['x']:.0f}, {d['y']:.0f})" if d.get("x") is not None and d.get("y") is not None else ""
        return f"{who}{where}"
    if a.type == "drag":
        return f"Drag ({d['from_x']:.0f}, {d['from_y']:.0f}) → ({d['to_x']:.0f}, {d['to_y']:.0f})"
    if a.type == "type":
        t = d["text"].replace("\n", "↵")
        return f'Type "{t[:70]}{"…" if len(t) > 70 else ""}"'
    if a.type == "key":
        return f"Press {_fmt_keys(d['keys'])}"
    if a.type == "scroll":
        return f"Scroll {d['direction']} ×{d['amount']}"
    if a.type == "wait":
        return f"Wait {d['ms'] / 1000:.1f}s"
    return a.type


class AgentRunner:
    """Runs one task to completion. Call from a worker thread."""

    def __init__(self, client: LLMClient, actuator: Actuator, emit: Emit, settings: dict[str, Any]):
        self.client = client
        self.actuator = actuator
        self.emit = emit
        self.settings = settings
        self._locked = threading.Lock()

    # -- helpers -------------------------------------------------------------
    def _emit(self, event: str, **data: Any) -> None:
        try:
            self.emit(event, data)
        except Exception:
            pass

    def _sleep_interruptible(self, seconds: float) -> None:
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            if self.actuator.stop_event.is_set():
                raise StopRequested()
            time.sleep(min(0.03, max(0.0, end - time.perf_counter())))

    def _execute(self, a: Action, rect: tuple[int, int, int, int]) -> str:
        """Execute one action. Returns a short note for the model's progress log."""
        act = self.actuator
        d = a.args
        if a.type == "move":
            x, y = norm_to_screen(d["x"], d["y"], rect)
            act.smooth_move(x, y)
            return f"moved to ({d['x']:.0f},{d['y']:.0f})"
        if a.type == "click":
            if d.get("x") is not None and d.get("y") is not None:
                x, y = norm_to_screen(d["x"], d["y"], rect)
                act.click(x, y, button=d.get("button", "left"), count=d.get("count", 1))
            else:
                act.click(None, None, button=d.get("button", "left"), count=d.get("count", 1))
            self._sleep_interruptible(0.02)
            return f"clicked {d.get('button', 'left')} x{d.get('count', 1)} at ({d.get('x')},{d.get('y')})"
        if a.type == "drag":
            fx, fy = norm_to_screen(d["from_x"], d["from_y"], rect)
            tx, ty = norm_to_screen(d["to_x"], d["to_y"], rect)
            act.drag(fx, fy, tx, ty, duration=d.get("duration"), button=d.get("button", "left"))
            self._sleep_interruptible(0.02)
            return f"dragged ({d['from_x']:.0f},{d['from_y']:.0f}) to ({d['to_x']:.0f},{d['to_y']:.0f})"
        if a.type == "type":
            act.type_text(d["text"])
            self._sleep_interruptible(0.015)
            return f"typed {len(d['text'])} chars"
        if a.type == "key":
            act.press_keys(d["keys"])
            self._sleep_interruptible(0.02)
            return f"pressed {d['keys']}"
        if a.type == "scroll":
            if d.get("x") is not None and d.get("y") is not None:
                x, y = norm_to_screen(d["x"], d["y"], rect)
                act.smooth_move(x, y)
            act.scroll(d.get("amount", 3), d.get("direction", "down"))
            self._sleep_interruptible(0.02)
            return f"scrolled {d.get('direction', 'down')} x{d.get('amount', 3)}"
        if a.type == "wait":
            self._sleep_interruptible(d.get("ms", 500) / 1000.0)
            return f"waited {d.get('ms', 500)}ms"
        return "noop"

    # -- main loop -----------------------------------------------------------
    def _complete_interruptible(self, act: Actuator, turns: list[Turn], **kwargs: Any) -> str:
        """Ask the model on a helper thread so Stop / Ctrl+Alt+Q take effect immediately."""
        box: dict[str, Any] = {}

        def _call() -> None:
            try:
                box["raw"] = self.client.complete(turns, **kwargs)
            except BaseException as exc:  # noqa: BLE001 - re-raised on the agent thread
                box["err"] = exc

        helper = threading.Thread(target=_call, name="agent-llm", daemon=True)
        helper.start()
        while helper.is_alive():
            if act.stop_event.is_set():
                # Abandon the in-flight request; the daemon helper thread finishes on its own.
                raise StopRequested()
            helper.join(0.05)
        if "err" in box:
            raise box["err"]
        return str(box.get("raw") or "")

    def run(self, task: str) -> AgentResult:
        task = (task or "").strip()
        if not task:
            return AgentResult(ok=False, error="No task given.")
        if not self._locked.acquire(blocking=False):
            return AgentResult(ok=False, error="An agent run is already in progress.")
        result = AgentResult()
        act = self.actuator
        s = self.settings
        max_steps = max(1, min(80, int(s.get("max_steps", 25) or 25)))
        max_width = int(s.get("screenshot_max_width", 1400) or 1400)
        show_thoughts = bool(s.get("show_thoughts", True))
        speak_enabled = bool(s.get("speak", False))

        history: list[str] = []
        cap: Capture | None = None
        try:
            act.pause_on_mouse = bool(s.get("pause_on_mouse", True))
            act.mouse_speed = float(s.get("mouse_speed", 0.2))
            act.type_speed = float(s.get("type_speed", 0.25))
            act.begin_session()
            self._emit("status", state="thinking", text="Looking at your screen…")
            try:
                cap = capture_screen(max_width=max_width)
            except Exception as exc:
                result.error = f"Couldn't capture the screen: {exc}"
                self._emit("error", message=result.error)
                return result
            self._emit("screenshot", jpeg=cap.jpeg)

            step = 0
            while step < max_steps:
                if act.stop_event.is_set():
                    raise StopRequested()
                step += 1
                result.steps = step
                self._emit("step", step=step, max_steps=max_steps)
                self._emit("status", state="thinking", text=f"Thinking about step {step}…")

                progress = "\n".join(history[-28:]) if history else "(nothing yet - this is the first step)"
                user_text = (
                    f"TASK FROM THE USER:\n{task}\n\n"
                    f"PROGRESS SO FAR:\n{progress}\n\n"
                    f"This screenshot is the current state of the desktop. Reply with the next JSON step only."
                )
                raw = self._complete_interruptible(
                    act,
                    [Turn(role="user", text=user_text, images=[cap.jpeg])],
                    system=SYSTEM_PROMPT,
                    json_mode=True,
                    max_output_tokens=1200,
                    timeout=(15, 130),
                )
                if act.stop_event.is_set():
                    raise StopRequested()
                fb = getattr(self.client, "last_fallback", None)
                if fb:
                    # The chosen model was rate-limited / gone and the client moved to another one.
                    self.client.last_fallback = None
                    old_m, new_m, reason = fb
                    self._emit(
                        "warning",
                        message=f"{old_m}: {reason} — switched to {new_m}.",
                        model_from=old_m,
                        model_to=new_m,
                    )

                turn = parse_turn(raw)
                if turn.parse_error:
                    history.append(
                        f"Step {step}: your previous reply was not valid JSON. Reply with exactly one JSON object "
                        f'like {{"thought":"...","actions":[{{"type":"wait","ms":200}}],"done":false,"message":"","speak":""}}.'
                    )
                    self._emit("warning", message="The model sent an invalid step - asking it to correct itself.")
                    continue

                if turn.thought and show_thoughts:
                    self._emit("thought", text=turn.thought)
                if turn.done:
                    msg = turn.message or turn.thought or "Done."
                    result.ok = True
                    result.message = msg
                    self._emit("assistant", text=msg, final=True)
                    if speak_enabled and (turn.speak or msg):
                        self._emit("speak", text=turn.speak or msg)
                    return result

                self._emit("status", state="acting", text=f"Step {step}: {describe_action(turn.actions[0])}")
                notes: list[str] = []
                for idx, a in enumerate(turn.actions):
                    label = describe_action(a)
                    self._emit("action", step=step, index=idx, kind=a.type, label=label, args=a.args)
                    armed = a.type != "wait"
                    try:
                        if armed:
                            try:
                                act.arm_takeover()
                            except Exception:  # noqa: BLE001 - takeover watch is best-effort
                                armed = False
                        note = self._execute(a, cap.rect)
                        notes.append(note)
                        self._emit("action_done", step=step, index=idx, kind=a.type, ok=True)
                    except StopRequested:
                        # Mark the in-flight action so the UI doesn't leave it looking "pending".
                        self._emit("action_done", step=step, index=idx, kind=a.type, ok=False, error="Stopped")
                        raise
                    except ActuatorError as exc:
                        notes.append(f"FAILED ({exc})")
                        self._emit("action_done", step=step, index=idx, kind=a.type, ok=False, error=str(exc))
                    except Exception as exc:  # noqa: BLE001 - keep the loop alive on odd UI errors
                        notes.append(f"ERROR ({exc})")
                        self._emit("action_done", step=step, index=idx, kind=a.type, ok=False, error=str(exc))
                    finally:
                        if armed:
                            try:
                                act.disarm_takeover()
                            except Exception:  # noqa: BLE001
                                pass
                for w in turn.warnings:
                    notes.append(f"note: {w}")
                entry = f"Step {step}: "
                if turn.thought:
                    entry += f"[{turn.thought[:160]}] "
                entry += "; ".join(notes) if notes else "no actions executed"
                history.append(entry[:600])

                # Let the UI settle a moment, then grab the next screenshot.
                self._emit("status", state="thinking", text="Checking the result…")
                try:
                    cap = capture_screen(max_width=max_width)
                except Exception as exc:
                    result.error = f"Couldn't capture the screen: {exc}"
                    self._emit("error", message=result.error)
                    return result
                self._emit("screenshot", jpeg=cap.jpeg)

            result.ok = False
            result.error = f"Reached the step limit ({max_steps}). The task may be unfinished."
            result.message = result.error
            self._emit("assistant", text=f"I stopped after {max_steps} steps without finishing. Tell me to continue, or raise the step limit in Settings.", final=True, limit=True)
            return result

        except StopRequested:
            result.stopped = True
            result.takeover = act.takeover_event.is_set()
            if result.takeover:
                result.message = "You moved the mouse, so I paused and handed control back to you."
            else:
                result.message = "Stopped. Control is yours."
            self._emit("assistant", text=result.message, final=True, stopped=True)
            return result
        except LLMError as exc:
            result.error = exc.message
            self._emit("error", message=exc.message)
            return result
        except Exception as exc:  # noqa: BLE001
            result.error = f"Unexpected error: {exc}"
            self._emit("error", message=result.error)
            return result
        finally:
            try:
                act.end_session()
            except Exception:
                pass
            self._emit("status", state="idle", text="Ready")
            self._locked.release()
