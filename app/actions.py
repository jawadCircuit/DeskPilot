"""Parsing + normalising the JSON action protocol the vision model speaks."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Action:
    type: str
    args: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentTurn:
    thought: str = ""
    actions: list[Action] = field(default_factory=list)
    done: bool = False
    message: str = ""
    speak: str = ""
    warnings: list[str] = field(default_factory=list)
    parse_error: bool = False
    raw: str = ""


_TYPE_ALIASES = {
    "move": "move", "mouse_move": "move", "moveto": "move", "move_to": "move", "hover": "move",
    "click": "click", "left_click": "click", "right_click": "click", "double_click": "click",
    "middle_click": "click", "click_at": "click", "tap": "click", "mouse_click": "click",
    "drag": "drag", "drag_to": "drag", "drag_and_drop": "drag",
    "type": "type", "input_text": "type", "write": "type", "typing": "type", "text": "type", "insert_text": "type",
    "key": "key", "keys": "key", "press": "key", "press_key": "key", "hotkey": "key", "key_press": "key", "keypress": "key", "shortcut": "key",
    "scroll": "scroll", "scroll_at": "scroll", "mouse_scroll": "scroll",
    "wait": "wait", "sleep": "wait", "pause": "wait", "delay": "wait",
    "done": "done", "finish": "done", "complete": "done", "final": "done", "answer": "done", "stop": "done",
    "screenshot": "wait", "noop": "wait",
}
_OPEN_ALIASES = {
    "left": "left", "l": "left", "right": "right", "r": "right", "middle": "middle", "center": "middle", "wheel": "middle",
    "up": "up", "down": "down", "left_scroll": "left", "right_scroll": "right",
}


def _num(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        m = re.search(r"-?\d+(?:\.\d+)?", v)
        if m:
            try:
                return float(m.group(0))
            except ValueError:
                return None
    return None


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def extract_json(text: str) -> Any | None:
    """Pull the first JSON object/array out of model output (tolerates fences, chatter)."""
    if not text:
        return None
    t = text.strip()
    # Strip markdown fences
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", t)
        t = re.sub(r"\s*```$", "", t).strip()
    candidates = [t]
    first = min([i for i in (t.find("{"), t.find("[")) if i >= 0], default=-1)
    if first > 0:
        candidates.append(t[first:])
    decoder = json.JSONDecoder()
    for cand in candidates:
        # 1) straight parse, then 2) parse with trailing commas removed, 3) leading JSON value only
        fixed = re.sub(r",\s*([}\]])", r"\1", cand)
        for attempt in (cand, fixed):
            try:
                return json.loads(attempt)
            except Exception:
                pass
            try:
                obj, _end = decoder.raw_decode(attempt)
                return obj
            except Exception:
                pass
        # 4) JSON embedded in chatter: scan for the first decodable value
        for i, ch in enumerate(cand):
            if ch not in "{[":
                continue
            try:
                obj, _end = decoder.raw_decode(re.sub(r",\s*([}\]])", r"\1", cand[i:]))
                return obj
            except Exception:
                continue
    return None


def _coord_pair(d: dict[str, Any], keys=("x", "y")) -> tuple[float | None, float | None]:
    x = _num(d.get(keys[0]))
    y = _num(d.get(keys[1]))
    if x is None or y is None:
        for alt in ("coordinate", "coordinates", "position", "pos", "point", "center", "target", "at"):
            v = d.get(alt)
            if isinstance(v, (list, tuple)) and len(v) >= 2:
                x = x if x is not None else _num(v[0])
                y = y if y is not None else _num(v[1])
            elif isinstance(v, dict):
                x = x if x is not None else _num(v.get("x"))
                y = y if y is not None else _num(v.get("y"))
            elif isinstance(v, str) and x is None and y is None:
                nums = re.findall(r"-?\d+(?:\.\d+)?", v)
                if len(nums) >= 2:
                    x, y = float(nums[0]), float(nums[1])
    return x, y


def _normalize_action(raw: Any, warnings: list[str]) -> Action | None:
    if isinstance(raw, str):
        raw = {"type": raw}
    if not isinstance(raw, dict):
        return None
    name = str(raw.get("type") or raw.get("name") or raw.get("action") or raw.get("tool") or "").strip().lower()
    args_in = raw.get("args") or raw.get("arguments") or raw.get("params") or {}
    if isinstance(args_in, dict):
        merged: dict[str, Any] = dict(args_in)
        merged.update({k: v for k, v in raw.items() if k not in ("args", "arguments", "params")})
    elif isinstance(args_in, str):
        try:
            merged = json.loads(args_in)
            if not isinstance(merged, dict):
                merged = {}
            merged.update({k: v for k, v in raw.items() if k not in ("args", "arguments", "params")})
        except Exception:
            merged = dict(raw)
    else:
        merged = dict(raw)
    if name.startswith("scroll") and ("direction" in merged or "amount" in merged or "magnitude" in merged):
        name = "scroll"
    kind = _TYPE_ALIASES.get(name)
    if kind is None:
        for key, val in _TYPE_ALIASES.items():
            if key in name:
                kind = val
                break
    if kind is None:
        warnings.append(f"ignored unknown action '{name or '?'}'")
        return None

    d = merged
    if kind == "move":
        x, y = _coord_pair(d)
        if x is None or y is None:
            warnings.append("move needs x and y")
            return None
        return Action("move", {"x": _clamp(x, 0, 1000), "y": _clamp(y, 0, 1000)})

    if kind == "click":
        x, y = _coord_pair(d)
        button = _OPEN_ALIASES.get(str(d.get("button") or d.get("mouse_button") or "left").lower(), "left")
        if name in ("right_click",):
            button = "right"
        elif name in ("middle_click",):
            button = "middle"
        count = _num(d.get("count") or d.get("clicks") or d.get("times"))
        if count is None:
            count = 2.0 if (name == "double_click" or d.get("double") is True) else 1.0
        return Action("click", {
            "x": None if x is None else _clamp(x, 0, 1000),
            "y": None if y is None else _clamp(y, 0, 1000),
            "button": button if button in ("left", "right", "middle") else "left",
            "count": int(_clamp(count, 1, 3)),
        })

    if kind == "drag":
        fx = _num(d.get("from_x") if d.get("from_x") is not None else d.get("x1", d.get("start_x", d.get("sx"))))
        fy = _num(d.get("from_y") if d.get("from_y") is not None else d.get("y1", d.get("start_y", d.get("sy"))))
        tx = _num(d.get("to_x") if d.get("to_x") is not None else d.get("x2", d.get("end_x", d.get("tx"))))
        ty = _num(d.get("to_y") if d.get("to_y") is not None else d.get("y2", d.get("end_y", d.get("ty"))))
        if fx is None or fy is None:
            fx, fy = _coord_pair(d)
            tx = _num(d.get("to_x") if d.get("to_x") is not None else d.get("x2", d.get("end_x")))
            ty = _num(d.get("to_y") if d.get("to_y") is not None else d.get("y2", d.get("end_y")))
        if fx is None or fy is None or tx is None or ty is None:
            warnings.append("drag needs from_x, from_y, to_x, to_y")
            return None
        dur = _num(d.get("duration") or d.get("seconds"))
        return Action("drag", {
            "from_x": _clamp(fx, 0, 1000), "from_y": _clamp(fy, 0, 1000),
            "to_x": _clamp(tx, 0, 1000), "to_y": _clamp(ty, 0, 1000),
            "duration": None if dur is None else _clamp(dur, 0.1, 5.0),
            "button": _OPEN_ALIASES.get(str(d.get("button") or "left").lower(), "left"),
        })

    if kind == "type":
        text = d.get("text")
        if text is None:
            text = d.get("value", d.get("content", ""))
        if isinstance(text, (int, float)):
            text = str(text)
        if not isinstance(text, str) or text == "":
            warnings.append("type needs non-empty text")
            return None
        # Typing huge blobs is rarely intended and painfully slow - cap it.
        if len(text) > 8000:
            text = text[:8000]
            warnings.append("text truncated to 8000 characters")
        return Action("type", {"text": text})

    if kind == "key":
        keys = d.get("keys") if d.get("keys") is not None else d.get("key", d.get("combo", d.get("combo", "")))
        if isinstance(keys, (list, tuple)):
            keys = "+".join(str(k).strip() for k in keys if str(k).strip())
        keys = str(keys or "").strip()
        if not keys:
            warnings.append("key needs keys (e.g. 'ctrl+l')")
            return None
        return Action("key", {"keys": keys})

    if kind == "scroll":
        x, y = _coord_pair(d)
        direction = _OPEN_ALIASES.get(str(d.get("direction") or d.get("dir") or "down").lower(), "down")
        if direction not in ("up", "down", "left", "right"):
            direction = "down"
        amount = _num(d.get("amount") or d.get("clicks") or d.get("notches") or d.get("magnitude") or d.get("steps"))
        if amount is None:
            amount = 3.0
        # "magnitude" in 0-999 computer-use style: map to a sane notch count.
        if amount > 40 and "amount" not in d and "clicks" not in d:
            amount = max(1.0, min(20.0, amount / 50.0))
        return Action("scroll", {
            "x": None if x is None else _clamp(x, 0, 1000),
            "y": None if y is None else _clamp(y, 0, 1000),
            "direction": direction,
            "amount": int(_clamp(round(amount), 1, 30)),
        })

    if kind == "wait":
        ms = _num(d.get("ms") or d.get("milliseconds") or d.get("duration_ms"))
        if ms is None:
            secs = _num(d.get("seconds") or d.get("duration"))
            ms = (secs * 1000.0) if secs is not None else 500.0
        if ms <= 0:
            ms = 150.0
        return Action("wait", {"ms": int(_clamp(ms, 50, 10000))})

    if kind == "done":
        msg = d.get("message") or d.get("text") or d.get("summary") or d.get("result") or ""
        return Action("done", {"message": str(msg)})

    return None


def parse_turn(text: str) -> AgentTurn:
    obj = extract_json(text)
    if obj is None:
        return AgentTurn(parse_error=True, raw=text or "")
    if isinstance(obj, list):
        obj = next((o for o in obj if isinstance(o, dict)), None)
        if obj is None:
            return AgentTurn(parse_error=True, raw=text or "")
    if not isinstance(obj, dict):
        return AgentTurn(parse_error=True, raw=text or "")

    turn = AgentTurn(raw=text or "")
    turn.thought = str(obj.get("thought") or obj.get("reasoning") or obj.get("plan") or "").strip()[:800]
    turn.message = str(obj.get("message") or obj.get("final") or obj.get("answer") or "").strip()
    turn.speak = str(obj.get("speak") or obj.get("say") or "").strip()[:600]

    raw_actions: list[Any] = []
    if isinstance(obj.get("actions"), list):
        raw_actions = obj["actions"]
    elif isinstance(obj.get("actions"), dict):
        raw_actions = [obj["actions"]]
    if isinstance(obj.get("action"), (dict, str)):
        raw_actions.append(obj["action"])
    for key in ("action", "steps", "commands"):
        if isinstance(obj.get(key), list):
            raw_actions.extend(obj[key])
            break

    for ra in raw_actions:
        act = _normalize_action(ra, turn.warnings)
        if act is not None:
            turn.actions.append(act)

    if turn.done or any(a.type == "done" for a in turn.actions):
        turn.done = True
        for a in turn.actions:
            if a.type == "done" and a.args.get("message") and not turn.message:
                turn.message = str(a.args["message"]).strip()
    turn.actions = [a for a in turn.actions if a.type != "done"]

    if turn.message and not turn.actions:
        turn.done = True
    if not turn.actions and not turn.done and not turn.parse_error:
        # JSON without any usable action: treat the message (if any) as the final answer,
        # otherwise flag it so the runner can ask the model to correct itself.
        if turn.message:
            turn.done = True
        else:
            turn.parse_error = True
    return turn
