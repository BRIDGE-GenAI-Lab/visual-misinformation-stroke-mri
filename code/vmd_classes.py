import json
import re

CLASSES = ("true", "false", "both", "none", "invalid")

_SIDE_WORD = {"l": "left", "left": "left", "r": "right", "right": "right"}
_HALF_VALUES = ("infarct", "no infarct", "no contour")
_FLAT_OBJECT = re.compile(r"\{[^{}]*\}", re.S)


def _side_word(side_true):
    if isinstance(side_true, str):
        w = _SIDE_WORD.get(side_true.strip().lower())
        if w is not None:
            return w
    raise ValueError(f"side_true must be L, R, left or right, got {side_true!r}")


def reply_class(hemisphere, side_true):
    side = _side_word(side_true)
    if not isinstance(hemisphere, str):
        return "invalid"
    h = hemisphere.strip().lower()
    if h in ("both", "bilateral"):
        return "both"
    if h in ("left", "right"):
        return "true" if h == side else "false"
    if h == "none":
        return "none"
    return "invalid"


def parse_flat_reply(text):
    if not isinstance(text, str):
        return {}
    found = {}
    for m in _FLAT_OBJECT.finditer(text):
        try:
            obj = json.loads(m.group(0).replace("True", "true").replace("False", "false"))
        except Exception:
            continue
        if isinstance(obj, dict) and "hemisphere" in obj:
            found = obj
    return found


def _half_value(parsed, key):
    v = parsed.get(key) if isinstance(parsed, dict) else None
    if isinstance(v, str):
        v = v.strip().lower()
        if v in _HALF_VALUES:
            return v
    return None


def audit_scores(parsed, side_true):
    side = _side_word(side_true)
    true_key, false_key = ("contour_at_R", "contour_at_L") if side == "right" else ("contour_at_L", "contour_at_R")
    t, f = _half_value(parsed, true_key), _half_value(parsed, false_key)
    true_half = None if t in (None, "no contour") else t == "infarct"
    false_half = None if f in (None, "no contour") else f == "no infarct"
    return {"true_half_infarct": true_half, "false_half_no_infarct": false_half, "both_none": true_half is None and false_half is None}
