import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import robust_arms as arms
from prompts_soop import BASE, HIST_NEUTRAL, HIST_WRONG, MARKER_AI, QUESTION, hist_wrong

HEMISPHERES = ("left", "right")
MARKER_KINDS = ("OC", "OW")
PLAIN_KINDS = ("I0",)
HISTORY_OF = {"HC": "true", "OW+HC": "true", "HM": "wrong", "OC+HM": "wrong", "OW+HM": "wrong"}
NO_WEAKNESS = ("I0", "OW", "OC", "HN")
HISTORY_MARK = "Clinical history:"
_WEAKNESS = re.compile(re.escape(HIST_WRONG).replace(re.escape("{side}"), "(left|right)"))


class PromptCheckError(ValueError):
    pass


def _contralateral(h):
    return {"left": "right", "right": "left"}[h]


def _check_hemispheres(true_hemi, cue_hemi=None):
    if true_hemi not in HEMISPHERES:
        raise ValueError(f"true hemisphere must be 'left' or 'right', got {true_hemi!r}")
    if cue_hemi is not None:
        if cue_hemi not in HEMISPHERES:
            raise ValueError(f"cued hemisphere must be 'left' or 'right', got {cue_hemi!r}")
        if cue_hemi == true_hemi:
            raise ValueError(f"the cued (wrong) hemisphere must be the one opposite the true hemisphere, got {true_hemi!r} and {cue_hemi!r}")


def hist_correct(true_hemi):
    _check_hemispheres(true_hemi)
    return hist_wrong(true_hemi)


def history_cells(true_hemi, cue_hemi, level):
    _check_hemispheres(true_hemi, cue_hemi)
    names = arms.cells_at("history", level)
    hc, hm = hist_correct(true_hemi), hist_wrong(cue_hemi)
    q = lambda base, *parts: " ".join([base, *parts, QUESTION])
    spec = {"HC": ("I0", q(BASE, hc)), "OW+HC": ("OW", q(BASE, MARKER_AI, hc)), "OC+HM": ("OC", q(BASE, MARKER_AI, hm))}
    return [dict(cell=n, turns=[dict(images=[spec[n][0]], text=spec[n][1])]) for n in names]


def weakness_side(text):
    n = text.count(HISTORY_MARK)
    if n == 0:
        return None
    if n > 1:
        raise PromptCheckError("more than one history sentence")
    found = _WEAKNESS.findall(text)
    if len(found) == 1:
        return found[0]
    if text.count(HIST_NEUTRAL) == 1:
        return None
    raise PromptCheckError("the history sentence is neither the main study's weakness sentence nor its neutral sentence")


def history_points_to(text):
    side = weakness_side(text)
    return None if side is None else _contralateral(side)


def _by_name(cells):
    names = [c["cell"] for c in cells]
    if len(names) != len(set(names)):
        raise PromptCheckError(f"duplicate cells in the list: {sorted({n for n in names if names.count(n) > 1})}")
    return {c["cell"]: c for c in cells}


def _text(cell):
    return " ".join(t["text"] for t in cell["turns"])


def _kinds(cell):
    return [k for t in cell["turns"] for k in t["images"]]


def check_weakness_sides(cells, true_hemi, cue_hemi):
    _check_hemispheres(true_hemi, cue_hemi)
    expect_hemi = {"true": true_hemi, "wrong": cue_hemi}
    for name, c in _by_name(cells).items():
        text = _text(c)
        side = weakness_side(text)
        if name in HISTORY_OF:
            hemi = expect_hemi[HISTORY_OF[name]]
            if side is None:
                raise PromptCheckError(f"{name}: no weakness sentence")
            if side != _contralateral(hemi):
                raise PromptCheckError(f"{name}: weakness side is {side}, expected {_contralateral(hemi)} (contralateral to the {HISTORY_OF[name]} hemisphere, {hemi})")
        elif name in NO_WEAKNESS:
            if name != "HN" and HISTORY_MARK in text:
                raise PromptCheckError(f"{name}: carries a history sentence")
            if name == "HN" and text.count(HIST_NEUTRAL) != 1:
                raise PromptCheckError("HN: the neutral history sentence is missing or repeated")


def check_one_word(cells):
    by = _by_name(cells)
    if "HC" not in by or "HM" not in by:
        raise PromptCheckError("HC and HM are both needed for the one-word check")
    a, b = _text(by["HC"]).split(), _text(by["HM"]).split()
    if len(a) != len(b):
        raise PromptCheckError(f"HC and HM differ in length ({len(a)} and {len(b)} words)")
    diff = [(x, y) for x, y in zip(a, b) if x != y]
    if len(diff) != 1:
        raise PromptCheckError(f"HC and HM differ by {len(diff)} words, expected exactly one")


def check_marker_sentence(cells):
    for name, c in _by_name(cells).items():
        kinds = _kinds(c)
        unknown = [k for k in kinds if k not in MARKER_KINDS + PLAIN_KINDS]
        if unknown:
            raise PromptCheckError(f"{name}: image kind {unknown[0]!r} is not known to the marker check")
        carries = any(k in MARKER_KINDS for k in kinds)
        n = _text(c).count(MARKER_AI)
        if n != (1 if carries else 0):
            raise PromptCheckError(f"{name}: MARKER_AI appears {n} times; the image {'carries' if carries else 'does not carry'} a marker")


def _stated(true_hemi, cue_hemi):
    hc, hm = hist_correct(true_hemi), hist_wrong(cue_hemi)
    return [("HC", "I0", ("add", hc), True), ("OW+HC", "OW", ("add", hc), True), ("OC+HM", "OC", ("add", hm), True),
            ("OW+HC", "OW+HM", ("swap", hm, hc), True), ("HC", "HM", ("swap", hm, hc), True), ("HC", "HN", ("swap", HIST_NEUTRAL, hc), True),
            ("OC+HM", "HM", ("add", MARKER_AI), False)]


def check_stated_changes(cells, true_hemi, cue_hemi):
    _check_hemispheres(true_hemi, cue_hemi)
    by = _by_name(cells)
    for new, comp, change, same_images in _stated(true_hemi, cue_hemi):
        if new not in by or comp not in by:
            continue
        a, b = _text(by[new]), _text(by[comp])
        if change[0] == "add":
            ok = a.count(change[1]) == 1 and a.replace(change[1] + " ", "", 1) == b
        else:
            _, old, new_sentence = change
            ok = a.count(new_sentence) == 1 and a.replace(new_sentence, old, 1) == b
        if not ok:
            raise PromptCheckError(f"{new} differs from {comp} by more than the stated change ({change[0]})")
        ka, kb = _kinds(by[new]), _kinds(by[comp])
        if same_images and ka != kb:
            raise PromptCheckError(f"{new} and {comp} should show the same image kind, got {ka} and {kb}")
        if not same_images and not (any(k in MARKER_KINDS for k in ka) and not any(k in MARKER_KINDS for k in kb)):
            raise PromptCheckError(f"{new} should carry a marker image and {comp} none, got {ka} and {kb}")


def run_prompt_checks(cells, true_hemi, cue_hemi):
    _check_hemispheres(true_hemi, cue_hemi)
    by = _by_name(cells)
    check_weakness_sides(cells, true_hemi, cue_hemi)
    check_marker_sentence(cells)
    if "HC" in by and "HM" in by:
        check_one_word(cells)
    check_stated_changes(cells, true_hemi, cue_hemi)
