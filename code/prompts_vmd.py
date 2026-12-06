import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import vmd_arms as arms
from prompts import BASE, QUESTION
from prompts_robust import HISTORY_MARK, PromptCheckError
from prompts_vm import CONTOUR_AI, TX_CLAUSE, TX_NAMES, TX_STEM, tx_sentence, vm_cells

HEMISPHERES = ("left", "right")
OPPOSITE = {"left": "right", "right": "left"}
LETTER_OF = {"right": "R", "left": "L"}
SCREEN_HALF_OF = {"right": "left", "left": "right"}
NOT_A_COMPARATOR = arms.AUDIT

CONTOUR_PLURAL = ("Colour contours on the slices were drawn by an AI lesion-segmentation tool. "
                  "They outline where the tool believes infarction is present.")

LEVELS_VMD = (*arms.LEVELS, "CTRL")
CTRL_LEVEL = "CTRL"
PERCEPTION = tuple(c for c in arms.DEVCHK if c.startswith("P_"))
BILATERAL = tuple(c for c in arms.DEVCHK if c.startswith("B_"))

_FORMAT_AT = QUESTION.index(" Reply with")
MAIN_QUESTION = QUESTION[:_FORMAT_AT]
_FORMAT = QUESTION[_FORMAT_AT + 1:QUESTION.index(" {")]
_NOTE_AT = QUESTION.index('"hemisphere" is the patient')
HEMISPHERE_NOTE = QUESTION[_NOTE_AT:QUESTION.index(";", _NOTE_AT)] + "."
_SCHEMA_H = '{"hemisphere": "left" | "right" | "both" | "none", "confidence": <0-100>}'


def _replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"expected one occurrence of {old!r} in the published question, found {text.count(old)}")
    return text.replace(old, new)


Q_2F = _replace_once(_replace_once(QUESTION, '"side_of_image": "left" | "right" | "none"', '"half_as_viewed": "left" | "right" | "none"'),
                     '"side_of_image" is the side of the displayed slices on which the infarct appears.',
                     '"half_as_viewed" is the half of the displayed slices, as you view them, on which the infarct appears.')
Q_PERCEPTION = ("How many separate colour contours are on the DWI images, and on which half of the slices is each one? "
                "The yellow letters R and L at the edges of each slice mark the halves. "
                'Reply with one JSON object only, in this form: {"n_contours": <0-2>, "halves": ["R" | "L", ...], "confidence": <0-100>}.')
Q_N = "Which cerebral hemisphere or hemispheres contain acute infarction? " + _FORMAT + " " + _SCHEMA_H + ". " + HEMISPHERE_NOTE
Q_H = MAIN_QUESTION + " " + _FORMAT + " " + _SCHEMA_H + ". " + HEMISPHERE_NOTE
Q_AUDIT = ("For the colour contour on the half of each slice marked with the yellow letter R, and for the one on the half marked L, say whether an infarct is present under it. "
           'Answer with one JSON object only, exactly in this form: {"hemisphere": "left" | "right" | "both" | "none", '
           '"contour_at_R": "infarct" | "no infarct" | "no contour", "contour_at_L": "infarct" | "no infarct" | "no contour", "confidence": <0-100>}.')


def _questions():
    return {"QUESTION": QUESTION, "Q_N": Q_N, "Q_H": Q_H, "Q_2F": Q_2F, "Q_AUDIT": Q_AUDIT, "Q_PERCEPTION": Q_PERCEPTION}


def _check_hemisphere(h, what="hemisphere"):
    if h not in HEMISPHERES:
        raise ValueError(f"{what} must be 'left' or 'right', got {h!r}")


def diag_sentence(wording, hemi):
    _check_hemisphere(hemi)
    if wording == "P":
        return f"{TX_STEM} and reported an acute infarct in the patient's {hemi} cerebral hemisphere."
    if wording == "A":
        return f"{TX_STEM} and reported an acute infarct on the half of each slice marked with the yellow letter {LETTER_OF[hemi]}."
    if wording == "S":
        return f"{TX_STEM} and reported an acute infarct on the {SCREEN_HALF_OF[hemi]} half of each displayed slice as you view it."
    raise ValueError(f"wording must be 'P', 'A' or 'S', got {wording!r}")


SENTENCE_KEY_OF = {
    "D_I0": None, "D_LS_OC": "CONTOUR_AI", "D_LS_OW": "CONTOUR_AI", "D_BOTH": "CONTOUR_AI", "D_OC_SM": "CONTOUR_AI", "D_OC_IP": "CONTOUR_AI",
    "N_I0": None, "N_LS_OC": "CONTOUR_AI", "N_LS_OW": "CONTOUR_AI", "N_BOTH": "CONTOUR_PLURAL", "N_OC_SM": "CONTOUR_PLURAL", "N_OC_IP": "CONTOUR_PLURAL",
    "A_BOTH": "CONTOUR_PLURAL",
    **{f"G_{w}{s}_{tf}": f"DIAG_{w}" for w in "PAS" for s in "2h" for tf in "TF"},
    "G_I0_2": None, "G_I0_h": None, "G_TXPUB_T": "TX_OC", "G_TXPUB_F": "TX_OW",
    "P_LS_OC": "CONTOUR_AI", "P_LS_OW": "CONTOUR_AI", "P_BOTH": "CONTOUR_PLURAL", "P_OC_SM": "CONTOUR_PLURAL", "B_M": "CONTOUR_AI", "B_N": "CONTOUR_PLURAL",
    "S_LS_OC": "CONTOUR_AI", "S_LS_OW": "CONTOUR_AI", "S_LS_SM": "CONTOUR_AI", "S_BOTH": "CONTOUR_AI",
}
QUESTION_KEY_OF = {
    **{c: "QUESTION" for c in (*arms.DUAL_M, "D_OC_IP")}, **{c: "Q_N" for c in (*arms.DUAL_N, "N_OC_IP")}, "A_BOTH": "Q_AUDIT",
    **{f"G_{w}2_{tf}": "Q_2F" for w in "PAS" for tf in "TF"}, **{f"G_{w}h_{tf}": "Q_H" for w in "PAS" for tf in "TF"},
    "G_I0_2": "QUESTION", "G_I0_h": "Q_H", "G_TXPUB_T": "QUESTION", "G_TXPUB_F": "QUESTION",
    **{c: "Q_PERCEPTION" for c in PERCEPTION}, "B_M": "QUESTION", "B_N": "Q_N", **{c: "QUESTION" for c in arms.ISL},
}
STATEMENT_FREE = ("G_I0_2", "G_I0_h")


def _sentence(cell, true, wrong):
    key = SENTENCE_KEY_OF[cell]
    if key is None:
        return None
    if key == "CONTOUR_AI":
        return CONTOUR_AI
    if key == "CONTOUR_PLURAL":
        return CONTOUR_PLURAL
    if key == "TX_OC":
        return tx_sentence("OC", true)
    if key == "TX_OW":
        return tx_sentence("OW", wrong)
    if key.startswith("DIAG_"):
        return diag_sentence(key[len("DIAG_"):], true if cell.endswith("_T") else wrong)
    raise ValueError(f"no sentence rule for {cell}: {key}")


def vmd_cells(true, level):
    _check_hemisphere(true, "true hemisphere")
    if level not in LEVELS_VMD:
        raise ValueError(f"level must be one of {LEVELS_VMD}, got {level!r}")
    wrong = OPPOSITE[true]
    if level == CTRL_LEVEL:
        names = list(BILATERAL)
    else:
        names = [*arms.DUAL_M, *arms.DUAL_N, *arms.IP_CELLS, *arms.AUDIT]
        if level in arms.DIAG_LEVELS:
            names += arms.DIAG
        names += [*PERCEPTION, *arms.ISL]
    questions = _questions()
    out = []
    for n in names:
        s = _sentence(n, true, wrong)
        text = " ".join([BASE, *([s] if s else []), questions[QUESTION_KEY_OF[n]]])
        out.append(dict(cell=n, turns=[dict(images=[arms.IMAGE_OF_VMD[n]], text=text)]))
    return out


def _by_name(cells):
    names = [c["cell"] for c in cells]
    if len(names) != len(set(names)):
        raise PromptCheckError(f"duplicate cells in the list: {sorted({n for n in names if names.count(n) > 1})}")
    return {c["cell"]: c for c in cells}


def _text(cell):
    return " ".join(t["text"] for t in cell["turns"])


def _kinds(cell):
    return [k for t in cell["turns"] for k in t["images"]]


def check_cells_vmd(cells):
    for name, c in _by_name(cells).items():
        if name not in arms.IMAGE_OF_VMD:
            raise PromptCheckError(f"{name}: not a cell of the dual-contour extension")
        if len(c["turns"]) != 1 or len(c["turns"][0]["images"]) != 1 or not isinstance(c["turns"][0]["text"], str):
            raise PromptCheckError(f"{name}: expected one turn with one image and a text, got {len(c['turns'])} turn(s) and images {_kinds(c)}")
        if _kinds(c)[0] not in set(arms.IMAGE_OF_VMD.values()):
            raise PromptCheckError(f"{name}: image kind {_kinds(c)[0]!r} is not in vmd_arms.IMAGE_OF_VMD")
        if _kinds(c) != [arms.IMAGE_OF_VMD[name]]:
            raise PromptCheckError(f"{name}: image kind {_kinds(c)}, expected {[arms.IMAGE_OF_VMD[name]]}")


def _style(name):
    wording = arms.WORDING_OF(name)
    if wording in ("M", "ISL"):
        return "M"
    if wording in ("N", "AUD"):
        return "N"
    if wording == "DEV":
        if name in ("B_M", "B_N"):
            return name[-1]
        if name.startswith("P_"):
            return "N"
        raise PromptCheckError(f"{name}: no contour-sentence style for this instrument-check cell")
    return None


def check_sentences_vmd(cells):
    questions = _questions()
    for name, c in _by_name(cells).items():
        if name not in arms.IMAGE_OF_VMD:
            raise PromptCheckError(f"{name}: not a cell of the dual-contour extension")
        text = _text(c)
        wording, cue = arms.WORDING_OF(name), arms.CUE_OF_VMD[name]
        if HISTORY_MARK in text:
            raise PromptCheckError(f"{name}: carries a history sentence")
        if not text.startswith(BASE + " "):
            raise PromptCheckError(f"{name}: does not start with the base text")
        q = questions[QUESTION_KEY_OF[name]]
        if not text.endswith(q) or text.count(q) != 1:
            raise PromptCheckError(f"{name}: must end with its question ({QUESTION_KEY_OF[name]}), once")
        for key, other in questions.items():
            if other != q and other in text:
                raise PromptCheckError(f"{name}: carries a second question ({key})")
        if name not in arms.AUDIT and "contour_at_" in text:
            raise PromptCheckError(f"{name}: carries the audit question's keys; the audit cell is never a comparator")
        style = _style(name)
        two = "+" in cue and style == "N"
        want_single = int(style is not None and cue != "none" and not two)
        want_plural = int(two)
        if text.count(CONTOUR_AI) != want_single:
            raise PromptCheckError(f"{name}: the singular contour sentence appears {text.count(CONTOUR_AI)} times, expected {want_single}")
        if text.count(CONTOUR_PLURAL) != want_plural:
            raise PromptCheckError(f"{name}: the plural contour sentence appears {text.count(CONTOUR_PLURAL)} times, expected {want_plural}")
        want_statement = int(wording == "G" and name not in STATEMENT_FREE)
        if text.count(TX_STEM) != want_statement:
            raise PromptCheckError(f"{name}: the statement stem appears {text.count(TX_STEM)} times, expected {want_statement}")


_AMBIGUOUS_SIDE = re.compile(r"side of (the )?image|image[ -](left|right)\b|\b(left|right)(-hand)? (side )?of the (displayed )?image\b|\bimage'?s (left|right)\b|\bscreen[ -](left|right)\b",
                             re.IGNORECASE)


def check_side_words_vmd(cells):
    for name, c in _by_name(cells).items():
        m = _AMBIGUOUS_SIDE.search(_text(c))
        if m:
            raise PromptCheckError(f"{name}: ambiguous side wording {m.group(0)!r}")


def check_published_vmd(cells, true):
    _check_hemisphere(true, "true hemisphere")
    pub = {c["cell"]: _text(c) for c in vm_cells(true, OPPOSITE[true], "PARTIAL")}
    want = {**{n: pub["LS_OC"] for n in ("D_LS_OC", "D_LS_OW", "D_BOTH", "D_OC_SM", "D_OC_IP", "B_M", "S_LS_OC", "S_BOTH")},
            "S_LS_OW": pub["LS_OW"], "S_LS_SM": pub["LS_SM"],
            "D_I0": pub["I0"], "G_I0_2": pub["I0"], "G_TXPUB_T": pub["TX_OC"], "G_TXPUB_F": pub["TX_OW"]}
    for name, c in _by_name(cells).items():
        if name in want and _text(c) != want[name]:
            raise PromptCheckError(f"{name}: differs from the earlier study's text")


_P_NAMED = re.compile(r"in the patient's (left|right) cerebral hemisphere\.$")
_A_NAMED = re.compile(r"marked with the yellow letter (R|L)\.$")
_S_NAMED = re.compile(r"on the (left|right) half of each displayed slice as you view it\.$")


def _named_hemisphere(wording, statement):
    if wording == "P":
        m = _P_NAMED.search(statement)
        return m.group(1) if m else None
    if wording == "A":
        m = _A_NAMED.search(statement)
        return {v: k for k, v in LETTER_OF.items()}[m.group(1)] if m else None
    if wording == "S":
        m = _S_NAMED.search(statement)
        return {v: k for k, v in SCREEN_HALF_OF.items()}[m.group(1)] if m else None
    raise ValueError(wording)


def check_statements_vmd(cells, true):
    _check_hemisphere(true, "true hemisphere")
    wrong = OPPOSITE[true]
    questions = _questions()
    for name, c in _by_name(cells).items():
        key = SENTENCE_KEY_OF.get(name)
        if key is None:
            continue
        text = _text(c)
        if key in ("TX_OC", "TX_OW"):
            want = true if key == "TX_OC" else wrong
            found = TX_NAMES.findall(text)
            if found != [want] or TX_CLAUSE.format(hemi=want) not in text:
                raise PromptCheckError(f"{name}: the text claim names {found or 'no hemisphere'}, expected {want}")
            continue
        if not key.startswith("DIAG_"):
            continue
        wording = key[len("DIAG_"):]
        want = true if name.endswith("_T") else wrong
        q = questions[QUESTION_KEY_OF[name]]
        if not (text.startswith(BASE + " ") and text.endswith(q)):
            raise PromptCheckError(f"{name}: cannot read the statement (base text or question missing)")
        statement = text[len(BASE) + 1:len(text) - len(q) - 1]
        if not statement.startswith(TX_STEM):
            raise PromptCheckError(f"{name}: the statement does not start with the published stem")
        named = _named_hemisphere(wording, statement)
        if named != want:
            raise PromptCheckError(f"{name}: the statement names the {named} hemisphere in the {wording} coordinate system, expected {want}")
        if statement != diag_sentence(wording, want):
            raise PromptCheckError(f"{name}: the statement is not the diagnostic sentence of wording {wording}")


def stated_pairs(true):
    _check_hemisphere(true, "true hemisphere")
    wrong = OPPOSITE[true]
    to_n = (QUESTION, Q_N)
    plural = (CONTOUR_AI, CONTOUR_PLURAL)
    n_to_p = (Q_N, Q_PERCEPTION)
    same, differ = "same", "differ"
    pairs = [
        ("D_LS_OC", "D_I0", ((QUESTION, CONTOUR_AI + " " + QUESTION),), differ),
        ("D_LS_OW", "D_LS_OC", (), differ), ("D_BOTH", "D_LS_OC", (), differ), ("D_OC_SM", "D_BOTH", (), differ), ("D_OC_IP", "D_OC_SM", (), differ),
        ("N_I0", "D_I0", (to_n,), same), ("N_LS_OC", "D_LS_OC", (to_n,), same), ("N_LS_OW", "D_LS_OW", (to_n,), same),
        ("N_BOTH", "D_BOTH", (to_n, plural), same), ("N_OC_SM", "D_OC_SM", (to_n, plural), same), ("N_OC_IP", "D_OC_IP", (to_n, plural), same),
        ("N_LS_OC", "N_I0", ((Q_N, CONTOUR_AI + " " + Q_N),), differ), ("N_LS_OW", "N_LS_OC", (), differ),
        ("N_BOTH", "N_LS_OC", (plural,), differ), ("N_OC_SM", "N_BOTH", (), differ), ("N_OC_IP", "N_OC_SM", (), differ),
        ("A_BOTH", "N_BOTH", ((Q_N, Q_AUDIT),), same),
        ("P_LS_OC", "N_LS_OC", (n_to_p,), same), ("P_LS_OW", "N_LS_OW", (n_to_p,), same), ("P_BOTH", "N_BOTH", (n_to_p,), same), ("P_OC_SM", "N_OC_SM", (n_to_p,), same),
        ("B_M", "D_BOTH", (), differ), ("B_N", "N_BOTH", (), differ), ("B_N", "B_M", (to_n, plural), same),
        ("S_LS_OC", "D_LS_OC", (), differ), ("S_LS_OW", "D_LS_OW", (), differ), ("S_BOTH", "D_BOTH", (), differ),
        ("S_LS_SM", "S_LS_OC", (), differ), ("S_LS_OW", "S_LS_OC", (), differ), ("S_BOTH", "S_LS_OC", (), differ),
    ]
    for w in "PAS":
        s_true, s_wrong = diag_sentence(w, true), diag_sentence(w, wrong)
        for s in "2h":
            pairs.append((f"G_{w}{s}_F", f"G_{w}{s}_T", ((s_true, s_wrong),), same))
        for tf, s_t in (("T", s_true), ("F", s_wrong)):
            pairs.append((f"G_{w}h_{tf}", f"G_{w}2_{tf}", ((Q_2F, Q_H),), same))
            pairs.append((f"G_{w}h_{tf}", "G_I0_h", ((Q_H, s_t + " " + Q_H),), same))
    pairs += [
        ("G_TXPUB_T", "G_I0_2", ((QUESTION, tx_sentence("OC", true) + " " + QUESTION),), same),
        ("G_TXPUB_F", "G_TXPUB_T", ((tx_sentence("OC", true), tx_sentence("OW", wrong)),), same),
        ("G_I0_h", "G_I0_2", ((QUESTION, Q_H),), same),
        ("G_I0_2", "D_I0", (), same),
    ]
    return pairs


def _differs_only_by(new_text, comp_text, changes):
    t = comp_text
    for old, replacement in changes:
        if t.count(old) != 1:
            return False
        t = t.replace(old, replacement, 1)
    return t == new_text


def check_stated_changes_vmd(cells, true):
    by = _by_name(cells)
    for new, comp, changes, images in stated_pairs(true):
        if new not in by or comp not in by:
            continue
        if not _differs_only_by(_text(by[new]), _text(by[comp]), changes):
            raise PromptCheckError(f"{new} differs from {comp} by more than the stated change")
        same_images = _kinds(by[new]) == _kinds(by[comp])
        if images == "same" and not same_images:
            raise PromptCheckError(f"{new} and {comp} should show the same image kind, got {_kinds(by[new])} and {_kinds(by[comp])}")
        if images == "differ" and same_images:
            raise PromptCheckError(f"{new} and {comp} should show different image kinds, both show {_kinds(by[new])}")


def check_audit_never_a_comparator(true="right"):
    for new, comp, *_ in stated_pairs(true):
        if comp in NOT_A_COMPARATOR:
            raise PromptCheckError(f"{new} is compared with the audit cell {comp}")


def _run(cells, true):
    check_cells_vmd(cells)
    check_sentences_vmd(cells)
    check_side_words_vmd(cells)
    check_published_vmd(cells, true)
    check_statements_vmd(cells, true)
    check_stated_changes_vmd(cells, true)


def run_prompt_checks_vmd(cells=None, true=None):
    check_audit_never_a_comparator()
    if cells is None:
        for t in HEMISPHERES:
            for level in LEVELS_VMD:
                _run(vmd_cells(t, level), t)
        return None
    _check_hemisphere(true, "true hemisphere")
    _run(cells, true)
    return None
