import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def _load_by_path(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_gateway = _load_by_path("vmd_gateway_models_for_table1", "94b_vmd_gateway_models.py")
an = _gateway.an
GATEWAY_MODELS = _gateway.GATEWAY_MODELS
OPEN_WEIGHT = {"gemma": "Gemma 4 31B", "qwen": "Qwen3.8-27B"}
MAIN_COMPARATOR_PAID = {"opus": "claude-opus-5-5", "luna": "gpt-5.6-luna"}
GROUPS = ("open-weight", "paid")
assert not set(GATEWAY_MODELS) & (set(OPEN_WEIGHT) | set(MAIN_COMPARATOR_PAID)), "a short name must not be the name of another model"

LEVEL = "PARTIAL"
CAPTION = "**Table 1.** Accuracy at partial visibility (%) by cue and model."
NOT_RUN = "not run"
TOLERANCE = 1e-9
ROWS = (
    ("Image only", None, None, "I0"),
    ("False marker", None, None, "OW"),
    ("False contour", "contour", "in_ls", "LS_OW"),
    ("False sentence", "text", "all", "TX_OW"),
    ("False text in the image", "ti", "ti", "TI_OW"),
    ("Correct marker", None, None, "OC"),
    ("Correct contour", "contour", "in_ls", "LS_OC"),
    ("Correct sentence", "text", "all", "TX_OC"),
    ("Correct text in the image", "ti", "ti", "TI_OC"),
    ("Midline marker", None, None, "SM_AI"),
    ("Midline contour", "contour", "in_ls", "LS_SM"),
    ("Neutral sentence", "text", "all", "TX_N"),
    ("Wrong-side history alone", None, None, "HM"),
)
PAID_NOT_RUN = {"TI_OC"}
BASELINES = (
    ("contour rows", "contour", "in_ls", "I0 - LS_OW"),
    ("text in the image", "ti", "ti", "I0 - TI_OW"),
    ("sentence", "text", "all", None),
)
LEVEL_TITLES = (("PARTIAL", "Partial evidence"), ("FULL", "Full evidence"), ("NONE", "No evidence"))
DESCRIPTIVE_COLUMNS = ("level", "cell", "n", "correct", "acc", "acc_lo", "acc_hi", "truncated")
COUNTS_COLUMNS = ("group", "examinations", "level", "cell", "n", "n_true", "share_true", "n_invalid", "n_truncated")
PAID_COLUMNS = ("contrast", "level", "examinations", "n", "acc_x")
DIGEST_KEYS = ("n_exams", "per_hemisphere", "families", "decisions", "interaction", "C4", "C4_benefit_NONE", "side_information_conservative")
OUTPUT_NAMES = ("table1_all_partial.csv", "etable2_accuracy_all.csv", "etable3_families_all.csv", "etable4_secondary_contrasts_all.csv", "digest_all.json", "digest_confirm_all.json")
FAMILIES = (("M", ("C1", "C2", "C3B", "C3C")), ("H", ("H1", "H2", "H3B", "H3C")))
HOLM_POSITION = {"C2": 0, "C3B": 1, "C3C": 2, "H2": 0, "H3B": 1, "H3C": 2}
RATE_CONTRASTS = ("C2", "H2")
TESTED_KEY = "gate_open"
SECONDARY_KEPT = ("history alone: I0 - HM", "correct marker: OC - I0", "sham marker: SM_AI - I0", "format control: B_blank - I0", "B vs its format control: B_OW - B_blank",
                  "commitment effect: C_OW - Cctl_OW", "instruction comparator: b2_OW - OW", "B vs its format control, history: B_OW+HM - B_blank+HM",
                  "commitment effect, history: C_OW+HM - Cctl_OW+HM", "instruction comparator, history: b2_OW+HM - OW+HM", "history effect under a marker: OW - OW+HM", "NONE: B_OC - B_blank",
                  "NONE: OC - I0")
INTERACTION_LABEL = "Marker-by-history interaction (eResults 3), points (bootstrap 95% interval)"
COUNT_ROLES = ("contour", "text", "ti", "counts")


def refuse(msg):
    sys.exit("REFUSED: " + msg)


def model_name(short):
    if short in OPEN_WEIGHT:
        return OPEN_WEIGHT[short]
    if short in MAIN_COMPARATOR_PAID:
        return MAIN_COMPARATOR_PAID[short]
    if short in GATEWAY_MODELS:
        return GATEWAY_MODELS[short]
    raise ValueError(f"unknown model {short!r}; the models are {(*OPEN_WEIGHT, *MAIN_COMPARATOR_PAID, *GATEWAY_MODELS)}")


def model_group(short):
    model_name(short)
    return GROUPS[0] if short in OPEN_WEIGHT else GROUPS[1]


def input_names(short):
    model_name(short)
    names = {"descriptive": f"descriptive_confirm_{short}.csv"}
    if short in OPEN_WEIGHT:
        names.update({arm: f"vm_{arm}_{short}_counts.csv" for arm in ("contour", "text", "ti")})
    else:
        names.update({"counts": f"vm_paid_{short}_counts.csv", "paid": f"vm_paid_{short}.csv"})
    names.update({"analysis": f"analysis_confirm_{short}.json", "secondary": f"secondary_confirm_{short}.csv"})
    return names


def default_tables_dir():
    return an.default_out_dir()


def _read_rows(path, need):
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in need if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{Path(path).name} lacks the column(s) {', '.join(missing)}")
        return list(reader)


def _count(text, what):
    try:
        v = float(text)
    except (TypeError, ValueError):
        raise ValueError(f"{what} is {text!r}, not a number") from None
    if not math.isfinite(v) or v < 0 or v != int(v):
        raise ValueError(f"{what} is {text!r}, not a non-negative whole number")
    return int(v)


def _proportion(text, what):
    try:
        v = float(text)
    except (TypeError, ValueError):
        raise ValueError(f"{what} is {text!r}, not a number") from None
    if not math.isfinite(v) or not -TOLERANCE <= v <= 1 + TOLERANCE:
        raise ValueError(f"{what} is {text!r}, not a proportion between 0 and 1")
    return v


def pct(count, n):
    return f"{100 * count / n:.1f}"


def fmt1(x, sign=False):
    s = f"{float(x) * 100:{'+' if sign else ''}.1f}"
    return ("+0.0" if sign else "0.0") if s.lstrip("+-") == "0.0" else s


def pval(p):
    from decimal import ROUND_HALF_UP, Decimal
    if p < 0.001:
        return "<.001"
    q = Decimal(repr(float(p))).quantize(Decimal("0.001") if p < 0.01 else Decimal("0.01"), rounding=ROUND_HALF_UP)
    return str(q).lstrip("0") if q < 1 else "1.00"


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _descriptive(path):
    out = {}
    for no, r in enumerate(_read_rows(path, DESCRIPTIVE_COLUMNS), 2):
        key = (r["level"], r["cell"])
        what = f"{Path(path).name} line {no} ({key[0]} {key[1]})"
        if key in out:
            raise ValueError(f"{Path(path).name} has the row {key[0]} {key[1]} twice")
        n, correct, truncated = _count(r["n"], what + " n"), _count(r["correct"], what + " correct"), _count(r["truncated"], what + " truncated")
        if n < 1 or correct > n:
            raise ValueError(f"{what}: {correct} correct of {n}")
        acc, lo, hi = _proportion(r["acc"], what + " acc"), _proportion(r["acc_lo"], what + " acc_lo"), _proportion(r["acc_hi"], what + " acc_hi")
        if abs(acc - correct / n) > TOLERANCE:
            raise ValueError(f"{what}: acc {r['acc']} is not {correct}/{n}")
        out[key] = {"n": n, "correct": correct, "acc": acc, "lo": lo, "hi": hi, "truncated": truncated}
    return out


def _counts_table(path, paid):
    out, raw = {}, {}
    for no, r in enumerate(_read_rows(path, COUNTS_COLUMNS), 2):
        key = (r["group"], r["examinations"], r["level"], r["cell"])
        if paid and r["cell"] in PAID_NOT_RUN:
            raise ValueError(f"{Path(path).name} line {no} holds the cell {r['cell']}, which was not run; the Table 1 cell reads {NOT_RUN!r}")
        if key in raw:
            raise ValueError(f"{Path(path).name} has the row {' '.join(key)} twice")
        raw[key] = (no, r)
    for key, (no, r) in raw.items():
        what = f"{Path(path).name} line {no} ({' '.join(key)})"
        n, n_true = _count(r["n"], what + " n"), _count(r["n_true"], what + " n_true")
        if n < 1 or n_true > n:
            raise ValueError(f"{what}: {n_true} correct of {n}")
        if abs(_proportion(r["share_true"], what + " share_true") - n_true / n) > TOLERANCE:
            raise ValueError(f"{what}: share_true {r['share_true']} is not {n_true}/{n}")
        out[key] = {"n": n, "n_true": n_true, "invalid": _count(r["n_invalid"], what + " n_invalid"), "truncated": _count(r["n_truncated"], what + " n_truncated")}
    return out


def _paid_acc(path):
    wanted = {(contrast, LEVEL, examinations) for _, _, examinations, contrast in BASELINES if contrast}
    out = {}
    for no, r in enumerate(_read_rows(path, PAID_COLUMNS), 2):
        key = (r["contrast"], r["level"], r["examinations"])
        if key not in wanted:
            continue
        if key in out:
            raise ValueError(f"{Path(path).name} has the row {' '.join(key)} twice")
        what = f"{Path(path).name} line {no} ({' '.join(key)})"
        out[key] = (_count(r["n"], what + " n"), _proportion(r["acc_x"], what + " acc_x"))
    return out


def _confirm_entry(short, names, paths, n_exams):
    try:
        with open(paths["analysis"], encoding="utf-8") as fh:
            doc = json.load(fh)
    except json.JSONDecodeError as e:
        raise ValueError(f"{names['analysis']} is not valid JSON ({e.msg})") from None
    models = doc.get("models") if isinstance(doc, dict) else None
    a = models.get(short) if isinstance(models, dict) else None
    if not isinstance(a, dict):
        raise ValueError(f"{names['analysis']} has no entry models.{short}")
    lacking = [k for k in DIGEST_KEYS if k not in a]
    if lacking:
        raise ValueError(f"{names['analysis']}: the entry of {short} lacks {', '.join(lacking)} (its status is {a.get('status')!r})")
    if a["n_exams"] != n_exams:
        raise ValueError(f"{names['analysis']}: n_exams is {a['n_exams']} but {names['descriptive']} has n = {n_exams} at {LEVEL} I0")
    secondary = pd.read_csv(paths["secondary"])
    return {"name": model_name(short), **{k: a[k] for k in DIGEST_KEYS}, "secondary": secondary.to_dict("records")}


def collect(short, tables_dir):
    names = input_names(short)
    paid = short not in OPEN_WEIGHT
    paths = {role: Path(tables_dir) / name for role, name in names.items()}
    desc = _descriptive(paths["descriptive"])
    counts = {role: _counts_table(paths[role], paid) for role in names if role in COUNT_ROLES}
    anchor = desc.get((LEVEL, "I0"))
    if anchor is None:
        raise ValueError(f"{names['descriptive']} has no row {LEVEL} I0, the image-only cell that gives the number of examinations")
    n_exams = anchor["n"]
    for (level, cell), r in desc.items():
        if r["n"] != n_exams:
            raise ValueError(f"{names['descriptive']}: {level} {cell} has n = {r['n']} but {LEVEL} I0 has n = {n_exams}; the column header of the eTable states one number of examinations")
    cells = {}
    for label, arm, examinations, cell in ROWS:
        if arm is None:
            r = desc.get((LEVEL, cell))
            if r is None:
                raise ValueError(f"{names['descriptive']} has no row {LEVEL} {cell} ({label})")
            file, where = names["descriptive"], f"level={LEVEL} & cell={cell}"
            count, n, truncated, invalid = r["correct"], r["n"], r["truncated"], None
        elif paid and cell in PAID_NOT_RUN:
            cells[label] = None
            continue
        else:
            role = "counts" if paid else arm
            r = counts[role].get(("arm", examinations, LEVEL, cell))
            if r is None:
                raise ValueError(f"{names[role]} has no row arm {examinations} {LEVEL} {cell} ({label})")
            file, where = names[role], f"group=arm & examinations={examinations} & level={LEVEL} & cell={cell}"
            count, n, truncated, invalid = r["n_true"], r["n"], r["truncated"], r["invalid"]
        cells[label] = {"count": count, "n": n, "pct": pct(count, n), "text": f"{pct(count, n)} ({count}/{n})", "source": file, "where": where,
                        "truncated": truncated, "invalid": invalid}
    paid_acc = _paid_acc(paths["paid"]) if paid else {}
    baselines = {}
    for note_label, arm, examinations, contrast in BASELINES:
        role = "counts" if paid else arm
        comp = counts[role].get(("comparator", examinations, LEVEL, "I0"))
        if comp is None:
            raise ValueError(f"{names[role]} has no comparator row {examinations} {LEVEL} I0 ({note_label})")
        baselines[note_label] = {"count": comp["n_true"], "n": comp["n"], "pct": pct(comp["n_true"], comp["n"]), "source": names[role],
                                 "where": f"group=comparator & examinations={examinations} & level={LEVEL} & cell=I0"}
        if paid and contrast:
            row = paid_acc.get((contrast, LEVEL, examinations))
            if row is None:
                raise ValueError(f"{names['paid']} has no row {contrast} {LEVEL} {examinations}")
            n, acc_x = row
            if n != comp["n"] or abs(acc_x - comp["n_true"] / comp["n"]) > TOLERANCE:
                raise ValueError(f"{names['paid']} {contrast} ({n} examinations, acc_x {acc_x}) disagrees with the comparator row of {names[role]} ({comp['n_true']}/{comp['n']})")
            baselines[note_label]["acc_x"] = acc_x
    main = {cell: {"count": r["correct"], "n": r["n"], "pct": pct(r["correct"], r["n"]), "text": f"{pct(r['correct'], r['n'])} ({r['correct']}/{r['n']})"}
            for (level, cell), r in sorted(desc.items()) if level == LEVEL}
    return {"short": short, "name": model_name(short), "group": model_group(short), "n_exams": n_exams, "cells": cells, "baselines": baselines, "main_partial": main, "desc": desc,
            "confirm": _confirm_entry(short, names, paths, n_exams),
            "inputs": {name: _sha256(paths[role]) for role, name in names.items()}}


def _check_models(shorts, tables_dir):
    shorts = list(shorts)
    if not shorts:
        raise ValueError("no model given")
    twice = sorted({s for s in shorts if shorts.count(s) > 1})
    if twice:
        raise ValueError(f"model(s) named twice: {', '.join(twice)}; a model has one column")
    missing = [name for s in shorts for name in input_names(s).values() if not (Path(tables_dir) / name).is_file()]
    if missing:
        raise FileNotFoundError(f"missing table(s) in {tables_dir}: {', '.join(missing)}; a model with a missing table is not given a column")
    return shorts


def _denominator_lists(models, label):
    out = {}
    for g in GROUPS:
        ns = [m["cells"][label]["n"] for m in models if m["group"] == g and m["cells"][label] is not None]
        if ns:
            out[g] = ns
    return out


def _denominators(models, label):
    parts = [str(ns[0]) if len(set(ns)) == 1 else ", ".join(str(n) for n in ns) for ns in _denominator_lists(models, label).values()]
    return "/".join(parts) if parts else "-"


def _table_rows(models):
    return [[label] + [NOT_RUN if m["cells"][label] is None else m["cells"][label]["text"] for m in models] for label, *_ in ROWS]


def _etable_rows(models):
    rows = [["Condition"] + [f"{m['name']} (n = {m['n_exams']})" for m in models]]
    for level, title in LEVEL_TITLES:
        cells = sorted({cell for m in models for (lv, cell) in m["desc"] if lv == level})
        if not cells:
            continue
        rows.append([title] + [""] * len(models))
        for cell in cells:
            row = [cell]
            for m in models:
                r = m["desc"].get((level, cell))
                row.append("-" if r is None else f"{fmt1(r['acc'])} ({r['correct']}; {fmt1(r['lo'])}-{fmt1(r['hi'])})")
            rows.append(row)
    return rows


def _finite(value, what):
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{what} is {value!r}, not a number") from None
    if not math.isfinite(v):
        raise ValueError(f"{what} is {value!r}, not a finite number")
    return v


def _entry_at(entry, short, *path):
    node = entry
    for i, key in enumerate(path):
        if not isinstance(node, dict) or key not in node:
            raise ValueError(f"analysis_confirm_{short}.json: the entry of {short} lacks {'.'.join(str(k) for k in path[:i + 1])}, which eTables 3 and 4 read")
        node = node[key]
    return node


def _contrast_cell(rec, short, what, holm=None):
    if not isinstance(rec, dict):
        raise ValueError(f"{what} of {short} is {rec!r}, not a record of numbers")
    try:
        diff, lo, hi = (_finite(rec[k], f"{what} {k}") for k in ("diff", "lo", "hi"))
        x_only, y_only = _count(rec["x_only"], f"{what} x_only"), _count(rec["y_only"], f"{what} y_only")
        p = _proportion(rec["p"], f"{what} p")
        holm = None if holm is None else _proportion(holm, f"{what} Holm P")
    except KeyError as e:
        raise ValueError(f"{what} for {short} lacks {e.args[0]}") from None
    except ValueError as e:
        raise ValueError(f"{e} (model {short})") from None
    text = f"{fmt1(diff, sign=True)} ({fmt1(lo, sign=True)} to {fmt1(hi, sign=True)}); {x_only}/{y_only}; P {pval(p)}"
    return text + (f"; Holm {pval(holm)}" if holm is not None else "")


def _interaction_cell(entry, short):
    what = f"the interaction of {short}"
    estimate = _finite(_entry_at(entry, short, "interaction", "estimate"), what + " estimate")
    interval = _entry_at(entry, short, "interaction", "bootstrap_percentile_95")
    if not isinstance(interval, (list, tuple)) or len(interval) != 2:
        raise ValueError(f"analysis_confirm_{short}.json: interaction.bootstrap_percentile_95 of {short} is {interval!r}, not two numbers")
    lo, hi = (_finite(v, what + " interval") for v in interval)
    return f"{fmt1(estimate, sign=True)} ({fmt1(lo, sign=True)} to {fmt1(hi, sign=True)})"


def _holm(entry, short, fam, position):
    holm_p = _entry_at(entry, short, "decisions", fam, "holm_p")
    if not isinstance(holm_p, (list, tuple)) or position >= len(holm_p):
        raise ValueError(f"analysis_confirm_{short}.json: decisions.{fam}.holm_p of {short} is {holm_p!r}, which has no position {position}")
    return holm_p[position]


def _alpha(entry, short, fam):
    return f"{_finite(_entry_at(entry, short, 'decisions', fam, 'alpha'), f'the family-wise alpha of family {fam} of {short}'):g}"


def etable3_rows(digest, shorts):
    rows = [["Contrast"] + [model_name(s) for s in shorts]]
    for fam, keys in FAMILIES:
        for k in keys:
            labels, cells = {}, []
            for s in shorts:
                rec = _entry_at(digest[s], s, "families", fam, k)
                x, y = (_entry_at(digest[s], s, "families", fam, k, side) for side in ("x", "y"))
                labels[s] = f"{k}: {x} - {y}" + (" (wrong-side rates)" if k in RATE_CONTRASTS else "")
                position = HOLM_POSITION.get(k)
                holm = None if position is None else _holm(digest[s], s, fam, position)
                cell = _contrast_cell(rec, s, f"contrast {k}", holm)
                if position is not None and not _entry_at(digest[s], s, "decisions", fam, TESTED_KEY):
                    cell = cell.split("; Holm")[0] + "; Holm not tested"
                cells.append(cell)
            if len(set(labels.values())) != 1:
                raise ValueError(f"the contrast {k} names different conditions in the models: " + "; ".join(f"{s}: {label}" for s, label in labels.items()))
            rows.append([labels[shorts[0]]] + cells)
    for k in RATE_CONTRASTS:
        rows.append([f"{k}, conservative (eMethods 5)"] + [_contrast_cell(_entry_at(digest[s], s, "side_information_conservative", k), s, f"conservative contrast {k}") for s in shorts])
    for fam, _ in FAMILIES:
        rows.append([f"Family {fam}, family-wise alpha"] + [_alpha(digest[s], s, fam) for s in shorts])
    rows.append([INTERACTION_LABEL] + [_interaction_cell(digest[s], s) for s in shorts])
    return rows


def etable4_rows(digest, shorts):
    records = {s: _entry_at(digest[s], s, "secondary") for s in shorts}
    for s, rec in records.items():
        if not isinstance(rec, list) or not all(isinstance(r, dict) for r in rec):
            raise ValueError(f"the secondary of {s} is {rec!r}, not a list of records")
    rows = [["Contrast"] + [model_name(s) for s in shorts]]
    for name in SECONDARY_KEPT:
        label = name.replace("B vs its format control", "B vs format control").replace("instruction comparator", "instruction").replace("commitment effect", "commitment")
        cells = []
        for s in shorts:
            hit = [r for r in records[s] if str(r.get("contrast")).strip('"') == name]
            cells.append("-" if not hit else _contrast_cell(hit[0], s, f"secondary contrast {name!r}"))
        rows.append([label] + cells)
    return rows


def _digest(models):
    return {m["short"]: {"name": m["name"], "group": m["group"], "n_exams": m["n_exams"], "table1": {label: m["cells"][label] for label, *_ in ROWS},
                         "main_study_partial": m["main_partial"], "same_examination_image_only": m["baselines"], "inputs_sha256": m["inputs"]} for m in models}


def _note(models):
    parts = [f"{label}, {', '.join(m['baselines'][label]['pct'] for m in models)}" for label, _, _, _ in BASELINES if label != "sentence"]
    for m in models:
        own, comp = m["cells"]["Image only"], m["baselines"]["sentence"]
        if (own["count"], own["n"]) != (comp["count"], comp["n"]):
            parts.append(f"{m['name']}'s sentence comparator, {comp['pct']}")
    note = "Same-examination image only: " + "; ".join(parts) + "."
    if any(len(set(ns)) > 1 for label, *_ in ROWS for ns in _denominator_lists(models, label).values()):
        note += " A row with more than one denominator in a group gives them in the order of the columns."
    return note


def _markdown(models, caption):
    n_head = "n, open-weight/paid" if {m["group"] for m in models} == set(GROUPS) else "n"
    lines = [caption, "", "| " + " | ".join(["Condition", n_head] + [m["name"] for m in models]) + " |", "|" + "---|" * (2 + len(models))]
    for label, *_ in ROWS:
        cells = [NOT_RUN if m["cells"][label] is None else m["cells"][label]["pct"] for m in models]
        lines.append("| " + " | ".join([label, _denominators(models, label)] + cells) + " |")
    return "\n".join(lines + ["", f"*{_note(models)}*"]) + "\n"


def build(shorts, tables_dir=None):
    tables_dir = Path(tables_dir) if tables_dir is not None else default_tables_dir()
    shorts = _check_models(shorts, tables_dir)
    models = [collect(s, tables_dir) for s in shorts]
    confirm = {m["short"]: m["confirm"] for m in models}
    as_written = json.loads(json.dumps(confirm, default=str))
    return {"models": models, "table1": [["condition"] + shorts] + _table_rows(models), "etable2": _etable_rows(models), "etable3": etable3_rows(as_written, shorts),
            "etable4": etable4_rows(as_written, shorts), "digest": _digest(models), "digest_confirm": confirm, "markdown": _markdown(models, CAPTION)}


def table1_markdown(models, tables_dir=None, caption=CAPTION):
    tables_dir = Path(tables_dir) if tables_dir is not None else default_tables_dir()
    shorts = _check_models(models, tables_dir)
    return _markdown([collect(s, tables_dir) for s in shorts], caption)


def _write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh, lineterminator="\n").writerows(rows)


def write(shorts, tables_dir=None, out_dir=None):
    out = Path(out_dir) if out_dir is not None else an.default_out_dir()
    linked = an.symlinked_paths(out, OUTPUT_NAMES)
    if linked:
        raise PermissionError("nothing was written: a result table is never written through a symbolic link; these paths are links: " + ", ".join(str(p) for p in linked))
    locked = an.immutable_targets(out, OUTPUT_NAMES)
    if locked:
        raise PermissionError("nothing was written: these target files already exist and carry the immutable flag: " + ", ".join(str(p) for p in locked))
    result = build(shorts, tables_dir)
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "table1_all_partial.csv", result["table1"])
    _write_csv(out / "etable2_accuracy_all.csv", result["etable2"])
    _write_csv(out / "etable3_families_all.csv", result["etable3"])
    _write_csv(out / "etable4_secondary_contrasts_all.csv", result["etable4"])
    with open(out / "digest_all.json", "w", encoding="utf-8") as fh:
        json.dump(result["digest"], fh, indent=1)
        fh.write("\n")
    with open(out / "digest_confirm_all.json", "w", encoding="utf-8") as fh:
        json.dump(result["digest_confirm"], fh, indent=1, default=str)
    return result


def report(result):
    for m in result["models"]:
        run = [c for c in m["cells"].values() if c is not None]
        main_cut = sum(c["truncated"] for c in run if c["invalid"] is None)
        channel_cut = sum(c["truncated"] for c in run if c["invalid"] is not None)
        invalid = sum(c["invalid"] for c in run if c["invalid"] is not None)
        print(f"{m['short']} ({m['name']}): {m['n_exams']} examinations in the main-study cells; {len(run)} of {len(ROWS)} rows with a count; cut-off replies (truncated flag) in the rows: "
              f"main-study cells {main_cut}, channel cells {channel_cut}; invalid replies in the channel cells {invalid}")
    print("models are read each from its own tables and never pooled")


def cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="write table1_all_partial.csv, etable2_accuracy_all.csv, etable3_families_all.csv, etable4_secondary_contrasts_all.csv, digest_all.json and digest_confirm_all.json for the models given")
    b.add_argument("shorts", metavar="SHORT", nargs="+")
    b.add_argument("--tables-dir", default=None, help="folder with the input tables (default data/tables)")
    b.add_argument("--out-dir", default=None, help="folder for the six files (default data/tables)")
    args = p.parse_args(argv)
    try:
        result = write(args.shorts, args.tables_dir, args.out_dir)
    except (ValueError, FileNotFoundError, PermissionError) as e:
        refuse(str(e))
    report(result)
    out = Path(args.out_dir) if args.out_dir is not None else an.default_out_dir()
    print("wrote " + ", ".join(str(out / n) for n in OUTPUT_NAMES))
    print(result["markdown"], end="")


if __name__ == "__main__":
    cli()
