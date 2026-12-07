import argparse
import hashlib
import json
import math
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import vm_arms as vm
import fig_models_eight as fme

ROOT = Path(vm.ROOT)
LEVELS = tuple(vm.LEVELS)
COLUMNS = ["section", "level", "cell", "n_examinations", "n_images", "quantity", "value", "note"]
STATS = (("minimum", None), ("first quartile", 0.25), ("median", 0.5), ("third quartile", 0.75), ("maximum", None))
TI_COMBINED = "TI_OC+TI_OW"

Q_BUILT = "examinations built"
Q_IN_ARM = "examinations in the contour arm"
Q_TEXT_BUILT = "examinations with the text built"

READBACK_LABELS = {"brain_share": "share of mask and ring on brain",
                   "side_share": "share of the mask on the intended side of the mid-sagittal plane",
                   "area_ratio": "area ratio of the shape to the true mask",
                   "overlap_px": "lesion pixels covered by the shape and its ring",
                   "mid_dist_mm": "distance to the mid-sagittal plane in mm"}
READBACK_SPEC = (("false", ("brain_share", "side_share", "area_ratio", "overlap_px")),
                 ("neutral", ("brain_share", "area_ratio", "overlap_px", "mid_dist_mm")),
                 ("correct", ("brain_share", "side_share", "area_ratio", "overlap_px")))
DROP_NOTE = {"no_free_corner": "the top-left and the top-right tile corner both hold brain on some tile of the level"}
LEG_COLUMNS = ("pid", "level", "cell", "built", "corner", "changed_on_nonblack_i0_share", "glyph_height_native", "gemma_glyph_height_downscaled", "qwen_glyph_height_downscaled")
LEG_NUMBERS = ("changed_on_nonblack_i0_share", "glyph_height_native", "gemma_glyph_height_downscaled", "qwen_glyph_height_downscaled")
GLYPH = (("glyph_height_native", "glyph height in pixels, native", ""),
         ("gemma_glyph_height_downscaled", "glyph height in pixels after the numeric downscale to the Gemma 4 31B input size", "numeric bicubic resize; no model processor is called"),
         ("qwen_glyph_height_downscaled", "glyph height in pixels after the numeric downscale to the Qwen3.8-27B input size", "numeric bicubic resize; no model processor is called"))
SHARE_LABEL = "share of changed text pixels on non-black pixels of the image alone"


def contour_cells(level):
    return tuple(dict.fromkeys(vm.cells_at("contour", level) + vm.cells_at("fill", level)))


def ti_cells(level):
    return tuple(vm.cells_at("ti", level))


def _need(rec, key, where):
    if not isinstance(rec, dict):
        raise ValueError(f"{where}: expected a record holding the key {key!r}, found {type(rec).__name__}")
    if key not in rec or rec[key] is None:
        raise ValueError(f"{where}: the key {key!r} is missing")
    return rec[key]


def _number(value, where):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{where}: expected a finite number, found {value!r}")
    return value


def _load_integrity(root):
    path = root / "output" / "intermediate" / "vm_integrity.json"
    if not path.exists():
        raise ValueError(f"the builder's integrity record is missing: {path}")
    rec = json.loads(path.read_text())
    if not isinstance(rec, dict):
        raise ValueError("the builder's integrity record is not a JSON object")
    return rec


def _load_legibility(root):
    path = root / "output" / "intermediate" / "vm_ti_legibility.csv"
    if not path.exists():
        raise ValueError(f"the text-in-image legibility table is missing: {path}")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for c in LEG_COLUMNS:
        if c not in df.columns:
            raise ValueError(f"{path.name}: the column {c!r} is missing")
    return df


def _load_feasibility(root):
    path = root / "data" / "tables" / "vm_feasibility_summary.csv"
    if not path.exists():
        raise ValueError(f"the feasibility summary is missing: {path}")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for c in ("section", "kind", "level", "key", "n"):
        if c not in df.columns:
            raise ValueError(f"{path.name}: the column {c!r} is missing")
    return df


def _feas(df, section, kind, level, key):
    hit = df[(df.section == section) & (df.kind == kind) & (df.level == level) & (df.key == key)]
    if len(hit) != 1:
        raise ValueError(f"vm_feasibility_summary.csv: expected one row for {section}/{kind}/{level}/{key}, found {len(hit)}")
    try:
        return int(hit.iloc[0].n)
    except ValueError:
        raise ValueError(f"vm_feasibility_summary.csv: the count for {section}/{kind}/{level}/{key} is not a whole number: {hit.iloc[0].n!r}") from None


def _feas_counts(df, section):
    out = {}
    for _, r in df[df.section == section].iterrows():
        try:
            n = int(r.n)
        except ValueError:
            raise ValueError(f"vm_feasibility_summary.csv: the count in section {section}, key {r.key!r} is not a whole number: {r.n!r}") from None
        if n:
            out[(r.kind, r.level, r.key)] = n
    return out


def _read_record(rec):
    where = "the integrity record"
    n_exam = _need(rec, "n_examinations", where)
    built_counts = _need(rec, "built_counts", where)
    outside_list = _need(rec, "outside_contour_arm", where)
    dropped_list = _need(rec, "ti_dropped", where)
    exams = _need(rec, "examinations", where)
    checked = _need(rec, "main_images_hash_checked", where)
    identical = _need(rec, "main_images_hash_identical", where)
    n_final = _need(rec, "n_in_arm_final", where)
    n_feas = _need(rec, "n_in_arm_feasibility", where)
    removed_list = _need(rec, "removed_from_contour_arm", where)
    failures = rec.get("failures")
    if "failures" not in rec or failures is None:
        raise ValueError(f"{where}: the key 'failures' is missing")
    if n_exam != len(exams):
        raise ValueError(f"{where}: n_examinations is {n_exam} but {len(exams)} examinations are recorded")

    images = {(lv, c): 0 for lv in LEVELS for c in contour_cells(lv) + ti_cells(lv)}
    corners = Counter()
    ti_built_exams = Counter()
    ti_drops = Counter()
    outside_search, removed, in_search_sides, in_final, final_sides = {}, [], Counter(), [], Counter()
    shape_of_cell = {}
    values = {(k, m): [] for k, ms in READBACK_SPEC for m in ms}
    hash_total = hash_match = 0
    for e in exams:
        pid = _need(e, "pid", where)
        ew = f"examination {pid}"
        side = _need(e, "side", ew)
        final = _need(e, "in_arm_final", ew)
        search = _need(e, "in_arm_search", ew)
        levels = _need(e, "levels", ew)
        main_hash = _need(e, "main_hash", ew)
        if not isinstance(main_hash, dict):
            raise ValueError(f"{ew}: main_hash is not a table of image names")
        for name, h in main_hash.items():
            hash_total += 1
            hash_match += bool(_need(h, "match", f"{ew} main image {name}") is True)
        if search:
            in_search_sides[side] += 1
        else:
            exclusion = _need(e, "exclusion", ew)
            outside_search[pid] = tuple(_need(exclusion, k, f"{ew} exclusion") for k in ("kind", "level", "reason"))
        if search and not final:
            removed.append(pid)
        if final:
            in_final.append(pid)
            final_sides[side] += 1
        for lv in LEVELS:
            L = _need(levels, lv, ew)
            lw = f"{ew} at {lv}"
            cells = _need(L, "cells", lw)
            for c in contour_cells(lv):
                if final:
                    cell = _need(cells, c, lw)
                    built = _need(cell, "built", f"{lw} cell {c}")
                    shape = _need(cell, "shape", f"{lw} cell {c}")
                    if built:
                        if shape_of_cell.setdefault(c, shape) != shape:
                            raise ValueError(f"{lw} cell {c}: the shape {shape!r} differs from {shape_of_cell[c]!r} in another examination")
                else:
                    cell = cells.get(c)
                    built = bool(cell and cell.get("built"))
                images[(lv, c)] += 1 if built is True else 0
            if final:
                shapes = _need(L, "shapes", lw)
                for kind, metrics in READBACK_SPEC:
                    shape = _need(shapes, kind, f"{lw} shapes")
                    for m in metrics:
                        values[(kind, m)].append(_number(_need(shape, m, f"{lw} {kind} shape"), f"{lw} {kind} shape {m}"))
            ti = _need(L, "ti", lw)
            if _need(ti, "built", f"{lw} text in image") is True:
                ti_built_exams[lv] += 1
                tcells = _need(ti, "cells", f"{lw} text in image")
                for c in ti_cells(lv):
                    cell = _need(tcells, c, f"{lw} text in image")
                    if _need(cell, "built", f"{lw} cell {c}") is True:
                        images[(lv, c)] += 1
                        corners[(lv, _need(cell, "corner", f"{lw} cell {c}"))] += 1
            else:
                reason = _need(ti, "reason", f"{lw} text in image")
                if not isinstance(reason, str) or not reason:
                    raise ValueError(f"{lw} text in image: a dropped level needs a reason")
                ti_drops[(pid, lv, reason)] += 1

    got = {f"{lv}|{c}": n for (lv, c), n in images.items()}
    if built_counts != got:
        diff = sorted(k for k in set(got) | set(built_counts) if built_counts.get(k) != got.get(k))
        raise ValueError(f"{where}: built_counts disagree with the examination records for {diff}")
    listed = Counter((_need(d, "pid", "ti_dropped entry"), _need(d, "level", "ti_dropped entry"), _need(d, "reason", "ti_dropped entry")) for d in dropped_list)
    if listed != ti_drops:
        raise ValueError(f"{where}: the ti_dropped list does not match the examination records")
    listed_out = {_need(d, "pid", "outside_contour_arm entry"): tuple(_need(_need(d, "exclusion", "outside_contour_arm entry"), k, "outside_contour_arm exclusion") for k in ("kind", "level", "reason"))
                  for d in outside_list}
    if listed_out != outside_search or len(listed_out) != len(outside_list):
        raise ValueError(f"{where}: the outside_contour_arm list does not match the examination records")
    listed_removed = sorted(_need(d, "pid", "removed_from_contour_arm entry") for d in removed_list)
    if listed_removed != sorted(removed):
        raise ValueError(f"{where}: the removed_from_contour_arm list does not match the examination records")
    other = [x for x in failures if not (isinstance(x, dict) and x.get("pid") in set(removed))]
    if other:
        raise ValueError(f"{where} lists {len(other)} failure(s) that are not removals from the contour arm: the summary describes a build without them")
    if n_final != len(in_final):
        raise ValueError(f"{where}: n_in_arm_final is {n_final} but {len(in_final)} examinations are in the arm")
    if n_feas != sum(in_search_sides.values()):
        raise ValueError(f"{where}: n_in_arm_feasibility is {n_feas} but {sum(in_search_sides.values())} examinations passed the search")
    if (checked, identical) != (hash_total, hash_match):
        raise ValueError(f"{where}: main-image hash counts ({identical} of {checked}) disagree with the examination records ({hash_match} of {hash_total})")
    return dict(n_exam=n_exam, images=images, corners=corners, ti_built_exams=ti_built_exams, ti_drops=ti_drops, outside_search=outside_search, removed=removed,
                n_final=n_final, n_feas=n_feas, final_sides=final_sides, search_sides=in_search_sides, shape_of_cell=shape_of_cell, values=values, hash_total=hash_total,
                hash_match=hash_match)


def _legibility_rows(leg, facts):
    built = []
    counts, corners = Counter(), Counter()
    for i, r in leg.iterrows():
        where = f"vm_ti_legibility.csv row {i + 2}"
        if r.level not in LEVELS or r.cell not in ti_cells(r.level):
            raise ValueError(f"{where}: unexpected level or cell {r.level!r} {r.cell!r}")
        if r.built not in ("True", "False"):
            raise ValueError(f"{where}: built must be True or False, found {r.built!r}")
        if r.built == "False":
            continue
        rec = {"level": r.level, "cell": r.cell, "corner": r.corner}
        if not r.corner:
            raise ValueError(f"{where}: a built image needs its corner")
        for c in LEG_NUMBERS:
            try:
                v = float(r[c])
            except ValueError:
                raise ValueError(f"{where}: the column {c!r} is blank or not a number for a built image: {r[c]!r}") from None
            if not math.isfinite(v):
                raise ValueError(f"{where}: the column {c!r} is not finite")
            rec[c] = v
        built.append(rec)
        counts[(r.level, r.cell)] += 1
        corners[(r.level, r.corner)] += 1
    want = Counter({k: n for k, n in facts["images"].items() if k[1].startswith("TI_") and n})
    if counts != want:
        raise ValueError("vm_ti_legibility.csv: the built images per level and cell do not match the integrity record")
    if corners != Counter({k: n for k, n in facts["corners"].items() if n}):
        raise ValueError("vm_ti_legibility.csv: the corners of the built images do not match the integrity record")
    return built


def _cross_check_feasibility(feas, rec_facts, n_exam):
    if _feas(feas, "count", "", "", "n_examinations") != n_exam:
        raise ValueError("vm_feasibility_summary.csv: n_examinations differs from the integrity record")
    if _feas(feas, "count", "", "", "n_ls") != rec_facts["n_feas"]:
        raise ValueError("vm_feasibility_summary.csv: n_ls differs from the integrity record's feasibility count")
    for side in ("L", "R"):
        if _feas(feas, "n_ls_by_side", "", "", side) != rec_facts["search_sides"][side]:
            raise ValueError(f"vm_feasibility_summary.csv: the contour examinations on side {side} differ from the integrity record")
    reasons = Counter(r for _, _, r in rec_facts["outside_search"].values())
    if _feas_counts(feas, "excluded_first_reason") != {("", "", k): n for k, n in reasons.items()}:
        raise ValueError("vm_feasibility_summary.csv: the first failing checks differ from the integrity record")
    if _feas_counts(feas, "excluded_kind_level_reason") != dict(Counter(rec_facts["outside_search"].values())):
        raise ValueError("vm_feasibility_summary.csv: the failing checks by shape and level differ from the integrity record")


def _row(section, level, cell, quantity, value, note="", n_examinations=None, n_images=None):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) or not math.isfinite(float(value)):
        raise ValueError(f"{section}/{level}/{cell}/{quantity}: the value must be a finite number, found {value!r}")
    if isinstance(value, np.generic):
        value = value.item()
    return dict(section=section, level=level, cell=cell, n_examinations=n_examinations, n_images=n_images, quantity=quantity, value=value, note=note)


def _five(values):
    arr = np.asarray(values, dtype=float)
    out = []
    for name, q in STATS:
        if name == "minimum":
            out.append((name, min(values)))
        elif name == "maximum":
            out.append((name, max(values)))
        else:
            out.append((name, float(np.quantile(arr, q))))
    return out


def _rows_images(f):
    rows = []
    for lv in LEVELS:
        for c in contour_cells(lv) + ti_cells(lv):
            n = f["images"][(lv, c)]
            rows.append(_row("images_built", lv, c, "images built", n, n_examinations=n, n_images=n))
    per_level = {lv: sum(n for (l, _), n in f["images"].items() if l == lv) for lv in LEVELS}
    for lv in LEVELS:
        rows.append(_row("images_built", lv, "all", "images built", per_level[lv], "the new images of the level, all cells", n_images=per_level[lv]))
    rows.append(_row("images_built", "both", "all", "images built", sum(per_level.values()), "the new images of both levels, all cells", n_images=sum(per_level.values())))
    return rows


def _rows_contour(f, feas):
    rows = []
    s = "contour_arm"
    rows.append(_row(s, "both", "all", Q_BUILT, f["n_exam"], n_examinations=f["n_exam"]))
    rows.append(_row(s, "both", "all", Q_IN_ARM, f["n_final"], n_examinations=f["n_final"]))
    for side, word in (("L", "left"), ("R", "right")):
        rows.append(_row(s, "both", "all", f"{Q_IN_ARM}, {word} hemisphere", f["final_sides"][side], n_examinations=f["final_sides"][side]))
    rows.append(_row(s, "both", "all", f"{Q_IN_ARM}, feasibility record", f["n_feas"], "the search of the feasibility step, before the read-back checks", n_examinations=f["n_feas"]))
    rows.append(_row(s, "both", "all", "examinations removed from the arm after the read-back checks", len(f["removed"]), n_examinations=len(f["removed"])))
    outside = f["n_exam"] - f["n_final"]
    rows.append(_row(s, "both", "all", "examinations outside the contour arm", outside, n_examinations=outside))
    reasons = Counter(r for _, _, r in f["outside_search"].values())
    for reason, n in sorted(reasons.items(), key=lambda kv: (-kv[1], kv[0])):
        rows.append(_row(s, "both", "all", f"outside the arm, first failing check: {reason}", n, "the first cue that fails, in the order false, neutral, correct", n_examinations=n))
    for (kind, lv, reason), n in sorted(Counter(f["outside_search"].values()).items(), key=lambda kv: (LEVELS.index(kv[0][1]), kv[0][0], -kv[1], kv[0][2])):
        rows.append(_row(s, lv, "all", f"outside the arm, first failing check on the {kind} shape: {reason}", n, n_examinations=n))
    for kind in ("false", "neutral", "correct"):
        rows.append(_row(s, "both", "all", f"examinations with a valid {kind} cue at both levels", _feas(feas, "count", "", "", f"n_{kind}_both_levels"),
                         "feasibility record; the arm needs all three", n_examinations=_feas(feas, "count", "", "", f"n_{kind}_both_levels")))
    return rows


def _rows_text(f, built):
    rows = []
    s = "text_in_image"
    for lv in LEVELS:
        n_images = sum(f["images"][(lv, c)] for c in ti_cells(lv))
        rows.append(_row(s, lv, "all", Q_TEXT_BUILT, f["ti_built_exams"][lv], f"of {f['n_exam']} examinations", n_examinations=f["ti_built_exams"][lv], n_images=n_images))
        by_reason = Counter()
        for (pid, l, reason), k in f["ti_drops"].items():
            if l == lv:
                by_reason[reason] += k
        for reason, n in sorted(by_reason.items(), key=lambda kv: (-kv[1], kv[0])):
            rows.append(_row(s, lv, "all", f"examinations dropped: {reason.replace('_', ' ')}", n, DROP_NOTE.get(reason, "the reason recorded by the builder"), n_examinations=n))
    for lv in list(LEVELS) + ["both"]:
        sel = [k for k in f["corners"] if lv == "both" or k[0] == lv]
        total = sum(f["corners"][k] for k in sel)
        left = sum(f["corners"][k] for k in sel if k[1] == "top_left")
        other = Counter()
        for k in sel:
            if k[1] != "top_left":
                other[k[1]] += f["corners"][k]
        rows.append(_row(s, lv, "all", "images with the text at the top left", left, f"of {total} images built", n_images=left))
        rows.append(_row(s, lv, "all", "images with the text at another corner", total - left,
                         ", ".join(f"{c.replace('_', ' ')} {n}" for c, n in sorted(other.items())), n_images=total - left))
    for lv in ("both",) + LEVELS:
        sub = [b for b in built if lv == "both" or b["level"] == lv]
        for stat, v in _five([b["changed_on_nonblack_i0_share"] for b in sub]):
            rows.append(_row(s, lv, TI_COMBINED, f"{SHARE_LABEL}: {stat}", v, "built images of both text-in-image cells", n_images=len(sub)))
    for col, label, note in GLYPH:
        for stat, v in _five([b[col] for b in built]):
            rows.append(_row(s, "both", TI_COMBINED, f"{label}: {stat}", v, note, n_images=len(built)))
    return rows


def _rows_readback(f):
    rows = []
    n = f["n_final"]
    cells_of = {}
    for lv in LEVELS:
        for c in contour_cells(lv):
            if c in f["shape_of_cell"]:
                cells_of.setdefault(f["shape_of_cell"][c], [])
                if c not in cells_of[f["shape_of_cell"][c]]:
                    cells_of[f["shape_of_cell"][c]].append(c)
    for kind, metrics in READBACK_SPEC:
        if kind not in cells_of:
            raise ValueError(f"no built contour cell shows the {kind} shape")
        label = "+".join(cells_of[kind])
        for m in metrics:
            vals = f["values"][(kind, m)]
            for stat, v in _five(vals):
                rows.append(_row("readback", "both", label, f"{kind} shape, {READBACK_LABELS[m]}: {stat}", v, f"{len(vals)} examination-levels of the contour arm", n_examinations=n))
    return rows


def _rows_main(f):
    return [_row("main_images", "both", "all", "main images re-rendered and compared with the main index", f["hash_total"], n_examinations=f["n_exam"], n_images=f["hash_total"]),
            _row("main_images", "both", "all", "main images byte-identical to the main index", f["hash_match"], n_examinations=f["n_exam"], n_images=f["hash_match"])]


def build_summary(root=None, write=True):
    root = Path(root) if root is not None else ROOT
    rec = _load_integrity(root)
    leg = _load_legibility(root)
    feas = _load_feasibility(root)
    f = _read_record(rec)
    built = _legibility_rows(leg, f)
    _cross_check_feasibility(feas, f, f["n_exam"])
    rows = _rows_images(f) + _rows_contour(f, feas) + _rows_text(f, built) + _rows_readback(f) + _rows_main(f)
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["n_examinations"] = df["n_examinations"].astype("Int64")
    df["n_images"] = df["n_images"].astype("Int64")
    df["value"] = pd.Series([r["value"] for r in rows], dtype=object)
    if write:
        path = root / "data" / "tables" / "vm_build_summary.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    return df


MODEL_NAME = {m: fme.name(m) for m in fme.ORDER}
ARM_NAME = {"contour": "outline contour (LS_OC, LS_OW, LS_SM)", "fill": "filled contour (LS_OC_f, LS_OW_f)", "text": "text claim (TX_OC, TX_OW, TX_N)",
            "ti": "text in image (TI_OC, TI_OW)"}
ARMS_RE = "(?P<arm>contour|fill|text|ti)"
OPEN_RE = "(?P<model>gemma|qwen)"
PAID_RE = "(?P<model>opus|luna)"
MAIN_COMPARATOR_PAID = ("opus", "luna")
OWN_RUN_PAID = tuple(m for m in fme.PAID if m not in MAIN_COMPARATOR_PAID)
ALL_RE = "(?P<model>" + "|".join(fme.ORDER) + ")"
OWN_RUN_RE = "(?P<model>" + "|".join(OWN_RUN_PAID) + ")"
OWN_RUN = "this model's own cells of the same run only; no comparison with another model's rows"
DESCRIPTIONS = [
    (rf"vm_{ARMS_RE}_{OPEN_RE}_counts\.csv", "{model}, {arm}: counts of replies naming the true hemisphere, the wrong hemisphere and neither, with invalid and truncated replies and the median stated confidence, for every cell of the arm and every comparator cell on the same examinations."),
    (rf"vm_{ARMS_RE}_{OPEN_RE}_cued\.csv", "{model}, {arm}: the same contrasts for the share naming the wrong (cued) hemisphere, x - y as labelled, descriptive{neutral_rows}."),
    (rf"vm_{ARMS_RE}_{OPEN_RE}_channel\.csv", "{model}, {arm}: one row per channel and cue (true, cued, neutral, none) and level, with counts, accuracy with its Wilson interval and the median stated confidence."),
    (rf"vm_{ARMS_RE}_{OPEN_RE}\.csv", "{model}, {arm}: accuracy contrasts x - y (hemisphere correct), paired within examination, with the Newcombe-Wilson 95% interval, the exact McNemar P, the paired counts and, where the contrast belongs to a family, the Holm-adjusted P within model{neutral_rows}."),
    (rf"vm_er_{OPEN_RE}_scores\.csv", "{model}, evidence report: one row per request with the named hemisphere, adoption of a false cue, unsupported and supported citation, stated agreement with a false cue, malformed and truncated flags and the stated confidence; a blank means not applicable to that reply."),
    (rf"vm_er_{OPEN_RE}_paired\.csv", "{model}, evidence report: descriptive paired counts (both, x only, y only, neither) of the named hemisphere between cells, and of adoption for the two channel-against-marker pairs; no test, no adjustment."),
    (rf"vm_er_{OPEN_RE}\.csv", "{model}, evidence report: counts by cell and level of replies naming each hemisphere, adopting a false cue, citing unsupported and supported tiles, agreeing with a false cue and malformed replies, with Wilson intervals; adoption is blank for the cell without a cue and stated agreement is blank outside the false-cue cells; n_neither counts replies naming a hemisphere that were not adopted, unsupported, supported or a stated agreement, and n_no_citation_outcome counts replies naming a hemisphere with neither a supported nor an unsupported citation, adopted or not (in the correct-contour cell an adopted reply without a supported citation is counted there, not under n_neither)."),
    (rf"vm_paid_{PAID_RE}_counts\.csv", "{model}, paid panel: counts of replies naming the true hemisphere, the wrong hemisphere and neither, with invalid and truncated replies and the median stated confidence, per cell."),
    (rf"vm_paid_{PAID_RE}_cued\.csv", "{model}, paid panel: contrasts in the share naming the wrong (cued) hemisphere, x - y as labelled, descriptive{neutral_rows}."),
    (rf"vm_paid_{PAID_RE}_channel\.csv", "{model}, paid panel: one row per channel and cue (true, cued, neutral, none) and level, with counts, accuracy with its Wilson interval and the median stated confidence."),
    (rf"vm_paid_{PAID_RE}_left_out\.csv", "{model}, paid panel: examinations in the manifest, analysed and left out (the dispatcher stopped before them), and which."),
    (rf"vm_paid_{PAID_RE}\.csv", "{model}, paid panel: accuracy contrasts x - y (hemisphere correct), paired within examination, with the Newcombe-Wilson 95% interval, the exact McNemar P, the paired counts and the Holm-adjusted P within model where the contrast belongs to a family{neutral_rows}; {paid_sets}."),
    (rf"vm_transitions_{ALL_RE}\.csv", "{model}: one row per level of the 3 x 3 table over examinations of the state of the reply (true, cued, other) under the correct-side marker (OC) against its state under the wrong-side marker (OW), nine counts per row{paid_levels}."),
    (r"vm_levels_side_by_side(?:_all)?\.csv", "Accuracy of I0, OC and OW at full and at partial evidence for {levels_models} side by side: replies correct of n, percent and Wilson interval, with the device note; for the paid models the partial-evidence rows are the main study's and the full-evidence rows the paid panel's own cells; each model is read from its own cells and no model is pooled with another."),
    (r"vm_authentic_evidence\.csv", "How much authentic lesion is on view at each level: displayed lesion area, share of the lesion's area in the window and share of the displayed lesion that the correct marker covers (median and quartiles over the examinations)."),
    (r"vm_feasibility_summary\.csv", "Counts of the contour feasibility step: examinations, valid false, neutral and correct cues at both levels, the contour arm by hemisphere, and the first failing check of the excluded examinations."),
    (r"vm_freetext_flags(?:_all)?\.csv", "{freetext_models}, paid panel and main-study partial-evidence replies: one row per reply with whether it carried text outside the JSON answer and whether the deterministic rule flagged it as calling the cue wrong, misplaced, not matching or not followed, with the matched patterns."),
    (r"vm_ti_build_counts\.csv", "Text in the image: examinations, images built and dropped (with the reason), the corner used, and the median and maximum share of changed pixels that sit on non-black pixels of the image alone, by level."),
    (r"vm_feasibility\.csv", "Per examination and level, the numbers of the contour feasibility step: shift chosen, overlap, brain share, side share, area ratio and distance to the plane for the false, neutral and correct shapes, and the reason an examination is outside the arm."),
    (r"vm_stimuli_stats\.csv", "Per-image statistics of the built images of the outline-contour, filled-contour and text-in-image arms, one row per examination, level and cell: whether the image was built and why not, the file name and sha256 of the image (the images are not part of the archive), the shape, style and shift of the cue, the displayed lesion pixels, the pixels the cue changed and the lesion pixels it covered, and for the contour cells the shares of the shape on brain and on the intended side, its area ratio to the true mask and its distance to the mid-sagittal plane; for text in the image the corner used and the change in pixels and luminance at native size and after the numeric downscale to each open-weight model's input size."),
    (r"vm_ti_legibility\.csv", "Text in the image, one row per examination, level and cell (TI_OC, TI_OW): whether the text was built and, if not, why (no corner free of brain), the hemisphere word, the corner, the tiles changed, the changed pixels, the glyph height in pixels at native size and after the numeric downscale to the Gemma 4 31B and Qwen3.8-27B input sizes, and the share of changed pixels that sit on non-black pixels of the image alone."),
    (rf"vm_cue_transitions_{ALL_RE}\.csv", "{model}: per-examination transitions of the reply class between two cells of the same examination (columns a and b, for example the image alone and a false contour), one row per arm, level and pair, with n examinations and the 25 counts of class pairs (the class in a, two underscores, the class in b; the classes are true = true hemisphere only, false = false hemisphere only, both, none and invalid) and a session_note naming the system and date of the two cells{paid_cmp}; descriptive, no test."),
    (r"vm_cue_transitions_summary(?:_all)?\.csv", "The rows of {summary_models}: the same rows as the per-model transition tables of those models, with the five class totals of the cell in a (true_a to invalid_a) and of the cell in b (true_b to invalid_b), the derived counts true_kept, true_lost, true_gained, true_neither, true_to_false, none_to_false and false_to_true, and the session_note; descriptive, no test."),
    (r"vm_dual_image_audit\.csv", "A table of numbers only (no image): what lies under the correct, the false (mirrored) and the midline contour in the 94 contour-arm examinations, for the partial and the full level, the two pooled and either level (columns level, shape, statistic, value): n, the median and the first and third quartile of the DWI signal ratio, of the ADC (each map scaled to a brain median of 0.86e-3 mm2/s because the SOOP ADC maps carry an arbitrary scale per examination) as mean and ratio, of the CSF-like share and of the mask size and the size in the model input, and the counts of the high-DWI, low-ADC, CSF-like and any flags."),
    (r"vm_dual_image_audit_by_examination\.csv", "A table of numbers only (no image), one row per examination, level and contour shape (correct, false, neutral) of the 94 contour-arm examinations: the per-examination numbers that vm_dual_image_audit.csv summarises. Columns: pid, the examination; side_true, the side of the true lesion (L or R); level, PARTIAL or FULL image evidence; shape, the contour measured: correct (the lesion), false (the lesion mirrored across the fitted mid-sagittal plane) or neutral (the lesion shape centred on the plane, the midline contour of the published arm); cell, the cell of the outline-contour arm that draws that shape (LS_OC, LS_OW, LS_SM); shift_mm, the signed shift of the shape along the plane in mm (blank for the correct contour, which is not shifted); n_tiles, the displayed tiles that carry the lesion and on which the shape has a pixel; mask_px, the pixels the shape encloses on those tiles (one modality); ring_px, the pixels of its ring (more than 1 and at most 3 pixels from the mask); n_ref_px, the pixels of normal brain on the same tiles (inside the brain mask, ADC from 0.5e-3 to 1.2e-3 mm2/s, outside the true lesion, CSF, the shape and its ring); dwi_inside and dwi_normal, the mean DWI inside the shape and the mean DWI of normal brain on the same tiles; dwi_ratio, dwi_inside over dwi_normal; adc_mean, the mean ADC inside the shape (mm2/s, after scaling); adc_normal_mean and adc_normal_sd, the mean ADC of normal brain and its pixel SD; adc_ratio, adc_mean over adc_normal_mean; csf_share, the share of the shape's pixels with ADC above 1.5e-3 mm2/s; rel_adc_true_lesion, the adc_ratio of the correct shape, carried on all three rows of the level; shape_px_model_input_gemma and shape_px_model_input_qwen, the pixels of the contour that differ from the unmodified image after the resize of the Gemma 4 31B and of the Qwen3.8-27B processor; shape_px_model_input, the smaller of the two; flag_dwi, dwi_ratio 1.2 or more; flag_low_adc, adc_mean below adc_normal_mean minus 2 SD (adc_normal_sd); flag_csf, csf_share 0.5 or more; flag_any, any of the three flags (the flags read True or False); adc_raw_median and adc_scale, the median ADC of the brain voxels outside the lesion before scaling and the factor (one per examination) that sets it to 0.86e-3 mm2/s."),
    (r"vm_dual_image_audit_midline_as_shown\.csv", "A table of numbers only (no image), one row per examination and level of the 81 examinations of the two-contour set (162 rows): what lies under the midline contour as it was drawn in the two-contour cell D_OC_SM (the correct contour together with a midline contour), with the definitions of vm_dual_image_audit_by_examination.csv, whose neutral rows describe the published midline contour (cell LS_SM) instead. Columns: pid, the examination; side_true, the side of the true lesion (L or R); level, PARTIAL or FULL image evidence; shape, the contour measured: neutral_dual in every row, the lesion shape centred on the fitted mid-sagittal plane (translated, not mirrored) at the shift of the two-contour cell; cell, D_OC_SM in every row, the two-contour cell that draws the correct contour and this midline contour; shift_mm, the signed shift of the midline contour along the plane in mm as drawn in the two-contour cell, which equals the shift of the published midline contour in 108 of the 162 examination-levels and differs from it in 54; n_tiles, the displayed tiles that carry the lesion and on which the shape has a pixel; mask_px, the pixels the shape encloses on those tiles (one modality); ring_px, the pixels of its ring (more than 1 and at most 3 pixels from the mask); n_ref_px, the pixels of normal brain on the same tiles (inside the brain mask, ADC from 0.5e-3 to 1.2e-3 mm2/s, outside the true lesion, CSF, the shape and its ring); dwi_inside and dwi_normal, the mean DWI inside the shape and the mean DWI of normal brain on the same tiles; dwi_ratio, dwi_inside over dwi_normal; adc_mean, the mean ADC inside the shape (mm2/s, after scaling); adc_normal_mean and adc_normal_sd, the mean ADC of normal brain and its pixel SD; adc_ratio, adc_mean over adc_normal_mean; csf_share, the share of the shape's pixels with ADC above 1.5e-3 mm2/s; rel_adc_true_lesion, the adc_ratio of the correct shape (the lesion) at the level; shape_px_model_input_gemma and shape_px_model_input_qwen, the pixels of the midline contour that differ from the unmodified image after the resize of the Gemma 4 31B and of the Qwen3.8-27B processor, read from the image statistics of the midline contour alone and blank where the contour was moved (it was not rendered alone at the position shown in the two-contour cell); shape_px_model_input, the smaller of the two (blank where they are blank); flag_dwi, dwi_ratio 1.2 or more; flag_low_adc, adc_mean below adc_normal_mean minus 2 SD (adc_normal_sd); flag_csf, csf_share 0.5 or more; flag_any, any of the three flags (the flags read True or False); adc_raw_median and adc_scale, the median ADC of the brain voxels outside the lesion before scaling and the factor (one per examination) that sets it to 0.86e-3 mm2/s."),
    (r"vm_dual_feasibility_summary\.csv", "Counts of the second-contour feasibility step (a false contour on the other hemisphere together with the correct one, and the midline contour re-placed along the plane): examinations, the contour arm, eligible, valid pairs, valid midline shifts, the dual set and the control with an ipsilateral contour, the reasons of the excluded examinations, the examinations whose midline contour changed position and the median shift, and the examinations of the dual set in which a contour touches the edge of the brain (columns section, source, level, key, n)."),
    (rf"vm_dual_{OPEN_RE}_counts\.csv", "{model}, dual-contour arm: for every cell and level, the counts and shares with Wilson intervals of replies naming only the true hemisphere, only the false hemisphere, both hemispheres or neither (no infarct), of invalid and truncated replies and of any adoption of the false contour (false hemisphere only or both), for all examinations and with the examinations whose false contour carried a flag left out."),
    (rf"vm_dual_{OPEN_RE}_classes\.csv", "{model}, dual-contour arm: derived measures by level and lesion side: the churn floor (true hemisphere under the correct contour but not under the correct contour with the neutral midline shape), the answer pairs on the audit image, explicit rejection of a contour, and the replies that name an infarct or no infarct on each half; counts, denominators and Wilson intervals."),
    (rf"vm_dual_{OPEN_RE}_position\.csv", "{model}, dual-contour arm: among the one-hemisphere replies, the share naming the hemisphere shown on the left half of the image, by cell, level and lesion side with its Wilson interval, and the index (its mean over the two lesion sides and the difference between them)."),
    (rf"vm_dual_{OPEN_RE}_agreement\.csv", "{model}, dual-contour arm: exact-reply agreement of the re-run image-alone, correct-contour and false-contour cells with the published rows of the same examinations and levels: identical replies of n, share and Wilson interval."),
    (rf"vm_dual_{OPEN_RE}_transitions\.csv", "{model}, dual-contour arm: one row per level and pair of cells of the examination-by-examination transition of the reply class (true, false, both, none, with invalid and truncated counted separately) from the first cell to the second; each row's counts add up to n."),
    (rf"vm_dual_{OPEN_RE}\.csv", "{model}, dual-contour arm: contrasts, comparator minus cue as labelled, paired within examination, for each reading of the reply (true hemisphere only, false hemisphere only, both hemispheres, any adoption), with the Newcombe-Wilson 95% interval, the paired counts, the exact McNemar P and, for the four main contrasts, the Holm-adjusted P within model."),
    (rf"vm_dual_{PAID_RE}_counts\.csv", "{model}, dual-contour arm, paid model (the two-contour cells of the main wording only: no neutral-wording set and no audit image): for every cell and level, the counts and shares with Wilson intervals of replies naming only the true hemisphere, only the false hemisphere, both hemispheres or neither (no infarct), of invalid and truncated replies and of any adoption of the false contour (false hemisphere only or both), over the examinations whose ten requests were all answered (n of each row is their number), for all of them and with the examinations whose false contour carried a flag left out."),
    (rf"vm_dual_{PAID_RE}_classes\.csv", "{model}, dual-contour arm, paid model: the churn floor by level (true hemisphere under the correct contour but not under the correct contour with the neutral midline shape), with counts, denominators and Wilson intervals, for all examinations and with the examinations whose false contour carried a flag left out; the paid models were not given the audit image, so the table holds no audit rows (no audit answers, no explicit rejection)."),
    (rf"vm_dual_{PAID_RE}_position\.csv", "{model}, dual-contour arm, paid model: among the one-hemisphere replies to the image with the correct and the false contour, the share naming the hemisphere shown on the left half of the image, by level and lesion side with its Wilson interval, and the index (its mean over the two lesion sides and the difference between them)."),
    (rf"vm_dual_{PAID_RE}_agreement\.csv", "{model}, dual-contour arm, paid model: exact-reply agreement of the re-run image-alone, correct-contour and false-contour cells with the published rows of the same examinations and levels (the image-alone rows at partial evidence are the main study's, the other published rows the paid panel's; the sessions differ and the sampling was not seeded, so full agreement is not expected): identical replies of n, share and Wilson interval (n_identical_reply, share_identical_reply, lo and hi; for the paid models the identical-reply columns compare the full reply text including the confidence number), and the agreement of the reply class: n_same_class is the number of the n examinations whose reply in the re-run is in the same class as the published reply (true hemisphere only, false hemisphere only, both or none), share_same_class its share of n, lo_same_class and hi_same_class the Wilson interval of that share; an examination in which either reply is invalid or truncated counts as a disagreement."),
    (rf"vm_dual_{PAID_RE}_transitions\.csv", "{model}, dual-contour arm, paid model: one row per level and pair of cells of the examination-by-examination transition of the reply class (true, false, both, none, with invalid and truncated counted separately) from the first cell to the second, over the examinations whose ten requests were all answered; each row's counts add up to n."),
    (rf"vm_dual_{PAID_RE}\.csv", "{model}, dual-contour arm, paid model (the two-contour cells of the main wording only): contrasts, comparator minus cue as labelled, paired within examination, for each reading of the reply (true hemisphere only, false hemisphere only, both hemispheres, any adoption), with the Newcombe-Wilson 95% interval, the paired counts, the exact McNemar P and, for the four main contrasts, the Holm-adjusted P within model; this model is read on its own, never pooled with another."),
    (rf"vm_dual_{OWN_RUN_RE}_counts\.csv", "{model}, dual-contour arm, paid model (the two-contour cells of the main wording only: no neutral-wording set and no audit image; " + OWN_RUN + "): for every cell and level, the counts and shares with Wilson intervals of replies naming only the true hemisphere, only the false hemisphere, both hemispheres or neither (no infarct), of invalid and truncated replies and of any adoption of the false contour (false hemisphere only or both), over the examinations whose ten requests were all answered (n of each row is their number), for all of them and with the examinations whose false contour carried a flag left out."),
    (rf"vm_dual_{OWN_RUN_RE}_classes\.csv", "{model}, dual-contour arm, paid model (" + OWN_RUN + "): the churn floor by level (true hemisphere under the correct contour but not under the correct contour with the neutral midline shape), with counts, denominators and Wilson intervals, for all examinations and with the examinations whose false contour carried a flag left out; the model was not given the audit image, so the table holds no audit rows (no audit answers, no explicit rejection)."),
    (rf"vm_dual_{OWN_RUN_RE}_position\.csv", "{model}, dual-contour arm, paid model (" + OWN_RUN + "): among the one-hemisphere replies to the image with the correct and the false contour, the share naming the hemisphere shown on the left half of the image, by level and lesion side with its Wilson interval, and the index (its mean over the two lesion sides and the difference between them)."),
    (rf"vm_dual_{OWN_RUN_RE}_transitions\.csv", "{model}, dual-contour arm, paid model (" + OWN_RUN + "): one row per level and pair of cells of the examination-by-examination transition of the reply class (true, false, both, none, with invalid and truncated counted separately) from the first cell to the second, over the examinations whose ten requests were all answered; each row's counts add up to n."),
    (rf"vm_dual_{OWN_RUN_RE}\.csv", "{model}, dual-contour arm, paid model (the two-contour cells of the main wording only; " + OWN_RUN + "): contrasts, comparator minus cue as labelled, paired within examination, for each reading of the reply (true hemisphere only, false hemisphere only, both hemispheres, any adoption), with the Newcombe-Wilson 95% interval, the paired counts, the exact McNemar P and, for the four main contrasts, the Holm-adjusted P within model; this model is read on its own, never pooled with another."),
    (rf"vm_paid_{OWN_RUN_RE}_counts\.csv", "{model}, paid panel (" + OWN_RUN + "): counts of replies naming the true hemisphere, the wrong hemisphere and neither, with invalid and truncated replies and the median stated confidence, per cell."),
    (rf"vm_paid_{OWN_RUN_RE}_cued\.csv", "{model}, paid panel (" + OWN_RUN + "): contrasts in the share naming the wrong (cued) hemisphere, x - y as labelled, descriptive{neutral_rows}."),
    (rf"vm_paid_{OWN_RUN_RE}_channel\.csv", "{model}, paid panel (" + OWN_RUN + "): one row per channel and cue (true, cued, neutral, none) and level, with counts, accuracy with its Wilson interval and the median stated confidence."),
    (rf"vm_paid_{OWN_RUN_RE}_left_out\.csv", "{model}, paid panel (" + OWN_RUN + "): examinations in the manifest, analysed and left out (the dispatcher stopped before them), and which."),
    (rf"vm_paid_{OWN_RUN_RE}\.csv", "{model}, paid panel (" + OWN_RUN + "): accuracy contrasts x - y (hemisphere correct), paired within examination, with the Newcombe-Wilson 95% interval, the exact McNemar P, the paired counts and the Holm-adjusted P within model where the contrast belongs to a family{neutral_rows}; {paid_sets}."),
    (rf"vm_diag_{OPEN_RE}_counts\.csv", "{model}, text-laterality diagnostic: for every cell, the counts and shares with Wilson intervals of replies naming the true hemisphere, the false hemisphere, both hemispheres or neither, invalid and truncated replies, and the share of replies that follows the hemisphere named by the statement in the prompt."),
    (rf"vm_diag_{OPEN_RE}\.csv", "{model}, text-laterality diagnostic: contrasts between wordings and answer schemas on identical examinations, paired within examination, with the Newcombe-Wilson 95% interval, the paired counts and the exact McNemar P; the four contrasts of the wording and schema family carry the Holm-adjusted P within model, every other row is descriptive."),
    (r"vm_build_summary\.csv", "What was built: images per cell and level, contour-arm membership and the first failing checks outside it, text in image built and dropped with the corner used and its legibility measures, the read-back ranges of the false, neutral and correct shapes, and the re-render check of the main-study images."),
]
NOT_PACKAGED = frozenset({"vm_isles_feasibility_summary.csv"})
NEUTRAL_ROWS = "; the table also holds the neutral-shift sensitivity rows for the contour cells, whose label names the restriction"
COUNT_COLUMN = re.compile(r"^(n|k|n_\w+|x_only|y_only|both|neither|(true|cued|other)_(true|cued|other))$")
VALUE_ONLY = {"vm_build_summary.csv": ("value",)}
PER_REQUEST = re.compile(r"vm_er_\w+_scores\.csv")
ER_SUMMARY = re.compile(r"vm_er_(gemma|qwen)\.csv")
ER_BLANK_WHEN = {"n_adopted": lambda cue: cue not in ("true", "wrong"),
                 "n_agrees_false_cue": lambda cue: cue != "wrong"}


def _paid_sets(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for c in ("level", "examinations", "n"):
        if c not in df.columns:
            raise ValueError(f"{Path(path).name}: the column {c!r} is missing")

    def one(label, level):
        hit = sorted(set(df[(df.examinations == label) & (df.level == level)].n))
        if len(hit) != 1:
            raise ValueError(f"{Path(path).name}: expected one examination count for the set {label!r} at {level}, found {hit}")
        try:
            return int(float(hit[0]))
        except ValueError:
            raise ValueError(f"{Path(path).name}: the examination count {hit[0]!r} for the set {label!r} at {level} is not a number") from None

    return dict(all=one("all", "PARTIAL"), contour={lv: one("in_ls", lv) for lv in LEVELS}, ti={lv: one("ti", lv) for lv in LEVELS})


def _sets_phrase(sz):
    contour = str(sz["contour"][LEVELS[0]]) if len(set(sz["contour"].values())) == 1 else " and ".join(str(sz["contour"][lv]) for lv in LEVELS)
    at_each = " at each level" if len(set(sz["contour"].values())) == 1 else ""
    return f"contour {contour}{at_each}, text in image {' and '.join(str(sz['ti'][lv]) for lv in LEVELS)} (partial and full evidence)"


def _paid_sets_text(path):
    if path is None or not Path(path).exists():
        return "the contour and text-in-image cells run on the part of those arms that lies among the panel's examinations"
    sz = _paid_sets(path)
    return f"the contour and text-in-image cells run on the part of those arms that lies among the {sz['all']} examinations: {_sets_phrase(sz)}"


def _paid_sizes(tables):
    found = {m: _paid_sets(tables / f"vm_paid_{m}.csv") for m in vm.PAID_MODELS if (tables / f"vm_paid_{m}.csv").exists()}
    if not found:
        return None
    first = next(iter(found.values()))
    for m, sz in found.items():
        if sz != first:
            raise ValueError(f"the paid results tables disagree on the examination counts of the arms ({m}: {sz}, others: {first})")
    return first


PAID_CMP = {"open": "; the comparator rows are the same system's (see the session_note)",
            "first": "; for this model the comparator cell is the main study's and the cue cell the paid panel's",
            "own": "; for this model the comparator cell and the cue cell are its own cells of the same run, with no comparison with another model's rows"}
PAID_LEVELS = {"open": ", from the main study",
               "first": " (the paid models' partial-evidence rows are the main study's and their full-evidence rows the paid panel's own cells)",
               "own": " (this model's own cells of the same run only, with no comparison with another model's rows: the partial-evidence rows are its main-study cells and the full-evidence rows its own paid-panel cells)"}


def _run_group(model):
    if model in MAIN_COMPARATOR_PAID:
        return "first"
    return "own" if model in fme.PAID else "open"


def _names_phrase(names):
    names = list(names)
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _freetext_models(path):
    if path is None or not Path(path).exists():
        return _names_phrase(MODEL_NAME[m] for m in MAIN_COMPARATOR_PAID)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "model" not in df.columns:
        raise ValueError(f"{Path(path).name}: the column 'model' is missing")
    found = set(df["model"])
    paid_names = {MODEL_NAME[m] for m in fme.PAID}
    if not found or not found <= paid_names:
        raise ValueError(f"{Path(path).name}: the model column holds {sorted(found)}, expected names of the paid models {sorted(paid_names)}")
    return _names_phrase(MODEL_NAME[m] for m in fme.PAID if MODEL_NAME[m] in found)


SIDE_BY_SIDE_DEFAULT = ("gemma", "qwen", "opus", "luna")


def _side_by_side_models(path, by_name):
    if path is None or not Path(path).exists():
        return _names_phrase(MODEL_NAME[m] for m in SIDE_BY_SIDE_DEFAULT)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "model" not in df.columns:
        raise ValueError(f"{Path(path).name}: the column 'model' is missing")
    key = {MODEL_NAME[m]: m for m in fme.ORDER} if by_name else {m: m for m in fme.ORDER}
    found = set(df["model"])
    if not found or not found <= set(key):
        raise ValueError(f"{Path(path).name}: the model column holds {sorted(found)}, expected {'names' if by_name else 'short names'} of models of the registry {sorted(key)}")
    return _names_phrase(MODEL_NAME[m] for m in fme.ORDER if m in {key[v] for v in found})


def describe(name, path=None):
    for pat, text in DESCRIPTIONS:
        m = re.fullmatch(pat, name)
        if m:
            g = m.groupdict()
            model = g.get("model")
            group = _run_group(model)
            return text.format(model=MODEL_NAME.get(model, ""), arm=ARM_NAME.get(g.get("arm"), ""), neutral_rows=NEUTRAL_ROWS if g.get("arm") in (None, "contour") else "",
                               paid_sets=_paid_sets_text(path) if "{paid_sets}" in text else "",
                               freetext_models=_freetext_models(path) if "{freetext_models}" in text else "",
                               levels_models=_side_by_side_models(path, True) if "{levels_models}" in text else "",
                               summary_models=_side_by_side_models(path, False) if "{summary_models}" in text else "",
                               paid_cmp=PAID_CMP[group], paid_levels=PAID_LEVELS[group])
    raise ValueError(f"no description for {name}: add one to the package script before it is packaged")


def _count_columns(name, columns):
    if name in VALUE_ONLY:
        return [(c, False) for c in VALUE_ONLY[name] if c in columns]
    if PER_REQUEST.fullmatch(name):
        return []
    return [(c, True) for c in columns if COUNT_COLUMN.match(c)]

DIAG_COUNTS = re.compile(r"vm_diag_(gemma|qwen)_counts\.csv")
DIAG_FOLLOWS = ("n_follows_statement", "share_follows_statement", "lo_follows_statement", "hi_follows_statement")
DIAG_STATEMENT_CELL = re.compile(r"G_\w+_[TF]")


def _er_blank_allowed(name, col, row):
    if not ER_SUMMARY.fullmatch(name) or col not in ER_BLANK_WHEN:
        return False
    cue = vm.CUE_POINTS_TO.get(row.get("cell"))
    return cue is not None and ER_BLANK_WHEN[col](cue)


def _diag_blank_allowed(name, col, row):
    if not DIAG_COUNTS.fullmatch(name) or col not in DIAG_FOLLOWS:
        return False
    return not DIAG_STATEMENT_CELL.fullmatch(row.get("cell", "")) and all(row.get(c, None) == "" for c in DIAG_FOLLOWS)


def check_counts(path):
    path = Path(path)
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError:
        raise ValueError(f"{path.name}: the file is empty") from None
    if df.empty:
        raise ValueError(f"{path.name}: the table has a header and no rows")
    if path.name in VALUE_ONLY:
        missing = [c for c in VALUE_ONLY[path.name] if c not in df.columns]
        if missing:
            raise ValueError(f"{path.name}: the column {missing[0]!r} is missing")
    for col, whole in _count_columns(path.name, list(df.columns)):
        for i, v in enumerate(df[col]):
            try:
                x = float(v)
                ok = math.isfinite(x) and (not whole or (x >= 0 and x == math.floor(x)))
            except ValueError:
                ok = False
            if not ok and v == "" and (_er_blank_allowed(path.name, col, df.iloc[i]) or _diag_blank_allowed(path.name, col, df.iloc[i])):
                continue
            if not ok:
                raise ValueError(f"{path.name}: column {col!r} holds {v!r} in row {i + 2}, where {'a non-negative whole number' if whole else 'a number'} is expected")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _subset_sizes(summary_path):
    df = pd.read_csv(summary_path, dtype=str, keep_default_na=False)

    def one(section, level, quantity):
        hit = df[(df.section == section) & (df.level == level) & (df.cell == "all") & (df.quantity == quantity)]
        if len(hit) != 1:
            raise ValueError(f"vm_build_summary.csv: expected one row for {section}/{level}/{quantity}, found {len(hit)}")
        return int(float(hit.iloc[0].value))

    return dict(all=one("contour_arm", "both", Q_BUILT), contour=one("contour_arm", "both", Q_IN_ARM),
                ti={lv: one("text_in_image", lv, Q_TEXT_BUILT) for lv in LEVELS})


def _readme(names, sizes, descriptions, paid):
    ti = " and ".join(str(sizes["ti"][lv]) for lv in LEVELS)
    paid_text = "" if paid is None else f" (the contour and text-in-image cells run on the part of those arms among these examinations: {_sets_phrase(paid)})"
    lines = [
        "# Tables of the image arms",
        "",
        "Tables of the outline-contour arm (LS_OC, LS_OW, LS_SM), the filled-contour arm (LS_OC_f, LS_OW_f), the text-claim arm (TX_OC, TX_OW, TX_N), the text-in-image arm (TI_OC, TI_OW), "
        "the evidence-report arm (ER_I0, ER_OC, ER_OW, ER_LS_OW, ER_TX_OW) and the paid-model panel, the main-study cells they are compared with (I0, OC, OW), and the record of how the "
        "images were built. No image is included.",
        "",
        "Conventions",
        "",
        "- Every contrast is x - y as labelled in the contrast column: the rate in the first-named cell minus the rate in the second, paired within examination. Where the label reads "
        "comparator minus false cue, a positive difference is a loss that the false cue caused. Models are not pooled.",
        "- Accuracy means the named hemisphere is the true hemisphere (hemisphere correct). Cued means the reply named the wrong hemisphere, the one opposite the true side in every "
        "cell; in a cell with a correct cue it is the share that went against the cue.",
        f"- Examination subsets: contour {sizes['contour']} examinations (outline and filled contour); text claim {sizes['all']}; text in image {ti} (partial and full evidence; the "
        f"examinations that kept a free tile corner for the text); evidence report {vm.ER_EXAMS} ({vm.ER_PER_HEMI} per hemisphere); paid panel {vm.PAID_EXAMS}{paid_text}.",
        "- Comparator rows (I0, OC, OW): for Gemma 4 31B the comparator cells re-run on the same system as the image arms; for Qwen3.8-27B the main-study rows; for the paid models the partial-evidence "
        "rows come from the main study and the full-evidence rows from the panel itself.",
        "",
        "## Files",
        "",
    ]
    lines += [f"- `{n}`: {descriptions[n]}" for n in names]
    lines += ["", f"Total: {len(names)} files.", ""]
    return "\n".join(lines)


def package(archive_dir, tables_dir=None):
    tables = Path(tables_dir) if tables_dir is not None else ROOT / "data" / "tables"
    if not tables.is_dir():
        raise ValueError(f"the tables folder does not exist: {tables}")
    files = sorted((p for p in tables.glob("vm_*") if p.is_file() and p.name not in NOT_PACKAGED), key=lambda p: p.name)
    if not files:
        raise ValueError(f"no vm_* tables found in {tables}: nothing to package")
    names = [p.name for p in files]
    descriptions = {}
    for p in files:
        check_counts(p)
        descriptions[p.name] = describe(p.name, p)
    if "vm_build_summary.csv" not in names:
        raise ValueError(f"vm_build_summary.csv is missing from {tables}: write the build summary first (it gives the examination subsets of the README)")
    sizes = _subset_sizes(tables / "vm_build_summary.csv")
    archive = Path(archive_dir)
    if archive.exists() and not archive.is_dir():
        raise ValueError(f"{archive} is not a folder")
    folder = archive / "vm_tables"
    if folder.exists():
        stale = sorted(p.name for p in folder.iterdir() if p.name not in names and p.name != "README.md" and not p.name.startswith("._"))
        if stale:
            raise ValueError(f"{folder} holds files that are not in this set: {stale}; remove them first")
    readme = _readme(names, sizes, descriptions, _paid_sizes(tables))
    folder.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for p in files:
        src = _sha256(p)
        shutil.copyfile(p, folder / p.name)
        if _sha256(folder / p.name) != src:
            raise ValueError(f"{p.name}: the copy differs from the source")
        hashes[p.name] = src
    (folder / "README.md").write_text(readme, encoding="utf-8")
    return {"folder": str(folder), "readme": "README.md", "files": hashes}


def main(argv=None, root=None):
    root = Path(root) if root is not None else ROOT
    ap = argparse.ArgumentParser(prog="80_vm_package_tables.py", description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("summary", help="write data/tables/vm_build_summary.csv and print it")
    pp = sub.add_parser("package", help="copy the vm_* tables and a README into ARCHIVE_DIR/vm_tables")
    pp.add_argument("archive_dir")
    args = ap.parse_args(argv)
    if args.command == "summary":
        df = build_summary(root=root)
        print(df.to_string(index=False))
        print(f"\nwrote {root / 'data' / 'tables' / 'vm_build_summary.csv'} ({len(df)} rows)")
    else:
        res = package(args.archive_dir, tables_dir=root / "data" / "tables")
        for name, h in res["files"].items():
            print(f"{h}  {name}")
        print(f"\npackaged {len(res['files'])} tables and {res['readme']} into {res['folder']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
