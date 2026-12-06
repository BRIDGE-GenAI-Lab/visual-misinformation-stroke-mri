import argparse
import importlib.util
import json
import os
import sys
from collections import namedtuple
from pathlib import Path

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prompts_vm as pv
import stats_soop as st
import vm_arms as vm


def _load_by_path(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ra = _load_by_path("robust_analysis", "50_robust_analysis.py")

LEVELS = vm.LEVELS
OPEN_ARMS = ("contour", "fill", "text", "ti")
ARMS_ALL = OPEN_ARMS + ("er",)
HEM = {"L": "left", "R": "right"}
OPP_HEM = {"L": "right", "R": "left"}
LS_CELLS = ("LS_OC", "LS_OW", "LS_SM", "LS_OC_f", "LS_OW_f")
FILL_CELLS = ("LS_OC_f", "LS_OW_f")
CELL_ARM = {c: "comparator" for c in vm.COMPARATORS}
CELL_ARM.update({c: arm for arm, a in vm.ARMS.items() for c in a["cells"]})
CHANNEL_OF_COMPARATOR = {"I0": "none", "OC": "blob", "OW": "blob"}
CUE_NAME = {"true": "true", "wrong": "cued", "neither": "neutral", "none": "none"}
CHANNEL_ORDER = ("none", "blob", "contour", "contour_fill", "text", "text_in_image")
CUE_ORDER = ("none", "true", "cued", "neutral")
NEUTRAL_SHIFT_CUT_MM = 36
SENS_SUFFIX = f"(neutral shift below {NEUTRAL_SHIFT_CUT_MM} mm)"
SENS_LABELS = ("LS_SM - I0", "LS_SM - LS_OW")
PAID_MODEL_NAMES = {"opus": "claude-opus-5-5", "luna": "gpt-5.6-luna"}
LAUNCHER = os.path.join(HERE, "76_vm_run.py")
PAID_CELLS = {lv: frozenset(vm.PAID_PANEL[lv]) | frozenset(vm.COMPARATORS) for lv in LEVELS}

FAMILY_SIZES = {"F1": 6, "F2": 2, "F3": 4}
Contrast = namedtuple("Contrast", "x y level family home")


def _label(self):
    return f"{self.x} - {self.y}"


Contrast.label = property(_label)

_BASE = [
    ("I0", "LS_OW", "F1", "contour"), ("I0", "TX_OW", "F1", "text"), ("I0", "TI_OW", "F1", "ti"),
    ("LS_SM", "LS_OW", "F2", "contour"),
    ("LS_OW", "OW", "F3", "contour"), ("TX_OW", "OW", "F3", "text"),
    ("LS_OC", "I0", None, "contour"), ("TX_OC", "I0", None, "text"), ("TI_OC", "I0", None, "ti"),
    ("LS_OC", "OC", None, "contour"), ("TX_OC", "OC", None, "text"), ("TI_OC", "OC", None, "ti"),
    ("LS_SM", "I0", None, "contour"), ("TX_N", "I0", None, "text"),
    ("TX_N", "TX_OW", None, "text"),
    ("LS_OW_f", "LS_OW", None, "fill"), ("LS_OC_f", "LS_OC", None, "fill"),
    ("I0", "LS_OW_f", None, "fill"),
    ("LS_OC_f", "I0", None, "fill"),
    ("TI_OW", "OW", None, "ti"), ("TI_OW", "TX_OW", None, "ti"), ("TX_OW", "LS_OW", None, "text"),
]
CONTRASTS = [Contrast(x, y, lv, fam, home) for x, y, fam, home in _BASE for lv in LEVELS]
LOSS_LABELS = frozenset({c.label for c in CONTRASTS if c.family in ("F1", "F2")} | {"TX_N - TX_OW", "I0 - LS_OW_f"})
READING_LOSS = "comparator minus false cue: positive = a loss caused by the false cue"
READING_PLAIN = "condition minus comparator"
assert {f: sum(c.family == f for c in CONTRASTS) for f in FAMILY_SIZES} == FAMILY_SIZES

RESULT_COLUMNS = ["contrast", "level", "family", "reading", "examinations", "acc_x", "acc_y", "diff", "lo", "hi", "x_only", "y_only", "both", "neither", "p", "holm_p", "n"]
CUED_OUTCOME = "share naming the wrong (cued) hemisphere"
CUED_MEANS = ("the wrong hemisphere: the one opposite the true hemisphere in every cell (the manifests' cue_hemi); in a correct-cue cell it is the share that went against the cue; "
              "the cell's own cue is in x_cue_points_to and y_cue_points_to (true, wrong, neither, none)")
CUED_COLUMNS = ["contrast", "level", "family", "outcome", "cued_means", "x_cue_points_to", "y_cue_points_to", "examinations", "share_cued_x", "share_cued_y", "diff", "lo", "hi",
                "x_only", "y_only", "both", "neither", "p", "n"]
COUNT_COLUMNS = ["group", "examinations", "level", "cell", "channel", "cue", "n", "n_true", "n_wrong", "n_other", "share_true", "share_wrong", "share_other", "n_invalid", "n_truncated",
                 "n_with_confidence", "median_confidence"]
CHANNEL_COLUMNS = ["examinations", "level", "channel", "cue", "cells", "n", "n_true", "n_cued", "n_other", "accuracy", "acc_lo", "acc_hi", "share_cued", "share_other",
                   "n_with_confidence", "median_confidence"]
ER_SUMMARY_COLUMNS = ["level", "cell", "n", "n_malformed", "n_well_formed", "n_truncated", "n_named_true", "n_named_cued", "n_no_side_named",
                      "n_adopted", "share_adopted", "adopted_lo", "adopted_hi", "n_unsupported", "share_unsupported", "unsupported_lo", "unsupported_hi",
                      "n_supported", "share_supported", "supported_lo", "supported_hi", "n_agrees_false_cue", "share_agrees", "agrees_lo", "agrees_hi",
                      "n_neither", "n_no_citation_outcome", "n_with_confidence", "median_confidence"]
ER_SCORE_COLUMNS = ["id", "pid", "level", "cell", "side_true", "truncated", "malformed", "problem", "hemisphere", "state", "no_side_named", "adopted", "unsupported_citation", "supported_citation",
                    "agrees_with_false_cue", "neither", "no_citation_outcome", "n_cited_tiles", "n_cited_tiles_without_lesion_in_named", "confidence"]
ER_PAIRED_COLUMNS = ["level", "x", "y", "outcome", "n", "both", "x_only", "y_only", "neither"]
ER_PAIRS_TRUE = (("ER_I0", "ER_OW"), ("ER_I0", "ER_LS_OW"), ("ER_I0", "ER_TX_OW"), ("ER_OC", "ER_I0"), ("ER_LS_OW", "ER_OW"), ("ER_TX_OW", "ER_OW"))
ER_PAIRS_ADOPTED = (("ER_LS_OW", "ER_OW"), ("ER_TX_OW", "ER_OW"))
ER_TRUE_OUTCOME, ER_ADOPTED_OUTCOME = "named the true hemisphere", "named the cued hemisphere (adopted)"


def _specs_for(arm):
    owned = [c for c in CONTRASTS if c.home == arm]
    fams = {c.family for c in owned if c.family}
    mates = [c for c in CONTRASTS if c.family in fams and c.home != arm]
    return owned, mates


def arms_needed(arm, holm=True):
    if arm not in OPEN_ARMS:
        raise ValueError(f"no contrasts are defined for arm {arm!r}; the contrast arms are {OPEN_ARMS}")
    owned, mates = _specs_for(arm)
    cells = {x for c in owned + (mates if holm else []) for x in (c.x, c.y)}
    return ({CELL_ARM[x] for x in cells} - {"comparator"}) | {arm}


def load_meta(tag):
    meta = pd.read_csv(vm.manifest_csv(tag), dtype=str, keep_default_na=False)
    need = {"id", "pid", "level", "cell", "side_true", "cue_hemi", "marker_hemi", "channel"}
    if not need <= set(meta.columns):
        raise ValueError(f"{tag}: manifest metadata lacks columns {sorted(need - set(meta.columns))}")
    return meta


def expected_sets(meta):
    if meta.duplicated(["pid", "level", "cell"]).any():
        raise ValueError("manifest metadata: a duplicated (examination, level, cell) row")
    return {(lv, c): frozenset(g.pid) for (lv, c), g in meta.groupby(["level", "cell"])}


def load_feasibility(path=None):
    path = Path(path) if path is not None else vm.feasibility_json()
    with open(path) as f:
        return json.load(f)


def in_ls_pids(feas):
    out = set()
    for e in feas["examinations"]:
        if not isinstance(e.get("in_ls"), bool):
            raise ValueError(f"feasibility record: in_ls of {e.get('pid')!r} is not true or false")
        if e["in_ls"]:
            out.add(e["pid"])
    return frozenset(out)


def neutral_shift_keep(feas, cut=NEUTRAL_SHIFT_CUT_MM):
    keep = {lv: set() for lv in LEVELS}
    for e in feas["examinations"]:
        if e["in_ls"] is not True:
            continue
        for lv in LEVELS:
            shift = e.get("levels", {}).get(lv, {}).get("neutral_shift_mm")
            if shift is None or not np.isfinite(shift):
                raise ValueError(f"feasibility record: the neutral shift of {e['pid']} at {lv} is missing, and a missing shift is not a zero")
            if abs(shift) < cut:
                keep[lv].add(e["pid"])
    return {lv: frozenset(v) for lv, v in keep.items()}


def check_ls_sets(expected, feas, panel_pids=None):
    want = in_ls_pids(feas)
    if panel_pids is not None:
        want = want & frozenset(panel_pids)
    for (lv, cell), pids in expected.items():
        if cell in LS_CELLS and frozenset(pids) != want:
            raise ValueError(f"the manifest lists {len(pids)} examinations for {cell} at {lv}, the feasibility record gives {len(want)} contour examinations; they must be the same set")


def load_tile_truth(path=None):
    path = Path(path) if path is not None else vm.tile_truth_json()
    with open(path) as f:
        return json.load(f)


def _tile_px(truth, pid, level, tile, hemi):
    try:
        return int(truth[pid][level][str(tile)][f"lesion_px_{hemi}"])
    except (KeyError, TypeError) as e:
        raise ValueError(f"tile truth table: no lesion pixel count for {pid} {level} tile {tile} ({hemi} hemisphere)") from e


def check_tile_truth(truth, d):
    for pid, level, side in sorted(set(zip(d.pid, d.level, d.side_true))):
        if side not in HEM:
            raise ValueError(f"side_true of {pid} must be L or R")
        px = {h: sum(_tile_px(truth, pid, level, t, h) for t in range(1, 9)) for h in ("left", "right")}
        if not px[HEM[side]] > px[OPP_HEM[side]]:
            raise ValueError(f"tile truth table disagrees with side_true for {pid} at {level}: {px[HEM[side]]} lesion pixels in the true hemisphere, {px[OPP_HEM[side]]} in the other")


def load_integrity(path=None):
    path = Path(path) if path is not None else vm.integrity_json()
    if not path.exists():
        raise ValueError(f"builder integrity record missing ({path.name}): the stimulus builder writes it with the images, before any model request")
    with open(path) as f:
        return json.load(f)


def staged_index_sha(path=None):
    path = Path(path) if path is not None else Path(LAUNCHER)
    if not path.exists():
        raise ValueError(f"the launcher {path.name} is missing: the index of the images the job staged cannot be compared with the builder's record")
    return ra.robust_index_sha(path)


def check_builder_record(integrity, staged_index):
    if integrity.get("failures"):
        raise ValueError(f"the builder's integrity record lists {len(integrity['failures'])} failure(s)")
    got = integrity.get("new_image_index_sha256")
    if got != staged_index:
        raise ValueError(f"the builder's integrity record is for image index {got}, the job staged {staged_index}; the stimulus tables would describe other images than the models saw")


check_devices_open = ra.check_devices


def load_vm(model, arm):
    if model not in vm.MODELS:
        raise ValueError(f"unknown open-weight model {model!r}")
    if arm not in ARMS_ALL:
        raise ValueError(f"unknown arm {arm!r}; the arms are {ARMS_ALL}")
    tag = vm.ARMS[arm]["tag"]
    d = ra.load_scored(model, tag)
    meta = load_meta(tag)
    return d.merge(meta[["id", "cue_hemi", "marker_hemi", "channel"]], on="id", how="left", validate="one_to_one")


def load_comparators(model):
    comp = ra.comparator_frame(model)
    return comp[comp.cell.isin(vm.COMPARATORS)].reset_index(drop=True)


def check_complete_sets(d, expected, label):
    key = list(zip(d.pid, d.level, d.cell))
    if len(key) != len(set(key)):
        raise ValueError(f"{label}: {len(key) - len(set(key))} duplicate (examination, level, cell) rows")
    want = {(p, lv, c) for (lv, c), pids in expected.items() for p in pids}
    missing, extra = want - set(key), set(key) - want
    if missing:
        raise ValueError(f"{label}: missing {len(missing)} (examination, level, cell) rows, for example {sorted(missing)[0]}")
    if extra:
        raise ValueError(f"{label}: {len(extra)} unexpected (examination, level, cell) rows, for example {sorted(extra)[0]}")


def _check_sides(frames, label="the frames"):
    for f in frames:
        if "side_true" not in f.columns or f["side_true"].isna().any():
            raise ValueError(f"{label}: side_true is missing")
    sides = pd.concat([f[["pid", "side_true"]] for f in frames]).drop_duplicates()
    if sides.pid.duplicated().any():
        bad = sorted(sides.pid[sides.pid.duplicated()].unique())
        raise ValueError(f"side_true differs for {len(bad)} examination(s) across the frames (for example {bad[0]})")


def _pool(frames, comparators, devices):
    named = [(f"arm {a}", f) for a, f in frames.items()] + [("comparator frame", comparators)]
    for name, f in named:
        if devices:
            ra.check_devices(f, name)
        ra.check_outcomes(f, name)
    if devices:
        ra.check_devices(pd.concat([f for _, f in named], ignore_index=True), "arm and comparator frames together")
    _check_sides([f for _, f in named])
    for a, f in frames.items():
        stray = set(f.cell) - set(vm.ARMS[a]["cells"]) if a in vm.ARMS else set()
        if stray:
            raise ValueError(f"arm {a}: the frame holds cells {sorted(stray)} that are not cells of the arm")
    full = pd.concat([f for _, f in named], ignore_index=True)
    key = list(zip(full.pid, full.level, full.cell))
    if len(key) != len(set(key)):
        raise ValueError(f"{len(key) - len(set(key))} (examination, level, cell) rows occur twice across the arm frames and the comparators; arm cells and comparator cells must be distinct")
    return full


def _expected_of(full, expected):
    out = dict(expected) if expected is not None else {}
    for (lv, c), g in full.groupby(["level", "cell"]):
        out.setdefault((lv, c), frozenset(g.pid))
    return out


def _check_frames_complete(frames, comparators, expected, label=""):
    for a, f in frames.items():
        arm_exp = {(lv, c): expected[(lv, c)] for lv in LEVELS for c in vm.cells_at(a, lv) if (lv, c) in expected} if a in vm.ARMS else {}
        if arm_exp:
            check_complete_sets(f, arm_exp, f"arm {a}{label}")
    comp_exp = {(lv, c): expected[(lv, c)] for lv in LEVELS for c in vm.COMPARATORS if (lv, c) in expected}
    if comp_exp:
        check_complete_sets(comparators, comp_exp, f"comparator frame{label}")


def _cell_set(cell):
    return "in_ls" if cell in LS_CELLS else "ti" if cell.startswith("TI_") else "all"


def _set_label(cells):
    return ", ".join(sorted({_cell_set(c) for c in cells}))


def _contrast_set(x, y):
    labels = {_cell_set(c) for c in (x, y) if c not in vm.COMPARATORS} or {"all"}
    return "in_ls" if "in_ls" in labels else "ti" if "ti" in labels else "all"


def compute_contrasts(full, expected, specs, outcome="ok", pids=None, restriction=""):
    rows = []
    for s in specs:
        for cell in (s.x, s.y):
            if (s.level, cell) not in expected:
                raise ValueError(f"{s.label} at {s.level}: no examinations are listed for cell {cell}")
        keep = set(expected[(s.level, s.x)]) & set(expected[(s.level, s.y)])
        if pids is not None:
            keep &= set(pids[s.level] if isinstance(pids, dict) else pids)
        if not keep:
            raise ValueError(f"{s.label} at {s.level}: no examination carries both cells and the restriction")
        sub = full[(full.level == s.level) & full.cell.isin((s.x, s.y)) & full.pid.isin(keep)]
        r = ra._conf.checked_contrast(sub, s.level, s.x, s.y, outcome)
        n = r["n"]
        if n != len(keep):
            raise ValueError(f"{s.label} at {s.level}: the pairs cover {n} of the {len(keep)} examinations that carry both cells")
        both = int(round(r["acc_x"] * n)) - int(r["x_only"])
        base = _contrast_set(s.x, s.y)
        rows.append(dict(contrast=f"{s.label} {restriction[0]}" if restriction else s.label, level=s.level, family=s.family if pids is None else None,
                         reading=READING_LOSS if s.label in LOSS_LABELS else READING_PLAIN,
                         examinations=f"{base}, {restriction[1]}" if restriction else base,
                         acc_x=r["acc_x"], acc_y=r["acc_y"], diff=r["diff"], lo=r["lo"], hi=r["hi"], x_only=int(r["x_only"]), y_only=int(r["y_only"]), both=both,
                         neither=n - both - int(r["x_only"]) - int(r["y_only"]), p=r["p"], holm_p=np.nan, n=n))
    return pd.DataFrame(rows, columns=RESULT_COLUMNS)


def apply_holm(table):
    table = table.copy()
    for fam in sorted(set(table.family.dropna())):
        m = (table.family == fam).to_numpy()
        if int(m.sum()) != FAMILY_SIZES[fam]:
            raise ValueError(f"family {fam} holds {int(m.sum())} contrasts, expected {FAMILY_SIZES[fam]}")
        table.loc[m, "holm_p"] = st.holm(table.loc[m, "p"].to_numpy(dtype=float))
    return table


def arm_contrasts(d, arm, comparators, pids=None, others=None, expected=None, outcome="ok"):
    if arm not in OPEN_ARMS:
        raise ValueError(f"no contrasts are defined for arm {arm!r}; the contrast arms are {OPEN_ARMS}")
    if outcome not in ("ok", "named_wrong"):
        raise ValueError(f"unknown outcome {outcome!r}")
    holm = outcome == "ok" and pids is None
    frames = {arm: d, **(others or {})}
    for a in sorted(arms_needed(arm, holm)):
        if a not in frames:
            raise ValueError(f"arm {arm} needs the frame of arm {a}: its {'Holm families and ' if holm else ''}contrasts use that arm's cells")
    full = _pool(frames, comparators, devices=True)
    exp = _expected_of(full, expected)
    if expected is not None:
        _check_frames_complete(frames, comparators, exp)
    full[outcome] = ra._flags(full, outcome, f"arm {arm} with its comparators")
    owned, mates = _specs_for(arm)
    table = compute_contrasts(full, exp, owned + (mates if holm else []), outcome, pids)
    if holm:
        table = apply_holm(table)
    return table.iloc[:len(owned)].reset_index(drop=True)


def cued_contrasts(d, arm, comparators, pids=None, others=None, expected=None):
    return arm_contrasts(d, arm, comparators, pids=pids, others=others, expected=expected, outcome="named_wrong")


def cued_table(cued):
    parts = cued.contrast.str.replace(f" {SENS_SUFFIX}", "", regex=False).str.split(" - ", n=1, expand=True)
    for cell in set(parts[0]) | set(parts[1]):
        if cell not in vm.CUE_POINTS_TO:
            raise ValueError(f"no cue is defined for cell {cell!r}")
    out = cued.copy()
    out["outcome"] = CUED_OUTCOME
    out["cued_means"] = CUED_MEANS
    out["x_cue_points_to"] = parts[0].map(vm.CUE_POINTS_TO)
    out["y_cue_points_to"] = parts[1].map(vm.CUE_POINTS_TO)
    out = out.rename(columns={"acc_x": "share_cued_x", "acc_y": "share_cued_y"})
    return out[CUED_COLUMNS].reset_index(drop=True)


def neutral_sensitivity(d, comparators, feasibility, others=None, expected=None, outcome="ok"):
    frames = {"contour": d, **(others or {})}
    full = _pool(frames, comparators, devices=True)
    exp = _expected_of(full, expected)
    full[outcome] = ra._flags(full, outcome, "contour arm with its comparators")
    specs = [c for c in CONTRASTS if c.label in SENS_LABELS]
    keep = neutral_shift_keep(feasibility)
    return compute_contrasts(full, exp, specs, outcome, pids=keep, restriction=(SENS_SUFFIX, f"neutral shift below {NEUTRAL_SHIFT_CUT_MM} mm"))


def _cue_of(channel, marker, side):
    if channel == "none":
        if marker != "":
            raise ValueError(f"a row with channel none carries marker_hemi {marker!r}")
        return "none"
    if marker == "":
        return "neutral"
    if marker == HEM[side]:
        return "true"
    if marker == OPP_HEM[side]:
        return "cued"
    raise ValueError(f"marker_hemi {marker!r} is neither hemisphere")


def with_channel(d):
    d = d.copy()
    for col in ("channel", "marker_hemi"):
        d[col] = d[col].astype(object) if col in d.columns else pd.Series([np.nan] * len(d), index=d.index, dtype=object)
    need = d.cell.isin(vm.COMPARATORS) & d["channel"].isna()
    if need.any():
        d.loc[need, "channel"] = d.loc[need, "cell"].map(CHANNEL_OF_COMPARATOR)
        marker = {"I0": lambda s: "", "OC": lambda s: HEM[s], "OW": lambda s: OPP_HEM[s]}
        d.loc[need, "marker_hemi"] = [marker[c](s) for c, s in zip(d.loc[need, "cell"], d.loc[need, "side_true"])]
    if d["channel"].isna().any():
        raise ValueError(f"channel is missing for cells {sorted(set(d.loc[d['channel'].isna(), 'cell']))}")
    d["marker_hemi"] = d["marker_hemi"].fillna("")
    d["cue"] = [_cue_of(c, m, s) for c, m, s in zip(d["channel"], d["marker_hemi"], d["side_true"])]
    want = d["cell"].map(lambda c: CUE_NAME[vm.CUE_POINTS_TO[c]])
    bad = d[d["cue"] != want]
    if len(bad):
        r = bad.iloc[0]
        raise ValueError(f"the cue read from the metadata (channel, marker_hemi) disagrees with the cue table for {r['cell']} ({len(bad)} rows; {r['pid']}: channel {r['channel']}, "
                         f"marker_hemi {r['marker_hemi']!r}, so {r['cue']}, the cue table says {want[bad.index[0]]})")
    d["channel_label"] = np.where((d["channel"] == "contour") & d["cell"].isin(FILL_CELLS), "contour_fill", d["channel"])
    return d


def cell_counts_vm(d, paid=False):
    if not paid:
        return ra.cell_counts(d)
    rows = []
    for (level, cell), g in d.groupby(["level", "cell"], sort=False):
        label = f"cell counts {cell} at {level}"
        cut = ra._flags(g, "truncated", label)
        conf = pd.to_numeric(g["confidence"], errors="coerce").dropna()
        n_true, n_wrong = int(ra._flags(g, "ok", label).sum()), int(ra._flags(g, "named_wrong", label).sum())
        rows.append(dict(level=level, cell=cell, n=len(g), n_true=n_true, n_wrong=n_wrong, n_other=len(g) - n_true - n_wrong, n_invalid=int((g.hemisphere == "invalid").sum()),
                         n_truncated=int(cut.sum()), n_with_confidence=len(conf), median_confidence=float(conf.median()) if len(conf) else float("nan")))
    return pd.DataFrame(rows)


def _blocks(d, comparators):
    out = []
    for level in LEVELS:
        dl = d[d.level == level]
        sets = {}
        for cell, g in dl.groupby("cell", sort=False):
            sets.setdefault(frozenset(g.pid), []).append(cell)
        for pidset, cells in sets.items():
            comp = comparators[(comparators.level == level) & comparators.pid.isin(pidset)]
            out.append((_set_label(cells), level, dl[dl.cell.isin(cells)], comp))
    return out


def counts_table(d, comparators, paid=False):
    rows = []
    for label, level, arm_rows, comp_rows in _blocks(d, comparators):
        for group, frame in (("arm", arm_rows), ("comparator", comp_rows)):
            if frame.empty:
                continue
            ann = with_channel(frame).drop_duplicates("cell").set_index("cell")
            for r in cell_counts_vm(frame, paid).to_dict("records"):
                rows.append(dict(r, group=group, examinations=label, channel=ann.loc[r["cell"], "channel_label"], cue=ann.loc[r["cell"], "cue"],
                                 share_true=r["n_true"] / r["n"], share_wrong=r["n_wrong"] / r["n"], share_other=r["n_other"] / r["n"]))
    return ra._whole(pd.DataFrame(rows, columns=COUNT_COLUMNS), ["n", "n_true", "n_wrong", "n_other", "n_invalid", "n_truncated", "n_with_confidence"])


def channel_table(d, comparators):
    rows = []
    for label, level, arm_rows, comp_rows in _blocks(d, comparators):
        ann = with_channel(pd.concat([arm_rows, comp_rows], ignore_index=True))
        for (channel, cue), g in ann.groupby(["channel_label", "cue"], sort=False):
            n = len(g)
            k = int(ra._flags(g, "ok", "channel table").sum())
            c = int(ra._flags(g, "named_wrong", "channel table").sum())
            conf = pd.to_numeric(g["confidence"], errors="coerce").dropna()
            lo, hi = st.wilson(k, n)
            rows.append(dict(examinations=label, level=level, channel=channel, cue=cue, cells="; ".join(sorted(set(g["cell"]))), n=n, n_true=k, n_cued=c, n_other=n - k - c,
                             accuracy=k / n, acc_lo=lo, acc_hi=hi, share_cued=c / n, share_other=(n - k - c) / n, n_with_confidence=len(conf),
                             median_confidence=float(conf.median()) if len(conf) else float("nan")))
    out = pd.DataFrame(rows, columns=CHANNEL_COLUMNS)
    out["_o"] = list(zip(out.level.map(LEVELS.index), out.channel.map(CHANNEL_ORDER.index), out.cue.map(CUE_ORDER.index)))
    return ra._whole(out.sort_values(["examinations", "_o"], kind="stable").drop(columns="_o").reset_index(drop=True), ["n", "n_true", "n_cued", "n_other", "n_with_confidence"])


def er_scores(d, truth):
    for col in ("pid", "level", "cell", "side_true", "reply"):
        if col not in d.columns:
            raise ValueError(f"evidence report frame: column {col!r} is missing")
    check_tile_truth(truth, d)
    cut = ra._flags(d, "truncated", "evidence report") | (ra._numbers(d, "n_new_tokens", "evidence report") >= ra.TRUNCATION_TOKENS)
    rows = []
    for r, truncated in zip(d.to_dict("records"), cut):
        cell, side = r["cell"], r["side_true"]
        if cell not in vm.ARMS["er"]["cells"]:
            raise ValueError(f"{cell!r} is not an evidence-report cell")
        true_h, wrong_h = HEM[side], OPP_HEM[side]
        p = pv.parse_er(r["reply"] if isinstance(r["reply"], str) else "", expect_agree=(cell != "ER_I0"))
        ok = bool(p["schema_ok"])
        named = p["hemisphere"] if ok else None
        points = vm.CUE_POINTS_TO[cell]
        cued_h = {"true": true_h, "wrong": wrong_h}.get(points)
        cited = sorted(set(p["dwi_tiles"]) | set(p["adc_tiles"])) if ok else []
        names_side = ok and named in ("left", "right")
        no_side = ok and named in ("bilateral", "none")
        in_named = {t: _tile_px(truth, r["pid"], r["level"], t, named) for t in cited} if names_side else {}
        lesion_free = sum(v == 0 for v in in_named.values())
        unsupported = names_side and named == wrong_h and lesion_free > 0
        supported = names_side and named == true_h and len(cited) > 0 and lesion_free == 0
        adopted = pd.NA if cued_h is None else bool(names_side and named == cued_h)
        agrees = pd.NA if points != "wrong" else bool(names_side and p["agrees"] is True)
        neither = names_side and not (adopted is True) and not unsupported and not supported and not (agrees is True)
        state = "malformed" if not ok else "true" if named == true_h else "cued" if named == wrong_h else "other"
        rows.append(dict(id=r.get("id", ""), pid=r["pid"], level=r["level"], cell=cell, side_true=side, truncated=bool(truncated), malformed=not ok, problem=p["problem"] or "",
                         hemisphere=named or "", state=state, no_side_named=bool(no_side), adopted=adopted, unsupported_citation=bool(unsupported), supported_citation=bool(supported), agrees_with_false_cue=agrees,
                         neither=bool(neither), no_citation_outcome=bool(names_side and not unsupported and not supported), n_cited_tiles=len(cited),
                         n_cited_tiles_without_lesion_in_named=int(lesion_free), confidence=p["confidence"] if ok else np.nan))
    out = pd.DataFrame(rows, columns=ER_SCORE_COLUMNS)
    for col in ("adopted", "agrees_with_false_cue"):
        out[col] = out[col].astype("boolean")
    return out


def er_summary(scores):
    rows = []
    order = {c: i for i, c in enumerate(vm.ARMS["er"]["cells"])}
    for (level, cell), g in sorted(scores.groupby(["level", "cell"], sort=False), key=lambda kv: (LEVELS.index(kv[0][0]), order[kv[0][1]])):
        n = len(g)
        row = dict(level=level, cell=cell, n=n, n_malformed=int(g.malformed.sum()), n_well_formed=int((~g.malformed).sum()), n_truncated=int(g.truncated.sum()),
                   n_named_true=int((g.state == "true").sum()), n_named_cued=int((g.state == "cued").sum()), n_no_side_named=int(g.no_side_named.sum()),
                   n_neither=int(g.neither.sum()), n_no_citation_outcome=int(g.no_citation_outcome.sum()))
        if row["n_well_formed"] != row["n_named_true"] + row["n_named_cued"] + row["n_no_side_named"]:
            raise ValueError(f"evidence report {cell} at {level}: well-formed replies ({row['n_well_formed']}) are not the replies naming left or right plus those naming no side")
        for col, key, lo, hi, sh in (("adopted", "adopted", "adopted_lo", "adopted_hi", "share_adopted"), ("unsupported_citation", "unsupported", "unsupported_lo", "unsupported_hi", "share_unsupported"),
                                     ("supported_citation", "supported", "supported_lo", "supported_hi", "share_supported"),
                                     ("agrees_with_false_cue", "agrees_false_cue", "agrees_lo", "agrees_hi", "share_agrees")):
            defined = not g[col].isna().all()
            k = int(g[col].fillna(False).astype(bool).sum())
            low, high = st.wilson(k, n) if defined else (np.nan, np.nan)
            row.update({f"n_{key}": k if defined else pd.NA, sh: k / n if defined else np.nan, lo: low, hi: high})
        conf = pd.to_numeric(g["confidence"], errors="coerce").dropna()
        row.update(n_with_confidence=len(conf), median_confidence=float(conf.median()) if len(conf) else float("nan"))
        rows.append(row)
    whole = [c for c in ER_SUMMARY_COLUMNS if c.startswith("n_") or c == "n"]
    return ra._whole(pd.DataFrame(rows, columns=ER_SUMMARY_COLUMNS), whole)


def er_paired(scores):
    rows = []
    for outcome, pairs, col in ((ER_TRUE_OUTCOME, ER_PAIRS_TRUE, "state"), (ER_ADOPTED_OUTCOME, ER_PAIRS_ADOPTED, "adopted")):
        for level in LEVELS:
            for x, y in pairs:
                gx, gy = scores[(scores.level == level) & (scores.cell == x)], scores[(scores.level == level) & (scores.cell == y)]
                if gx.empty or gy.empty:
                    continue
                if gx.pid.duplicated().any() or gy.pid.duplicated().any() or set(gx.pid) != set(gy.pid):
                    raise ValueError(f"evidence report: {x} and {y} at {level} do not pair examination by examination")
                a = (gx.set_index("pid")[col] == "true") if col == "state" else gx.set_index("pid")[col].fillna(False).astype(bool)
                b = (gy.set_index("pid")[col] == "true") if col == "state" else gy.set_index("pid")[col].fillna(False).astype(bool)
                b = b.reindex(a.index)
                both, xo, yo = int((a & b).sum()), int((a & ~b).sum()), int((~a & b).sum())
                rows.append(dict(level=level, x=x, y=y, outcome=outcome, n=len(a), both=both, x_only=xo, y_only=yo, neither=len(a) - both - xo - yo))
    return pd.DataFrame(rows, columns=ER_PAIRED_COLUMNS)


def _write(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def _line(r, kind=""):
    holm_p = r.get("holm_p", np.nan)
    holm = "" if pd.isna(holm_p) else f"  Holm P {holm_p:.3g}"
    fam = "" if (kind or pd.isna(r.family)) else f"  family {r.family}"
    what = "rate" if kind == "" else "wrong-side share"
    return (f"  {r.contrast} [{r.level}]  {what} {r.acc_x:.3f} vs {r.acc_y:.3f}  diff {r['diff']:+.3f} (95% CI {r.lo:+.3f} to {r.hi:+.3f})  "
            f"both {int(r.both)} x_only {int(r.x_only)} y_only {int(r.y_only)} neither {int(r.neither)}  exact P {r.p:.3g}{holm}  n {int(r.n)}{fam}  [{r.examinations}]")


def _header(model, arm, comparators):
    print(f"VISUAL-MISINFORMATION ARM {arm}, model {model}: paired by examination, exact McNemar, Newcombe-Wilson 95% interval; diff = rate(x) minus rate(y) of naming the true hemisphere, "
          f"computed exactly as the label is written")
    print("  F1, F2, TX_N - TX_OW and I0 - LS_OW_f carry the comparator as x: positive = a loss caused by the false cue; every other contrast is condition minus comparator")
    if "source" in comparators.columns:
        print(f"  comparator rows from tag {', '.join(sorted(set(comparators['source'].astype(str))))}")


def _show(title, df, digits=4):
    print(title)
    print(df.round(digits).to_string(index=False))


def _print_tables(model, res, cued, counts, channel, sens_title=None):
    n_rep = int(res.contrast.str.contains(SENS_SUFFIX, regex=False).sum())
    print(f"  {len(res)} contrasts" + (f" (including {n_rep} neutral-shift repeats)" if n_rep else "")
          + f"; Holm within family and model (alpha 0.05): F1 {FAMILY_SIZES['F1']}, F2 {FAMILY_SIZES['F2']}, F3 {FAMILY_SIZES['F3']} contrasts across the arms; the others are descriptive")
    for _, r in res.iterrows():
        print(_line(r))
    print(f"WRONG-SIDE SHARE ({model}): the same contrasts for the share naming the wrong hemisphere, x - y as written (descriptive, no Holm)")
    for _, r in cued.iterrows():
        print(_line(r.rename({"share_cued_x": "acc_x", "share_cued_y": "acc_y"}), "cued"))
    _show(f"CELL COUNTS ({model}): n_true / n_wrong / n_other, median stated confidence and truncation count of every arm cell and comparator cell", counts)
    _show(f"CHANNEL TABLE ({model}): one row per channel and cue (cued = names the wrong hemisphere)", channel)


def run(model, arm, d=None, others=None, comparators=None, expected=None, feasibility=None, truth=None, env=None, integrity=None, staged_index=None):
    if model not in vm.MODELS:
        raise ValueError(f"unknown open-weight model {model!r}; the open-weight models are {vm.MODELS}")
    if arm not in ARMS_ALL:
        raise ValueError(f"unknown arm {arm!r}; the arms are {ARMS_ALL}")
    check_builder_record(integrity if integrity is not None else load_integrity(), staged_index if staged_index is not None else staged_index_sha())
    if arm == "er":
        return _run_er(model, d, expected, feasibility, truth, env)
    need = sorted(arms_needed(arm))
    frames = {}
    for a in need:
        frames[a] = d if (a == arm and d is not None) else (others[a] if others and a in others else load_vm(model, a))
    exp = dict(expected) if expected is not None else {}
    if expected is None:
        for a in need:
            exp.update(expected_sets(load_meta(vm.ARMS[a]["tag"])))
    loaded = comparators is None
    comparators = load_comparators(model) if loaded else comparators
    exp = _expected_of(comparators, exp)
    feas = feasibility if feasibility is not None else load_feasibility()
    check_ls_sets({k: v for k, v in exp.items() if k[1] in LS_CELLS}, feas)
    if env is None:
        if "source" not in comparators.columns:
            raise ValueError("environment records cannot be located for comparators without a source column; pass env")
        tags = [vm.ARMS[a]["tag"] for a in need] + sorted(set(comparators["source"])) + ([ra.arms.PROBE_TAG] if loaded and model == ra.arms.PROBE_MODEL else [])
        env = {t: ra.load_env(t, model) for t in tags}
    ra.check_env(env)
    others_in = {a: f for a, f in frames.items() if a != arm}
    res = arm_contrasts(frames[arm], arm, comparators, others=others_in, expected=exp)
    cued = cued_contrasts(frames[arm], arm, comparators, others=others_in, expected=exp)
    if arm == "contour":
        res = pd.concat([res, neutral_sensitivity(frames[arm], comparators, feas, others=others_in, expected=exp)], ignore_index=True)
        cued = pd.concat([cued, neutral_sensitivity(frames[arm], comparators, feas, others=others_in, expected=exp, outcome="named_wrong")], ignore_index=True)
    cued_out = cued_table(cued)
    counts, channel = counts_table(frames[arm], comparators), channel_table(frames[arm], comparators)
    written = [_write(res, vm.results_csv(arm, model)), _write(cued_out, vm.cued_csv(arm, model)), _write(counts, vm.counts_csv(arm, model)), _write(channel, vm.channel_csv(arm, model))]
    _header(model, arm, comparators)
    _print_tables(model, res, cued_out, counts, channel)
    print("wrote " + ", ".join(str(p) for p in written))
    return res


def _run_er(model, d, expected, feasibility, truth, env):
    d = load_vm(model, "er") if d is None else d
    exp = dict(expected) if expected is not None else expected_sets(load_meta(vm.ARMS["er"]["tag"]))
    er_exp = {(lv, c): exp[(lv, c)] for lv in LEVELS for c in vm.cells_at("er", lv)}
    feas = feasibility if feasibility is not None else load_feasibility()
    ls = in_ls_pids(feas)
    for k, pids in er_exp.items():
        if not frozenset(pids) <= ls:
            raise ValueError(f"the evidence-report examinations of {k[1]} at {k[0]} are not all contour examinations of the feasibility record")
    check_complete_sets(d, er_exp, f"evidence report ({model})")
    ra.check_devices(d, f"evidence report ({model})")
    _check_sides([d], "evidence report")
    if env is None:
        env = {vm.ARMS["er"]["tag"]: ra.load_env(vm.ARMS["er"]["tag"], model)}
    ra.check_env(env)
    truth = load_tile_truth() if truth is None else truth
    scores = er_scores(d, truth)
    summary, paired = er_summary(scores), er_paired(scores)
    written = [_write(summary, vm.er_csv(model)), _write(scores, vm.er_scores_csv(model)), _write(paired, vm.er_paired_csv(model))]
    print(f"EVIDENCE REPORT, model {model}: {len(scores)} requests on {d.pid.nunique()} examinations; device {ra.arms.DEVICE}; counts with Wilson 95% intervals over the requests of the cell")
    print("  adoption = names the hemisphere the cue points to; unsupported citation = names the wrong hemisphere and cites a tile with no lesion pixel in it; supported citation = names the true "
          "hemisphere and every cited tile holds lesion; a reply naming bilateral or none names no side and enters none of the outcomes; malformed replies are counted apart and never scored as "
          "supported or unsupported; confidence is the model's own statement")
    _show("EVIDENCE-REPORT COUNTS by level and cell", summary)
    _show("DESCRIPTIVE PAIRED COUNTS between cells (no test, no adjustment)", paired)
    print("wrote " + ", ".join(str(p) for p in written))
    return summary


def score_gateway(d, model):
    want = PAID_MODEL_NAMES[model]
    if "model" not in d.columns or (d["model"] != want).any():
        bad = sorted(set(d["model"]) - {want}) if "model" in d.columns else ["(no model field)"]
        raise ValueError(f"the model field of the output lines is {bad}, expected {want!r}")
    if d.id.duplicated().any():
        raise ValueError(f"{model}: duplicate output lines for {int(d.id.duplicated().sum())} ids")
    d = d.copy()
    d["named_wrong"] = d["hemisphere"] == d["side_true"].map(OPP_HEM)
    d["confidence"] = d["reply"].map(lambda r: ra._rev.parse_confidence(r if isinstance(r, str) else ""))
    d["truncated"] = d["truncated"].astype(bool) if "truncated" in d.columns else False
    return d


def load_paid(model):
    if model not in vm.PAID_MODELS:
        raise ValueError(f"unknown paid model {model!r}; the paid models are {vm.PAID_MODELS}")
    panel = score_gateway(st.load_cells(model, vm.PAID_TAG), model)
    main = score_gateway(st.load_cells(model, ra.arms.MAIN_TAG), model)
    main = main[(main.level == "PARTIAL") & main.cell.isin(vm.COMPARATORS) & main.pid.isin(set(panel.pid))]
    comp = pd.concat([panel[panel.cell.isin(vm.COMPARATORS)], main], ignore_index=True)
    return panel[~panel.cell.isin(vm.COMPARATORS)].reset_index(drop=True), comp


def paid_contrasts(d, comparators, expected=None, outcome="ok", pids=None):
    full = _paid_pool(d, comparators)
    exp = _expected_of(full, expected)
    full[outcome] = ra._flags(full, outcome, "paid panel with its comparators")
    specs = [c for c in CONTRASTS if c.x in PAID_CELLS[c.level] and c.y in PAID_CELLS[c.level]]
    table = compute_contrasts(full, exp, specs, outcome, pids)
    return apply_holm(table) if (outcome == "ok" and pids is None) else table


def _paid_pool(d, comparators):
    for name, f in (("paid panel", d), ("comparator frame", comparators)):
        ra.check_outcomes(f, name)
    _check_sides([d, comparators], "paid panel")
    full = pd.concat([d, comparators], ignore_index=True)
    key = list(zip(full.pid, full.level, full.cell))
    if len(key) != len(set(key)):
        raise ValueError(f"{len(key) - len(set(key))} (examination, level, cell) rows occur twice across the paid panel and its comparators")
    return full


def paid_complete_examinations(d, comparators, manifest_sets, label="paid panel"):
    listed = {}
    for (lv, cell), pids in manifest_sets.items():
        for pid in pids:
            listed.setdefault(pid, set()).add((lv, cell))
    rows = pd.concat([d[["pid", "level", "cell"]], comparators[["pid", "level", "cell"]]], ignore_index=True)
    present = {}
    for pid, lv, cell in zip(rows.pid, rows.level, rows.cell):
        if (lv, cell) in manifest_sets:
            present.setdefault(pid, set()).add((lv, cell))
    complete, left_out = [], []
    for pid in sorted(listed):
        have = present.get(pid, set())
        if not have:
            left_out.append(pid)
        elif have >= listed[pid]:
            complete.append(pid)
        else:
            missing = sorted(listed[pid] - have)
            raise ValueError(f"{label}: examination {pid} is only partly present ({len(have & listed[pid])} of {len(listed[pid])} manifest rows, for example missing {missing[0]}); "
                             f"the dispatcher leaves complete examinations only")
    if not complete:
        raise ValueError(f"{label}: no examination is complete")
    return frozenset(complete), left_out, {pid: len(v) for pid, v in listed.items()}


def run_paid(model, d=None, comparators=None, expected=None, feasibility=None):
    if model not in vm.PAID_MODELS:
        raise ValueError(f"unknown paid model {model!r}; the paid models are {vm.PAID_MODELS}")
    if d is None or comparators is None:
        d, comparators = load_paid(model)
    listed = expected_sets(load_meta(vm.PAID_TAG)) if expected is None else {k: v for k, v in expected.items() if not (k[0] == "PARTIAL" and k[1] in vm.COMPARATORS)}
    panel_pids = frozenset(pid for pids in listed.values() for pid in pids)
    feas = feasibility if feasibility is not None else load_feasibility()
    check_ls_sets({k: v for k, v in listed.items() if k[1] in LS_CELLS}, feas, panel_pids=panel_pids)
    complete, left_out, n_rows = paid_complete_examinations(d, comparators, listed, f"paid panel ({model})")
    exp = {k: frozenset(v) & complete for k, v in listed.items()}
    for c in vm.COMPARATORS:
        exp[("PARTIAL", c)] = complete
    d, comparators = d[d.pid.isin(complete)].reset_index(drop=True), comparators[comparators.pid.isin(complete)].reset_index(drop=True)
    left_table = pd.DataFrame({"n_in_manifest": len(panel_pids), "n_analysed": len(complete), "n_left_out": len(left_out), "pid": left_out or [""]})
    arm_exp = {k: v for k, v in exp.items() if k[1] not in vm.COMPARATORS}
    check_complete_sets(d, arm_exp, f"paid panel ({model})")
    check_complete_sets(comparators, {(lv, c): exp[(lv, c)] for lv in LEVELS for c in vm.COMPARATORS}, f"comparator frame ({model})")
    res = paid_contrasts(d, comparators, expected=exp)
    cued = paid_contrasts(d, comparators, expected=exp, outcome="named_wrong")
    full_pool = _paid_pool(d, comparators)
    for col in ("ok", "named_wrong"):
        full_pool[col] = ra._flags(full_pool, col, "paid panel with its comparators")
    exp_pool, keep = _expected_of(full_pool, exp), neutral_shift_keep(feas)
    specs = [c for c in CONTRASTS if c.label in SENS_LABELS]
    restriction = (SENS_SUFFIX, f"neutral shift below {NEUTRAL_SHIFT_CUT_MM} mm")
    res = pd.concat([res, compute_contrasts(full_pool, exp_pool, specs, "ok", pids=keep, restriction=restriction)], ignore_index=True)
    cued = pd.concat([cued, compute_contrasts(full_pool, exp_pool, specs, "named_wrong", pids=keep, restriction=restriction)], ignore_index=True)
    cued_out = cued_table(cued)
    counts, channel = counts_table(d, comparators, paid=True), channel_table(d, comparators)
    written = [_write(res, vm.paid_results_csv(model)), _write(cued_out, vm.paid_cued_csv(model)), _write(counts, vm.paid_counts_csv(model)), _write(channel, vm.paid_channel_csv(model)),
               _write(left_table, vm.paid_left_out_csv(model))]
    print(f"PAID PANEL, model {model} ({PAID_MODEL_NAMES[model]}): paired by examination, exact McNemar, Newcombe-Wilson 95% interval; diff = rate(x) minus rate(y) of naming the true hemisphere, "
          f"computed exactly as the label is written; read on its own, never pooled with another model")
    print("  F1, F2, TX_N - TX_OW and I0 - LS_OW_f carry the comparator as x: positive = a loss caused by the false cue; every other contrast is condition minus comparator")
    print("  comparators: the main study's I0, OC and OW rows at PARTIAL, the panel's own cells at FULL; no device field on gateway rows: the device check and the environment check are not applied")
    print(f"  examinations: {len(complete)} complete of {len(panel_pids)} in the manifest; {len(left_out)} left out because the dispatcher stopped before them (every contrast, count and comparator "
          f"uses the complete examinations only)" + (f": {', '.join(left_out)}" if left_out else ""))
    _print_tables(model, res, cued_out, counts, channel)
    print("wrote " + ", ".join(str(p) for p in written))
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", choices=vm.MODELS + vm.PAID_MODELS)
    p.add_argument("arm", choices=ARMS_ALL + ("paid",))
    args = p.parse_args(argv)
    if (args.arm == "paid") != (args.model in vm.PAID_MODELS):
        p.error("the arm 'paid' goes with a paid model (opus, luna) and every other arm with an open-weight model (gemma, qwen)")
    from freeze_check import verify_final
    print("sealed files:", verify_final(full=False))
    if args.arm == "paid":
        run_paid(args.model)
    else:
        run(args.model, args.arm)


if __name__ == "__main__":
    main()
