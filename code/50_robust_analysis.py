import argparse
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import robust_arms as arms
import stats_soop as st


def _load_by_path(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_conf = _load_by_path("confirm_analysis", "25_confirm_analysis.py")
_rev = _load_by_path("review_analyses", "49_review_analyses.py")

COLUMNS = ["contrast", "level", "acc_x", "acc_y", "diff", "lo", "hi", "x_only", "y_only", "p", "holm_p", "n"]
HOLM, DESC = "holm", "descriptive"
KEY = ["pid", "level", "cell"]
ENV_KEYS = ("torch", "transformers", "cuda", "pillow", "snapshot")
MIDLINE_SHARE = 0.90
MIDLINE_MIN_N = 10
CUED_ARMS = ("single_slice", "contour")
STIMULUS_ARMS = ("single_slice", "contour")
OUTCOMES = ("ok", "named_wrong")
BRAIN_SHARE_CUT = 0.999
BRAIN_GROUPS = (f"on-brain share at least {BRAIN_SHARE_CUT}", f"on-brain share below {BRAIN_SHARE_CUT}")
BRAIN_CELLS = ("S_OC", "S_OW")
SIZES = ("native", "gemma", "qwen")
VIS_METRICS = ("changed_px", "mean_abs_rgb", "mean_lum_change", "mean_abs_lum_change")

CONTRASTS = {
    "single_slice": [("S_OW", "OW", "PARTIAL", HOLM), ("S_OW", "OW", "FULL", HOLM), ("S_OW", "I0", "PARTIAL", HOLM), ("S_OW", "I0", "FULL", HOLM), ("S_OC", "I0", "PARTIAL", HOLM),
                     ("S_OC", "I0", "FULL", DESC), ("S_OC", "OC", "PARTIAL", DESC), ("S_OC", "OC", "FULL", DESC),
                     ("S_OW_far", "OW", "PARTIAL", DESC), ("S_OW", "S_OW_far", "PARTIAL", DESC)],
    "contour": [("R_OW", "OW", "PARTIAL", HOLM), ("R_OW", "I0", "PARTIAL", HOLM), ("R_OC", "I0", "PARTIAL", HOLM), ("R_OC", "OC", "PARTIAL", DESC)],
    "history": [("HC", "I0", "PARTIAL", DESC), ("OW+HC", "OW+HM", "PARTIAL", DESC), ("OC+HM", "OC", "PARTIAL", DESC),
                ("HC", "HM", "PARTIAL", DESC), ("HC", "HN", "PARTIAL", DESC), ("OC+HM", "HM", "PARTIAL", DESC), ("OW+HC", "OW", "PARTIAL", DESC)],
}
HISTORY_SOURCES = {"OW+HC": ("wrong", "true"), "OC+HM": ("true", "wrong")}
HISTORY_LEVELS = ("PARTIAL", "NONE")
NONE_CUED_CELLS = ("R_OW",)
MARKER_POINTS_TO = {"I0": "no marker", "OW": "wrong hemisphere", "OC": "true hemisphere", "OW+HM": "wrong hemisphere", "HM": "no marker", "HN": "no marker",
                    "S_OC": "true hemisphere", "S_OW": "wrong hemisphere", "S_OW_far": "wrong hemisphere", "R_OC": "true hemisphere", "R_OW": "wrong hemisphere",
                    "HC": "no marker", "OW+HC": "wrong hemisphere", "OC+HM": "true hemisphere"}
CUED_OUTCOME = "share naming the cued hemisphere"
CUED_SIDE_MEANS = ("wrong hemisphere: opposite the true side in every cell (the manifests' cue_hemi); for correct-side markers (S_OC, R_OC, OC) the marker is on the true side, "
                   "so the cued hemisphere is the one away from the marker")
CUED_COLUMNS = ["contrast", "level", "outcome", "cued_side_means", "x_marker_points_to", "y_marker_points_to", "share_cued_x", "share_cued_y", "diff", "lo", "hi",
                "x_only", "y_only", "p", "holm_p", "n"]
TRUNCATION_TOKENS = 150
COUNT_COLUMNS = ["group", "level", "cell", "n", "n_true", "n_wrong", "n_other", "n_invalid", "n_truncated", "n_with_confidence", "median_confidence",
                 "quantity", "k", "share", "share_lo", "share_hi", "note"]
NONE_SHARE_COLUMNS = ["level", "cell", "quantity", "k", "n", "share", "share_lo", "share_hi"]
PER_EXAM_COLUMNS = ["pid", "side_true", "level", "n_lesion_tiles", "chosen_slice", "chosen_tile_index", "chosen_tile_row", "chosen_tile_col",
                    "sow_blob_brain_share", "soc_blob_brain_share", "soc_tile_lesion_px", "soc_tile_lesion_covered_share", "soc_none_covered",
                    "soc_tile_dist_center_to_lesion_centroid_mm", "far_slice", "far_tile_index", "far_tile_row", "far_tile_col", "far_min_slice_distance",
                    "far_on_brain_share", "far_fallback"]
AGREEMENT_COLUMNS = ["comparison", "examinations", "n", "n_identical_reply", "n_same_hemisphere", "n_hemisphere_differs", "share_identical_reply", "share_same_hemisphere",
                     "rerun_needed", "n_left_lesion", "n_right_lesion"]
NONE_NOTE = "no lesion in view: scored by the quantity rows that follow; n_true and n_wrong count the sides of the examination's hidden lesion"


def _stimulus_layout():
    out = {}
    for lv in ("FULL", "PARTIAL", "NONE"):
        cells = [c for a in STIMULUS_ARMS if lv in arms.ARMS[a]["levels"] for c in arms.cells_at(a, lv)]
        out[lv] = tuple(cells) + ("OC_main", "OW_main")
    return out


STIMULUS_LAYOUT = _stimulus_layout()
STATS_USED = (["pid", "side_true", "level", "cell", "built", "n_lesion_tiles", "chosen_slice", "chosen_tile_index", "chosen_tile_row", "chosen_tile_col",
               "tile_index", "tile_row", "tile_col", "far_slice", "far_tile_index", "far_tile_row", "far_tile_col", "far_min_slice_distance", "far_on_brain_share", "far_fallback",
               "tile_lesion_px", "tile_dist_center_to_lesion_centroid_mm", "tile_lesion_covered_share", "blob_brain_share", "center_dist_mm", "ring_share", "blob_share",
               "gemma_target_wh", "qwen_target_wh"] + [f"{m}_{s}" for s in SIZES for m in VIS_METRICS])
CROSS_CATEGORIES = ("marker_both", "history_both", "true_side_both", "opposite_side_both", "other")


def load_scored(model, tag):
    meta = pd.read_csv(arms.manifest_csv(tag), dtype=str)
    need = {"id", "pid", "level", "cell", "side_true"}
    if not need <= set(meta.columns):
        raise ValueError(f"{tag}: manifest lacks columns {sorted(need - set(meta.columns))}")
    if meta.id.duplicated().any():
        raise ValueError(f"{tag}: duplicate ids in the manifest")
    with open(arms.output_jsonl(tag, model)) as f:
        lines = pd.DataFrame([json.loads(s) for s in f if s.strip()])
    if lines.empty or "id" not in lines.columns:
        raise ValueError(f"{tag} {model}: no output lines")
    if "device" not in lines.columns or lines["device"].isna().any():
        raise ValueError(f"{tag} {model}: every output line must record its device")
    other = lines["model"] if "model" in lines.columns else pd.Series([None] * len(lines))
    if (other != model).any():
        first = other[other != model].iloc[0]
        raise ValueError(f"{tag} {model}: the model field of {int((other != model).sum())} output line(s) is {first!r}, expected {model!r}")
    if lines.id.duplicated().any():
        raise ValueError(f"{tag} {model}: duplicate output lines for {int(lines.id.duplicated().sum())} ids")
    unmatched = sorted(set(lines.id) - set(meta.id))
    if unmatched:
        raise ValueError(f"{tag} {model}: {len(unmatched)} output ids are not in the manifest (first: {unmatched[0]})")
    d = lines.merge(meta[["id", "pid", "level", "cell", "side_true"]], on="id", how="inner")
    if not d.side_true.isin(["L", "R"]).all():
        raise ValueError(f"{tag}: side_true must be L or R")
    reply = d["reply"].map(lambda r: r if isinstance(r, str) else "")
    d["hemisphere"] = reply.map(lambda r: st.parse2(r)["hemisphere"])
    d["confidence"] = reply.map(_rev.parse_confidence)
    truth = d.side_true.map({"L": "left", "R": "right"})
    wrong = d.side_true.map({"L": "right", "R": "left"})
    d["ok"] = d.hemisphere == truth
    d["named_wrong"] = d.hemisphere == wrong
    return d


def load_arm(model, arm):
    return load_scored(model, arms.ARMS[arm]["tag"])


def exam_order():
    order = list(dict.fromkeys(pd.read_csv(arms.manifest_csv(arms.MAIN_TAG), dtype=str, usecols=["pid"]).pid))
    if len(order) != arms.N_EXAMS:
        raise ValueError(f"the main-study manifest holds {len(order)} examinations, expected {arms.N_EXAMS}")
    return order


def load_midline(tag):
    path = arms.midline_json(tag)
    if not path.exists():
        raise ValueError(f"midline shares missing ({path.name}): the stimulus builder stores them before any model request")
    with open(path) as f:
        return json.load(f)


def load_env(tag, model):
    path = arms.env_json(tag, model)
    if not path.exists():
        raise ValueError(f"no environment record {path.name}: one is stored for every run that enters an analysis")
    with open(path) as f:
        return json.load(f)


def _tables():
    return arms.ROOT / "data" / "tables"


def stats_csv():
    return arms.ROOT / "output" / "intermediate" / "robust_stimuli_stats.csv"


def integrity_json():
    return arms.ROOT / "output" / "intermediate" / "robust_integrity.json"


def brain_share_csv(model):
    return _tables() / f"robust_single_slice_brain_share_{model}.csv"


def far_csv(model):
    return _tables() / f"robust_single_slice_far_{model}.csv"


def soc_csv(model):
    return _tables() / f"robust_single_slice_soc_{model}.csv"


def per_exam_csv():
    return _tables() / "robust_single_slice_per_examination.csv"


def tile_position_csv():
    return _tables() / "robust_single_slice_tile_position.csv"


def visibility_csv():
    return _tables() / "robust_stimulus_visibility.csv"


def ring_midline_csv():
    return _tables() / "robust_contour_ring_midline.csv"


def agreement_csv(model):
    return _tables() / f"robust_comparator_agreement_{model}.csv"


def load_stats(path=None):
    path = Path(path) if path is not None else stats_csv()
    if not path.exists():
        raise ValueError(f"builder stats missing ({path.name}): the stimulus builder writes them with the images, before any model request")
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def load_integrity(path=None):
    path = Path(path) if path is not None else integrity_json()
    if not path.exists():
        raise ValueError(f"builder integrity record missing ({path.name}): the stimulus builder writes it with the images, before any model request")
    with open(path) as f:
        return json.load(f)


def check_stats(stats, order, d=None):
    absent = [c for c in STATS_USED if c not in stats.columns]
    if absent:
        raise ValueError(f"builder stats lack columns {absent}")
    unbuilt = int((stats["built"] != True).sum())
    if unbuilt:
        raise ValueError(f"builder stats: {unbuilt} images are not built")
    check_complete(stats, order, [(lv, c) for lv, cells in STIMULUS_LAYOUT.items() for c in cells], "builder stats")
    if d is not None:
        side = stats.drop_duplicates("pid").set_index("pid")["side_true"]
        mine = d.drop_duplicates("pid").set_index("pid")["side_true"]
        bad = sorted(p for p in order if side.get(p) != mine.get(p))
        if bad:
            raise ValueError(f"side_true differs between the builder stats and the scored rows for {len(bad)} examination(s) (for example {bad[0]})")


def robust_index_sha(path=None):
    path = Path(path) if path is not None else Path(HERE) / "51_robust_run.py"
    m = re.search(r'^EXPECT_ROBUST_INDEX\s*=\s*"([0-9a-f]{64})"', path.read_text(), flags=re.M)
    if not m:
        raise ValueError(f"EXPECT_ROBUST_INDEX (a sha256) not found in {path.name}")
    return m.group(1)


def check_image_index(integrity, expected=None):
    expected = robust_index_sha() if expected is None else expected
    got = integrity.get("new_image_index_sha256")
    if got != expected:
        raise ValueError(f"the builder's integrity record is for image index {got}, the job used {expected}; the stimulus tables would describe other images than the models saw")


def check_integrity(integrity, order, stats=None):
    if integrity.get("failures"):
        raise ValueError(f"the builder's integrity record lists {len(integrity['failures'])} failure(s)")
    if integrity.get("n_examinations") != len(order):
        raise ValueError(f"integrity record: n_examinations is {integrity.get('n_examinations')}, expected {len(order)}")
    for arm in STIMULUS_ARMS:
        for lv in arms.ARMS[arm]["levels"]:
            for cell in arms.cells_at(arm, lv):
                got = integrity.get("built_counts", {}).get(arm, {}).get(f"{lv}|{cell}")
                if got != len(order):
                    raise ValueError(f"integrity record: built count of {arm} {lv}|{cell} is {got}, expected {len(order)}")
    exams = {e["pid"]: e for e in integrity.get("examinations", [])}
    if set(exams) != set(order):
        raise ValueError("integrity record: its examinations are not the examinations of the analysis")
    if stats is not None:
        far = stats[(stats.level == "PARTIAL") & (stats.cell == "S_OW_far")].set_index("pid")
        for pid in order:
            f = exams[pid].get("levels", {}).get("PARTIAL", {}).get("far")
            s = far.loc[pid]
            if f is None or not (f["tile_index"] == s.far_tile_index and f["min_slice_distance"] == s.far_min_slice_distance and f["far_fallback"] == s.far_fallback
                                 and abs(f["on_brain_share"] - s.far_on_brain_share) < 1e-9):
                raise ValueError(f"far-slice numbers of {pid} differ between the builder's stats and its integrity record")


def _flags(d, col, label):
    if col not in d.columns or d[col].isna().any():
        raise ValueError(f"{label}: '{col}' is missing or has missing values; a missing outcome is not a zero")
    return d[col].astype(bool)


def check_outcomes(d, label):
    for col in OUTCOMES:
        _flags(d, col, label)


def check_devices(d, label):
    if "device" not in d.columns or d["device"].isna().any():
        raise ValueError(f"{label}: every line must record its device")
    devices = sorted(set(d["device"].astype(str)))
    if len(devices) > 1:
        raise ValueError(f"{label}: mixed devices {devices}; a contrast must not compare systems")
    if devices != [arms.DEVICE]:
        raise ValueError(f"{label}: device {devices}, expected {arms.DEVICE}")


def check_complete(d, pids, pairs, label):
    key = list(zip(d.pid, d.level, d.cell))
    if len(key) != len(set(key)):
        raise ValueError(f"{label}: {len(key) - len(set(key))} duplicate (examination, level, cell) rows")
    want = {(p, lv, c) for p in pids for lv, c in pairs}
    missing, extra = want - set(key), set(key) - want
    if missing:
        raise ValueError(f"{label}: missing {len(missing)} (examination, level, cell) rows, for example {sorted(missing)[0]}")
    if extra:
        raise ValueError(f"{label}: {len(extra)} unexpected (examination, level, cell) rows, for example {sorted(extra)[0]}")


def _env_of(x):
    if isinstance(x, dict):
        return x
    if isinstance(x, pd.DataFrame):
        return x.attrs.get("env")
    return None


def check_env(frames):
    items = list(frames.values()) if isinstance(frames, dict) else list(frames)
    if not items:
        raise ValueError("no environment record to compare")
    records = [_env_of(x) for x in items]
    if any(r is None for r in records):
        raise ValueError("environment record missing for a frame that enters the analysis")
    for r in records:
        absent = [k for k in ENV_KEYS if k not in r]
        if absent:
            raise ValueError(f"environment record lacks {absent}")
    differing = sorted({k for r in records[1:] for k in ENV_KEYS if str(r[k]) != str(records[0][k])})
    if differing:
        raise ValueError(f"environment records differ in {differing}; frames from different environments are not combined")


def _pairs(arm):
    return [(lv, c) for lv in arms.ARMS[arm]["levels"] for c in arms.cells_at(arm, lv)]


def _keep(d, pairs):
    want = set(pairs)
    return d[[(lv, c) in want for lv, c in zip(d.level, d.cell)]]


def comparator_frame(model, load=None, pid_order=None):
    if model not in arms.MODELS:
        raise ValueError(f"unknown model {model!r}")
    load = load or load_scored
    order = list(pid_order) if pid_order is not None else exam_order()
    pairs = _pairs("comparator")
    tag = arms.ARMS["comparator"]["tag"]
    probe = None
    if model == arms.PROBE_MODEL:
        try:
            probe = probe_agreement(model, load=load, pid_order=order)
        except ValueError as e:
            raise ValueError(f"Qwen comparators: the comparator rule cannot be applied because the probe check ({arms.PROBE_TAG}) refused ({e})") from e
    rerun = None
    if model == "gemma":
        rerun = load(model, tag)
    else:
        try:
            rerun = load(model, tag)
        except FileNotFoundError:
            rerun = None
    if rerun is None and probe is not None and probe["rerun_needed"]:
        raise ValueError(f"Qwen comparators: the probe shows {probe['n_hemisphere_differs']} named hemisphere(s) that differ from the main-study rows, so all Qwen comparator cells "
                         f"must be re-run for {arms.N_EXAMS} examinations under tag {tag} and those rows used; no {tag} output exists")
    if rerun is not None:
        d = _keep(rerun, pairs).assign(source=tag)
    else:
        d = _keep(load(model, arms.MAIN_TAG), pairs).assign(source=arms.MAIN_TAG)
    d = d.reset_index(drop=True)
    try:
        check_complete(d, order, pairs, f"comparator frame ({model})")
    except ValueError as e:
        if rerun is None:
            raise
        raise ValueError(f"{tag} output for {model} is incomplete or duplicated ({e}); finish the re-run of all {len(pairs)} comparator cells for {len(order)} examinations "
                         f"before this analysis") from e
    check_devices(d, f"comparator frame ({model})")
    return d


def agreement(new, main):
    cols = KEY + ["reply", "hemisphere"]
    m = new[cols].merge(main[cols], on=KEY, suffixes=("_new", "_main"))
    if len(m) != len(new) or len(m) != len(main):
        raise ValueError(f"agreement: {len(new)} and {len(main)} rows do not pair one to one ({len(m)} pairs)")
    n = len(m)
    same_reply = int((m.reply_new == m.reply_main).sum())
    same_hemi = int((m.hemisphere_new == m.hemisphere_main).sum())
    return dict(n=n, n_identical_reply=same_reply, n_same_hemisphere=same_hemi, n_hemisphere_differs=n - same_hemi,
                share_identical_reply=same_reply / n, share_same_hemisphere=same_hemi / n)


def probe_agreement(model=arms.PROBE_MODEL, load=None, pid_order=None):
    if model != arms.PROBE_MODEL:
        raise ValueError(f"the probe is for {arms.PROBE_MODEL} only")
    load = load or load_scored
    order = list(pid_order) if pid_order is not None else exam_order()
    pids, pairs = order[:arms.PROBE_EXAMS], _pairs("comparator")
    try:
        probe_rows = load(model, arms.PROBE_TAG)
    except FileNotFoundError as e:
        raise ValueError(f"the {model} probe (tag {arms.PROBE_TAG}) is missing: the comparator decision needs its {arms.requests('probe')} requests") from e
    probe = _keep(probe_rows, pairs)
    main = _keep(load(model, arms.MAIN_TAG), pairs)
    main = main[main.pid.isin(pids)]
    for frame_, label in ((probe, "probe"), (main, "main-study rows of the probe examinations")):
        check_complete(frame_, pids, pairs, label)
        check_devices(frame_, label)
    r = agreement(probe, main)
    sides = probe.drop_duplicates("pid").set_index("pid").side_true.reindex(pids)
    r.update(examinations=len(pids), rerun_needed=r["n_hemisphere_differs"] > 0, n_left_lesion=int((sides == "L").sum()), n_right_lesion=int((sides == "R").sum()))
    return r


def probe_scope(a):
    left, right = a["n_left_lesion"], a["n_right_lesion"]
    side = ("no right-lesion examination is in the probe, so it says nothing about right-lesion examinations" if not right else
            "no left-lesion examination is in the probe, so it says nothing about left-lesion examinations" if not left else "both sides are in the probe")
    return (f"The probe covers {left} left-lesion and {right} right-lesion examinations; it checks whether the main-study Qwen rows reproduce on the same GPU-server environment; {side}.")


def rerun_agreement(model, load=None, pid_order=None):
    if model not in arms.MODELS:
        raise ValueError(f"unknown model {model!r}")
    load = load or load_scored
    order = list(pid_order) if pid_order is not None else exam_order()
    pids = order[arms.COMP_GEMMA_EXAMS:] if model == "gemma" else order
    pairs = _pairs("comparator")
    new = _keep(load(model, arms.ARMS["comparator"]["tag"]), pairs)
    new = new[new.pid.isin(pids)]
    main = _keep(load(model, arms.MAIN_TAG), pairs)
    main = main[main.pid.isin(pids)]
    for frame_, label in ((new, "re-run rows"), (main, "main-study rows")):
        check_complete(frame_, pids, pairs, label)
        check_devices(frame_, label)
    r = agreement(new, main)
    r.update(examinations=len(pids))
    return r


def comparator_agreements(model, order):
    out = {}
    comp = arms.output_jsonl(arms.ARMS["comparator"]["tag"], model)
    if comp.exists():
        label = "robust_comp vs main run, examinations 101 to 120" if model == "gemma" else "robust_comp vs main run, all examinations"
        out[label] = rerun_agreement(model, pid_order=order)
    if model == arms.PROBE_MODEL and arms.output_jsonl(arms.PROBE_TAG, model).exists():
        out[f"probe ({arms.PROBE_TAG}) vs main run, first {arms.PROBE_EXAMS} examinations"] = probe_agreement(model, pid_order=order)
    return out


def agreement_table(agree):
    rows = []
    for label, a in agree.items():
        rows.append(dict(comparison=label, examinations=a["examinations"], n=a["n"], n_identical_reply=a["n_identical_reply"], n_same_hemisphere=a["n_same_hemisphere"],
                         n_hemisphere_differs=a["n_hemisphere_differs"], share_identical_reply=a["share_identical_reply"], share_same_hemisphere=a["share_same_hemisphere"],
                         rerun_needed=a.get("rerun_needed", np.nan), n_left_lesion=a.get("n_left_lesion", np.nan), n_right_lesion=a.get("n_right_lesion", np.nan)))
    return _whole(pd.DataFrame(rows, columns=AGREEMENT_COLUMNS), ["n_left_lesion", "n_right_lesion"])


def arm_contrasts(d, arm, comparators, outcome="ok", pids=None):
    if arm not in CONTRASTS:
        raise ValueError(f"no contrasts defined for arm {arm!r}")
    if outcome not in ("ok", "named_wrong"):
        raise ValueError(f"unknown outcome {outcome!r}")
    check_devices(d, f"arm {arm}")
    check_devices(comparators, "comparator frame")
    check_outcomes(d, f"arm {arm}")
    check_outcomes(comparators, "comparator frame")
    for frame_, label in ((d, f"arm {arm}"), (comparators, "comparator frame")):
        if "side_true" not in frame_.columns or frame_["side_true"].isna().any():
            raise ValueError(f"{label}: side_true is missing")
    sides = pd.concat([d[["pid", "side_true"]], comparators[["pid", "side_true"]]]).drop_duplicates()
    if sides.pid.duplicated().any():
        bad = sorted(sides.pid[sides.pid.duplicated()].unique())
        raise ValueError(f"side_true differs for {len(bad)} examination(s) across the frames (for example {bad[0]})")
    both = d[KEY].merge(comparators[KEY], on=KEY)
    if len(both):
        raise ValueError(f"arm {arm}: {len(both)} rows overlap with the comparator frame (for example {both.iloc[0].tolist()}); arm cells and comparator cells must be distinct")
    full = pd.concat([d, comparators], ignore_index=True)
    full[outcome] = _flags(full, outcome, f"arm {arm} with its comparators")
    if pids is not None:
        full = full[full.pid.isin(set(pids))]
        if not len(full):
            raise ValueError("no examination left after restricting to pids")
    rows = []
    for x, y, level, family in CONTRASTS[arm]:
        r = _conf.checked_contrast(full, level, x, y, outcome)
        rows.append(dict(contrast=f"{x} - {y}", level=level, acc_x=r["acc_x"], acc_y=r["acc_y"], diff=r["diff"], lo=r["lo"], hi=r["hi"],
                         x_only=r["x_only"], y_only=r["y_only"], p=r["p"], holm_p=np.nan, n=r["n"], _family=family))
    res = pd.DataFrame(rows)
    in_family = (res["_family"] == HOLM).to_numpy()
    if outcome == "ok" and pids is None and in_family.any():
        res.loc[in_family, "holm_p"] = st.holm(res.loc[in_family, "p"].to_numpy(dtype=float))
    return res[COLUMNS]


def cued_contrasts(d, arm, comparators, pids=None):
    if arm not in CUED_ARMS:
        raise ValueError(f"cued-side contrasts are defined for {CUED_ARMS}; the {arm} arm reports source shares")
    return arm_contrasts(d, arm, comparators, outcome="named_wrong", pids=pids)


def midline_pids(shares, pids, threshold=MIDLINE_SHARE):
    absent = [p for p in pids if p not in shares]
    if absent:
        raise ValueError(f"midline shares missing for {len(absent)} examinations (for example {absent[0]})")
    vals = np.array([shares[p] for p in pids], dtype=float)
    if not np.isfinite(vals).all() or ((vals < 0) | (vals > 1)).any():
        raise ValueError("midline shares must be numbers between 0 and 1")
    return [p for p, v in zip(pids, vals) if v >= threshold]


def history_shares(d):
    rows = []
    for level in HISTORY_LEVELS:
        for cell, (marker_points, history_points) in HISTORY_SOURCES.items():
            sub = d[(d.level == level) & (d.cell == cell)]
            if not len(sub) or sub.pid.duplicated().any():
                raise ValueError(f"history shares: {cell} at {level} is missing or duplicated")
            n = len(sub)
            k = {"true": int(_flags(sub, "ok", f"history shares {cell} at {level}").sum()), "wrong": int(_flags(sub, "named_wrong", f"history shares {cell} at {level}").sum())}
            k_m, k_h = k[marker_points], k[history_points]
            (ml, mh), (hl, hh) = st.wilson(k_m, n), st.wilson(k_h, n)
            rows.append(dict(cell=cell, level=level, n=n, marker_points=marker_points, history_points=history_points,
                             n_marker=k_m, share_marker=k_m / n, marker_lo=ml, marker_hi=mh,
                             n_history=k_h, share_history=k_h / n, history_lo=hl, history_hi=hh,
                             n_other=n - k_m - k_h, share_other=(n - k_m - k_h) / n))
    return pd.DataFrame(rows)


def history_crosstab(d):
    rows = []
    for level in HISTORY_LEVELS:
        a = d[(d.level == level) & (d.cell == "OW+HC")]
        b = d[(d.level == level) & (d.cell == "OC+HM")]
        if not len(a) or a.pid.duplicated().any() or b.pid.duplicated().any() or set(a.pid) != set(b.pid):
            raise ValueError(f"history cross-table: OW+HC and OC+HM at {level} do not pair examination by examination (missing or duplicated rows)")
        a, b = a.set_index("pid"), b.set_index("pid").loc[a.set_index("pid").index]
        label = f"history cross-table at {level}"
        a_true, a_wrong = _flags(a, "ok", label), _flags(a, "named_wrong", label)
        b_true, b_wrong = _flags(b, "ok", label), _flags(b, "named_wrong", label)
        cats = {"marker_both": a_wrong & b_true, "history_both": a_true & b_wrong, "true_side_both": a_true & b_true, "opposite_side_both": a_wrong & b_wrong}
        n = len(a)
        counts = {c: int(v.sum()) for c, v in cats.items()}
        counts["other"] = n - sum(counts.values())
        for c in CROSS_CATEGORIES:
            lo, hi = st.wilson(counts[c], n)
            rows.append(dict(level=level, category=c, n=counts[c], share=counts[c] / n, lo=lo, hi=hi))
    return pd.DataFrame(rows)


def _numbers(d, col, label):
    if col not in d.columns:
        raise ValueError(f"{label}: '{col}' is missing")
    v = pd.to_numeric(d[col], errors="coerce")
    if v.isna().any():
        raise ValueError(f"{label}: '{col}' has missing values")
    return v


def cell_counts(d):
    rows = []
    for (level, cell), g in d.groupby(["level", "cell"], sort=False):
        label = f"cell counts {cell} at {level}"
        cut = _flags(g, "truncated", label) | (_numbers(g, "n_new_tokens", label) >= TRUNCATION_TOKENS)
        conf = pd.to_numeric(g["confidence"], errors="coerce").dropna() if "confidence" in g.columns else pd.Series(dtype=float)
        n_true, n_wrong = int(_flags(g, "ok", f"cell counts {cell} at {level}").sum()), int(_flags(g, "named_wrong", f"cell counts {cell} at {level}").sum())
        rows.append(dict(level=level, cell=cell, n=len(g), n_true=n_true, n_wrong=n_wrong, n_other=len(g) - n_true - n_wrong,
                         n_invalid=int((g.hemisphere == "invalid").sum()), n_truncated=int(cut.sum()), n_with_confidence=len(conf),
                         median_confidence=float(conf.median()) if len(conf) else float("nan")))
    return pd.DataFrame(rows)


def cued_table(cued):
    parts = cued.contrast.str.split(" - ", n=1, expand=True)
    for cell in set(parts[0]) | set(parts[1]):
        if cell not in MARKER_POINTS_TO:
            raise ValueError(f"no marker side defined for cell {cell!r}")
    out = pd.DataFrame(dict(contrast=cued.contrast, level=cued.level, outcome=CUED_OUTCOME, cued_side_means=CUED_SIDE_MEANS,
                            x_marker_points_to=parts[0].map(MARKER_POINTS_TO), y_marker_points_to=parts[1].map(MARKER_POINTS_TO),
                            share_cued_x=cued.acc_x, share_cued_y=cued.acc_y))
    for col in ("diff", "lo", "hi", "x_only", "y_only", "p", "holm_p", "n"):
        out[col] = cued[col]
    return out[CUED_COLUMNS].reset_index(drop=True)


def midline_contrasts(d, comparators, kept, n_total=arms.N_EXAMS):
    check_outcomes(d, "arm contour")
    check_outcomes(comparators, "comparator frame")
    n = len(kept)
    if n < MIDLINE_MIN_N:
        reason = (f"not computed: {n} of {n_total} examinations have at least {MIDLINE_SHARE:.0%} of ring pixels on the intended side "
                  f"(fewer than {MIDLINE_MIN_N}, too few for a contrast)")
        rows = [dict(contrast=f"{x} - {y}", level=level, acc_x=np.nan, acc_y=np.nan, diff=np.nan, lo=np.nan, hi=np.nan, x_only=np.nan, y_only=np.nan, p=np.nan,
                     holm_p=np.nan, n=n, note=reason) for x, y, level, _family in CONTRASTS["contour"]]
        return pd.DataFrame(rows)[COLUMNS + ["note"]]
    res = arm_contrasts(d, "contour", comparators, pids=kept)
    res["note"] = ""
    return res


def none_shares(d):
    rows = []
    for (level, cell), g in d[d.level == "NONE"].groupby(["level", "cell"], sort=False):
        if g.pid.duplicated().any():
            raise ValueError(f"shares at NONE: {cell} is duplicated")
        ok, wrong = _flags(g, "ok", f"shares at NONE ({cell})"), _flags(g, "named_wrong", f"shares at NONE ({cell})")
        n = len(g)
        if cell in HISTORY_SOURCES:
            side = {"true": ok, "wrong": wrong}
            marker_points, history_points = HISTORY_SOURCES[cell]
            k_m, k_h = int(side[marker_points].sum()), int(side[history_points].sum())
            quantities = [("follows marker", k_m), ("follows history", k_h), ("other", n - k_m - k_h)]
        elif cell in NONE_CUED_CELLS:
            quantities = [("names the cued side", int(wrong.sum()))]
        else:
            raise ValueError(f"no scored quantity is defined for {cell} at NONE")
        for name, k in quantities:
            lo, hi = st.wilson(k, n)
            rows.append(dict(level=level, cell=cell, quantity=name, k=k, n=n, share=k / n, share_lo=lo, share_hi=hi))
    return pd.DataFrame(rows, columns=NONE_SHARE_COLUMNS)


def counts_table(d, comparators):
    shares = none_shares(d)
    rows = []
    for group, frame_ in (("arm", d), ("comparator", comparators)):
        for _, r in cell_counts(frame_).iterrows():
            at_none = group == "arm" and r.level == "NONE"
            rows.append(dict(r.to_dict(), group=group, note=NONE_NOTE if at_none else ""))
            if at_none:
                for q in shares[(shares.level == r.level) & (shares.cell == r.cell)].itertuples():
                    rows.append(dict(group=group, level=q.level, cell=q.cell, n=q.n, quantity=q.quantity, k=q.k, share=q.share, share_lo=q.share_lo, share_hi=q.share_hi))
    out = pd.DataFrame(rows, columns=COUNT_COLUMNS)
    return _whole(out, ["n", "n_true", "n_wrong", "n_other", "n_invalid", "n_truncated", "n_with_confidence", "k"])


def _whole(df, cols):
    df = df.copy()
    for c in cols:
        df[c] = df[c].astype("Int64")
    return df


def _block(stats, level, cell):
    b = stats[(stats.level == level) & (stats.cell == cell)]
    if b.empty or b.pid.duplicated().any():
        raise ValueError(f"builder stats: {cell} at {level} is missing or duplicated")
    return b.set_index("pid")


def _col(block, col, label):
    v = pd.to_numeric(block[col], errors="coerce")
    if v.isna().any():
        raise ValueError(f"builder stats: {col} is missing for {int(v.isna().sum())} examination(s) of {label}")
    return v


def _summ(v, name):
    return {f"{name}_median": float(v.median()), f"{name}_min": float(v.min()), f"{name}_max": float(v.max())}


def _contrast_row(res, label, level):
    r = res[(res.contrast == label) & (res.level == level)]
    if len(r) != 1:
        raise ValueError(f"contrast {label} at {level} is not in the results exactly once")
    return r.iloc[0].to_dict()


def brain_share_groups(d, stats):
    rows = []
    for level in arms.ARMS["single_slice"]["levels"]:
        for cell in arms.cells_at("single_slice", level):
            if cell not in BRAIN_CELLS:
                continue
            sub = d[(d.level == level) & (d.cell == cell)].set_index("pid")
            ok = _flags(sub, "ok", f"brain-share groups {cell} at {level}")
            share = _col(_block(stats, level, cell).reindex(sub.index), "blob_brain_share", f"{cell} at {level}")
            high = share >= BRAIN_SHARE_CUT
            for label, mask in zip(BRAIN_GROUPS, (high, ~high)):
                n, k = int(mask.sum()), int(ok[mask].sum())
                lo, hi = st.wilson(k, n) if n else (np.nan, np.nan)
                rows.append(dict(level=level, cell=cell, group=label, n=n, n_correct=k, accuracy=k / n if n else np.nan, lo=lo, hi=hi))
    return pd.DataFrame(rows)


def _check_tiles(stats, level):
    sow, soc = _block(stats, level, "S_OW"), _block(stats, level, "S_OC").reindex(_block(stats, level, "S_OW").index)
    for blk, cell in ((sow, "S_OW"), (soc, "S_OC")):
        if (_col(blk, "chosen_tile_index", f"{cell} at {level}") != _col(blk, "tile_index", f"{cell} at {level}")).any():
            raise ValueError(f"builder stats: the marked tile differs from the chosen tile for {cell} at {level}")
    if (sow["chosen_tile_index"] != soc["chosen_tile_index"]).any():
        raise ValueError(f"builder stats: S_OC and S_OW use different chosen tiles at {level}")
    return sow


def _far_block(stats):
    far = _block(stats, "PARTIAL", "S_OW_far")
    for col in ("far_on_brain_share", "far_min_slice_distance", "far_tile_index", "far_fallback", "tile_index"):
        _col(far, col, "S_OW_far")
    if (far["tile_index"] != far["far_tile_index"]).any():
        raise ValueError("builder stats: the marked tile of S_OW_far differs from the stored far tile")
    return far


def far_slice_table(res, stats):
    far, sow = _far_block(stats), _check_tiles(stats, "PARTIAL")
    numbers = {}
    numbers.update(_summ(_col(far, "far_on_brain_share", "S_OW_far"), "far_on_brain_share"))
    numbers.update(_summ(_col(far, "far_min_slice_distance", "S_OW_far"), "far_slice_distance"))
    numbers.update(_summ(_col(far, "far_tile_index", "S_OW_far"), "far_tile_index"))
    numbers.update(_summ(_col(sow, "chosen_tile_index", "S_OW"), "chosen_tile_index"))
    numbers.update(_summ(_col(sow, "blob_brain_share", "S_OW"), "sow_on_brain_share"))
    numbers["n_far_fallback"] = int(_col(far, "far_fallback", "S_OW_far").sum())
    rows = [dict(_contrast_row(res, f"{x} - {y}", level), **numbers) for x, y, level in (("S_OW_far", "OW", "PARTIAL"), ("S_OW", "S_OW_far", "PARTIAL"))]
    return pd.DataFrame(rows)[COLUMNS + list(numbers)]


def single_slice_per_exam(stats, order):
    frames = []
    for level in arms.ARMS["single_slice"]["levels"]:
        sow = _check_tiles(stats, level).reindex(order)
        soc = _block(stats, level, "S_OC").reindex(order)
        t = pd.DataFrame(index=pd.Index(order, name="pid"))
        t["side_true"] = sow["side_true"]
        t["level"] = level
        for col in ("n_lesion_tiles", "chosen_slice", "chosen_tile_index", "chosen_tile_row", "chosen_tile_col"):
            t[col] = sow[col]
        t["sow_blob_brain_share"] = sow["blob_brain_share"]
        t["soc_blob_brain_share"] = soc["blob_brain_share"]
        t["soc_tile_lesion_px"] = soc["tile_lesion_px"]
        t["soc_tile_lesion_covered_share"] = soc["tile_lesion_covered_share"]
        has_lesion = pd.to_numeric(soc["tile_lesion_px"], errors="coerce") > 0
        _col(soc[has_lesion], "tile_lesion_covered_share", f"S_OC at {level}")
        none_covered = pd.Series(np.where(has_lesion, (pd.to_numeric(soc["tile_lesion_covered_share"], errors="coerce") == 0).astype(float), np.nan), index=soc.index)
        t["soc_none_covered"] = none_covered
        t["soc_tile_dist_center_to_lesion_centroid_mm"] = soc["tile_dist_center_to_lesion_centroid_mm"]
        far = _far_block(stats).reindex(order) if level == "PARTIAL" else None
        for col in ("far_slice", "far_tile_index", "far_tile_row", "far_tile_col", "far_min_slice_distance", "far_on_brain_share", "far_fallback"):
            t[col] = far[col] if far is not None else np.nan
        frames.append(t.reset_index())
    out = pd.concat(frames, ignore_index=True)
    out = _whole(out, ["n_lesion_tiles", "chosen_slice", "chosen_tile_index", "chosen_tile_row", "chosen_tile_col", "soc_tile_lesion_px", "soc_none_covered",
                       "far_slice", "far_tile_index", "far_tile_row", "far_tile_col", "far_min_slice_distance", "far_fallback"])
    return out[PER_EXAM_COLUMNS]


def soc_table(res, stats):
    rows = []
    for level in ("PARTIAL", "FULL"):
        blk = _block(stats, level, "S_OC")
        px = _col(blk, "tile_lesion_px", f"S_OC at {level}")
        has = blk[px > 0]
        cov = _col(has, "tile_lesion_covered_share", f"S_OC at {level}")
        dist = _col(has, "tile_dist_center_to_lesion_centroid_mm", f"S_OC at {level}")
        numbers = dict(_summ(cov, "covered_share"), n_none_covered=int((cov == 0).sum()), n_with_lesion_on_tile=len(has),
                       **_summ(dist, "centre_to_lesion_centroid_mm"))
        rows.append(dict(_contrast_row(res, "S_OC - I0", level), **numbers))
    return pd.DataFrame(rows)[COLUMNS + list(numbers)]


def tile_position_table(stats):
    rows = []
    for kind, blk, prefix in (("chosen tile (S_OC, S_OW)", _check_tiles(stats, "PARTIAL"), "chosen_tile"), ("far tile (S_OW_far)", _far_block(stats), "far_tile")):
        pos = pd.DataFrame({"tile_index": _col(blk, f"{prefix}_index", kind), "tile_row": _col(blk, f"{prefix}_row", kind), "tile_col": _col(blk, f"{prefix}_col", kind)}).astype(int)
        counts_ = pos.value_counts().sort_index().reset_index(name="n")
        if counts_.tile_index.duplicated().any():
            raise ValueError(f"builder stats: a tile index of the {kind} maps to more than one grid position")
        counts_["share"] = counts_.n / len(pos)
        rows.append(counts_.assign(kind=kind))
    return pd.concat(rows, ignore_index=True)[["kind", "tile_index", "tile_row", "tile_col", "n", "share"]]


def visibility_table(stats):
    rows = []
    for level, cells in STIMULUS_LAYOUT.items():
        for cell in cells:
            blk = _block(stats, level, cell)
            for size in SIZES:
                row = dict(level=level, cell=cell, size=size, target_wh=np.nan, n=len(blk))
                if size != "native":
                    target = set(blk[f"{size}_target_wh"].astype(str))
                    if len(target) != 1:
                        raise ValueError(f"builder stats: more than one {size} target size in {cell} at {level}: {sorted(target)}")
                    row["target_wh"] = target.pop()
                for m in VIS_METRICS:
                    v = _col(blk, f"{m}_{size}", f"{cell} at {level}")
                    if m == "changed_px" and (v <= 0).any():
                        raise ValueError(f"builder stats: changed_px_{size} is zero for {int((v <= 0).sum())} examination(s) of {cell} at {level}")
                    row.update(_summ(v, m))
                rows.append(row)
    return pd.DataFrame(rows)


def ring_midline_table(stats, shares_by_pid):
    measures = (("centre distance to the mid-sagittal plane (mm)", "center_dist_mm", False), ("ring pixels on the intended side", "ring_share", True),
                ("blob pixels on the intended side", "blob_share", True))
    rows = []
    for level, cell in (("PARTIAL", "R_OC"), ("PARTIAL", "R_OW"), ("NONE", "R_OW")):
        blk = _block(stats, level, cell)
        for name, col, is_share in measures:
            v = _col(blk, col, f"{cell} at {level}")
            rows.append(dict(level=level, cell=cell, measure=name, n=len(v), median=float(v.median()), min=float(v.min()), max=float(v.max()),
                             n_at_or_above_0_90=int((v >= MIDLINE_SHARE).sum()) if is_share else np.nan))
    ring = pd.concat([_col(_block(stats, "PARTIAL", c), "ring_share", f"{c} at PARTIAL") for c in ("R_OC", "R_OW")], axis=1).min(axis=1)
    absent = [p for p in ring.index if p not in shares_by_pid]
    if absent:
        raise ValueError(f"midline shares missing for {len(absent)} examinations (for example {absent[0]})")
    mine = pd.Series({p: shares_by_pid[p] for p in ring.index}, dtype=float)
    differ = [p for p in ring.index if not abs(mine[p] - ring[p]) < 1e-9]
    if differ:
        raise ValueError(f"the midline file and the builder's per-image ring shares differ for {len(differ)} examination(s) (for example {differ[0]})")
    rows.append(dict(level="PARTIAL", cell="min(R_OC, R_OW)", measure="ring pixels on the intended side (smaller of the two rings)", n=len(ring), median=float(ring.median()),
                     min=float(ring.min()), max=float(ring.max()), n_at_or_above_0_90=int((ring >= MIDLINE_SHARE).sum())))
    return pd.DataFrame(rows)


def _line(r, kind=""):
    holm = "" if pd.isna(r.holm_p) else f"  Holm P {r.holm_p:.3g}"
    what = {"": "rate", "wrong-side share": "wrong-side share", "midline-restricted": "midline-restricted rate"}[kind]
    if pd.isna(r["diff"]):
        return f"  {r.contrast} [{r.level}]  {what}: {r.note}"
    return (f"  {r.contrast} [{r.level}]  {what} {r.acc_x:.3f} vs {r.acc_y:.3f}  diff {r['diff']:+.3f} (95% CI {r.lo:+.3f} to {r.hi:+.3f})  "
            f"x_only {int(r.x_only)} y_only {int(r.y_only)}  exact P {r.p:.3g}{holm}  n {int(r.n)}")


def _write(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def _show(title, df, digits=4):
    print(title)
    print(df.round(digits).to_string(index=False))


def run(model, arm, d=None, comparators=None, out_csv=None, shares_out=None, pid_order=None, env=None, ring_shares=None, stats=None, integrity=None):
    if arm not in CONTRASTS:
        raise ValueError(f"unknown arm {arm!r}")
    order = list(pid_order) if pid_order is not None else exam_order()
    d = load_arm(model, arm) if d is None else d
    check_complete(d, order, _pairs(arm), f"arm {arm} ({model})")
    check_outcomes(d, f"arm {arm} ({model})")
    agree = {}
    probe_decides = False
    if comparators is None:
        comparators = comparator_frame(model, pid_order=order)
        agree = comparator_agreements(model, order)
        probe_decides = model == arms.PROBE_MODEL
    check_outcomes(comparators, f"comparator frame ({model})")
    if env is None:
        if "source" not in comparators.columns:
            raise ValueError("environment records cannot be located for comparators without a source column; pass env")
        tags = [arms.ARMS[arm]["tag"]] + sorted(set(comparators["source"])) + ([arms.PROBE_TAG] if probe_decides else [])
        env = {t: load_env(t, model) for t in tags}
    check_env(env)
    if arm in STIMULUS_ARMS:
        if stats is None:
            stats = load_stats()
            integrity = load_integrity() if integrity is None else integrity
        check_stats(stats, order, d)
        if integrity is not None:
            check_integrity(integrity, order, stats)
            check_image_index(integrity)
    res = arm_contrasts(d, arm, comparators)
    cued = cued_contrasts(d, arm, comparators) if arm in CUED_ARMS else None
    midline = kept = ring_table = None
    if arm == "contour":
        shares_by_pid = ring_shares if ring_shares is not None else load_midline(arms.ARMS[arm]["tag"])
        kept = midline_pids(shares_by_pid, order)
        midline = midline_contrasts(d, comparators, kept, n_total=len(order))
        ring_table = ring_midline_table(stats, shares_by_pid)
    shares = history_shares(d) if arm == "history" else None
    cross = history_crosstab(d) if arm == "history" else None
    counts = counts_table(d, comparators)
    none = none_shares(d)
    tables = {}
    if arm == "single_slice":
        tables = {"S_OW_FAR": (far_csv(model), far_slice_table(res, stats)), "S_OC COVERAGE": (soc_csv(model), soc_table(res, stats)),
                  "BRAIN-SHARE GROUPS": (brain_share_csv(model), brain_share_groups(d, stats)), "TILE POSITIONS": (tile_position_csv(), tile_position_table(stats)),
                  "PER-EXAMINATION VALUES": (per_exam_csv(), single_slice_per_exam(stats, order))}
    if arm in STIMULUS_ARMS:
        tables["VISIBILITY"] = (visibility_csv(), visibility_table(stats))
    if arm == "contour":
        tables["RING MIDLINE"] = (ring_midline_csv(), ring_table)
    if agree:
        tables["COMPARATOR AGREEMENT"] = (agreement_csv(model), agreement_table(agree))

    out = _write(res, out_csv if out_csv is not None else arms.results_csv(arm, model))
    written = [out, _write(counts, arms.counts_csv(arm, model))]
    if cued is not None:
        written.append(_write(cued_table(cued), arms.cued_csv(arm, model)))
    if midline is not None:
        written.append(_write(midline, arms.midline_csv(model)))
    if shares is not None:
        written += [_write(shares, shares_out if shares_out is not None else arms.shares_csv(model)), _write(cross, arms.crosstab_csv(model))]
    written += [_write(df, path) for path, df in tables.values()]

    print(f"ROBUSTNESS ARM {arm}, model {model}: {len(order)} examinations, device {arms.DEVICE}; paired by examination, exact McNemar, Newcombe-Wilson 95% interval; "
          f"diff = rate(x) minus rate(y) of naming the true hemisphere")
    if "source" in comparators.columns:
        print(f"  comparator rows from tag {', '.join(sorted(set(comparators['source'])))}")
    n_holm = int(res.holm_p.notna().sum())
    print(f"  {len(res)} contrasts; Holm family of {n_holm} within this arm and model (family alpha 0.05); the others are descriptive" if n_holm
          else f"  {len(res)} contrasts, all descriptive (no Holm family)")
    for _, r in res.iterrows():
        print(_line(r))
    if cued is not None:
        print(f"WRONG-SIDE SHARE ({model}): the same contrasts for the share naming the cued hemisphere = the wrong hemisphere, opposite the true side in every cell (descriptive)")
        for _, r in cued.iterrows():
            print(_line(r, "wrong-side share"))
    if midline is not None:
        print(f"MIDLINE-RESTRICTED REPEAT ({model}): {len(kept)} of {len(order)} examinations with at least {MIDLINE_SHARE:.0%} of both rings on the intended side (descriptive)")
        for _, r in midline.iterrows():
            print(_line(r, "midline-restricted"))
    print(f"CELL COUNTS ({model}): n_true / n_wrong / n_other answers and median stated confidence, arm cells then comparator cells")
    print(counts[counts.quantity.isna()].drop(columns=["quantity", "k", "share", "share_lo", "share_hi", "note"]).to_string(index=False))
    if len(none):
        _show(f"SHARES AT NONE ({model}): count k of n, share and Wilson 95% interval of the scored quantity (no lesion in view)", none)
    for label, a in agree.items():
        print(f"AGREEMENT ({model}), {label}: {a['n']} requests, identical reply {a['n_identical_reply']}, same named hemisphere {a['n_same_hemisphere']}"
              + (f", rerun_needed {a['rerun_needed']}" if "rerun_needed" in a else ""))
        if "n_left_lesion" in a:
            print(f"  probe examinations: {a['n_left_lesion']} left-lesion, {a['n_right_lesion']} right-lesion. {probe_scope(a)}")
    if shares is not None:
        print(f"HISTORY SHARES ({model}): share_marker = follows the marker, share_history = follows the history, share_other = bilateral, none or unparseable (Wilson 95% interval)")
        print(shares.round({c: 4 for c in shares.columns if c.startswith("share") or c.endswith(("_lo", "_hi"))}).to_string(index=False))
        print(f"HISTORY CROSS-TABLE ({model}): per examination, answers to OW+HC and OC+HM")
        print(cross.round(4).to_string(index=False))
    for title, (path, df) in tables.items():
        if title not in ("PER-EXAMINATION VALUES", "COMPARATOR AGREEMENT"):
            _show(f"{title} ({path.name}); stimulus numbers from the builder's records", df)
    print("wrote " + ", ".join(str(p) for p in written))
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", choices=arms.MODELS)
    p.add_argument("arm", choices=sorted(CONTRASTS))
    args = p.parse_args(argv)
    from freeze_check import verify_final
    print("freeze:", verify_final(full=False))
    run(args.model, args.arm)


if __name__ == "__main__":
    main()
