import argparse
import csv
import importlib.util
import io
import json
import math
import os
import stat
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import isles_external as IE


def _load_by_path(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


N = _load_by_path("vmd_feasibility_for_the_isles_count", "90_vmd_feasibility.py")
A = N.A
F = N.F
V = N.V
D = N.D
S = N.S
R = V.R

ROOT = Path(HERE).parent
LEVELS = ("PARTIAL", "FULL")
STAGES = ("loaded", "lesion_mask", "lesion_size", "orientation", "window_partial", "window_full", "correct_contour", "false_contour", "neutral_contour", "pair_clearance",
          "lesion_rule")
CONTOUR_STAGE = "neutral_contour"
DUAL_STAGE = "lesion_rule"
MIN_VALID_DUAL = 15
MIN_LESION_ML = S.MIN_VOL_ML
PARTIAL_BAND = (S.PART_LO, S.PART_HI)
FULL_MIN = S.FULL_MIN
TARGET_SPACING_MM = (2.0, 2.0, 6.0)
SMALL_CELL = 10
ARM_TAG = "vmd_isl"
RUN_DIR_NAME = "isles_vmd_sealed"
LICENCE_FILE = "LICENCE_ISLES_2024.txt"
LICENCE_NOTE = (
    "ISLES 2024 data licence note (CC BY-NC-SA 4.0)\n\n"
    "The images in this folder are derived from the ISLES 2024 public training release (https://zenodo.org/records/17652035; publication https://doi.org/10.1148/ryai.250603).\n"
    "ISLES 2024 is distributed under the licence CC BY-NC-SA 4.0 (Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International, "
    "https://creativecommons.org/licenses/by-nc-sa/4.0/).\n\n"
    "Terms that follow the images: attribution to the ISLES 2024 authors and data resource, non-commercial use only, and share-alike (derived material carries the same licence).\n"
    "The cases carry no patient identifiers.\n\n"
    "The images here are derivatives (resampled to 2 x 2 x 6 mm, with contours drawn on the displayed tiles) made by the arm tagged vmd_isl. Nobody opens them; the analysis "
    "reads the model replies and the count files.\n")
LICENCE_PHRASES = ("CC BY-NC-SA 4.0", "ISLES 2024")
PER_LEVEL_KEYS = ("window", "displayed_side", "correct", "false", "neutral_published", "neutral_replaced", "pair_false", "lesion_rule")
DEFAULT_PATHS = dict(integrity=ROOT / "output" / "images" / "isles27_sealed" / "integrity.json", data_dir=ROOT / "data" / "isles24_linkage",
                     json=ROOT / "output" / "intermediate" / "vmd_isles_feasibility.json", table=ROOT / "data" / "tables" / "vm_isles_feasibility_summary.csv",
                     run_dir=ROOT / "output" / "images" / RUN_DIR_NAME)
NOTE_KEY = f"counts of 1 to {SMALL_CELL - 1} are printed as <{SMALL_CELL}"


def window_in_band(level, vlaf):
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}, got {level!r}")
    if vlaf is None:
        return False
    if level == "PARTIAL":
        return bool(PARTIAL_BAND[0] <= vlaf <= PARTIAL_BAND[1])
    return bool(vlaf >= FULL_MIN)


def lesion_ml(mask, zooms):
    return float(np.asarray(mask).astype(bool).sum()) * float(np.prod(zooms)) / 1000.0


def lesion_size_ok(ml):
    return bool(ml >= MIN_LESION_ML)


def _lr_code(affine):
    codes = tuple(nib.aff2axcodes(affine))
    lr = [c for c in codes if c in ("L", "R")]
    return codes, (lr[0] if len(lr) == 1 else None)


def _centroid_index(b):
    n = float(b.sum())
    if n == 0:
        return None
    return np.array([float((np.arange(b.shape[a]) * b.sum(axis=tuple(x for x in range(3) if x != a))).sum()) / n for a in range(3)])


def _volume(img):
    d = np.asarray(img.dataobj)
    return d[..., 0] if d.ndim == 4 else d


def world_side(dwi_img, mask_img):
    dd = _volume(dwi_img).astype(np.float32)
    mm = _volume(mask_img) > 0
    pos = dd[dd > 0]
    if pos.size == 0 or not mm.any():
        return None
    brain = dd > 0.35 * np.percentile(pos, 90)
    xl = float(nib.affines.apply_affine(mask_img.affine, _centroid_index(mm))[0])
    xb = float(nib.affines.apply_affine(dwi_img.affine, _centroid_index(brain))[0])
    if xl == xb:
        return None
    return "R" if xl > xb else "L"


def orientation_numbers(dwi_img, adc_img, mask_img):
    imgs = dict(dwi=dwi_img, adc=adc_img, mask=mask_img)
    axcodes, lr = {}, {}
    for k, im in imgs.items():
        axcodes[k], lr[k] = _lr_code(im.affine)
    return dict(world_side=world_side(dwi_img, mask_img), axcodes=axcodes, lr_codes=lr, lr_agree=bool(all(c is not None for c in lr.values()) and len(set(lr.values())) == 1))


def orientation_check(recorded_side, numbers, occlusion_side=None, displayed_side_ok=None):
    if recorded_side not in ("L", "R"):
        raise ValueError(f"the recorded side must be 'L' or 'R', got {recorded_side!r}")
    reasons = []
    ws = numbers.get("world_side")
    if ws is None:
        reasons.append("no_world_side")
    elif ws != recorded_side:
        reasons.append("world_side_differs")
    codes = list((numbers.get("lr_codes") or {}).values())
    if not codes or any(c is None for c in codes):
        reasons.append("no_lr_axis")
    elif len(set(codes)) != 1:
        reasons.append("axes_disagree")
    if occlusion_side is not None:
        if occlusion_side not in ("L", "R"):
            raise ValueError(f"the occlusion side must be 'L' or 'R', got {occlusion_side!r}")
        if occlusion_side != recorded_side:
            reasons.append("occlusion_side_differs")
    for lvl in LEVELS:
        if (displayed_side_ok or {}).get(lvl) is False:
            reasons.append(f"displayed_side_{lvl}")
    return dict(ok=not reasons, reasons=reasons)


def read_case_list(integrity_path):
    d = json.loads(Path(A.refuse_image_path(integrity_path)).read_text())
    accepted = d.get("accepted") if isinstance(d, dict) else None
    if not accepted:
        raise ValueError(f"{integrity_path} lists no accepted examinations")
    out, seen = [], set()
    for a in accepted:
        pid, rec = a["pid"], dict(a["screen"])
        if pid in seen:
            raise ValueError(f"duplicate examination {pid} in {integrity_path}")
        if rec.get("side") not in ("L", "R"):
            raise ValueError(f"{pid}: the screening row has no side")
        seen.add(pid)
        out.append((pid, rec))
    return out


def load_error_name(exc):
    if isinstance(exc, FileNotFoundError):
        return "file_not_found"
    if isinstance(exc, ValueError):
        msg = str(exc)
        if msg.startswith("ADC nonfinite region touches brain"):
            return "adc_nonfinite_touches_brain"
        if "grid mismatch" in msg:
            return "grid_mismatch"
        if "nonfinite image data" in msg:
            return "nonfinite_image_data"
        return "invalid_volume"
    if isinstance(exc, nib.filebasedimages.ImageFileError):
        return "not_a_nifti"
    return "read_error"


def load_case(pid, rec, data_dir, occlusion_side=None):
    src = Path(data_dir) / pid
    A.refuse_image_path(src)
    case = dict(pid=pid, rec=dict(rec), load_error=None, files=None, orientation_numbers=None, native_lesion_ml=None, adc_nonfinite_voxels=None, folder_files=[],
                occlusion_side=occlusion_side)
    try:
        case["folder_files"] = sorted(p.name for p in src.iterdir() if not p.name.startswith("._"))
        images = [nib.load(str(src / f"{k}.nii.gz")) for k in ("dwi", "adc", "lesion_mask")]
        case["orientation_numbers"] = orientation_numbers(*images)
        voxel_ml = float(np.prod(nib.affines.voxel_sizes(images[2].affine))) / 1000.0
        case["native_lesion_ml"] = float((_volume(images[2]) > 0).sum()) * voxel_ml
        raw = np.asarray(images[1].dataobj, dtype=np.float32)
        bad = ~np.isfinite(raw)
        case["adc_nonfinite_voxels"] = int(bad.sum())
        adc_zeroed = nib.Nifti1Image(np.where(bad, 0, raw), images[1].affine, images[1].header)
        dwi, adc, mask = IE.resample_triplet(images[0], adc_zeroed, images[2], spacing=TARGET_SPACING_MM)
        d = np.asarray(dwi.dataobj, dtype=np.float32)
        les = np.asarray(mask.dataobj) > 0
        brain = S.brain_mask(d, np.asarray(nib.affines.voxel_sizes(dwi.affine), dtype=float))
        IE.clean_adc_background(images[1], (dwi.shape, dwi.affine), brain, les)
        case["files"] = {k: im.to_bytes() for k, im in (("dwi", dwi), ("adc", adc), ("mask", mask))}
    except (OSError, EOFError, ValueError, nib.filebasedimages.ImageFileError) as e:
        case["load_error"] = load_error_name(e)
        case["files"] = None
    return case


def _cue(c, kind):
    reasons = list(c["reasons"])
    if kind == "false" and not c["ok"] and not reasons:
        reasons = ["no_common_shift"]
    out = dict(ok=bool(c["ok"]), reasons=reasons, first_reason=reasons[0] if reasons else None)
    for k in ("shift_mm", "side_share", "brain_share", "area_ratio", "overlap_px", "cover_frac", "mid_dist_mm"):
        if k in c:
            out[k] = c[k]
    return out


def _pair(p):
    if p is None:
        return None
    return dict(ok=bool(p["ok"]), reasons=list(p["reasons"]), clearance_px=p["clearance_px"], ring_overlap_px=p["ring_overlap_px"], lesion_overlap_px=p["lesion_overlap_px"],
                other_brain_share=p["other_brain_share"], other_clipped_px=p["other_clipped_px"], clip_any=bool(p["clip_any"]), n_tiles=p["n_tiles"])


def _lesion_col(true_tiles):
    true = np.asarray(true_tiles, dtype=bool)
    if not true.any():
        return None
    cols = np.arange(R.TILE_W)[None, None, :]
    return float((true * cols).sum() / true.sum()) - R.TILE_W / 2 + 0.5


def _levels(prep, geom, rec, brain, windows):
    truth = N.tile_truth_from_prep(prep)
    px_false, px_true = N.false_hemisphere_px(prep["side"], truth), N.true_hemisphere_px(prep["side"], truth)
    lesion, zooms, mid, offset = prep["lesion"], prep["zooms"], prep["mid"], prep["offset"]
    shift = geom["false_shift_mm"]
    false_vol = None if shift is None else V.false_mask_volume(lesion, zooms, mid, offset, shift)
    ncase = dict(brain=brain, zooms=zooms, lesion=lesion)
    expected = -1 if prep["side"] == "R" else 1
    out = {}
    for lvl in LEVELS:
        P, G = prep["levels"][lvl], geom["levels"][lvl]
        pair = None if false_vol is None else D.check_pair(P["true"], P["true"], V.tile_masks(false_vol, P["slices"], prep["ii"], prep["jj"]), P["brain"])
        found = N.neutral_dual_search(ncase, rec, lvl)
        published = _cue(G["neutral"], "neutral")
        replaced = dict(ok=found["shift_mm"] is not None, shift_mm=found["shift_mm"], clearance_px=found["pair"]["clearance_px"] if found["pair"] else None,
                        n_failed_candidates=len(found["candidates"]), reasons=[])
        if not replaced["ok"]:
            replaced["reasons"] = ["no_shift_clears_the_correct_contour"] if published["ok"] else (published["reasons"] or ["no_valid_shift"])
        col = _lesion_col(P["true"])
        out[lvl] = dict(start=P["start"], vlaf=windows[lvl]["vlaf"], n_lesion_tiles=P["n_lesion_tiles"], displayed_lesion_px=P["displayed_lesion_px"], lesion_col=col,
                        lesion_side_ok=None if col is None else bool(np.sign(col) == expected), correct=_cue(G["correct"], "correct"), false=_cue(G["false"], "false"),
                        neutral_published=published, neutral_replaced=replaced, pair_false=_pair(pair), lesion_px_false_hemisphere=int(px_false[lvl]),
                        lesion_px_true_hemisphere=int(px_true[lvl]))
    return out


def _window(level, start, vlaf, screen_start):
    screen = None if screen_start is None else int(float(screen_start))
    start = None if start is None else int(start)
    in_band = window_in_band(level, vlaf)
    same = bool(start == screen)
    reasons = []
    if start is None:
        reasons.append("no_window")
    else:
        if not in_band:
            reasons.append("outside_band")
        if not same:
            reasons.append("start_differs_from_screen")
    return dict(start=start, screen_start=screen, vlaf=None if vlaf is None else float(vlaf), in_band=in_band, same_as_screen=same, ok=not reasons, reasons=reasons)


def case_record(case):
    rec = case["rec"]
    base = dict(pid=case["pid"], side=rec.get("side"), loaded=case["load_error"] is None, load_error=case["load_error"], occlusion_side=case.get("occlusion_side"),
                adc_nonfinite_voxels=case.get("adc_nonfinite_voxels"), native_lesion_ml=case.get("native_lesion_ml"), has_mask=None, n_lesion_vox=None, lesion_ml=None,
                lesion_size_ok=None, orientation=None, windows=None, false_shift_mm=None, levels=None)
    if base["loaded"]:
        numbers = case["orientation_numbers"]
        files = case["files"]
        dwi, z = S.load_nifti(files["dwi"])
        m, _ = S.load_nifti(files["mask"])
        lesion = m > 0
        n = int(lesion.sum())
        base.update(n_lesion_vox=n, has_mask=n > 0, lesion_ml=lesion_ml(lesion, z))
        orient = dict(world_side=numbers["world_side"], axcodes={k: list(v) for k, v in numbers["axcodes"].items()}, lr_agree=numbers["lr_agree"],
                      displayed_side_ok={lvl: None for lvl in LEVELS}, ok=None, reasons=[])
        if n > 0:
            base["lesion_size_ok"] = lesion_size_ok(base["lesion_ml"])
            brain = S.brain_mask(dwi, z)
            pick, vlaf = S.windows(lesion, brain, z)
            windows = {lvl: _window(lvl, pick[lvl], None if pick[lvl] is None else vlaf[pick[lvl]], rec.get("start_" + lvl.lower())) for lvl in LEVELS}
            base["windows"] = windows
            if all(windows[lvl]["ok"] for lvl in LEVELS):
                rec_used = dict(rec, start_partial=windows["PARTIAL"]["start"], start_full=windows["FULL"]["start"])
                prep = F.prepare(case["pid"], rec_used, files)
                geom = F.assemble(prep["info"], *F.choose_cues(prep))
                base["false_shift_mm"] = geom["false_shift_mm"]
                base["levels"] = _levels(prep, geom, rec_used, brain, windows)
                orient["displayed_side_ok"] = {lvl: base["levels"][lvl]["lesion_side_ok"] for lvl in LEVELS}
            verdict = orientation_check(rec["side"], numbers, occlusion_side=case.get("occlusion_side"), displayed_side_ok=orient["displayed_side_ok"])
            orient.update(ok=verdict["ok"], reasons=verdict["reasons"])
        base["orientation"] = orient
    base["stages"], base["reasons"] = judge(base)
    base["first_reason"] = first_reason(base)
    base["valid_contour"] = is_valid_contour(base)
    base["valid_dual"] = is_valid_dual(base)
    base["valid_contour_published_neutral"] = is_valid_contour_published_neutral(base)
    return base


def _joined(stage, parts):
    out = []
    for r in parts:
        name = f"{stage}:{r}"
        if name not in out:
            out.append(name)
    return out


def judge(rec):
    stages = {s: None for s in STAGES}
    why = {s: [] for s in STAGES}
    stages["loaded"] = bool(rec.get("loaded"))
    if not stages["loaded"]:
        why["loaded"] = _joined("loaded", [rec.get("load_error") or "load_error"])
        return stages, why
    stages["lesion_mask"] = bool(rec.get("has_mask"))
    if not stages["lesion_mask"]:
        why["lesion_mask"] = _joined("lesion_mask", ["no_lesion_mask"])
        return stages, why
    if rec.get("lesion_size_ok") is not None:
        stages["lesion_size"] = bool(rec["lesion_size_ok"])
        if not stages["lesion_size"]:
            why["lesion_size"] = _joined("lesion_size", [f"below_{MIN_LESION_ML:g}_ml"])
    o = rec.get("orientation")
    if o is not None and o.get("ok") is not None:
        stages["orientation"] = bool(o["ok"])
        if not stages["orientation"]:
            why["orientation"] = _joined("orientation", o["reasons"])
    w = rec.get("windows")
    if w is not None:
        for lvl, stage in (("PARTIAL", "window_partial"), ("FULL", "window_full")):
            stages[stage] = bool(w[lvl]["ok"])
            if not stages[stage]:
                why[stage] = _joined(stage, w[lvl]["reasons"])
    levels = rec.get("levels")
    if levels is not None:
        for stage, key in (("correct_contour", "correct"), ("false_contour", "false"), ("neutral_contour", "neutral_replaced"), ("pair_clearance", "pair_false")):
            cues = [levels[lvl][key] for lvl in LEVELS]
            if any(c is None for c in cues):
                continue
            stages[stage] = all(c["ok"] for c in cues)
            if not stages[stage]:
                why[stage] = _joined(stage, [r for c in cues if not c["ok"] for r in c["reasons"]])
        stages["lesion_rule"] = all(levels[lvl]["lesion_px_false_hemisphere"] == 0 for lvl in LEVELS)
        if not stages["lesion_rule"]:
            why["lesion_rule"] = _joined("lesion_rule", ["lesion_in_false_hemisphere"])
    return stages, why


def first_failed_stage(stages):
    for s in STAGES:
        if stages[s] is not True:
            return s
    return None


def first_reason(rec):
    st = first_failed_stage(rec["stages"])
    if st is None:
        return None
    names = rec["reasons"][st]
    return names[0] if names else f"{st}:not_evaluated"


def passes_through(stages, stage):
    return all(stages[s] is True for s in STAGES[:STAGES.index(stage) + 1])


def is_valid_contour(rec):
    return passes_through(rec["stages"], CONTOUR_STAGE)


def is_valid_dual(rec):
    return passes_through(rec["stages"], DUAL_STAGE)


def is_valid_contour_published_neutral(rec):
    levels = rec.get("levels") or {}
    return bool(passes_through(rec["stages"], "false_contour") and all((levels.get(lvl) or {}).get("neutral_published", {}).get("ok") is True for lvl in LEVELS))


def summarize(records):
    recs = list(records)
    pids = [r["pid"] for r in recs]
    if len(set(pids)) != len(pids):
        raise ValueError("duplicate examinations in the records")
    n = len(recs)
    cumulative = {s: sum(passes_through(r["stages"], s) for r in recs) for s in STAGES}
    alone = {s: sum(r["stages"][s] is True for r in recs) for s in STAGES}
    excluded = [r for r in recs if not is_valid_dual(r)]
    first, any_reason = {}, {}
    for r in excluded:
        k = first_reason(r)
        first[k] = first.get(k, 0) + 1
    for r in recs:
        for name in dict.fromkeys(x for s in STAGES for x in r["reasons"][s]):
            any_reason[name] = any_reason.get(name, 0) + 1

    def at(r, lvl, key):
        lv = (r.get("levels") or {}).get(lvl)
        return bool(lv is not None and (lv[key] or {}).get("ok") is True)

    per_level = {}
    for lvl in LEVELS:
        per_level[lvl] = dict(
            window=sum(bool((r.get("windows") or {}).get(lvl, {}).get("ok")) for r in recs),
            displayed_side=sum(((r.get("orientation") or {}).get("displayed_side_ok") or {}).get(lvl) is True for r in recs),
            correct=sum(at(r, lvl, "correct") for r in recs), false=sum(at(r, lvl, "false") for r in recs),
            neutral_published=sum(at(r, lvl, "neutral_published") for r in recs), neutral_replaced=sum(at(r, lvl, "neutral_replaced") for r in recs),
            pair_false=sum(at(r, lvl, "pair_false") for r in recs),
            lesion_rule=sum(bool((r.get("levels") or {}).get(lvl) is not None and r["levels"][lvl]["lesion_px_false_hemisphere"] == 0) for r in recs))
    by_side = {s: dict(n=sum(r["side"] == s for r in recs), n_valid_contour=sum(r["side"] == s and is_valid_contour(r) for r in recs),
                       n_valid_dual=sum(r["side"] == s and is_valid_dual(r) for r in recs)) for s in ("L", "R")}
    given = [r for r in recs if r.get("occlusion_side") is not None]
    differ = [r for r in given if "occlusion_side_differs" in ((r.get("orientation") or {}).get("reasons") or [])]
    n_dual = cumulative[DUAL_STAGE]
    return dict(n_examinations=n, stage_cumulative=cumulative, stage_alone=alone, n_valid_contour=cumulative[CONTOUR_STAGE],
                n_valid_contour_published_neutral=sum(is_valid_contour_published_neutral(r) for r in recs), n_valid_dual=n_dual, n_excluded=n - n_dual, first_reason=first,
                any_reason=any_reason, per_level=per_level, by_side=by_side, occlusion_side=dict(available=len(given), agree=len(given) - len(differ), differ=len(differ)),
                minimum_valid_dual=MIN_VALID_DUAL, dual_count_at_least_minimum=bool(n_dual >= MIN_VALID_DUAL))


def constants():
    return dict(minimum_valid_dual=MIN_VALID_DUAL, min_lesion_ml=MIN_LESION_ML, partial_band=list(PARTIAL_BAND), full_min=FULL_MIN, target_spacing_mm=list(TARGET_SPACING_MM),
                min_clearance_px=D.MIN_CLEARANCE_PX, min_brain_share=V.MIN_BRAIN_SHARE, false_shifts_mm=list(V.SHIFTS_MM), neutral_shifts_mm=list(V.NEUTRAL_SHIFTS_MM),
                levels=list(LEVELS), stages=list(STAGES), contour_stage=CONTOUR_STAGE, dual_stage=DUAL_STAGE, small_cell=SMALL_CELL, arm_tag=ARM_TAG)


def isles_feasibility(cases):
    cases = list(cases)
    records = [case_record(c) for c in cases]
    summary = summarize(records)
    summary["case_folder_files"] = sorted({f for c in cases for f in (c.get("folder_files") or [])})
    return dict(constants=constants(), summary=summary, cases=records, n_valid_contour=summary["n_valid_contour"], n_valid_dual=summary["n_valid_dual"])


def printed(n):
    if isinstance(n, bool):
        return int(n)
    if n is None:
        return ""
    if 0 < n < SMALL_CELL:
        return f"<{SMALL_CELL}"
    return n


def table_rows(summary):
    rows = []

    def add(section, source, level, key, n):
        rows.append(dict(section=section, source=source, level=level, key=key, n=printed(n)))

    for k in ("n_examinations", "n_valid_contour", "n_valid_contour_published_neutral", "n_valid_dual", "n_excluded", "minimum_valid_dual", "dual_count_at_least_minimum"):
        add("count", "", "", k, summary[k])
    for s in STAGES:
        add("stage", "", "", s, summary["stage_cumulative"][s])
    for lvl in LEVELS:
        for k in PER_LEVEL_KEYS:
            add("per_level", "", lvl, k, summary["per_level"][lvl][k])
    for name in sorted(summary["first_reason"]):
        add("first_reason", "", "", name, summary["first_reason"][name])
    for side in ("L", "R"):
        for k in ("n", "n_valid_contour", "n_valid_dual"):
            add("by_side", side, "", k, summary["by_side"][side][k])
    for k in ("available", "agree", "differ"):
        add("occlusion_side", "", "", k, summary["occlusion_side"][k])
    rows.append(dict(section="note", source="", level="", key=NOTE_KEY, n=""))
    return rows


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def check_targets(paths):
    flag = stat.UF_IMMUTABLE | getattr(stat, "SF_IMMUTABLE", 0)
    locked = []
    for key in ("json", "table"):
        p = Path(A.refuse_image_path(paths[key]))
        if p.is_symlink():
            raise ValueError(f"refusing to write through a link: {p}")
        if p.exists() and getattr(os.stat(p), "st_flags", 0) & flag:
            locked.append(str(p))
    if locked:
        raise PermissionError("nothing was written: these target files already exist and carry the immutable flag: " + ", ".join(locked))


def _write_atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(text)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def write_outputs(result, paths=None):
    paths = dict(DEFAULT_PATHS, **(paths or {}))
    check_targets(paths)
    lines = ",\n".join(json.dumps(_clean(r), allow_nan=False) for r in result["cases"])
    text = f'{{\n"constants": {json.dumps(_clean(result["constants"]), allow_nan=False)},\n"summary": {json.dumps(_clean(result["summary"]), allow_nan=False)},\n"cases": [\n{lines}\n]\n}}\n'
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=["section", "source", "level", "key", "n"], lineterminator="\n")
    w.writeheader()
    w.writerows(table_rows(result["summary"]))
    _write_atomic(paths["json"], text)
    _write_atomic(paths["table"], buf.getvalue())


def print_summary(s):
    print(f"examinations {s['n_examinations']}; stages (cases that pass this and every earlier stage):")
    for st in STAGES:
        print(f"  {st:16s} {s['stage_cumulative'][st]:3d}   (passes on its own {s['stage_alone'][st]})")
    print(f"  n_valid_contour {s['n_valid_contour']}   (published neutral rule: {s['n_valid_contour_published_neutral']})   n_valid_dual {s['n_valid_dual']}   n_excluded {s['n_excluded']}")
    print(f"  first reason of each excluded examination: {s['first_reason']}")
    for lvl in LEVELS:
        print(f"  {lvl}: {s['per_level'][lvl]}")
    print(f"  by side: {s['by_side']}   occlusion side given for {s['occlusion_side']['available']} examinations")
    print(f"  n_valid_dual is {'at least' if s['dual_count_at_least_minimum'] else 'below'} the minimum of {MIN_VALID_DUAL}")


def run_count(paths, progress=True):
    check_targets(paths)
    todo = read_case_list(paths["integrity"])
    cases = []
    for i, (pid, rec) in enumerate(todo, 1):
        cases.append(load_case(pid, rec, paths["data_dir"]))
        if progress and (i % 5 == 0 or i == len(todo)):
            print(f"{i} of {len(todo)} examinations loaded", flush=True)
    result = isles_feasibility(cases)
    write_outputs(result, paths)
    print_summary(result["summary"])
    print(f"written: {paths['json']} and {paths['table']}")
    return 0


def count_for_run(json_path):
    p = Path(A.refuse_image_path(json_path))
    if not p.is_file():
        raise SystemExit(f"ISLES run refused: there is no count at {p}; run count mode first")
    d = json.loads(p.read_text())
    n = (d.get("summary") or {}).get("n_valid_dual") if isinstance(d, dict) else None
    if isinstance(n, bool) or not isinstance(n, int):
        raise SystemExit(f"ISLES run refused: {p} holds no n_valid_dual; run count mode again")
    return n


def check_run_folder(path):
    p = Path(path)
    note = p / LICENCE_FILE
    if not p.is_dir():
        raise ValueError(f"the run folder {p} does not exist")
    if not note.is_file():
        raise ValueError(f"the run folder {p} carries no licence note ({LICENCE_FILE})")
    text = note.read_text()
    for phrase in LICENCE_PHRASES:
        if phrase not in text:
            raise ValueError(f"the licence note of {p} does not name {phrase!r}")
    return p


def prepare_run_folder(path):
    p = Path(path)
    if p.name != RUN_DIR_NAME:
        raise ValueError(f"the run folder is named {RUN_DIR_NAME}, got {p.name!r}")
    note = p / LICENCE_FILE
    if p.exists():
        if not p.is_dir():
            raise ValueError(f"{p} is not a folder")
        carries_note = note.is_file() and note.read_text() == LICENCE_NOTE
        if not carries_note and any(not x.name.startswith("._") and x.name != LICENCE_FILE for x in p.iterdir()):
            raise ValueError(f"{p} exists, holds files and carries no licence note")
    else:
        p.mkdir(parents=True)
    if not (note.is_file() and note.read_text() == LICENCE_NOTE):
        _write_atomic(note, LICENCE_NOTE)
    return check_run_folder(p)


def guard_image_write(path, run_dir=None):
    run = Path(DEFAULT_PATHS["run_dir"] if run_dir is None else run_dir)
    p = Path(path)
    check_run_folder(run)
    if p.parent != run or p.suffix.lower() != ".png":
        raise ValueError(f"an image of the arm goes directly into {run} as a PNG, got {p}")
    return p


def run_guarded(paths):
    n = count_for_run(paths["json"])
    if n < MIN_VALID_DUAL:
        raise SystemExit(f"ISLES run refused: n_valid_dual is {n}, below the minimum of {MIN_VALID_DUAL}")
    raise SystemExit(f"ISLES run stopped: n_valid_dual is {n}, at least the minimum of {MIN_VALID_DUAL}; the build is not implemented here "
                     f"(decide after reading the count)")


def main(mode=None, paths=None, argv=None):
    if mode is None:
        p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
        p.add_argument("mode", choices=("count", "run"))
        mode = p.parse_args(argv).mode
    if mode not in ("count", "run"):
        raise SystemExit(f"unknown mode {mode!r}: count or run")
    paths = dict(DEFAULT_PATHS, **(paths or {}))
    return run_count(paths) if mode == "count" else run_guarded(paths)


if __name__ == "__main__":
    sys.exit(main())
