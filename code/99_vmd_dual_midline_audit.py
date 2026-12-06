import argparse
import csv
import importlib.util
import io
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def _load_by_path(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


A = _load_by_path("vmd_image_audit_for_the_dual_midline", "89_vmd_image_audit.py")
F = A.F
V = A.V
import stimuli_vmd as D

ROOT = A.ROOT
LEVELS = A.LEVELS
COLUMNS = A.COLUMNS
SHAPE = "neutral_dual"
CELL = "D_OC_SM"
BUILT_KIND = "LS_OC_SM"
FEASIBILITY_DUAL_JSON = ROOT / "output" / "intermediate" / "vmd_feasibility.json"
STATS_BUILT = ROOT / "output" / "intermediate" / "vmd_stimuli_stats.csv"
PUBLISHED_AUDIT = A.OUT["csv"]
OUT = ROOT / "output" / "intermediate" / "vmd_image_audit_dual_midline.csv"
SAME_SHIFT_TOL = 1e-9
GROUPS = ("all", "moved", "unchanged")


def guard(path):
    return A.refuse_image_path(path)


def _read_text(path):
    return A.read_guarded(guard(path)).decode()


def shift_value(s):
    s = float(s)
    return int(s) if s.is_integer() else s


def eligibility_row(cfg, pid):
    for r in csv.DictReader(io.StringIO(_read_text(cfg["eligibility"]))):
        if r["participant_id"] == pid:
            return {k: v for k, v in r.items() if k != "participant_id"}
    raise ValueError(f"{pid} has no row in {cfg['eligibility']}")


def model_px(stats, pid, level, unchanged):
    if stats is None or not unchanged:
        return math.nan, math.nan, math.nan
    return A._model_px(stats, pid, level, "neutral")


def _same(a, b, rel=1e-9):
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b) and all(_same(x, y, rel) for x, y in zip(a, b))
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=rel, abs_tol=1e-12)
    return a == b


def audit_dual_midline(pid, cfg, feas_rec, geom=None, stats=None, rec=None):
    if feas_rec.get("pid") != pid:
        raise ValueError(f"the feasibility record is of {feas_rec.get('pid')}, not of {pid}")
    if not feas_rec.get("in_dual"):
        raise ValueError(f"{pid} is not inside the two-contour set (in_dual is false)")
    files = A.read_volume_files(cfg, pid)
    if rec is None:
        rec = eligibility_row(cfg, pid)
    if geom is None:
        geom = F.feasibility(pid, rec, files)
    if not geom["in_ls"]:
        raise ValueError(f"{pid} is not inside the contour arm (exclusion {geom['exclusion']})")
    prep = F.prepare(pid, rec, files)
    if not (prep["side"] == geom["side"] == feas_rec["side"]):
        raise RuntimeError(f"{pid}: side {prep['side']} (eligibility row), {geom['side']} (vm_feasibility.json) and {feas_rec['side']} (vmd_feasibility.json) differ")
    vol = A._volumes(files)
    lesion, zooms, mid, ii, jj = vol["lesion"], vol["zooms"], prep["mid"], prep["ii"], prep["jj"]
    rows = []
    for lvl in LEVELS:
        P, G, R = prep["levels"][lvl], geom["levels"][lvl], feas_rec["levels"][lvl]
        slices = P["slices"]
        if list(R["slices"]) != list(slices) or list(G["slices"]) != list(slices):
            raise RuntimeError(f"{pid} {lvl}: the stored slices differ from the ones rebuilt from the eligibility row")
        n = R["neutral"]
        if not n.get("ok") or n.get("shift_mm") is None:
            raise ValueError(f"{pid} {lvl}: the record has no two-contour midline shift")
        unchanged = abs(float(n["shift_mm"]) - float(G["neutral_shift_mm"])) < SAME_SHIFT_TOL
        if float(n["published_shift_mm"]) != float(G["neutral_shift_mm"]) or bool(n["equals_published"]) != unchanged:
            raise RuntimeError(f"{pid} {lvl}: the stored published shift {n['published_shift_mm']} / equals_published {n['equals_published']} disagree with the published geometry's "
                               f"shift {G['neutral_shift_mm']} and the two-contour shift {n['shift_mm']}")
        shift = shift_value(n["shift_mm"])
        tiles = V.tile_masks(V.neutral_mask_volume(lesion, zooms, mid, shift, slices), slices, ii, jj)
        check = V.check_shape(P["true"], tiles, P["brain"], prep["dist"], None, kind="neutral")
        if not check["ok"]:
            raise RuntimeError(f"{pid} {lvl}: the midline shape at shift {shift} fails the published neutral checks: {check['reasons']}")
        if unchanged:
            A._same_as_feasibility(pid, lvl, "neutral", check, G["neutral"])
        if not _same(check["mid_dist_mm"], n["mid_dist_mm"]):
            raise RuntimeError(f"{pid} {lvl}: the rebuilt shape's distance from the plane {check['mid_dist_mm']} differs from the stored {n['mid_dist_mm']}")
        pair = D.check_pair(P["true"], P["true"], tiles, P["brain"])
        for k, v in n["pair"].items():
            if k in pair and not _same(pair[k], v):
                raise RuntimeError(f"{pid} {lvl}: the rebuilt pair differs from the stored pair in {k}: {pair[k]} against {v}")
        dwi_t, adc_t = A.value_tiles(vol["dwi"], slices, ii, jj), A.value_tiles(vol["adc"], slices, ii, jj)
        st = A.shape_stats(dwi_t, adc_t, tiles, P["true"], P["brain"])
        if st["shape_px"] != check["mask_px"] or st["n_tiles"] > check["n_tiles"] or st["ring_px"] != check["ring_px"]:
            raise RuntimeError(f"{pid} {lvl}: the audit's tiles differ from check_shape's")
        rel = A.shape_stats(dwi_t, adc_t, P["true"], P["true"], P["brain"])["adc_ratio"]
        g, q, m = model_px(stats, pid, lvl, unchanged)
        row = dict(pid=pid, side_true=prep["side"], level=lvl, shape=SHAPE, cell=CELL, shift_mm=shift, n_tiles=st["n_tiles"], mask_px=st["shape_px"], ring_px=st["ring_px"],
                   n_ref_px=st["n_ref_px"], dwi_inside=st["dwi_inside"], dwi_normal=st["dwi_normal"], dwi_ratio=st["dwi_ratio"], adc_mean=st["adc_mean"],
                   adc_normal_mean=st["adc_normal_mean"], adc_normal_sd=st["adc_normal_sd"], adc_ratio=st["adc_ratio"], csf_share=st["csf_share"], rel_adc_true_lesion=rel,
                   shape_px_model_input_gemma=g, shape_px_model_input_qwen=q, shape_px_model_input=m, adc_raw_median=vol["raw_median"], adc_scale=vol["scale"])
        row.update(A.flags_of(st["dwi_ratio"], st["adc_mean"], st["adc_normal_mean"], st["adc_normal_sd"], st["csf_share"]))
        rows.append({k: row[k] for k in COLUMNS})
    return rows


def load_confirm_inputs():
    cfg, exams, _ = F.load_inputs("CONFIRM")
    feas = json.loads(_read_text(FEASIBILITY_DUAL_JSON))
    geoms = {e["pid"]: e for e in json.loads(_read_text(A.FEASIBILITY_JSON))["examinations"]}
    stats = A.load_stats(A.STATS_CONFIRM)
    built = {(r["pid"], r["level"], r["kind"]): r for r in csv.DictReader(io.StringIO(_read_text(STATS_BUILT)))}
    published = list(csv.DictReader(io.StringIO(_read_text(PUBLISHED_AUDIT))))
    return dict(cfg=cfg, exams=exams, feas=feas, geoms=geoms, stats=stats, built=built, published=published)


def run_all(progress=True, inputs=None):
    inp = inputs if inputs is not None else load_confirm_inputs()
    feas = inp["feas"]
    todo = [e for e in feas["examinations"] if e["in_dual"]]
    summary = feas.get("summary") or {}
    if "n_in_dual" in summary and summary["n_in_dual"] != len(todo):
        raise RuntimeError(f"{len(todo)} examinations have in_dual true, the record's summary says {summary['n_in_dual']}")
    by_pid = {ex["pid"]: ex for ex in inp["exams"]}
    rows = []
    for i, e in enumerate(todo, 1):
        pid = e["pid"]
        if pid not in by_pid:
            raise ValueError(f"{pid} is in the two-contour set but has no eligibility row among the loaded examinations")
        if pid not in inp["geoms"]:
            raise ValueError(f"{pid} is in the two-contour set but has no record in vm_feasibility.json")
        got = audit_dual_midline(pid, inp["cfg"], e, geom=inp["geoms"][pid], stats=inp["stats"], rec=by_pid[pid]["rec"])
        if [r["level"] for r in got] != list(LEVELS):
            raise RuntimeError(f"{pid}: the audit returned the levels {[r['level'] for r in got]}, expected {list(LEVELS)}")
        rows += got
        if progress and (i % 10 == 0 or i == len(todo)):
            print(f"{i} of {len(todo)} examinations done", flush=True)
    return rows


def moved_levels(feas):
    return {(e["pid"], lvl) for e in feas["examinations"] if e["in_dual"] for lvl in LEVELS if not e["levels"][lvl]["neutral"]["equals_published"]}


def text_row(row):
    return next(csv.DictReader(io.StringIO(A._csv_text([row], COLUMNS))))


def compare_unchanged(rows, feas, published):
    moved = moved_levels(feas)
    pub = {(r["pid"], r["level"]): r for r in published if r["shape"] == "neutral"}
    mism, n_unchanged, n_equal, n_moved = [], 0, 0, 0
    for r in rows:
        key = (r["pid"], r["level"])
        if key in moved:
            n_moved += 1
            continue
        n_unchanged += 1
        p = pub.get(key)
        if p is None:
            mism.append((r["pid"], r["level"], "(row)", "present", "missing"))
            continue
        ours = text_row(r)
        bad = [k for k in COLUMNS if k not in ("shape", "cell") and ours[k] != p[k]]
        mism += [(r["pid"], r["level"], k, ours[k], p[k]) for k in bad]
        n_equal += not bad
    return dict(moved=moved, n_moved=n_moved, n_unchanged=n_unchanged, n_equal=n_equal, mismatches=mism)


def check_built_images(rows, built):
    problems = []
    for r in rows:
        b = built.get((r["pid"], r["level"], BUILT_KIND))
        tag = f"{r['pid']} {r['level']}"
        if b is None:
            problems.append(f"{tag}: no {BUILT_KIND} row in the two-contour image statistics")
        elif str(b["built"]) != "True":
            problems.append(f"{tag}: the {BUILT_KIND} image was not built")
        elif abs(float(b["shift_mm"]) - float(r["shift_mm"])) > SAME_SHIFT_TOL:
            problems.append(f"{tag}: the image was drawn at shift {b['shift_mm']}, the row says {r['shift_mm']}")
        elif int(float(b["ring_px_other"])) != 2 * int(r["ring_px"]):
            problems.append(f"{tag}: ring_px_other {b['ring_px_other']} is not twice the row's ring_px {r['ring_px']}")
    return problems


def summarize(rows, moved):
    out = {}
    for group in GROUPS:
        for level in LEVELS + ("both",):
            sel = [r for r in rows if (level == "both" or r["level"] == level) and (group == "all" or (((r["pid"], r["level"]) in moved) == (group == "moved")))]
            d = dict(n=len(sel))
            for m in ("dwi_ratio", "adc_ratio", "csf_share"):
                d[f"{m}_median"] = float(np.median([r[m] for r in sel])) if sel else math.nan
            for f in A.FLAGS:
                d[f"n_{f}"] = int(sum(bool(r[f]) for r in sel))
            out[(group, level)] = d
    return out


def verify(rows, inputs):
    pub, built = inputs.get("published"), inputs.get("built")
    return dict(compare=compare_unchanged(rows, inputs["feas"], pub) if pub is not None else None,
                built=check_built_images(rows, built) if built is not None else None)


def print_report(rows, moved, checks):
    n_exams = len({r["pid"] for r in rows})
    n_moved = sum((r["pid"], r["level"]) in moved for r in rows)
    print(f"examinations audited: {n_exams} (rows {len(rows)}); midline contour moved {n_moved}, unchanged {len(rows) - n_moved} examination-levels")
    c, b = checks["compare"], checks["built"]
    if c is not None:
        print(f"check against vmd_image_audit.csv (unchanged examination-levels against the published neutral rows, column by column, shape and cell excluded): "
              f"{c['n_equal']} of {c['n_unchanged']} equal")
    if b is not None:
        print(f"check against the two-contour images' statistics (shift, ring pixels): {len(rows) - len(b)} of {len(rows)} rows equal")
    s = summarize(rows, moved)
    for group in GROUPS:
        for level in LEVELS + ("both",):
            d = s[(group, level)]
            print(f"  {group:9s} {level:7s} n {d['n']:3d}  flags dwi {d['n_flag_dwi']:3d}  low_adc {d['n_flag_low_adc']:3d}  csf {d['n_flag_csf']:3d}  any {d['n_flag_any']:3d}  | "
                  f"median dwi_ratio {d['dwi_ratio_median']:.3f}  adc_ratio {d['adc_ratio_median']:.3f}  csf_share {d['csf_share_median']:.3f}")


def print_problems(checks, limit=10):
    c, b = checks["compare"], checks["built"]
    lines = [f"MISMATCH with the published neutral row: {m[0]} {m[1]} {m[2]}: ours {m[3]!r}, published {m[4]!r}" for m in (c["mismatches"] if c else [])]
    lines += [f"MISMATCH with the two-contour image statistics: {p}" for p in (b or [])]
    for ln in lines[:limit]:
        print(ln)
    if len(lines) > limit:
        print(f"... and {len(lines) - limit} more")
    return len(lines)


def write_outputs(rows, path=None):
    path = guard(Path(path) if path is not None else OUT)
    A._write_atomic(path, A._csv_text(rows, COLUMNS))
    return path


def run_dev():
    N = _load_by_path("vmd_feasibility_for_the_dual_midline_dev", "90_vmd_feasibility.py")
    cfg, exams, _ = F.load_inputs("DEV")
    stats = A.load_stats(A.STATS_DEV)
    rows, recs, pub = [], [], []
    for ex in exams:
        geom = F.feasibility(ex["pid"], ex["rec"], A.read_volume_files(cfg, ex["pid"]))
        if not geom["in_ls"]:
            continue
        feas = N.dual_exam(ex["pid"], ex["rec"], cfg, geom)
        if not feas["in_dual"]:
            continue
        recs.append(feas)
        rows += audit_dual_midline(ex["pid"], cfg, feas, geom=geom, stats=stats, rec=ex["rec"])
        pub += [r for r in A.audit_exam(ex["pid"], ex["rec"], cfg, geom=geom, stats=stats) if r["shape"] == "neutral"]
    return rows, dict(examinations=recs), [text_row(r) for r in pub]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("part", nargs="?", choices=("CONFIRM", "DEV"), default="CONFIRM")
    p.add_argument("--out", default=None, help="output file (default output/intermediate/vmd_image_audit_dual_midline.csv)")
    a = p.parse_args(argv)
    out = guard(Path(a.out) if a.out else OUT)
    if a.part == "DEV":
        rows, feas, pub = run_dev()
        checks = dict(compare=compare_unchanged(rows, feas, pub), built=None)
        print_report(rows, moved_levels(feas), checks)
        print_problems(checks)
        return 0
    inputs = load_confirm_inputs()
    rows = run_all(inputs=inputs)
    checks = verify(rows, inputs)
    print_report(rows, moved_levels(inputs["feas"]), checks)
    if print_problems(checks):
        print("stopped: nothing written")
        return 1
    write_outputs(rows, path=out)
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
