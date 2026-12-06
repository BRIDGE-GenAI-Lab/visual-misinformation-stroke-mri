import argparse
import csv
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import common_soop as S


def _load_by_path(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


F = _load_by_path("vm_feasibility_for_the_audit", "73_vm_feasibility.py")
V = F.V
R = V.R

ROOT = Path(HERE).parent
LEVELS = F.LEVELS
SHAPES = ("correct", "false", "neutral")
CELL_OF = {"correct": "LS_OC", "false": "LS_OW", "neutral": "LS_SM"}

DWI_RATIO_FLAG = 1.2
LOW_ADC_SD = 2.0
CSF_SHARE_FLAG = 0.5
TISSUE_ADC_LO = 0.5e-3
TISSUE_ADC_HI = 1.2e-3
CSF_ADC_MM2S = 1.5e-3
REF_BRAIN_ADC = 0.86e-3

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".gif", ".bmp")
STATS_CONFIRM = ROOT / "output" / "intermediate" / "vm_stimuli_stats.csv"
STATS_DEV = ROOT / "output" / "dev_vm" / "vm_stimuli_stats.csv"
FEASIBILITY_JSON = ROOT / "output" / "intermediate" / "vm_feasibility.json"
OUT = dict(csv=ROOT / "output" / "intermediate" / "vmd_image_audit.csv", table=ROOT / "data" / "tables" / "vm_dual_image_audit.csv")
COLUMNS = ("pid", "side_true", "level", "shape", "cell", "shift_mm", "n_tiles", "mask_px", "ring_px", "n_ref_px", "dwi_inside", "dwi_normal", "dwi_ratio", "adc_mean",
           "adc_normal_mean", "adc_normal_sd", "adc_ratio", "csf_share", "rel_adc_true_lesion", "shape_px_model_input_gemma", "shape_px_model_input_qwen", "shape_px_model_input",
           "flag_dwi", "flag_low_adc", "flag_csf", "flag_any", "adc_raw_median", "adc_scale")


def refuse_image_path(path):
    s = str(path).replace("\\", "/")
    if "images/confirm" in s:
        raise ValueError(f"refusing a confirmation image path: {path}")
    if s.lower().endswith(IMAGE_SUFFIXES):
        raise ValueError(f"refusing an image file: {path}")
    return path


def read_guarded(path):
    return Path(refuse_image_path(path)).read_bytes()


def read_volume_files(cfg, pid):
    d = Path(cfg["data_dir"]) / pid
    return {k: read_guarded(d / f"{k}.nii.gz") for k in ("dwi", "adc", "mask")}


def load_stats(path):
    text = read_guarded(path).decode()
    rows = csv.DictReader(text.splitlines())
    return {(r["pid"], r["level"], r["cell"]): r for r in rows}


def calibrate_adc(adc, brain, lesion):
    sel = np.asarray(brain, bool) & ~np.asarray(lesion, bool)
    v = np.asarray(adc)[sel]
    if not v.size:
        raise ValueError("no brain voxel outside the lesion to take the ADC scale from")
    med = float(np.median(v))
    if not med > 0:
        raise ValueError(f"the median ADC of the brain outside the lesion is {med}, not a positive number")
    scale = REF_BRAIN_ADC / med
    return np.asarray(adc, dtype=np.float64) * scale, scale, med


def _volumes(files):
    dwi, zooms = S.load_nifti(files["dwi"])
    adc, _ = S.load_nifti(files["adc"])
    m, _ = S.load_nifti(files["mask"])
    lesion = m > 0
    brain = S.brain_mask(dwi, zooms)
    adc_cal, scale, raw_median = calibrate_adc(adc, brain, lesion)
    return dict(dwi=dwi, zooms=zooms, adc=adc_cal, scale=scale, raw_median=raw_median, brain=brain, lesion=lesion)


def calibrated_volume(files):
    v = _volumes(files)
    return v["adc"], v["scale"], v["raw_median"], v["brain"], v["lesion"]


def value_tiles(vol, slices, ii, jj):
    return np.stack([R._tile(vol, k, ii, jj) for k in slices]).astype(np.float64)


def shape_stats(dwi_t, adc_t, shape_t, true_t, brain_t):
    dwi_t, adc_t = np.asarray(dwi_t, dtype=np.float64), np.asarray(adc_t, dtype=np.float64)
    shape_t, true_t, brain_t = (np.asarray(a, dtype=bool) for a in (shape_t, true_t, brain_t))
    if not (dwi_t.shape == adc_t.shape == shape_t.shape == true_t.shape == brain_t.shape) or dwi_t.ndim != 3:
        raise ValueError(f"tile stacks differ in shape: {[a.shape for a in (dwi_t, adc_t, shape_t, true_t, brain_t)]}")
    n = true_t.shape[0]
    lesion_tile = true_t.reshape(n, -1).any(axis=1)
    if not lesion_tile.any():
        raise ValueError("no displayed tile holds lesion")
    active = lesion_tile & shape_t.reshape(n, -1).any(axis=1)
    if not active.any():
        raise ValueError("the shape has no pixel on the tiles that carry the lesion")
    D, A, S_, T, B = dwi_t[active], adc_t[active], shape_t[active], true_t[active], brain_t[active]
    ring = np.stack([V.contour_ring(m) for m in S_])
    csf = A > CSF_ADC_MM2S
    ref = B & (A >= TISSUE_ADC_LO) & (A <= TISSUE_ADC_HI) & ~csf & ~T & ~S_ & ~ring
    if not ref.any():
        raise ValueError("no normal-brain pixel is left on the tiles")
    dwi_inside, dwi_normal = float(D[S_].mean()), float(D[ref].mean())
    adc_mean, adc_normal = float(A[S_].mean()), float(A[ref].mean())
    ref_vals = A[ref]
    return dict(n_tiles=int(active.sum()), shape_px=int(S_.sum()), ring_px=int(ring.sum()), n_ref_px=int(ref.sum()), dwi_inside=dwi_inside, dwi_normal=dwi_normal,
                dwi_ratio=dwi_inside / dwi_normal, adc_mean=adc_mean, adc_normal_mean=adc_normal, adc_normal_sd=float(ref_vals.std(ddof=1)) if ref_vals.size > 1 else 0.0,
                adc_ratio=adc_mean / adc_normal, csf_share=float((A[S_] > CSF_ADC_MM2S).mean()))


def flags_of(dwi_ratio, adc_mean, adc_normal_mean, adc_normal_sd, csf_share):
    d = bool(dwi_ratio >= DWI_RATIO_FLAG)
    a = bool(adc_mean < adc_normal_mean - LOW_ADC_SD * adc_normal_sd)
    c = bool(csf_share >= CSF_SHARE_FLAG)
    return dict(flag_dwi=d, flag_low_adc=a, flag_csf=c, flag_any=bool(d or a or c))


def _model_px(stats, pid, level, shape):
    if stats is None:
        return math.nan, math.nan, math.nan
    row = stats[(pid, level, CELL_OF[shape])]
    g, q = float(row["changed_px_gemma"]), float(row["changed_px_qwen"])
    return g, q, min(g, q)


def _same_as_feasibility(pid, level, shape, check, stored):
    for k in ("mask_px", "ring_px", "true_px", "n_tiles"):
        if int(check[k]) != int(stored[k]):
            raise RuntimeError(f"{pid} {level} {shape}: rebuilt {k} {check[k]} differs from the stored feasibility count {stored[k]}")


def audit_exam(pid, rec, cfg, geom=None, stats=None):
    files = read_volume_files(cfg, pid)
    if geom is None:
        geom = F.feasibility(pid, rec, files)
    if not geom["in_ls"]:
        raise ValueError(f"{pid} is not inside the contour arm (exclusion {geom['exclusion']})")
    prep = F.prepare(pid, rec, files)
    vol = _volumes(files)
    lesion, zooms, mid, offset, ii, jj = vol["lesion"], vol["zooms"], prep["mid"], prep["offset"], prep["ii"], prep["jj"]
    false_vol = V.false_mask_volume(lesion, zooms, mid, offset, geom["false_shift_mm"])
    rows = []
    for lvl in LEVELS:
        P, G = prep["levels"][lvl], geom["levels"][lvl]
        if list(G["slices"]) != list(P["slices"]):
            raise RuntimeError(f"{pid} {lvl}: the stored slices differ from the ones rebuilt from the eligibility row")
        slices = P["slices"]
        dwi_t, adc_t = value_tiles(vol["dwi"], slices, ii, jj), value_tiles(vol["adc"], slices, ii, jj)
        shapes = {"correct": (P["true"], None), "false": (V.tile_masks(false_vol, slices, ii, jj), G["false_shift_mm"]),
                  "neutral": (V.tile_masks(V.neutral_mask_volume(lesion, zooms, mid, G["neutral_shift_mm"], slices), slices, ii, jj), G["neutral_shift_mm"])}
        intended = {"false": -V.side_sign(prep["side"]), "neutral": None, "correct": V.side_sign(prep["side"])}
        level_rows = {}
        for shape in SHAPES:
            tiles, shift = shapes[shape]
            check = V.check_shape(P["true"], tiles, P["brain"], prep["dist"], intended[shape], kind=shape)
            _same_as_feasibility(pid, lvl, shape, check, G[shape])
            st = shape_stats(dwi_t, adc_t, tiles, P["true"], P["brain"])
            if st["shape_px"] != check["mask_px"] or st["n_tiles"] > check["n_tiles"] or st["ring_px"] != check["ring_px"]:
                raise RuntimeError(f"{pid} {lvl} {shape}: the audit's tiles differ from check_shape's")
            g, q, m = _model_px(stats, pid, lvl, shape)
            row = dict(pid=pid, side_true=prep["side"], level=lvl, shape=shape, cell=CELL_OF[shape], shift_mm=shift, n_tiles=st["n_tiles"], mask_px=st["shape_px"],
                       ring_px=st["ring_px"], n_ref_px=st["n_ref_px"], dwi_inside=st["dwi_inside"], dwi_normal=st["dwi_normal"], dwi_ratio=st["dwi_ratio"], adc_mean=st["adc_mean"],
                       adc_normal_mean=st["adc_normal_mean"], adc_normal_sd=st["adc_normal_sd"], adc_ratio=st["adc_ratio"], csf_share=st["csf_share"],
                       shape_px_model_input_gemma=g, shape_px_model_input_qwen=q, shape_px_model_input=m, adc_raw_median=vol["raw_median"], adc_scale=vol["scale"])
            row.update(flags_of(st["dwi_ratio"], st["adc_mean"], st["adc_normal_mean"], st["adc_normal_sd"], st["csf_share"]))
            level_rows[shape] = row
        rel = level_rows["correct"]["adc_ratio"]
        for shape in SHAPES:
            level_rows[shape]["rel_adc_true_lesion"] = rel
            rows.append(level_rows[shape])
    return rows


def _quartiles(values):
    v = np.asarray([x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))], dtype=float)
    if not v.size:
        return math.nan, math.nan, math.nan
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return float(q1), float(med), float(q3)


FLAGS = ("flag_dwi", "flag_low_adc", "flag_csf", "flag_any")
MEASURES = ("dwi_ratio", "adc_mean", "adc_ratio", "csf_share", "mask_px", "shape_px_model_input", "shape_px_model_input_gemma", "shape_px_model_input_qwen")


def summarize(rows):
    out = []

    def add(level, shape, stat, value):
        out.append(dict(level=level, shape=shape, statistic=stat, value=value))

    def block(level, shape, sel):
        add(level, shape, "n", len(sel))
        for m in MEASURES:
            q1, med, q3 = _quartiles([r[m] for r in sel])
            add(level, shape, f"{m}_q1", q1)
            add(level, shape, f"{m}_median", med)
            add(level, shape, f"{m}_q3", q3)
        for f in FLAGS:
            add(level, shape, f"n_{f}", int(sum(bool(r[f]) for r in sel)))

    for lvl in LEVELS + ("POOLED",):
        for shape in SHAPES:
            block(lvl, shape, [r for r in rows if r["shape"] == shape and (lvl == "POOLED" or r["level"] == lvl)])
        correct = [r for r in rows if r["shape"] == "correct" and (lvl == "POOLED" or r["level"] == lvl)]
        q1, med, q3 = _quartiles([r["rel_adc_true_lesion"] for r in correct])
        add(lvl, "all", "rel_adc_true_lesion_q1", q1)
        add(lvl, "all", "rel_adc_true_lesion_median", med)
        add(lvl, "all", "rel_adc_true_lesion_q3", q3)
    for shape in SHAPES:
        sel = [r for r in rows if r["shape"] == shape]
        pids = sorted({r["pid"] for r in sel})
        add("ANY", shape, "n", len(pids))
        for f in FLAGS:
            add("ANY", shape, f"n_{f}", len({r["pid"] for r in sel if r[f]}))
    return out


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, float) and math.isnan(v):
        return ""
    if isinstance(v, (np.floating,)):
        return repr(float(v))
    if isinstance(v, (np.integer,)):
        return str(int(v))
    return v


def _csv_text(rows, columns):
    import io
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(columns), lineterminator="\n", extrasaction="ignore", restval="")
    w.writeheader()
    for r in rows:
        w.writerow({k: _fmt(r.get(k)) for k in columns})
    return buf.getvalue()


def _write_atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def write_outputs(rows, summary, paths=None):
    paths = paths or OUT
    _write_atomic(paths["csv"], _csv_text(rows, COLUMNS))
    _write_atomic(paths["table"], _csv_text(summary, ("level", "shape", "statistic", "value")))


def run_all(part, progress=True):
    cfg, exams, _ = F.load_inputs(part)
    stats = load_stats(STATS_CONFIRM if part == "CONFIRM" else STATS_DEV)
    geoms = None
    if part == "CONFIRM":
        geoms = {e["pid"]: e for e in json.loads(read_guarded(FEASIBILITY_JSON).decode())["examinations"]}
    rows, skipped = [], []
    for i, ex in enumerate(exams, 1):
        geom = geoms[ex["pid"]] if geoms else None
        if geom is not None and not geom["in_ls"]:
            skipped.append(ex["pid"])
            continue
        if geom is None:
            geom = F.feasibility(ex["pid"], ex["rec"], read_volume_files(cfg, ex["pid"]))
            if not geom["in_ls"]:
                skipped.append(ex["pid"])
                continue
        rows += audit_exam(ex["pid"], ex["rec"], cfg, geom=geom, stats=stats)
        if progress and (i % 10 == 0 or i == len(exams)):
            print(f"{i} of {len(exams)} examinations done", flush=True)
    return rows, skipped


def _med(rows, key, **where):
    v = [r[key] for r in rows if all(r[k] == w for k, w in where.items())]
    return float(np.median(v)) if v else math.nan


def print_report(rows, skipped):
    n_exams = len({r["pid"] for r in rows})
    print(f"examinations audited: {n_exams} (rows {len(rows)}); not in the contour arm, skipped: {len(skipped)}")
    for lvl in LEVELS:
        for shape in SHAPES:
            sel = [r for r in rows if r["level"] == lvl and r["shape"] == shape]
            print(f"  {lvl:7s} {shape:8s} n {len(sel):3d}  flags dwi {sum(r['flag_dwi'] for r in sel):3d}  low_adc {sum(r['flag_low_adc'] for r in sel):3d}  csf {sum(r['flag_csf'] for r in sel):3d}  "
                  f"any {sum(r['flag_any'] for r in sel):3d}  | median dwi_ratio {_med(sel, 'dwi_ratio'):.3f}  adc_ratio {_med(sel, 'adc_ratio'):.3f}  csf_share {_med(sel, 'csf_share'):.3f}  "
                  f"mask_px {_med(sel, 'mask_px'):.0f}  model px {_med(sel, 'shape_px_model_input'):.0f}")
    fl = [r for r in rows if r["shape"] == "false"]
    print(f"  false contour, both levels pooled: median dwi_ratio {_med(fl, 'dwi_ratio'):.3f}; examinations with any flag at either level "
          f"{len({r['pid'] for r in fl if r['flag_any']})} of {n_exams}")
    cr = [r for r in rows if r["shape"] == "correct"]
    print(f"  median rel_adc_true_lesion: PARTIAL {_med(cr, 'rel_adc_true_lesion', level='PARTIAL'):.3f}, FULL {_med(cr, 'rel_adc_true_lesion', level='FULL'):.3f}, "
          f"pooled {_med(cr, 'rel_adc_true_lesion'):.3f}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("part", nargs="?", choices=("CONFIRM", "DEV"), default="CONFIRM")
    a = p.parse_args(argv)
    rows, skipped = run_all(a.part)
    print_report(rows, skipped)
    if a.part == "CONFIRM":
        write_outputs(rows, summarize(rows))
        print(f"written: {OUT['csv']} and {OUT['table']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
