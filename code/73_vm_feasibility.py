import argparse
import csv
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import common_soop as S
import render_soop as RS
import stimuli_robust as SR
import stimuli_vm as V

ROOT = Path(HERE).parent
LEVELS = ("PARTIAL", "FULL")
KINDS = ("false", "neutral", "correct")
CHECK_REASONS = ("overlap", "brain", "side", "area")
LEVEL_REASON_KEYS = ("no_lesion_tile", "empty_shape") + CHECK_REASONS + ("valid_at_this_level",)
REASON_KEYS = ("no_lesion_tile", "empty_shape") + CHECK_REASONS + ("no_common_shift",)
NUMBER_KEYS = ("overlap_px", "brain_share", "side_share", "area_ratio", "mid_dist_mm", "cover_frac", "n_tiles", "mask_px", "ring_px", "true_px")
OUT = dict(json=ROOT / "output" / "intermediate" / "vm_feasibility.json", csv=ROOT / "data" / "tables" / "vm_feasibility.csv",
           summary_csv=ROOT / "data" / "tables" / "vm_feasibility_summary.csv")
COLUMNS = (["pid", "side", "level", "start", "n_lesion_tiles", "displayed_lesion_px"]
           + [f"{kind}_{f}" for kind in KINDS
              for f in (("ok", "reasons", "first_reason") + (() if kind == "correct" else ("shift_mm", "shown_shift_mm")) + ("overlap_px", "brain_share", "side_share", "area_ratio", "mid_dist_mm", "cover_frac"))]
           + ["false_both_levels", "neutral_both_levels", "correct_both_levels", "in_ls", "exclusion_kind", "exclusion_level", "exclusion_reason"])


def load_main_module():
    spec = importlib.util.spec_from_file_location("robust_build_images", os.path.join(HERE, "54_robust_build_images.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_inputs(part):
    mod = load_main_module()
    cfg = mod.make_cfg(part)
    return cfg, mod.load_exams(part, cfg), mod


def prepare(pid, rec, files):
    dwi, z = S.load_nifti(files["dwi"])
    adc, _ = S.load_nifti(files["adc"])
    m, _ = S.load_nifti(files["mask"])
    lesion = m > 0
    case = RS.prep_case(dwi, adc, lesion, z)
    side = rec["side"]
    if side not in ("L", "R"):
        raise ValueError(f"{pid}: side must be L or R, got {side!r}")
    mid = dict(theta_deg=float(rec["theta"]), x0_mm=float(rec["x0"]), y0_mm=float(rec["y0"]))
    offset = (float(rec["ov_dx"]), float(rec["ov_dy"]))
    ii, jj = SR.display_grid(case)
    levels = {}
    for lvl in LEVELS:
        start = int(float(rec["start_" + lvl.lower()]))
        slices = list(range(start, start + S.W))
        true = V.tile_masks(lesion.astype(np.float32), slices, ii, jj)
        levels[lvl] = dict(start=start, slices=slices, true=true, brain=V.tile_masks(case["brain"].astype(np.float32), slices, ii, jj),
                           n_lesion_tiles=int(true.reshape(len(slices), -1).any(1).sum()), displayed_lesion_px=int(true.sum()))
    return dict(pid=pid, side=side, mid=mid, offset=offset, zooms=z, lesion=lesion, ii=ii, jj=jj, dist=V.tile_signed_distance(case, mid), levels=levels,
                info=dict(pid=pid, side=side, mid=mid, offset_mm=list(offset),
                          levels={lvl: dict(start=L["start"], slices=L["slices"], n_lesion_tiles=L["n_lesion_tiles"], displayed_lesion_px=L["displayed_lesion_px"])
                                  for lvl, L in levels.items()}))


def check_at(prep, level, vol, kind):
    L = prep["levels"][level]
    sign = V.side_sign(prep["side"])
    intended = {"false": -sign, "neutral": None, "correct": sign}[kind]
    tiles = np.zeros_like(L["true"]) if vol is None or not L["true"].any() else V.tile_masks(vol, L["slices"], prep["ii"], prep["jj"])
    return V.check_shape(L["true"], tiles, L["brain"], prep["dist"], intended, kind=kind)


def search_shift(evaluate, shifts, levels):
    trials = []
    for s in shifts:
        res = evaluate(s)
        trials.append((s, res))
        if all(res[lvl]["ok"] for lvl in levels):
            return s, trials
    return None, trials


def n_failed(check):
    r = check["reasons"]
    return len(CHECK_REASONS) if ("empty_shape" in r or "no_lesion_tile" in r) else len(r)


def best_candidate(trials, level):
    best = None
    for s, res in trials:
        key = (n_failed(res[level]), abs(s))
        if best is None or key < best[0]:
            best = (key, s, res[level])
    return best[1], best[2]


def choose_cues(prep):
    lesion, zooms, mid, offset = prep["lesion"], prep["zooms"], prep["mid"], prep["offset"]
    any_lesion = any(L["true"].any() for L in prep["levels"].values())

    def false_eval(shift):
        vol = V.false_mask_volume(lesion, zooms, mid, offset, shift) if any_lesion else None
        return {lvl: check_at(prep, lvl, vol, "false") for lvl in LEVELS}

    false_pick = search_shift(false_eval, V.SHIFTS_MM, LEVELS)
    neutral = {}
    for lvl in LEVELS:
        L = prep["levels"][lvl]

        def neutral_eval(shift, lvl=lvl, L=L):
            vol = V.neutral_mask_volume(lesion, zooms, mid, shift, L["slices"]) if L["true"].any() else None
            return {lvl: check_at(prep, lvl, vol, "neutral")}

        neutral[lvl] = search_shift(neutral_eval, V.NEUTRAL_SHIFTS_MM, (lvl,))
    correct = {lvl: check_at(prep, lvl, prep["lesion"], "correct") for lvl in LEVELS}
    return false_pick, neutral, correct


def _cue(res, ok, shift, shown, trials=None, level=None):
    cue = {k: res[k] for k in NUMBER_KEYS}
    cue.update(ok=bool(ok), shift_mm=shift, shown_shift_mm=shown, reasons=list(res["reasons"]), first_reason=res["reasons"][0] if res["reasons"] else None, per_tile=res["per_tile"])
    if trials is not None and not ok:
        cue["candidates"] = [[s, list(r[level]["reasons"])] for s, r in trials]
    return cue


def _shift_cue(pick, level):
    shift, trials = pick
    if shift is not None:
        return _cue(trials[-1][1][level], True, shift, shift)
    shown, res = best_candidate(trials, level)
    return _cue(res, False, None, shown, trials, level)


def exclusion_of(cues):
    for kind in KINDS:
        if all(cues[kind][lvl]["ok"] for lvl in LEVELS):
            continue
        for lvl in LEVELS:
            if cues[kind][lvl]["first_reason"]:
                return dict(kind=kind, level=lvl, reason=cues[kind][lvl]["first_reason"])
        return dict(kind=kind, level=None, reason="no_common_shift")
    return None


def assemble(info, false_pick, neutral_picks, correct_checks):
    cues = {"false": {lvl: _shift_cue(false_pick, lvl) for lvl in LEVELS},
            "neutral": {lvl: _shift_cue(neutral_picks[lvl], lvl) for lvl in LEVELS},
            "correct": {lvl: _cue(correct_checks[lvl], correct_checks[lvl]["ok"], None, None) for lvl in LEVELS}}
    levels = {}
    for lvl in LEVELS:
        d = dict(info["levels"][lvl])
        d.update(false_ok=cues["false"][lvl]["ok"], false_shift_mm=cues["false"][lvl]["shift_mm"], neutral_ok=cues["neutral"][lvl]["ok"],
                 neutral_shift_mm=cues["neutral"][lvl]["shift_mm"], correct_ok=cues["correct"][lvl]["ok"],
                 false=cues["false"][lvl], neutral=cues["neutral"][lvl], correct=cues["correct"][lvl])
        levels[lvl] = d
    both = {kind: all(cues[kind][lvl]["ok"] for lvl in LEVELS) for kind in KINDS}
    return dict(pid=info["pid"], side=info["side"], mid=info["mid"], offset_mm=list(info["offset_mm"]), levels=levels, false_shift_mm=false_pick[0],
                false_both_levels=both["false"], neutral_both_levels=both["neutral"], correct_both_levels=both["correct"],
                in_ls=all(both.values()), exclusion=exclusion_of(cues))


def feasibility(pid, rec, files):
    prep = prepare(pid, rec, files)
    return assemble(prep["info"], *choose_cues(prep))


def summarize(records):
    sides = ("L", "R")
    out = dict(n_examinations=len(records),
               n_false_both_levels=sum(bool(r["false_both_levels"]) for r in records), n_neutral_both_levels=sum(bool(r["neutral_both_levels"]) for r in records),
               n_correct_both_levels=sum(bool(r["correct_both_levels"]) for r in records), n_ls=sum(bool(r["in_ls"]) for r in records),
               n_by_side={s: sum(r["side"] == s for r in records) for s in sides}, n_ls_by_side={s: sum(r["side"] == s and bool(r["in_ls"]) for r in records) for s in sides})
    for kind in KINDS:
        tbl = {lvl: {k: 0 for k in LEVEL_REASON_KEYS} for lvl in LEVELS}
        for r in records:
            if r[f"{kind}_both_levels"]:
                continue
            for lvl in LEVELS:
                tbl[lvl][r["levels"][lvl][kind]["first_reason"] or "valid_at_this_level"] += 1
        out[f"{kind}_first_reason"] = tbl
    excluded = {k: 0 for k in REASON_KEYS}
    detail = {}
    for r in records:
        if r["in_ls"]:
            continue
        ex = r["exclusion"]
        excluded[ex["reason"]] += 1
        key = f"{ex['kind']}|{ex['level'] or 'none'}|{ex['reason']}"
        detail[key] = detail.get(key, 0) + 1
    order = {f"{k}|{lvl}|{rs}": i for i, (k, lvl, rs) in enumerate((k, lvl, rs) for k in KINDS for lvl in LEVELS + ("none",) for rs in REASON_KEYS)}
    out["excluded_first_reason"] = excluded
    out["excluded_by_kind_level_reason"] = dict(sorted(detail.items(), key=lambda kv: order[kv[0]]))
    return out


def _flat(v):
    return "" if v is None else v


def csv_rows(records):
    rows = []
    for r in records:
        ex = r["exclusion"] or {}
        for lvl in LEVELS:
            L = r["levels"][lvl]
            row = dict(pid=r["pid"], side=r["side"], level=lvl, start=L["start"], n_lesion_tiles=L["n_lesion_tiles"], displayed_lesion_px=L["displayed_lesion_px"])
            for kind in KINDS:
                c = L[kind]
                row.update({f"{kind}_ok": c["ok"], f"{kind}_reasons": ";".join(c["reasons"]), f"{kind}_first_reason": _flat(c["first_reason"])})
                if kind != "correct":
                    row[f"{kind}_shift_mm"], row[f"{kind}_shown_shift_mm"] = _flat(c["shift_mm"]), _flat(c["shown_shift_mm"])
                for f in ("overlap_px", "brain_share", "side_share", "area_ratio", "mid_dist_mm", "cover_frac"):
                    row[f"{kind}_{f}"] = _flat(c[f])
            row.update(false_both_levels=r["false_both_levels"], neutral_both_levels=r["neutral_both_levels"], correct_both_levels=r["correct_both_levels"], in_ls=r["in_ls"],
                       exclusion_kind=_flat(ex.get("kind")), exclusion_level=_flat(ex.get("level")), exclusion_reason=_flat(ex.get("reason")))
            rows.append({k: row[k] for k in COLUMNS})
    return rows


def summary_rows(sm):
    rows = [dict(section="count", kind="", level="", key=k, n=sm[k]) for k in ("n_examinations", "n_false_both_levels", "n_neutral_both_levels", "n_correct_both_levels", "n_ls")]
    for section in ("n_by_side", "n_ls_by_side"):
        rows += [dict(section=section, kind="", level="", key=s, n=n) for s, n in sm[section].items()]
    for kind in KINDS:
        for lvl in LEVELS:
            rows += [dict(section="first_reason", kind=kind, level=lvl, key=k, n=n) for k, n in sm[f"{kind}_first_reason"][lvl].items()]
    rows += [dict(section="excluded_first_reason", kind="", level="", key=k, n=n) for k, n in sm["excluded_first_reason"].items()]
    for key, n in sm["excluded_by_kind_level_reason"].items():
        kind, lvl, reason = key.split("|")
        rows.append(dict(section="excluded_kind_level_reason", kind=kind, level=lvl, key=reason, n=n))
    return rows


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"{type(o)} is not JSON serialisable")


def _constants():
    return dict(SHIFTS_MM=list(V.SHIFTS_MM), NEUTRAL_SHIFTS_MM=list(V.NEUTRAL_SHIFTS_MM), MIN_BRAIN_SHARE=V.MIN_BRAIN_SHARE, MIN_SIDE_SHARE=V.MIN_SIDE_SHARE,
                AREA_RATIO=list(V.AREA_RATIO), GAP_PX=V.GAP_PX, WIDTH_PX=V.WIDTH_PX, levels=list(LEVELS), exclusion_order=list(KINDS), window_slices=S.W)


def _write_atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _csv_text(rows, columns):
    import io
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def write_outputs(records, sm, paths=None):
    paths = paths or OUT
    lines = ",\n".join(json.dumps(r, default=_json_default) for r in records)
    text = (f'{{\n"constants": {json.dumps(_constants())},\n"summary": {json.dumps(sm, default=_json_default)},\n"examinations": [\n{lines}\n]\n}}\n')
    _write_atomic(paths["json"], text)
    _write_atomic(paths["csv"], _csv_text(csv_rows(records), COLUMNS))
    _write_atomic(paths["summary_csv"], _csv_text(summary_rows(sm), ["section", "kind", "level", "key", "n"]))


def run_all(part, progress=True):
    cfg, exams, mod = load_inputs(part)
    records = []
    for i, ex in enumerate(exams, 1):
        records.append(feasibility(ex["pid"], ex["rec"], mod.read_files(cfg, ex["pid"])))
        if progress and (i % 10 == 0 or i == len(exams)):
            print(f"{i} of {len(exams)} examinations done", flush=True)
    return records


def print_counts(sm):
    print("counts (examinations):")
    for k in ("n_examinations", "n_false_both_levels", "n_neutral_both_levels", "n_correct_both_levels", "n_ls"):
        print(f"  {k} = {sm[k]}")
    print(f"  n_by_side = {sm['n_by_side']}   n_ls_by_side = {sm['n_ls_by_side']}")
    for kind in KINDS:
        for lvl in LEVELS:
            print(f"  {kind}, {lvl}, first reason of the best candidate, examinations without the cue: {sm[kind + '_first_reason'][lvl]}")
    print(f"  excluded by first reason (sums to {sm['n_examinations'] - sm['n_ls']}): {sm['excluded_first_reason']}")
    print(f"  excluded by cue, level and reason: {sm['excluded_by_kind_level_reason']}")


def print_dev(records):
    def mm(v):
        return "none" if v is None else f"{v:.2f}"

    for r in records:
        L = r["levels"]
        print(f"  {r['pid']} side {r['side']}: false shift {r['false_shift_mm']}; neutral shift PARTIAL {L['PARTIAL']['neutral_shift_mm']}, FULL {L['FULL']['neutral_shift_mm']}; "
              f"neutral distance mm {mm(L['PARTIAL']['neutral']['mid_dist_mm'])} / {mm(L['FULL']['neutral']['mid_dist_mm'])}; correct ok {L['PARTIAL']['correct_ok']} / {L['FULL']['correct_ok']}; "
              f"in_ls {r['in_ls']}; exclusion {r['exclusion']}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("part", nargs="?", choices=("CONFIRM", "DEV"), default="CONFIRM")
    a = p.parse_args(argv)
    records = run_all(a.part)
    sm = summarize(records)
    if a.part == "DEV":
        print_dev(records)
        print_counts(sm)
        return 0
    write_outputs(records, sm)
    print_counts(sm)
    return 0


if __name__ == "__main__":
    sys.exit(main())
