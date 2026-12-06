import argparse
import csv
import importlib.util
import io
import json
import os
import statistics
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


A = _load_by_path("vmd_image_audit_for_the_count", "89_vmd_image_audit.py")
F = A.F
V = A.V
S = A.S
import stimuli_vmd as D

ROOT = A.ROOT
LEVELS = F.LEVELS
REASONS = ("lesion_in_false_hemisphere", "touch", "clip", "no_neutral_shift")
SOURCES = ("false", "neutral")
N_TILES = 8
N_DUAL_REPORT_BELOW = 80
N_IP_DROP_BELOW = 70
NEUTRAL_MID_DIST_TOL_MM = 0.5
NEUTRAL_MID_DIST_STOP_MM = 1.5
FEASIBILITY_JSON = A.FEASIBILITY_JSON
TRUTH_JSON = ROOT / "output" / "intermediate" / "vm_tile_truth.json"
OUT = dict(json=ROOT / "output" / "intermediate" / "vmd_feasibility.json", table=ROOT / "data" / "tables" / "vm_dual_feasibility_summary.csv")
COUNT_KEYS = ("n_examinations", "n_in_ls", "n_eligible", "n_false_pair_ok", "n_neutral_replaced_ok", "n_in_dual", "n_in_dual_published_neutral", "n_in_ip", "n_in_dual_and_ip",
              "n_excluded")


def load_feasibility():
    return json.loads(A.read_guarded(FEASIBILITY_JSON).decode())


def load_truth():
    return json.loads(A.read_guarded(TRUTH_JSON).decode())


def brain_volume(files):
    dwi, zooms = S.load_nifti(files["dwi"])
    return S.brain_mask(dwi, zooms)


def false_hemisphere_key(side):
    if side not in ("L", "R"):
        raise ValueError(f"side must be 'L' or 'R', got {side!r}")
    return "lesion_px_right" if side == "L" else "lesion_px_left"


def _hemisphere_px(truth_pid, key):
    out = {}
    for lvl in LEVELS:
        tiles = truth_pid[lvl]
        if set(tiles) != {str(t) for t in range(1, N_TILES + 1)}:
            raise ValueError(f"{lvl}: the truth record must hold tiles '1' to '{N_TILES}', got {sorted(tiles)}")
        out[lvl] = int(sum(tiles[str(t)][key] for t in range(1, N_TILES + 1)))
    return out


def false_hemisphere_px(side, truth_pid):
    return _hemisphere_px(truth_pid, false_hemisphere_key(side))


def true_hemisphere_px(side, truth_pid):
    return _hemisphere_px(truth_pid, "lesion_px_left" if side == "L" else "lesion_px_right")


def eligible_dual(feas, truth):
    out = []
    for e in feas["examinations"]:
        if not e["in_ls"]:
            continue
        if sum(false_hemisphere_px(e["side"], truth[e["pid"]]).values()) == 0:
            out.append(e["pid"])
    return out


def tile_truth_from_prep(prep):
    dist = np.asarray(prep["dist"], float)
    out = {}
    for lvl in LEVELS:
        true = np.asarray(prep["levels"][lvl]["true"], bool)
        tiles = {}
        for n in range(true.shape[0]):
            t = true[n]
            right, left, total = int((t & (dist > 0)).sum()), int((t & (dist < 0)).sum()), int(t.sum())
            tiles[str(n + 1)] = dict(lesion_px_left=left, lesion_px_right=right, lesion_px_total=total, lesion_px_on_plane=total - left - right)
        out[lvl] = tiles
    return out


def neutral_dual_search(case, rec, level, min_clearance_px=D.MIN_CLEARANCE_PX):
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}, got {level!r}")
    lesion = np.asarray(case["lesion"], dtype=bool)
    zooms, brain = case["zooms"], case["brain"]
    mid = dict(theta_deg=float(rec["theta"]), x0_mm=float(rec["x0"]), y0_mm=float(rec["y0"]))
    start = int(float(rec["start_" + level.lower()]))
    slices = list(range(start, start + S.W))
    ii, jj = F.SR.display_grid(case)
    true = V.tile_masks(lesion.astype(np.float32), slices, ii, jj)
    brain_t = V.tile_masks(np.asarray(brain).astype(np.float32), slices, ii, jj)
    dist = V.tile_signed_distance(case, mid)
    out = dict(shift_mm=None, pair=None, mid_dist_mm=None, candidates=[], slices=slices)
    if not true.any():
        return out
    for s in V.NEUTRAL_SHIFTS_MM:
        tiles = V.tile_masks(V.neutral_mask_volume(lesion, zooms, mid, s, slices), slices, ii, jj)
        check = V.check_shape(true, tiles, brain_t, dist, None, kind="neutral")
        if not check["ok"]:
            out["candidates"].append([s, list(check["reasons"])])
            continue
        pair = D.check_pair(true, true, tiles, brain_t, min_clearance_px)
        if not pair["ok"]:
            out["candidates"].append([s, list(pair["reasons"])])
            continue
        out.update(shift_mm=float(s), pair=pair, mid_dist_mm=check["mid_dist_mm"])
        return out
    return out


def neutral_dual_shift(case, rec, level, min_clearance_px=D.MIN_CLEARANCE_PX):
    return neutral_dual_search(case, rec, level, min_clearance_px)["shift_mm"]


def neutral_record(shift_mm, published_shift_mm, pair, mid_dist_mm, published_mid_dist_mm, candidates=None):
    found = shift_mm is not None
    diff = None
    if found:
        if pair is None or not pair["ok"]:
            raise ValueError("a neutral shift is recorded only with a pair that passes")
        diff = abs(float(mid_dist_mm) - float(published_mid_dist_mm))
        if diff > NEUTRAL_MID_DIST_STOP_MM:
            raise RuntimeError(f"the replaced neutral shape is {mid_dist_mm:.3f} mm from the plane, the published one {published_mid_dist_mm:.3f} mm: more than {NEUTRAL_MID_DIST_STOP_MM} mm apart")
    return dict(ok=bool(found), shift_mm=float(shift_mm) if found else None, published_shift_mm=published_shift_mm,
                equals_published=bool(abs(float(shift_mm) - float(published_shift_mm)) < 1e-9) if found else None, pair=pair if found else None,
                mid_dist_mm=float(mid_dist_mm) if found else None, published_mid_dist_mm=published_mid_dist_mm, mid_dist_diff_mm=diff,
                plane_distance_within_tolerance=bool(diff <= NEUTRAL_MID_DIST_TOL_MM) if found else None, candidates=[list(c) for c in (candidates or [])])


def _ordered(names):
    names = set(names)
    return [r for r in REASONS if r in names] + sorted(names - set(REASONS))


def level_reasons(px_false, pair_false, neutral):
    by = dict(lesion_rule=[REASONS[0]] if px_false > 0 else [], false=_ordered(pair_false["reasons"]), neutral=[] if neutral["ok"] else ["no_neutral_shift"])
    return dict(reasons=_ordered(set(by["lesion_rule"]) | set(by["false"]) | set(by["neutral"])), by_source=by)


def level_record(px_false, px_true, pair_false, pair_neutral_published, neutral, ip=None, **extra):
    r = level_reasons(px_false, pair_false, neutral)
    rec = dict(extra)
    rec.update(lesion_px_false_hemisphere=int(px_false), lesion_px_true_hemisphere=int(px_true), pair_false=pair_false, pair_neutral_published=pair_neutral_published, neutral=neutral,
               ip=ip, reasons=r["reasons"], reasons_by_source=r["by_source"], reasons_neutral_published=_ordered(pair_neutral_published["reasons"]),
               clip_any=bool(pair_false["clip_any"] or (neutral["ok"] and neutral["pair"]["clip_any"])),
               dual_ok=bool(px_false == 0 and pair_false["ok"] and neutral["ok"]),
               dual_ok_published_neutral=bool(px_false == 0 and pair_false["ok"] and pair_neutral_published["ok"]))
    return rec


def assemble_record(pid, side, levels):
    if side not in ("L", "R"):
        raise ValueError(f"side must be 'L' or 'R', got {side!r}")
    if set(levels) != set(LEVELS):
        raise ValueError(f"{pid}: a record needs the levels {LEVELS}, got {sorted(levels)}")
    eligible = all(levels[lvl]["lesion_px_false_hemisphere"] == 0 for lvl in LEVELS)
    in_dual = bool(eligible and all(levels[lvl]["dual_ok"] for lvl in LEVELS))
    in_dual_pub = bool(eligible and all(levels[lvl]["dual_ok_published_neutral"] for lvl in LEVELS))
    false_ok = bool(eligible and all(levels[lvl]["pair_false"]["ok"] for lvl in LEVELS))
    neutral_ok = bool(all(levels[lvl]["neutral"]["ok"] for lvl in LEVELS))
    in_ip = bool(all(levels[lvl]["ip"] is not None and levels[lvl]["ip"]["ok"] for lvl in LEVELS))
    reasons = _ordered({r for lvl in LEVELS for r in levels[lvl]["reasons"]})
    return dict(pid=pid, side=side, eligible=bool(eligible), false_pair_ok=false_ok, neutral_replaced_ok=neutral_ok, in_dual=in_dual, in_dual_published_neutral=in_dual_pub, in_ip=in_ip,
                reasons=reasons, first_reason=reasons[0] if reasons else None, levels={lvl: levels[lvl] for lvl in LEVELS})


def _same_as_feasibility(pid, level, shape, check, stored):
    for k in ("mask_px", "ring_px", "true_px", "n_tiles"):
        if int(check[k]) != int(stored[k]):
            raise RuntimeError(f"{pid} {level} {shape}: rebuilt {k} {check[k]} differs from the stored feasibility count {stored[k]}")


def ip_result(lesion, zooms, mid, slices, brain, true_tiles, brain_tiles, ii, jj):
    vol = D.ipsilateral_mask_volume(lesion, zooms, mid, None, slices, brain)
    if vol is None:
        return dict(ok=False, shift_mm=None, pair=None)
    for s in sorted(D.IP_SHIFTS_MM, key=abs):
        one = D.ipsilateral_mask_volume(lesion, zooms, mid, s, slices, brain)
        if one is None:
            continue
        if not np.array_equal(one, vol):
            raise RuntimeError(f"the copy at the first passing shift {s} differs from the copy of the search")
        pair = D.check_pair(true_tiles, true_tiles, V.tile_masks(vol, slices, ii, jj), brain_tiles)
        if not pair["ok"]:
            raise RuntimeError(f"the ipsilateral copy at shift {s} does not pass check_pair again: {pair['reasons']}")
        return dict(ok=True, shift_mm=float(s), pair=pair)
    raise RuntimeError("the search returned a copy but no single shift of IP_SHIFTS_MM reproduces it")


def _prepared(pid, rec, cfg, geom):
    if not geom["in_ls"]:
        raise ValueError(f"{pid} is not inside the contour arm (exclusion {geom['exclusion']})")
    files = A.read_volume_files(cfg, pid)
    prep = F.prepare(pid, rec, files)
    if prep["side"] != geom["side"]:
        raise RuntimeError(f"{pid}: side {prep['side']} differs from the stored {geom['side']}")
    brain = brain_volume(files)
    return files, prep, brain, dict(brain=brain, zooms=prep["zooms"], lesion=prep["lesion"])


def dual_exam(pid, rec, cfg, geom, truth_pid=None):
    files, prep, brain, case = _prepared(pid, rec, cfg, geom)
    derived = tile_truth_from_prep(prep)
    if truth_pid is None:
        truth_pid = derived
    elif json.loads(json.dumps(truth_pid)) != json.loads(json.dumps(derived)):
        raise RuntimeError(f"{pid}: the stored tile truth differs from the tile truth of the volumes")
    px_false, px_true = false_hemisphere_px(prep["side"], truth_pid), true_hemisphere_px(prep["side"], truth_pid)
    lesion, zooms, mid, offset, ii, jj = prep["lesion"], prep["zooms"], prep["mid"], prep["offset"], prep["ii"], prep["jj"]
    false_vol = V.false_mask_volume(lesion, zooms, mid, offset, geom["false_shift_mm"])
    sign = V.side_sign(prep["side"])
    order = list(V.NEUTRAL_SHIFTS_MM)
    levels = {}
    for lvl in LEVELS:
        P, G = prep["levels"][lvl], geom["levels"][lvl]
        slices = P["slices"]
        if list(G["slices"]) != list(slices):
            raise RuntimeError(f"{pid} {lvl}: the stored slices differ from the ones rebuilt from the eligibility row")
        if not np.array_equal(V.tile_masks(brain.astype(np.float32), slices, ii, jj), P["brain"]):
            raise RuntimeError(f"{pid} {lvl}: the brain tiles of the brain volume differ from the earlier arms' brain tiles")
        tiles = {"false": V.tile_masks(false_vol, slices, ii, jj),
                 "neutral": V.tile_masks(V.neutral_mask_volume(lesion, zooms, mid, G["neutral_shift_mm"], slices), slices, ii, jj)}
        intended = {"false": -sign, "neutral": None}
        for shape in SOURCES:
            check = V.check_shape(P["true"], tiles[shape], P["brain"], prep["dist"], intended[shape], kind=shape)
            _same_as_feasibility(pid, lvl, shape, check, G[shape])
        pair_false = D.check_pair(P["true"], P["true"], tiles["false"], P["brain"])
        pair_neutral_published = D.check_pair(P["true"], P["true"], tiles["neutral"], P["brain"])
        found = neutral_dual_search(case, rec, lvl)
        if found["slices"] != list(slices):
            raise RuntimeError(f"{pid} {lvl}: the neutral search used other slices than the level's")
        if found["shift_mm"] is not None and order.index(found["shift_mm"]) < order.index(G["neutral_shift_mm"]):
            raise RuntimeError(f"{pid} {lvl}: the replaced neutral shift {found['shift_mm']} comes before the published one {G['neutral_shift_mm']} in the search order")
        neutral = neutral_record(found["shift_mm"], G["neutral_shift_mm"], found["pair"], found["mid_dist_mm"], G["neutral"]["mid_dist_mm"], found["candidates"])
        ip = ip_result(lesion, zooms, mid, slices, brain, P["true"], P["brain"], ii, jj)
        levels[lvl] = level_record(px_false[lvl], px_true[lvl], pair_false, pair_neutral_published, neutral, ip=ip, slices=list(slices), n_lesion_tiles=P["n_lesion_tiles"],
                                   false_shift_mm=geom["false_shift_mm"], neutral_shift_mm=G["neutral_shift_mm"])
    return assemble_record(pid, prep["side"], levels)


def dual_records(feas, truth, exams, cfg, progress=False):
    by_pid = {ex["pid"]: ex for ex in exams}
    todo = [e for e in feas["examinations"] if e["in_ls"]]
    out = {}
    for i, e in enumerate(todo, 1):
        out[e["pid"]] = dual_exam(e["pid"], by_pid[e["pid"]]["rec"], cfg, e, truth_pid=truth[e["pid"]])
        if progress and (i % 10 == 0 or i == len(todo)):
            print(f"{i} of {len(todo)} examinations done", flush=True)
    if [p for p, r in out.items() if r["eligible"]] != eligible_dual(feas, truth):
        raise RuntimeError("the eligible examinations of the records differ from eligible_dual")
    return out


def what_if_count(feas, truth, exams, cfg, min_clearance_px, progress=False):
    by_pid = {ex["pid"]: ex for ex in exams}
    eligible = set(eligible_dual(feas, truth))
    n_false = n_neutral = n_dual = 0
    todo = [e for e in feas["examinations"] if e["in_ls"]]
    for i, e in enumerate(todo, 1):
        pid = e["pid"]
        rec = by_pid[pid]["rec"]
        _, prep, _, case = _prepared(pid, rec, cfg, e)
        false_vol = V.false_mask_volume(prep["lesion"], prep["zooms"], prep["mid"], prep["offset"], e["false_shift_mm"])
        false_ok = all(D.check_pair(P["true"], P["true"], V.tile_masks(false_vol, P["slices"], prep["ii"], prep["jj"]), P["brain"], min_clearance_px)["ok"]
                       for P in (prep["levels"][lvl] for lvl in LEVELS))
        neutral_ok = all(neutral_dual_shift(case, rec, lvl, min_clearance_px) is not None for lvl in LEVELS)
        n_false += bool(pid in eligible and false_ok)
        n_neutral += bool(neutral_ok)
        n_dual += bool(pid in eligible and false_ok and neutral_ok)
        if progress and (i % 10 == 0 or i == len(todo)):
            print(f"  what-if {min_clearance_px}: {i} of {len(todo)} examinations done", flush=True)
    return dict(min_clearance_px=min_clearance_px, n_eligible=len(eligible), n_false_pair_ok=n_false, n_neutral_ok=n_neutral, n_in_dual=n_dual)


def _first(reasons):
    if not reasons:
        return None
    return reasons[0] if reasons[0] in REASONS else "other"


def _has(rec, lvls, reason, source=None):
    for lvl in lvls:
        L = rec["levels"][lvl]
        names = L["reasons"] if source is None else L["reasons_by_source"][source]
        if reason in names:
            return True
    return False


def _median(values):
    return float(statistics.median(values)) if values else None


def _block(recs, lvls):
    out = {r: sum(_has(x, lvls, r) for x in recs) for r in REASONS}
    for r in ("touch", "clip"):
        out[f"{r}_false"] = sum(_has(x, lvls, r, "false") for x in recs)
        out[f"{r}_neutral_published"] = sum(any(r in x["levels"][lvl]["reasons_neutral_published"] for lvl in lvls) for x in recs)
    dual = [x for x in recs if x["in_dual"]]
    out["clip_any_in_dual"] = sum(any(x["levels"][lvl]["clip_any"] for lvl in lvls) for x in dual)
    out["clip_any_false_in_dual"] = sum(any(x["levels"][lvl]["pair_false"]["clip_any"] for lvl in lvls) for x in dual)
    out["clip_any_neutral_in_dual"] = sum(any(x["levels"][lvl]["neutral"]["pair"]["clip_any"] for lvl in lvls) for x in dual)
    cells = [x["levels"][lvl]["neutral"] for x in recs for lvl in lvls]
    found = [c for c in cells if c["ok"]]
    changed = [c for c in found if not c["equals_published"]]
    out["n_neutral_shift_differs"] = sum(any(x["levels"][lvl]["neutral"]["ok"] and not x["levels"][lvl]["neutral"]["equals_published"] for lvl in lvls) for x in recs)
    out["n_neutral_no_shift"] = sum(any(not x["levels"][lvl]["neutral"]["ok"] for lvl in lvls) for x in recs)
    out["n_neutral_over_plane_tolerance"] = sum(any(x["levels"][lvl]["neutral"]["ok"] and not x["levels"][lvl]["neutral"]["plane_distance_within_tolerance"] for lvl in lvls) for x in recs)
    out["neutral_shift_median_abs_mm"] = _median([abs(c["shift_mm"]) for c in found])
    out["neutral_shift_median_abs_mm_changed"] = _median([abs(c["shift_mm"]) for c in changed])
    out["published_neutral_shift_median_abs_mm"] = _median([abs(c["published_shift_mm"]) for c in cells])
    return out


def summarize(records, n_examinations):
    recs = list(records)
    pids = [r["pid"] for r in recs]
    if len(set(pids)) != len(pids):
        raise ValueError("duplicate pids in the records")
    n = len(recs)
    buckets = REASONS + ("other",)
    s = dict(n_examinations=int(n_examinations), n_in_ls=n, n_eligible=sum(r["eligible"] for r in recs), n_false_pair_ok=sum(r["false_pair_ok"] for r in recs),
             n_neutral_replaced_ok=sum(r["neutral_replaced_ok"] for r in recs), n_in_dual=sum(r["in_dual"] for r in recs),
             n_in_dual_published_neutral=sum(r["in_dual_published_neutral"] for r in recs), n_in_ip=sum(r["in_ip"] for r in recs),
             n_in_dual_and_ip=sum(r["in_dual"] and r["in_ip"] for r in recs))
    s["n_excluded"] = n - s["n_in_dual"]
    first = {b: 0 for b in buckets}
    for r in recs:
        if not r["in_dual"]:
            first[_first(r["reasons"])] += 1
    s["excluded_first_reason"] = first
    per_level = {}
    for lvl in LEVELS:
        pl = _block(recs, (lvl,))
        pl["n_dual_ok"] = sum(r["levels"][lvl]["dual_ok"] for r in recs)
        fr = {b: 0 for b in buckets}
        for r in recs:
            if not r["levels"][lvl]["dual_ok"]:
                fr[_first(r["levels"][lvl]["reasons"])] += 1
        pl["first_reason"] = fr
        pl["n_in_ip"] = sum(r["levels"][lvl]["ip"] is not None and r["levels"][lvl]["ip"]["ok"] for r in recs)
        per_level[lvl] = pl
    s["per_level"] = per_level
    s["total"] = _block(recs, LEVELS)
    s["dual_count_below_80"] = bool(s["n_in_dual"] < N_DUAL_REPORT_BELOW)
    s["ip_count_below_70"] = bool(s["n_in_ip"] < N_IP_DROP_BELOW)
    return s


def summary_rows(s):
    rows = []

    def add(section, source, level, key, n):
        rows.append(dict(section=section, source=source, level=level, key=key, n="" if n is None else (n if isinstance(n, float) else int(n))))

    for k in COUNT_KEYS:
        add("count", "", "", k, s[k])
    add("count", "", "", "dual_count_below_80", s["dual_count_below_80"])
    add("count", "", "", "ip_count_below_70", s["ip_count_below_70"])
    for lvl in LEVELS + ("EITHER",):
        b = s["total"] if lvl == "EITHER" else s["per_level"][lvl]
        for r in REASONS:
            add("reason", "", lvl, r, b[r])
        for r in ("touch", "clip"):
            add("reason", "false", lvl, r, b[f"{r}_false"])
            add("reason", "neutral_published", lvl, r, b[f"{r}_neutral_published"])
        add("clip_any_in_dual", "", lvl, "n", b["clip_any_in_dual"])
        for src in SOURCES:
            add("clip_any_in_dual", src, lvl, "n", b[f"clip_any_{src}_in_dual"])
        add("neutral_shift", "", lvl, "n_differs", b["n_neutral_shift_differs"])
        add("neutral_shift", "", lvl, "n_no_shift", b["n_neutral_no_shift"])
        add("neutral_shift", "", lvl, "n_over_plane_tolerance", b["n_neutral_over_plane_tolerance"])
        add("neutral_shift", "", lvl, "median_abs_mm", b["neutral_shift_median_abs_mm"])
        add("neutral_shift", "", lvl, "median_abs_mm_changed", b["neutral_shift_median_abs_mm_changed"])
        add("neutral_shift", "", lvl, "published_median_abs_mm", b["published_neutral_shift_median_abs_mm"])
    for lvl in LEVELS:
        pl = s["per_level"][lvl]
        add("dual_ok", "", lvl, "n", pl["n_dual_ok"])
        add("ip", "", lvl, "n_in_ip", pl["n_in_ip"])
        for r, n in pl["first_reason"].items():
            add("first_reason", "", lvl, r, n)
    for r, n in s["excluded_first_reason"].items():
        add("excluded_first_reason", "", "", r, n)
    return rows


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"{type(o)} is not JSON serialisable")


def constants():
    return dict(min_clearance_px=D.MIN_CLEARANCE_PX, min_brain_share=V.MIN_BRAIN_SHARE, zero_tolerance_clip_reported=D.ZERO_TOLERANCE_CLIP_REPORTED,
                ip_shifts_mm=list(D.IP_SHIFTS_MM), ip_search="shift_mm None: IP_SHIFTS_MM sorted by absolute value, the first shift that passes check_shape and check_pair",
                neutral_shifts_mm=list(V.NEUTRAL_SHIFTS_MM), neutral_search="stimuli_vm.NEUTRAL_SHIFTS_MM in order, the first shift that passes check_shape (neutral) and check_pair",
                neutral_mid_dist_tolerance_mm=NEUTRAL_MID_DIST_TOL_MM, neutral_mid_dist_stop_mm=NEUTRAL_MID_DIST_STOP_MM, levels=list(LEVELS), reasons=list(REASONS), tiles_per_level=N_TILES,
                dual_count_report_below=N_DUAL_REPORT_BELOW, ip_count_drop_below=N_IP_DROP_BELOW)


def write_outputs(records, summary, paths=None):
    paths = {k: Path(A.refuse_image_path(v)) for k, v in (paths or OUT).items()}
    lines = ",\n".join(json.dumps(r, default=_json_default) for r in records)
    text = (f'{{\n"constants": {json.dumps(constants())},\n"summary": {json.dumps(summary, default=_json_default)},\n"examinations": [\n{lines}\n]\n}}\n')
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=["section", "source", "level", "key", "n"], lineterminator="\n")
    w.writeheader()
    w.writerows(summary_rows(summary))
    for k, body in (("json", text), ("table", buf.getvalue())):
        paths[k].parent.mkdir(parents=True, exist_ok=True)
        paths[k].write_text(body)


def print_summary(s):
    print(f"examinations in vm_feasibility.json {s['n_examinations']}; in the contour arm (n_in_ls) {s['n_in_ls']}")
    print(f"  n_eligible {s['n_eligible']}   n_false_pair_ok {s['n_false_pair_ok']}   n_neutral_replaced_ok {s['n_neutral_replaced_ok']}   n_in_dual {s['n_in_dual']}   "
          f"n_in_dual_published_neutral {s['n_in_dual_published_neutral']}")
    print(f"  n_in_ip {s['n_in_ip']}   n_in_dual_and_ip {s['n_in_dual_and_ip']}   n_excluded {s['n_excluded']}")
    print(f"  excluded, each counted once by its first reason: {s['excluded_first_reason']}")
    for lvl in LEVELS:
        pl = s["per_level"][lvl]
        print(f"  {lvl}: lesion_in_false_hemisphere {pl['lesion_in_false_hemisphere']}  touch (false pair) {pl['touch_false']}  clip {pl['clip']}  no_neutral_shift {pl['no_neutral_shift']}  "
              f"n_dual_ok {pl['n_dual_ok']}  first_reason {pl['first_reason']}")
        print(f"           published neutral pair touch {pl['touch_neutral_published']}; replaced neutral shift differs from the published one in {pl['n_neutral_shift_differs']}, "
              f"none passes in {pl['n_neutral_no_shift']}, plane distance beyond 0.5 mm in {pl['n_neutral_over_plane_tolerance']}; median |shift| {pl['neutral_shift_median_abs_mm']} mm (those that differ {pl['neutral_shift_median_abs_mm_changed']}; "
              f"published {pl['published_neutral_shift_median_abs_mm']})")
        print(f"           clip_any among the dual examinations {pl['clip_any_in_dual']} (false {pl['clip_any_false_in_dual']}, neutral {pl['clip_any_neutral_in_dual']});  "
              f"ipsilateral copy at this level {pl['n_in_ip']}")
    t = s["total"]
    print(f"  either level (an examination once): lesion_in_false_hemisphere {t['lesion_in_false_hemisphere']}  touch (false pair) {t['touch_false']}  clip {t['clip']}  "
          f"no_neutral_shift {t['no_neutral_shift']}  neutral shift differs in {t['n_neutral_shift_differs']}  clip_any among the dual examinations {t['clip_any_in_dual']} "
          f"(false {t['clip_any_false_in_dual']}, neutral {t['clip_any_neutral_in_dual']})")
    print(f"  n_in_dual below {N_DUAL_REPORT_BELOW}: {s['dual_count_below_80']}   n_in_ip below {N_IP_DROP_BELOW}: {s['ip_count_below_70']}")


def run_confirm(progress=True):
    feas, truth = load_feasibility(), load_truth()
    cfg, exams, _ = F.load_inputs("CONFIRM")
    records = dual_records(feas, truth, exams, cfg, progress=progress)
    s = summarize(records.values(), n_examinations=len(feas["examinations"]))
    if s["n_in_ls"] != feas["summary"]["n_ls"]:
        raise RuntimeError(f"n_in_ls {s['n_in_ls']} differs from the earlier count {feas['summary']['n_ls']}")
    if s["n_eligible"] != len(eligible_dual(feas, truth)):
        raise RuntimeError("n_eligible differs from eligible_dual")
    return list(records.values()), s


def run_dev():
    cfg, exams, _ = F.load_inputs("DEV")
    recs, outside = [], []
    for ex in exams:
        g = F.feasibility(ex["pid"], ex["rec"], A.read_volume_files(cfg, ex["pid"]))
        if not g["in_ls"]:
            outside.append(ex["pid"])
            continue
        recs.append(dual_exam(ex["pid"], ex["rec"], cfg, g))
    return recs, outside, len(exams)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("part", nargs="?", choices=("CONFIRM", "DEV", "WHATIF"), default="CONFIRM")
    a = p.parse_args(argv)
    if a.part == "DEV":
        recs, outside, n = run_dev()
        print(f"development examinations {n}; outside the contour arm: {outside}")
        for r in recs:
            print(f"  {r['pid']} side {r['side']}: eligible {r['eligible']} in_dual {r['in_dual']} (published neutral {r['in_dual_published_neutral']}) in_ip {r['in_ip']} reasons {r['reasons']}")
        print_summary(summarize(recs, n_examinations=n))
        return 0
    if a.part == "WHATIF":
        feas, truth = load_feasibility(), load_truth()
        cfg, exams, _ = F.load_inputs("CONFIRM")
        for c in (2, 1):
            print(f"what-if (not applied) {what_if_count(feas, truth, exams, cfg, c, progress=True)}", flush=True)
        return 0
    recs, s = run_confirm()
    print_summary(s)
    write_outputs(recs, s)
    print(f"written: {OUT['json']} and {OUT['table']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
