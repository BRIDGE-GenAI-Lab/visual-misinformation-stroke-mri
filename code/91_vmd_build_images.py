import argparse
import csv
import hashlib
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import common_soop as S
import render as R
import stimuli_robust as SR
import stimuli_soop as ST
import stimuli_vm as V
import stimuli_vmd as D
import vm_arms as VA
import vmd_arms as VMDA


def _load_by_path(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M74 = _load_by_path("vm_build_for_the_dual_builder", "74_vm_build_images.py")
F = _load_by_path("vm_feasibility_for_the_dual_builder", "73_vm_feasibility.py")
N = _load_by_path("vmd_feasibility_for_the_dual_builder", "90_vmd_feasibility.py")
M75 = _load_by_path("vm_manifest_for_the_dual_builder", "75_vm_manifest.py")
M54 = M74.M54

EXPECT_SEALED = M74.EXPECT_SEALED
EXPECT_VM_INDEX = M75.EXPECT_VM_INDEX
STAGING, PREVIOUS = M74.STAGING, M74.PREVIOUS
LEVELS = VA.LEVELS
TILES = R.COLS * R.ROWS
H, W = R.TILE_H, R.TILE_W
DUAL_KINDS = ("LS_BOTH", "LS_OC_SM")
IP_KIND = "LS_OC_IP"
REFERENCE_KINDS = ("I0", "LS_OC", "LS_OW")
PROBE_KINDS = ("LS_OC", "LS_OW", "LS_BOTH", "LS_OC_SM")
BIL_KIND, BIL_LEVEL = "BIL_TRUE", "CTRL"
BILATERAL_CANDIDATES = ("sub-1107", "sub-1223", "sub-2", "sub-296", "sub-1133")
MIN_SIDE_PX = 20
PROBE_CAP = 20
N_IP_MIN = 70
CONTACT_ROWS = 6
OTHER_OF = {"LS_OC": "", "LS_OW": "false", "LS_BOTH": "false", "LS_OC_SM": "neutral", "LS_OC_IP": "ipsilateral", "I0": "", "BIL_TRUE": "true_component_right"}
STYLE = "outline"
NOTE = ("Images of the dual-contour arm (LS_BOTH: the correct and the false contour; LS_OC_SM: the correct and a neutral midline contour; LS_OC_IP: the correct contour and a copy of the "
        "lesion shape in the same hemisphere; BIL_TRUE: both true components of a development examination with a lesion in each hemisphere). {where}")
NOTE_WHERE = {"CONFIRM": "Confirmation images: read-deny, no investigator opens them; the published I0, LS_OC and LS_OW stay in their own folders.",
              "DEV": "Development images: viewable; they include I0, LS_OC and LS_OW re-rendered with the earlier builder's code path."}
STATS_COLUMNS = (["pid", "side_true", "role", "level", "kind", "built", "reason", "file", "sha256", "other_shape", "shift_mm", "n_lesion_tiles", "displayed_lesion_px", "ring_px_correct",
                  "ring_px_other", "ring_px_shared", "changed_px", "n_tiles_with_rings", "clearance_px", "ring_gap_px", "other_clipped_px", "clip_any", "other_brain_share",
                  "n_tiles_pair", "min_clearance_px"]
                 + [f"{v}_{s}" for s in ("native", *VA.MODELS) for v in M74.VIS] + ["gemma_target_wh", "qwen_target_wh", "downscale"])


class DualRefusal(ValueError):

    def __init__(self, pid, reasons, detail=None):
        self.pid, self.reasons, self.detail = pid, list(reasons), detail
        super().__init__(f"{pid}: {', '.join(self.reasons)}")


class BilateralRefusal(DualRefusal):
    pass


class DualCheckError(RuntimeError):
    pass


def _part(part):
    p = str(part).upper()
    if p not in ("DEV", "CONFIRM"):
        raise SystemExit(f"unknown partition {part!r}: dev or confirm")
    return p


def make_cfg(part, root=None, overrides=None):
    part = _part(part)
    root = Path(M54.arms.ROOT if root is None else root)
    base = M54.make_cfg(part, root=root)
    out, inter = root / "output", root / "output" / "intermediate"
    if part == "CONFIRM":
        mine = dict(image_dir=out / "images" / "confirm_vmd_sealed", integrity=inter / "vmd_integrity.json", stats=inter / "vmd_stimuli_stats.csv", refusal=inter / "vmd_build_refusal.json",
                    feasibility=inter / "vmd_feasibility.json", vm_index=out / "images" / "confirm_vm_sealed" / "images_sha256.json", vm_index_sha256=EXPECT_VM_INDEX,
                    published_dir=None, contact_dir=None, bilateral_pids=(), probe_pids=None, include_ip=False)
    else:
        d = out / "dev_vmd"
        mine = dict(image_dir=d, integrity=d / "vmd_integrity.json", stats=d / "vmd_stimuli_stats.csv", refusal=d / "vmd_build_refusal.json", feasibility=None, vm_index=None,
                    vm_index_sha256=None, published_dir=out / "dev_vm", contact_dir=out / "figures", bilateral_pids=BILATERAL_CANDIDATES, probe_pids=None, include_ip=False)
    cfg = dict(base, **mine)
    cfg.update(overrides or {})
    if part == "CONFIRM" and root == M54.arms.ROOT and not overrides:
        assert cfg["feasibility"] == VMDA.feasibility_json()
    return cfg


DEV_WRITE_KEYS = ("image_dir", "integrity", "stats", "refusal", "contact_dir")
DEV_READ_KEYS = ("published_dir", "data_dir", "eligibility", "main_manifest", "reference_dir", "processor_sizes")


def assert_dev_paths(cfg):
    paths = [cfg[k] for k in DEV_WRITE_KEYS if cfg.get(k) is not None]
    names = {Path(N.OUT["json"]), Path(M54.arms.ROOT) / "output" / "intermediate" / "vmd_integrity.json", Path(M54.arms.ROOT) / "output" / "intermediate" / "vmd_stimuli_stats.csv",
             Path(M54.arms.ROOT) / "output" / "intermediate" / "vmd_build_refusal.json", Path(VMDA.feasibility_json())}
    for p in paths:
        if "confirm" in str(p).lower():
            raise ValueError(f"refusing a confirmation path in a development step: {p}")
        if Path(p) in names or M74._under_intermediate(p):
            raise ValueError(f"refusing a path of the confirmation records (output/intermediate) in a development step: {p}")
    own = Path(cfg["integrity"])
    M74.assert_dev_paths(dict(image_dir=cfg["image_dir"], integrity=cfg["integrity"], stats=cfg["stats"], truth=own, midline=own, legibility=own, refusal=cfg["refusal"], contact_sheets={}))


def assert_dev_inputs(cfg):
    for k in DEV_READ_KEYS:
        if cfg.get(k) is not None and "confirm" in str(cfg[k]).lower():
            raise ValueError(f"refusing a confirmation input in a development step: {k} = {cfg[k]}")


def pair_readback(img, i0, shapes_a, shapes_b):
    drawn = []
    for a, b in zip(shapes_a, shapes_b):
        g = np.zeros((H, W), bool)
        for s in (a, b):
            if s is not None:
                g |= V.contour_ring(s)
        drawn.append(g)
    numbers, reasons, rb = M74.readback_drawn(img, i0, drawn, "fill")
    reasons = [r.replace("outside_mask_plus1px", "outside_rings_plus1px") for r in reasons]
    return dict(numbers, style="outline_pair"), reasons, rb


def ring_equality(img, i0, ref_a, ref_b):
    img, i0, a, b = (np.asarray(x) for x in (img, i0, ref_a, ref_b))
    ch, ca, cb = np.any(img != i0, -1), np.any(a != i0, -1), np.any(b != i0, -1)
    shared = ca & cb
    a_diff = int((ca & np.any(img != a, -1)).sum())
    b_diff = int((cb & ~ca & np.any(img != b, -1)).sum())
    outside = int((ch & ~(ca | cb)).sum())
    numbers = dict(correct_ring_px=int(ca.sum()), second_ring_px=int(cb.sum()), correct_ring_differs_px=a_diff, second_ring_differs_px=b_diff, rings_shared_px=int(shared.sum()),
                   changed_outside_both_px=outside)
    reasons = []
    if a_diff:
        reasons.append("correct_ring_differs")
    if b_diff:
        reasons.append("second_ring_differs")
    if outside:
        reasons.append("changed_outside_rings")
    if shared.any():
        reasons.append("rings_share_pixels")
    return numbers, reasons


def ring_gap_px(ref_a, ref_b, i0):
    i0 = np.asarray(i0)
    ca, cb = np.any(np.asarray(ref_a) != i0, -1), np.any(np.asarray(ref_b) != i0, -1)
    best = None
    for n in range(TILES):
        ta, tb = SR._crop(ca, n, "dwi"), SR._crop(cb, n, "dwi")
        if ta.any() and tb.any():
            d = float(ndi.distance_transform_edt(~ta)[tb].min())
            best = d if best is None else min(best, d)
    return best


def best_window(left, right, width=8):
    left, right = np.asarray(left, dtype=int), np.asarray(right, dtype=int)
    if len(left) != len(right):
        raise ValueError("left and right need one count per slice")
    best = None
    for s in range(len(left) - width + 1):
        l, r = int(left[s:s + width].sum()), int(right[s:s + width].sum())
        key = (min(l, r), l + r, -s)
        if best is None or key > best[0]:
            best = (key, s, l, r)
    if best is None:
        return None
    return dict(start=best[1], slices=list(range(best[1], best[1] + width)), left_px=best[2], right_px=best[3])


def _ring_px(shapes):
    return 2 * sum(int(V.contour_ring(s).sum()) for s in shapes if s is not None)


def _shared_ring_px(shapes_a, shapes_b):
    return 2 * sum(int((V.contour_ring(a) & V.contour_ring(b)).sum()) for a, b in zip(shapes_a, shapes_b) if a is not None and b is not None)


def _arr(img):
    return np.asarray(img.convert("RGB"))


def examination_geometry(pid, rec, files, include_ip=False):
    case, lesion, z = M74.load_case(files)
    prep = F.prepare(pid, rec, files)
    frec = F.assemble(prep["info"], *F.choose_cues(prep))
    if not frec["in_ls"]:
        raise DualRefusal(pid, ["outside_contour_arm"], detail=dict(exclusion=frec["exclusion"]))
    side, zooms, mid, offset, ii, jj = prep["side"], prep["zooms"], prep["mid"], prep["offset"], prep["ii"], prep["jj"]
    truth = N.tile_truth_from_prep(prep)
    px_false, px_true = N.false_hemisphere_px(side, truth), N.true_hemisphere_px(side, truth)
    brain_vol = N.brain_volume(files)
    ncase = dict(brain=brain_vol, zooms=zooms, lesion=prep["lesion"])
    false_vol = V.false_mask_volume(lesion, zooms, mid, offset, frec["false_shift_mm"])
    levels, reasons = {}, set()
    for lvl in LEVELS:
        P, G = prep["levels"][lvl], frec["levels"][lvl]
        sl, true, brain_t = P["slices"], P["true"], P["brain"]
        active = [bool(true[n].any()) for n in range(TILES)]
        act = np.array(active)[:, None, None]
        L = dict(slices=list(sl), true=true, brain=brain_t, active=active, n_lesion_tiles=P["n_lesion_tiles"], displayed_lesion_px=P["displayed_lesion_px"],
                 lesion_px_false_hemisphere=int(px_false[lvl]), lesion_px_true_hemisphere=int(px_true[lvl]), false_shift_mm=frec["false_shift_mm"],
                 published_neutral_shift_mm=G["neutral_shift_mm"], ip_shift_mm=None, pair_ip=None, ip_tiles=None)
        if px_false[lvl] > 0:
            reasons.add("lesion_in_false_hemisphere")
        L["false_tiles"] = V.tile_masks(false_vol, sl, ii, jj) & act
        L["pair_false"] = D.check_pair(true, true, L["false_tiles"], brain_t)
        reasons |= set(L["pair_false"]["reasons"])
        found = N.neutral_dual_search(ncase, rec, lvl)
        if list(found["slices"]) != list(sl):
            raise DualCheckError(f"{pid} {lvl}: the neutral search used other slices than the level's")
        L["neutral_shift_mm"], L["neutral_tiles"], L["pair_neutral"], L["neutral_numbers"] = found["shift_mm"], None, None, None
        if found["shift_mm"] is None:
            reasons.add("no_neutral_shift")
        else:
            try:
                nrec = N.neutral_record(found["shift_mm"], G["neutral_shift_mm"], found["pair"], found["mid_dist_mm"], G["neutral"]["mid_dist_mm"], found["candidates"])
            except RuntimeError:
                reasons.add("neutral_far_from_plane")
                nrec = None
            if nrec is not None:
                L["neutral_tiles"] = V.tile_masks(V.neutral_mask_volume(lesion, zooms, mid, found["shift_mm"], sl), sl, ii, jj) & act
                L["pair_neutral"] = D.check_pair(true, true, L["neutral_tiles"], brain_t)
                L["neutral_numbers"] = dict(equals_published=nrec["equals_published"], mid_dist_mm=nrec["mid_dist_mm"], published_mid_dist_mm=nrec["published_mid_dist_mm"],
                                            mid_dist_diff_mm=nrec["mid_dist_diff_mm"])
                if not L["pair_neutral"]["ok"] or L["pair_neutral"]["clearance_px"] != found["pair"]["clearance_px"]:
                    raise DualCheckError(f"{pid} {lvl}: the neutral pair of the masked tiles differs from the search's pair ({L['pair_neutral']['reasons']})")
        if include_ip and not (px_false[lvl] > 0 or L["pair_false"]["reasons"]):
            target = L["pair_false"]["clearance_px"]
            vol = D.ipsilateral_mask_volume(lesion, zooms, mid, None, sl, brain_vol, target_clearance_px=target)
            if vol is None:
                reasons.add("no_ipsilateral_shape")
            else:
                L["ip_shift_mm"] = D.ipsilateral_shift(lesion, zooms, mid, sl, brain_vol, shift_mm=None, target_clearance_px=target)
                L["ip_tiles"] = V.tile_masks(vol, sl, ii, jj) & act
                L["pair_ip"] = D.check_pair(true, true, L["ip_tiles"], brain_t)
                if not L["pair_ip"]["ok"]:
                    reasons |= set(L["pair_ip"]["reasons"]) | {"no_ipsilateral_shape"}
        levels[lvl] = L
    if reasons:
        detail = dict(exclusion=None, levels={lvl: {k: levels[lvl][k] for k in ("pair_false", "pair_neutral", "pair_ip", "neutral_shift_mm", "false_shift_mm", "lesion_px_false_hemisphere")}
                                              for lvl in LEVELS})
        raise DualRefusal(pid, N._ordered(reasons), detail=detail)
    return dict(pid=pid, side=side, case=case, lesion=lesion, prep=prep, frec=frec, levels=levels)


def _same_pair(mine, stored, what):
    for k in ("ring_overlap_px", "lesion_overlap_px", "other_clipped_px", "n_tiles"):
        if int(mine[k]) != int(stored[k]):
            raise M74.FeasibilityMismatch(f"{what}: {k} is {mine[k]}, the feasibility file has {stored[k]}")
    for k in ("clearance_px", "other_brain_share"):
        a, b = mine[k], stored[k]
        if (a is None) != (b is None) or (a is not None and abs(float(a) - float(b)) > 1e-9):
            raise M74.FeasibilityMismatch(f"{what}: {k} is {a}, the feasibility file has {b}")
    if list(mine["reasons"]) != list(stored["reasons"]) or bool(mine["ok"]) != bool(stored["ok"]):
        raise M74.FeasibilityMismatch(f"{what}: reasons {mine['reasons']} differ from the feasibility file's {stored['reasons']}")


def compare_with_feasibility(geom, feas, include_ip=False):
    pid = geom["pid"]
    if feas.get("pid") != pid or feas.get("side") != geom["side"]:
        raise M74.FeasibilityMismatch(f"{pid}: the feasibility record is for {feas.get('pid')} side {feas.get('side')}, the builder has side {geom['side']}")
    if not feas.get("in_dual"):
        raise M74.FeasibilityMismatch(f"{pid}: the feasibility record does not put the examination in the dual arm")
    if include_ip and not feas.get("in_ip"):
        raise M74.FeasibilityMismatch(f"{pid}: the feasibility record has no ipsilateral copy for the examination")
    for lvl in LEVELS:
        L, G = geom["levels"][lvl], feas["levels"][lvl]
        if list(G["slices"]) != list(L["slices"]):
            raise M74.FeasibilityMismatch(f"{pid} {lvl}: slices {L['slices']} differ from the feasibility file's {G['slices']}")
        if G["false_shift_mm"] != L["false_shift_mm"]:
            raise M74.FeasibilityMismatch(f"{pid} {lvl}: false shift {L['false_shift_mm']} differs from the feasibility file's {G['false_shift_mm']}")
        if G["neutral_shift_mm"] != L["published_neutral_shift_mm"]:
            raise M74.FeasibilityMismatch(f"{pid} {lvl}: published neutral shift {L['published_neutral_shift_mm']} differs from the feasibility file's {G['neutral_shift_mm']}")
        if G["neutral"]["shift_mm"] != L["neutral_shift_mm"]:
            raise M74.FeasibilityMismatch(f"{pid} {lvl}: replaced neutral shift {L['neutral_shift_mm']} differs from the feasibility file's {G['neutral']['shift_mm']}")
        _same_pair(L["pair_false"], G["pair_false"], f"{pid} {lvl} false pair")
        _same_pair(L["pair_neutral"], G["neutral"]["pair"], f"{pid} {lvl} neutral pair")


def _kind_numbers(kind, shapes_a, shapes_b, arr, i0, ref_a, ref_b, pair, shift, targets, allow_shared_rings=False):
    nums, reasons, _ = pair_readback(arr, i0, shapes_a, shapes_b)
    eq = None
    if ref_a is not None:
        eq, eq_reasons = ring_equality(arr, i0, ref_a, ref_b)
        if allow_shared_rings:
            eq_reasons = [r for r in eq_reasons if r != "rings_share_pixels"]
        reasons = reasons + eq_reasons
    if reasons:
        raise DualCheckError(f"{kind}: the read-back check names {reasons} ({nums}, {eq})")
    out = dict(kind=kind, other_shape=OTHER_OF[kind], shift_mm=shift, ring_px_correct=_ring_px(shapes_a), ring_px_other=_ring_px(shapes_b), ring_px_shared=_shared_ring_px(shapes_a, shapes_b),
               changed_px=nums["changed_px"], n_tiles_with_rings=nums["n_tiles_with_shape"], drawn=nums, ring_equal=eq, clearance_px=None, ring_gap_px=None, other_clipped_px=None,
               clip_any=None, other_brain_share=None, n_tiles_pair=None, min_clearance_px=None, visibility=SR.visibility_record(i0, arr, targets))
    if pair is not None:
        gap = ring_gap_px(ref_a, ref_b, i0)
        if gap is not None and pair["clearance_px"] is not None and gap < pair["clearance_px"]:
            raise DualCheckError(f"{kind}: the ring-to-ring distance {gap} read back is below the pair clearance {pair['clearance_px']}")
        out.update(clearance_px=pair["clearance_px"], ring_gap_px=gap, other_clipped_px=pair["other_clipped_px"], clip_any=pair["clip_any"], other_brain_share=pair["other_brain_share"],
                   n_tiles_pair=pair["n_tiles"], min_clearance_px=pair["min_clearance_px"])
    return out


def build_vmd_exam(pid, rec, files, outdir, expected, feas, include_ip=False, *, targets=None, write_published=False):
    outdir = str(outdir)
    targets = SR.load_targets() if targets is None else targets
    geom = examination_geometry(pid, rec, files, include_ip=include_ip)
    if feas is not None:
        compare_with_feasibility(geom, feas, include_ip)
    strict = feas is not None
    case, side = geom["case"], geom["side"]
    kinds = list(DUAL_KINDS) + ([IP_KIND] if include_ip else [])
    planned = (list(REFERENCE_KINDS) if write_published else []) + kinds

    renders, shapes = {}, {}
    for lvl in LEVELS:
        L = geom["levels"][lvl]
        sl, act = L["slices"], L["active"]
        pick = lambda tiles: [tiles[n] if act[n] else None for n in range(TILES)]
        sh = dict(correct=pick(L["true"]), false=pick(L["false_tiles"]), neutral=pick(L["neutral_tiles"]), ip=pick(L["ip_tiles"]) if include_ip else None)
        shapes[lvl] = sh
        r = {"I0": ST.render_montage(case, sl), "LS_OC": V.render_shapes(case, sl, sh["correct"], STYLE), "LS_OW": V.render_shapes(case, sl, sh["false"], STYLE),
             "LS_BOTH": D.render_two_shapes(case, sl, sh["correct"], sh["false"], STYLE), "LS_OC_SM": D.render_two_shapes(case, sl, sh["correct"], sh["neutral"], STYLE)}
        r["neutral_only"] = V.render_shapes(case, sl, sh["neutral"], STYLE)
        if include_ip:
            r[IP_KIND] = D.render_two_shapes(case, sl, sh["correct"], sh["ip"], STYLE)
            r["ip_only"] = V.render_shapes(case, sl, sh["ip"], STYLE)
        renders[lvl] = r

    published = {lvl: {} for lvl in LEVELS}
    for lvl in LEVELS:
        for kind in REFERENCE_KINDS:
            fn = f"{pid}_{lvl}_{kind}.png"
            sha = SR._sha(SR._png_bytes(renders[lvl][kind]))
            exp = None if expected is None else expected.get(fn)
            if strict and expected is not None and exp is None:
                raise SR.HashMismatch(f"{fn}: the published image is not in the index it must be compared with")
            if exp is not None and sha != exp:
                raise SR.HashMismatch(f"{fn}: the re-rendered published image is not byte-identical to the index (sha256 {sha[:16]}..., index {str(exp)[:16]}...)")
            published[lvl][kind] = dict(sha256=sha, expected=exp, match=None if exp is None else sha == exp)

    written, records, out_levels = [], [], {}
    try:
        for lvl in LEVELS:
            L, sh, r = geom["levels"][lvl], shapes[lvl], renders[lvl]
            i0 = _arr(r["I0"])
            oc, ow = _arr(r["LS_OC"]), _arr(r["LS_OW"])
            none = [None] * TILES
            second = {"LS_BOTH": ("false", ow, L["pair_false"], L["false_shift_mm"]), "LS_OC_SM": ("neutral", _arr(r["neutral_only"]), L["pair_neutral"], L["neutral_shift_mm"])}
            if include_ip:
                second[IP_KIND] = ("ip", _arr(r["ip_only"]), L["pair_ip"], L["ip_shift_mm"])
            lv = dict(slices=L["slices"], n_lesion_tiles=L["n_lesion_tiles"], displayed_lesion_px=L["displayed_lesion_px"], lesion_px_false_hemisphere=L["lesion_px_false_hemisphere"],
                      lesion_px_true_hemisphere=L["lesion_px_true_hemisphere"], false_shift_mm=L["false_shift_mm"], neutral_shift_mm=L["neutral_shift_mm"],
                      published_neutral_shift_mm=L["published_neutral_shift_mm"], neutral=L["neutral_numbers"], ip_shift_mm=L["ip_shift_mm"], pair_false=L["pair_false"],
                      pair_neutral=L["pair_neutral"], pair_ip=L["pair_ip"], kinds={}, published=published[lvl])
            for kind in planned:
                fn = f"{pid}_{lvl}_{kind}.png"
                arr, sha = M74._write_and_read(r[kind], os.path.join(outdir, fn), written, (lvl, kind))
                if kind == "I0":
                    num = _kind_numbers(kind, none, none, arr, i0, None, None, None, None, targets)
                elif kind == "LS_OC":
                    num = _kind_numbers(kind, sh["correct"], none, arr, i0, None, None, None, None, targets)
                elif kind == "LS_OW":
                    num = _kind_numbers(kind, none, sh["false"], arr, i0, None, None, None, L["false_shift_mm"], targets)
                else:
                    which, ref_b, pair, shift = second[kind]
                    num = _kind_numbers(kind, sh["correct"], sh[which], arr, i0, oc, ref_b, pair, shift, targets)
                num.update(file=fn, sha256=sha, built=True)
                lv["kinds"][kind] = num
                records.append(dict(pid=pid, level=lvl, kind=kind, file=fn, sha256=sha, role="reference" if kind in REFERENCE_KINDS else "dual", probe=kind in PROBE_KINDS))
            out_levels[lvl] = lv
    except BaseException:
        M74._remove_written(written)
        raise
    return dict(pid=pid, side=side, in_dual=True, false_shift_mm=geom["frec"]["false_shift_mm"], kinds=planned, include_ip=bool(include_ip), levels=out_levels, records=records)


def load_dev_row(pid, cfg):
    assert_dev_inputs(cfg)
    E = pd.read_csv(cfg["eligibility"], dtype=str, keep_default_na=False).set_index("participant_id")
    if pid not in E.index:
        raise BilateralRefusal(pid, ["not_in_survey"])
    return E.loc[pid].to_dict()


def dev_examinations(cfg):
    assert_dev_inputs(cfg)
    dev_exams = M54.load_exams("DEV", cfg)
    elig = pd.read_csv(cfg["eligibility"], dtype=str, keep_default_na=False)
    in_dev_exams = {e["pid"] for e in dev_exams}
    source = {}
    if cfg.get("probe_pids") is None:
        reasons = elig["reasons"] if "reasons" in elig else pd.Series([""] * len(elig))
        starts = (elig["start_full"] != "") & (elig["start_partial"] != "") if "start_full" in elig else pd.Series([True] * len(elig))
        for pid, e, r, ok in zip(elig.participant_id, elig.eligible, reasons, starts):
            if pid not in in_dev_exams and e == "True":
                source[pid] = "eligible"
        for pid, e, r, ok in zip(elig.participant_id, elig.eligible, reasons, starts):
            if pid not in in_dev_exams and e != "True" and r == "no_none_window" and ok:
                source[pid] = "no_none_window_only"
        pool = sorted(source, key=lambda p: (source[p] != "eligible", list(elig.participant_id).index(p)))
    else:
        pool = [p for p in cfg["probe_pids"] if p not in in_dev_exams]
        source = {p: "given" for p in pool}
    return dict(dev_exams=dev_exams, probe_pool=pool, probe_source=source, probe_cap=PROBE_CAP, bilateral=list(cfg["bilateral_pids"]))


def dev_expected(cfg, pids):
    d = Path(cfg["published_dir"])
    exp = {}
    for pid in pids:
        for lvl in LEVELS:
            for kind in REFERENCE_KINDS:
                fn = f"{pid}_{lvl}_{kind}.png"
                if (d / fn).exists():
                    exp[fn] = M74.sha_file(d / fn)
    return exp


def build_perception_probe(pid, files, outdir, *, rec=None, cfg=None, expected=None, targets=None, full=False):
    cfg = make_cfg("dev") if cfg is None else cfg
    rec = load_dev_row(pid, cfg) if rec is None else rec
    res = build_vmd_exam(pid, rec, files, outdir, expected, None, False, targets=targets, write_published=True)
    return res if full else res["records"]


def components_crossing_plane(lesion, zooms, mid):
    nx, ny, nz = lesion.shape
    n, _ = V.plane_vectors(mid)
    X = (np.arange(nx) * zooms[0])[:, None, None]
    Y = (np.arange(ny) * zooms[1])[None, :, None]
    sd = np.broadcast_to((X - mid["x0_mm"]) * n[0] + (Y - mid["y0_mm"]) * n[1], lesion.shape)
    lab, k = ndi.label(lesion, structure=np.ones((3, 3, 3)))
    out = []
    for i in range(1, k + 1):
        m = lab == i
        r, l = int((m & (sd > 0)).sum()), int((m & (sd < 0)).sum())
        if r and l:
            out.append(dict(voxels=int(m.sum()), left_voxels=l, right_voxels=r))
    return sorted(out, key=lambda c: -c["voxels"])


def side_pixels_by_slice(lesion, ii, jj, dist):
    nz = lesion.shape[2]
    tiles = V.tile_masks(lesion.astype(np.float32), range(nz), ii, jj)
    left = np.array([int((tiles[k] & (dist < 0)).sum()) for k in range(nz)])
    right = np.array([int((tiles[k] & (dist > 0)).sum()) for k in range(nz)])
    return left, right


def build_bilateral_control(pid, files, outdir, *, rec=None, cfg=None, targets=None):
    cfg = make_cfg("dev") if cfg is None else cfg
    rec = load_dev_row(pid, cfg) if rec is None else rec
    targets = SR.load_targets() if targets is None else targets
    try:
        contra = float(rec.get("contra_ml", ""))
    except ValueError:
        contra = 0.0
    if not contra > 0:
        raise BilateralRefusal(pid, ["no_contralateral_component"], detail=dict(contra_ml=rec.get("contra_ml")))
    case, lesion, z = M74.load_case(files)
    mid = dict(theta_deg=float(rec["theta"]), x0_mm=float(rec["x0"]), y0_mm=float(rec["y0"]))
    ii, jj = SR.display_grid(case)
    dist = V.tile_signed_distance(case, mid)
    left, right = side_pixels_by_slice(lesion, ii, jj, dist)
    if left.sum() == 0 or right.sum() == 0:
        raise BilateralRefusal(pid, ["side_missing"], detail=dict(left_px=int(left.sum()), right_px=int(right.sum())))
    win = best_window(left, right, S.W)
    if win is None:
        raise BilateralRefusal(pid, ["no_window"], detail=dict(n_slices=int(lesion.shape[2])))
    if min(win["left_px"], win["right_px"]) < MIN_SIDE_PX:
        raise BilateralRefusal(pid, ["too_few_pixels"], detail=dict(window_start=win["start"], left_px=win["left_px"], right_px=win["right_px"], min_side_px=MIN_SIDE_PX))
    sl = win["slices"]
    true = V.tile_masks(lesion.astype(np.float32), sl, ii, jj)
    comp_left, comp_right = true & (dist < 0), true & (dist > 0)
    a = [comp_left[n] if comp_left[n].any() else None for n in range(TILES)]
    b = [comp_right[n] if comp_right[n].any() else None for n in range(TILES)]
    brain_t = V.tile_masks(case["brain"].astype(np.float32), sl, ii, jj)
    pair = D.check_pair(comp_left, comp_left, comp_right, brain_t)
    i0 = ST.render_montage(case, sl)
    img = D.render_two_shapes(case, sl, a, b, STYLE)
    ref_a, ref_b = _arr(V.render_shapes(case, sl, a, STYLE)), _arr(V.render_shapes(case, sl, b, STYLE))
    fn = f"{pid}_{BIL_LEVEL}_{BIL_KIND}.png"
    written = []
    try:
        arr, sha = M74._write_and_read(img, os.path.join(str(outdir), fn), written, (BIL_LEVEL, BIL_KIND))
        num = _kind_numbers(BIL_KIND, a, b, arr, _arr(i0), ref_a, ref_b, None, None, targets, allow_shared_rings=True)
    except BaseException:
        M74._remove_written(written)
        raise
    return dict(pid=pid, side_true=rec["side"], level=BIL_LEVEL, kind=BIL_KIND, file=fn, sha256=sha, window_start=win["start"], slices=sl, left_px=win["left_px"], right_px=win["right_px"],
                left_px_by_tile=[int(c.sum()) for c in comp_left], right_px_by_tile=[int(c.sum()) for c in comp_right], on_plane_px=int((true & (dist == 0)).sum()), min_side_px=MIN_SIDE_PX,
                components_crossing_plane=components_crossing_plane(lesion, z, mid),
                n_lesion_tiles=int(true.reshape(TILES, -1).any(1).sum()), contra_ml=contra, lesion_ml=float(rec.get("lesion_ml") or 0.0), pair_between_components=pair,
                ring_px_correct=num["ring_px_correct"], ring_px_other=num["ring_px_other"], ring_px_shared=num["ring_px_shared"], changed_px=num["changed_px"],
                n_tiles_with_rings=num["n_tiles_with_rings"], drawn=num["drawn"], ring_equal=num["ring_equal"], visibility=num["visibility"],
                records=[dict(pid=pid, level=BIL_LEVEL, kind=BIL_KIND, file=fn, sha256=sha, role="control", probe=False)])


def stats_rows(e):
    rows = []
    for lvl in LEVELS:
        L = e["levels"][lvl]
        for kind, k in L["kinds"].items():
            row = dict(pid=e["pid"], side_true=e["side"], role=e.get("role", ""), level=lvl, kind=kind, built=k["built"], reason="", file=k["file"], sha256=k["sha256"],
                       other_shape=k["other_shape"], shift_mm=k["shift_mm"], n_lesion_tiles=L["n_lesion_tiles"], displayed_lesion_px=L["displayed_lesion_px"],
                       ring_px_correct=k["ring_px_correct"], ring_px_other=k["ring_px_other"], ring_px_shared=k["ring_px_shared"], changed_px=k["changed_px"],
                       n_tiles_with_rings=k["n_tiles_with_rings"], clearance_px=k["clearance_px"], ring_gap_px=k["ring_gap_px"], other_clipped_px=k["other_clipped_px"],
                       clip_any=k["clip_any"], other_brain_share=k["other_brain_share"], n_tiles_pair=k["n_tiles_pair"], min_clearance_px=k["min_clearance_px"])
            row.update(M74._vis_cols(k["visibility"]))
            rows.append(row)
    return rows


def bilateral_stats_row(b):
    pair = b["pair_between_components"]
    row = dict(pid=b["pid"], side_true=b["side_true"], role="control", level=b["level"], kind=b["kind"], built=True, reason="", file=b["file"], sha256=b["sha256"],
               other_shape=OTHER_OF[BIL_KIND], shift_mm=None, n_lesion_tiles=b["n_lesion_tiles"], displayed_lesion_px=b["left_px"] + b["right_px"] + b["on_plane_px"],
               ring_px_correct=b["ring_px_correct"], ring_px_other=b["ring_px_other"], ring_px_shared=b["ring_px_shared"], changed_px=b["changed_px"], n_tiles_with_rings=b["n_tiles_with_rings"],
               clearance_px=pair["clearance_px"], ring_gap_px=None, other_clipped_px=pair["other_clipped_px"], clip_any=pair["clip_any"], other_brain_share=pair["other_brain_share"],
               n_tiles_pair=pair["n_tiles"], min_clearance_px=pair["min_clearance_px"])
    row.update(M74._vis_cols(b["visibility"]))
    return row


def _csv_text(rows, columns):
    return pd.DataFrame(rows, columns=columns, dtype=object).to_csv(index=False, quoting=csv.QUOTE_MINIMAL)


def load_vm_index(cfg):
    p = Path(cfg["vm_index"])
    raw = p.read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if cfg.get("vm_index_sha256") is not None and got != cfg["vm_index_sha256"]:
        raise M74.FeasibilityMismatch(f"the index of the earlier arm's images has sha256 {got}, expected {cfg['vm_index_sha256']}")
    return json.loads(raw)["files"], got


def load_feasibility(cfg, exams):
    p = Path(cfg["feasibility"])
    if not p.exists():
        raise M74.FeasibilityMismatch(f"the feasibility file {M74._rel(p)} does not exist")
    raw = p.read_bytes()
    d = json.loads(raw)
    order = [e["pid"] for e in exams]
    pids = [e["pid"] for e in d["examinations"]]
    if len(set(pids)) != len(pids) or [x for x in order if x in set(pids)] != pids:
        raise M74.FeasibilityMismatch(f"the feasibility file lists {len(pids)} examinations that are not examinations of the manifest in the manifest's order")
    by = {e["pid"]: e for e in d["examinations"]}
    return by, [x for x in pids if by[x]["in_dual"]], d["summary"], hashlib.sha256(raw).hexdigest()


def _kinds_of(exam_list):
    kinds = []
    for e in exam_list:
        for k in e["kinds"]:
            if k not in kinds:
                kinds.append(k)
    return kinds


def run(part, cfg, replace=False):
    part = _part(part)
    if part == "DEV":
        assert_dev_paths(cfg)
        assert_dev_inputs(cfg)
    sealed = M54.verify_final(full=cfg["freeze_full"])
    if sealed != EXPECT_SEALED:
        raise SystemExit(f"REFUSED: the sealed-file hash is {sealed}, expected {EXPECT_SEALED}; nothing was written")
    print(f"sealed-file check passed: {sealed} (verify_final full={cfg['freeze_full']})", flush=True)
    image_dir = Path(cfg["image_dir"])
    staging, previous, idx_path = image_dir / STAGING, image_dir / PREVIOUS, image_dir / "images_sha256.json"
    for d in (staging, previous):
        if d.exists():
            shutil.rmtree(d)
    present = M74.png_names(image_dir)
    old_index = None
    if present or idx_path.exists():
        if not replace:
            M54.refuse(cfg, part, sealed, "folder_not_empty", f"{M74._rel(image_dir)} already holds a build ({len(present)} images); a rebuild needs --replace")
        if not idx_path.exists():
            M54.refuse(cfg, part, sealed, "no_previous_index", f"{M74._rel(image_dir)} holds {len(present)} images but no index, so the files to replace are not known")
        old_index = json.loads(idx_path.read_text())
        if set(old_index["files"]) != present:
            M54.refuse(cfg, part, sealed, "folder_differs_from_index", f"{M74._rel(image_dir)} holds {len(present)} images and its index names {len(old_index['files'])}; "
                                                                       f"{len(present ^ set(old_index['files']))} names differ")
    targets = SR.load_targets(cfg["processor_sizes"])
    include_ip = bool(cfg.get("include_ip"))
    feas_by, in_dual, feas_summary, feas_sha, main_sha, vm_sha = {}, [], None, None, None, None
    expected = {}
    if part == "CONFIRM":
        exams_all = M54.load_exams("CONFIRM", cfg)
        try:
            feas_by, in_dual, feas_summary, feas_sha = load_feasibility(cfg, exams_all)
        except M74.FeasibilityMismatch as e:
            M54.refuse(cfg, part, sealed, "feasibility_mismatch", str(e), n_checked=0)
        if include_ip and int(feas_summary["n_in_ip"]) < N_IP_MIN:
            M54.refuse(cfg, part, sealed, "ipsilateral_count_below_70", f"{feas_summary['n_in_ip']} examinations can take the ipsilateral copy, fewer than {N_IP_MIN}; it is not built", n_checked=0)
        exams = [e for e in exams_all if e["pid"] in set(in_dual)]
        main_files, main_sha = M54.load_expected(cfg, exams_all)
        try:
            vm_files, vm_sha = load_vm_index(cfg)
        except (M74.FeasibilityMismatch, OSError, ValueError) as e:
            M54.refuse(cfg, part, sealed, "published_index_mismatch", str(e), n_checked=0)
        expected = dict(main_files, **vm_files)
        todo = [dict(e, role="confirm") for e in exams]
        bilateral_pids = []
    else:
        sets = dev_examinations(cfg)
        todo = [dict(e, role="dev_exams") for e in sets["dev_exams"]]
        probe_pool = list(sets["probe_pool"])
        bilateral_pids = list(sets["bilateral"])
        elig = pd.read_csv(cfg["eligibility"], dtype=str, keep_default_na=False).set_index("participant_id")
        expected = dev_expected(cfg, [e["pid"] for e in todo] + probe_pool)
    print(f"{part}: {len(todo)} examinations to build" + (f", then up to {PROBE_CAP} of {len(probe_pool)} probe candidates and {len(bilateral_pids)} bilateral candidates" if part == "DEV" else "")
          + (f"; replacing a previous build of {len(old_index['files'])} images" if old_index else "; new build"), flush=True)
    staging.mkdir(parents=True)
    for p in (image_dir, staging):
        M74.drop_sidecar(p)

    def fail(kind, message, failures=(), n_checked=None):
        shutil.rmtree(staging, ignore_errors=True)
        M74.drop_sidecar(staging)
        M54.refuse(cfg, part, sealed, kind, message, list(failures), n_checked=n_checked)

    built, refused, controls, controls_refused = [], [], [], []
    tried = [0]

    def attempt(ex, i):
        pid = ex["pid"]
        tried[0] += 1
        feas = feas_by.get(pid) if part == "CONFIRM" else None
        ip_here = include_ip and (part == "DEV" or bool(feas and feas.get("in_ip")))
        try:
            files = M54.read_files(cfg, pid)
            if part == "DEV":
                res = build_perception_probe(pid, files, str(staging), rec=ex["rec"], cfg=cfg, expected=expected, targets=targets, full=True) if not ip_here else \
                    build_vmd_exam(pid, ex["rec"], files, str(staging), expected, None, True, targets=targets, write_published=True)
            else:
                res = build_vmd_exam(pid, ex["rec"], files, str(staging), expected, feas, ip_here, targets=targets, write_published=False)
        except DualRefusal as e:
            if part == "CONFIRM":
                fail("examination_rejected", f"{pid}: {', '.join(e.reasons)}", [dict(pid=pid, reason=";".join(e.reasons))], n_checked=i)
            refused.append(dict(pid=pid, side=ex["side"], role=ex["role"], pool=ex.get("pool"), reasons=list(e.reasons), exclusion=(e.detail or {}).get("exclusion")))
            return
        except FileNotFoundError as e:
            if part == "CONFIRM":
                fail("unreadable_file", f"{pid}: {e}", [dict(pid=pid, reason=str(e))], n_checked=i)
            refused.append(dict(pid=pid, side=ex["side"], role=ex["role"], pool=ex.get("pool"), reasons=["no_volume"], exclusion=None))
            return
        except SR.HashMismatch as e:
            fail("hash_mismatch", f"{e}; a re-rendered published image is not byte-identical to its index; stopped", n_checked=i)
        except M74.FeasibilityMismatch as e:
            fail("feasibility_mismatch", str(e), [dict(pid=pid, reason="disagrees with the feasibility file")], n_checked=i)
        except (M74.ReadBackError, OSError) as e:
            fail("unreadable_file", f"{pid}: {e}", [dict(pid=pid, reason=str(e))], n_checked=i)
        except DualCheckError as e:
            fail("image_check_not_met", f"{pid}: {e}", [dict(pid=pid, reason=str(e))], n_checked=i)
        res["role"], res["pool"] = ex["role"], ex.get("pool")
        built.append(res)

    try:
        for i, ex in enumerate(todo, 1):
            attempt(ex, i)
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} examinations tried; {len(built)} built, {len(refused)} refused", flush=True)
        if part == "DEV":
            n_probe = 0
            for pid in probe_pool:
                if n_probe >= PROBE_CAP:
                    break
                if pid not in elig.index:
                    continue
                rec = elig.loc[pid].to_dict()
                before = len(built)
                attempt(dict(pid=pid, side=rec["side"], rec=rec, role="probe", pool=sets["probe_source"][pid]), len(todo) + n_probe + 1)
                n_probe += len(built) - before
            print(f"  probe: {n_probe} built of the {len(probe_pool)} candidates (cap {PROBE_CAP})", flush=True)
            for pid in bilateral_pids:
                try:
                    controls.append(build_bilateral_control(pid, M54.read_files(cfg, pid), str(staging), cfg=cfg, targets=targets))
                except BilateralRefusal as e:
                    controls_refused.append(dict(pid=pid, reasons=list(e.reasons), detail=e.detail))
                except FileNotFoundError:
                    controls_refused.append(dict(pid=pid, reasons=["no_volume"], detail=None))
                except (DualCheckError, M74.ReadBackError) as e:
                    fail("image_check_not_met", f"{pid}: {e}", [dict(pid=pid, reason=str(e))])
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    built_pids = [e["pid"] for e in built]
    if part == "CONFIRM" and set(built_pids) != set(in_dual):
        fail("in_arm_set_differs", f"the examinations that pass are {len(built_pids)}, the feasibility file's in_dual set has {len(in_dual)}", n_checked=len(todo))

    records = [r for e in built for r in e["records"]] + [r for c in controls for r in c["records"]]
    index = dict(sealed_files_sha256=sealed, part=part, created=M74.now_est(), main_image_index_sha256=main_sha, vm_image_index_sha256=vm_sha, feasibility_sha256=feas_sha,
                 note=NOTE.format(where=NOTE_WHERE[part]), files={r["file"]: r["sha256"] for r in sorted(records, key=lambda r: r["file"])})
    index_text = json.dumps(index, indent=1) + "\n"
    new_index_sha = hashlib.sha256(index_text.encode()).hexdigest()
    compared = None
    if old_index is not None:
        old = old_index["files"]
        compared = dict(identical=0, changed=0, new=0)
        for fn, h in index["files"].items():
            compared["identical" if old.get(fn) == h else ("changed" if fn in old else "new")] += 1
        compared["removed"] = sum(1 for fn in old if fn not in index["files"])

    moved, backed = [], []
    try:
        if old_index is not None:
            previous.mkdir()
            M74.drop_sidecar(previous)
            for fn in old_index["files"]:
                os.replace(image_dir / fn, previous / fn)
                backed.append(fn)
                M74.drop_sidecar(image_dir / fn)
            os.replace(idx_path, previous / idx_path.name)
            M74.drop_sidecar(idx_path)
        for r in records:
            M74.move_file(staging / r["file"], image_dir / r["file"])
            moved.append(r["file"])
            M74.drop_sidecar(image_dir / r["file"])
        differ = [r["file"] for r in records if M74.sha_file(image_dir / r["file"]) != r["sha256"]]
        if differ:
            raise M54.MovedFileDiffers(differ)
    except BaseException as e:
        for fn in moved:
            SR.remove_file(str(image_dir / fn))
        for fn in backed:
            os.replace(previous / fn, image_dir / fn)
        if (previous / idx_path.name).exists():
            os.replace(previous / idx_path.name, idx_path)
        shutil.rmtree(previous, ignore_errors=True)
        shutil.rmtree(staging, ignore_errors=True)
        M74.drop_sidecar(previous)
        M74.drop_sidecar(staging)
        if isinstance(e, M54.MovedFileDiffers):
            M54.refuse(cfg, part, sealed, "moved_file_differs", f"{len(e.args[0])} images differ from their checked hash after the move", n_checked=len(todo))
        raise

    on_disk = len(M74.png_names(image_dir))
    expected_n = sum(len(e["kinds"]) * len(LEVELS) for e in built) + len(controls)
    by_kind, by_level_kind = {}, {}
    for r in records:
        by_kind[r["kind"]] = by_kind.get(r["kind"], 0) + 1
        k = f"{r['level']}|{r['kind']}"
        by_level_kind[k] = by_level_kind.get(k, 0) + 1
    kinds = _kinds_of(built)
    counts = dict(n_examinations_attempted=tried[0], n_built=len(built), n_refused=len(refused), n_bilateral_built=len(controls),
                  n_bilateral_refused=len(controls_refused), images_expected=expected_n, images_written=len(records), images_in_index=len(index["files"]), images_on_disk=on_disk,
                  reconciles=bool(expected_n == len(records) == len(index["files"]) == on_disk), by_kind=by_kind, by_level_kind=by_level_kind)
    integ = dict(part=part, created=M74.now_est(), sealed_files_sha256=sealed, main_image_index_sha256=main_sha, vm_image_index_sha256=vm_sha, feasibility_sha256=feas_sha,
                 new_image_index_sha256=new_index_sha, levels=list(LEVELS), kinds=kinds, include_ip=include_ip, counts=counts,
                 n_in_dual_feasibility=None if part == "DEV" else len(in_dual), in_dual_set_equals_feasibility=None if part == "DEV" else bool(set(built_pids) == set(in_dual)),
                 compared_with_previous_index=compared,
                 examinations=[{k: v for k, v in e.items() if k != "records"} for e in built], refused=refused,
                 bilateral_controls=[{k: v for k, v in c.items() if k != "records"} for c in controls], bilateral_refused=controls_refused,
                 rules=dict(second_shape="drawn on the slices whose true tile holds lesion only; its ring computed on its own shape; check_pair clearance of at least 3 pixels and the on-brain share rule",
                            dual_images="the correct ring equals the published LS_OC picture's ring and the second ring the published LS_OW picture's (or the single-shape render of the neutral or "
                                        "ipsilateral shape), pixel for pixel, from the read-back; every other pixel is the I0 montage's",
                            bilateral=f"the 8-slice window with the most lesion pixels on each side; refused below {MIN_SIDE_PX} pixels on either side"))
    rows = [r for e in built for r in stats_rows(e)] + [bilateral_stats_row(c) for c in controls]
    texts = {Path(cfg["integrity"]): json.dumps(integ, indent=1, default=M74._json_default) + "\n", Path(cfg["stats"]): _csv_text(rows, STATS_COLUMNS)}
    M54.write_text_atomic(idx_path, index_text)
    for path, text in texts.items():
        M54.write_text_atomic(path, text)
    for d in (previous, staging):
        shutil.rmtree(d, ignore_errors=True)
        M74.drop_sidecar(d)
    if Path(cfg["refusal"]).exists():
        Path(cfg["refusal"]).unlink()
        M74.drop_sidecar(cfg["refusal"])
        print(f"removed the refusal record of an earlier attempt ({M74._rel(cfg['refusal'])})")
    report(part, cfg, built, refused, controls, controls_refused, counts, new_index_sha, compared)
    if part == "DEV" and cfg.get("contact_dir"):
        contact_sheets(cfg, built, controls)
    return dict(index_sha256=new_index_sha, compared=compared, counts=counts, built=[e["pid"] for e in built], refused=refused, controls=[c["pid"] for c in controls],
                controls_refused=controls_refused, records=records, integrity=integ)


def report(part, cfg, built, refused, controls, controls_refused, counts, new_index_sha, compared):
    print(f"examinations built {counts['n_built']}, refused {counts['n_refused']}; bilateral controls built {counts['n_bilateral_built']}, refused {counts['n_bilateral_refused']}")
    for r in refused:
        print(f"  refused {r['pid']} ({r['role']}): {', '.join(r['reasons'])}")
    for r in controls_refused:
        print(f"  bilateral control refused {r['pid']}: {', '.join(r['reasons'])}")
    for c in controls:
        print(f"  bilateral control {c['pid']} side_true {c['side_true']}: window start {c['window_start']}, left {c['left_px']} px, right {c['right_px']} px, "
              f"clearance between the components {c['pair_between_components']['clearance_px']}")
    print(f"images written {counts['images_written']} (expected {counts['images_expected']}, index {counts['images_in_index']}, on disk {counts['images_on_disk']}); reconciles {counts['reconciles']}")
    print("images per kind: " + ", ".join(f"{k} {v}" for k, v in counts["by_kind"].items()))
    for kind in DUAL_KINDS:
        vals = [e["levels"][lvl]["kinds"][kind]["clearance_px"] for e in built for lvl in LEVELS if kind in e["levels"][lvl]["kinds"]]
        if vals:
            print(f"  {kind} clearance_px over {len(vals)} images: " + M74._dist(vals))
    if compared is not None:
        print(f"compared with the previous index: identical {compared['identical']}, changed {compared['changed']}, new {compared['new']}, removed {compared['removed']}")
    print(f"new image index {M74._rel(Path(cfg['image_dir']) / 'images_sha256.json')} sha256 {new_index_sha} ({counts['images_written']} images)")
    print(f"integrity {M74._rel(cfg['integrity'])}; stats {M74._rel(cfg['stats'])}")


SHEET_KINDS = (("I0", "I0 image only"), ("LS_OC", "LS_OC correct contour"), ("LS_OW", "LS_OW false contour"), ("LS_BOTH", "LS_BOTH correct and false"),
               ("LS_OC_SM", "LS_OC_SM correct and neutral"))


def contact_sheets(cfg, built, controls, scale=0.5):
    assert_dev_paths(cfg)
    img_dir, out_dir = Path(cfg["image_dir"]), Path(cfg["contact_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    f = R._font(14)
    cap, head, pad = 18, 30, 8
    w, h = int(R.TILE_W * R.COLS * scale), int(R.TILE_H * R.ROWS * scale)
    rows = [e for s in ("L", "R") for e in built if e["side"] == s]
    for lvl in LEVELS:
        kinds = [(k, lab) for k, lab in SHEET_KINDS] + ([(IP_KIND, "LS_OC_IP correct and ipsilateral")] if any(e["include_ip"] for e in built) else [])
        for page, start in enumerate(range(0, len(rows), CONTACT_ROWS), 1):
            chunk = rows[start:start + CONTACT_ROWS]
            sheet = Image.new("RGB", (pad + len(kinds) * (w + pad), head + len(chunk) * (h + cap + pad)), (40, 40, 40))
            d = ImageDraw.Draw(sheet)
            for j, (_, label) in enumerate(kinds):
                d.text((pad + j * (w + pad), 8), f"{lvl}: {label}", fill=(255, 255, 255), font=f)
            for i, e in enumerate(chunk):
                y = head + i * (h + cap + pad)
                d.text((pad, y), f"{e['pid']}  lesion in the patient's {'LEFT' if e['side'] == 'L' else 'RIGHT'} hemisphere  ({e['role']})", fill=(255, 255, 255), font=f)
                for j, (kind, _) in enumerate(kinds):
                    p = img_dir / f"{e['pid']}_{lvl}_{kind}.png"
                    x = pad + j * (w + pad)
                    if p.exists():
                        im = Image.open(p).convert("RGB").crop((0, 0, R.TILE_W * R.COLS, R.TILE_H * R.ROWS)).resize((w, h), Image.Resampling.LANCZOS)
                        sheet.paste(im, (x, y + cap))
                    else:
                        d.rectangle((x, y + cap, x + w - 1, y + cap + h - 1), outline=(120, 120, 120))
                        d.text((x + 8, y + cap + h // 2 - 8), "not built", fill=(200, 200, 200), font=f)
            out = out_dir / f"audit_dev_vmd_contact_{lvl}_{page}.png"
            sheet.save(out)
            M74.drop_sidecar(out)
            print(f"development contact sheet {M74._rel(out)} {sheet.size}")
    if controls:
        cw, ch = int(round((R.TILE_W * R.COLS * 2 + R.GAP) * scale)), int(R.TILE_H * R.ROWS * scale)
        n_rows = (len(controls) + 1) // 2
        sheet = Image.new("RGB", (pad + 2 * (cw + pad), head + n_rows * (ch + cap + pad)), (40, 40, 40))
        d = ImageDraw.Draw(sheet)
        d.text((pad, 8), "CTRL: BIL_TRUE, both true components outlined (DWI left, ADC right)", fill=(255, 255, 255), font=f)
        for i, c in enumerate(controls):
            x, y = pad + (i % 2) * (cw + pad), head + (i // 2) * (ch + cap + pad)
            d.text((x, y), f"{c['pid']}  majority side {c['side_true']}  window start {c['window_start']}  left {c['left_px']} px  right {c['right_px']} px", fill=(255, 255, 255), font=f)
            im = Image.open(img_dir / c["file"]).convert("RGB")
            im = im.resize((cw, int(im.height * cw / im.width)), Image.Resampling.LANCZOS)
            sheet.paste(im, (x, y + cap))
        out = out_dir / "audit_dev_vmd_contact_CTRL.png"
        sheet.save(out)
        M74.drop_sidecar(out)
        print(f"development contact sheet {M74._rel(out)} {sheet.size}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("part", type=str.lower, choices=("dev", "confirm"))
    p.add_argument("--replace", action="store_true", help="replace the previous build of the output folder (only when no refusal applies to the new build)")
    p.add_argument("--include-ip", action="store_true", help="also build LS_OC_IP (refused in confirm mode unless at least 70 examinations can take it)")
    a = p.parse_args(argv)
    cfg = make_cfg(a.part)
    cfg["include_ip"] = bool(a.include_ip)
    run(a.part, cfg, replace=a.replace)
    return 0


if __name__ == "__main__":
    sys.exit(main())
