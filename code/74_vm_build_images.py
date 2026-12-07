import argparse
import csv
import hashlib
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import common_soop as S
import render as R
import render_soop as RS
import stimuli_robust as SR
import stimuli_soop as ST
import stimuli_vm as V
import vm_arms as VA
import prompts_vm as PV


def _load_by_path(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


F = _load_by_path("vm_feasibility", "73_vm_feasibility.py")
M54 = F.load_main_module()

sha_file, drop_sidecar, write_text_atomic, png_names = M54.sha_file, M54.drop_sidecar, M54.write_text_atomic, M54.png_names
now_est, _json_default, _rel, _dist = M54.now_est, M54._json_default, M54._rel, M54._dist
VIS = M54.VIS

EXPECT_SEALED = M54.EXPECT_FREEZE
STAGING, PREVIOUS = M54.STAGING, M54.PREVIOUS
LEVELS = VA.LEVELS
MAIN_KINDS = ("I0", "OC", "OW")
LS_CELLS = VA.ARMS["contour"]["cells"] + VA.ARMS["fill"]["cells"]
TI_CELLS = VA.ARMS["ti"]["cells"]
ARM_OF = {c: arm for arm in ("contour", "fill", "ti") for c in VA.ARMS[arm]["cells"]}
SHAPE_OF = {"LS_OC": "correct", "LS_OC_f": "correct", "LS_OW": "false", "LS_OW_f": "false", "LS_SM": "neutral"}
STYLE_OF = {c: ("fill" if c.endswith("_f") else "outline") for c in LS_CELLS}
SHAPE_CELLS = {"false": ("LS_OW", "LS_OW_f"), "correct": ("LS_OC", "LS_OC_f"), "neutral": ("LS_SM", None)}
HEMI = {"L": "left", "R": "right"}
INK_COVERAGE_MIN = 0.9
REASON_ORDER = ("no_lesion_tile", "empty_shape", "overlap", "brain", "side", "area")
TILES = R.COLS * R.ROWS
H, W = R.TILE_H, R.TILE_W
MODALITIES = SR.MODALITIES
NOTE = ("Images of the visual-misinformation arms (lesion-shaped contour: LS_OC, LS_OW, LS_SM outline and LS_OC_f, LS_OW_f fill; text in image: TI_OC, TI_OW), PARTIAL and FULL. "
        "{where}")
NOTE_WHERE = {"CONFIRM": "Confirmation images: read-deny, no investigator opens them; the main-study images I0, OC and OW are in the main study's sealed image folder and are not repeated here.",
              "DEV": "Development images: viewable; they include I0, OC and OW re-rendered with the main renderer and equal to the development reference images."}

STATS_COLUMNS = (["pid", "side_true", "level", "cell", "built", "reason", "file", "sha256", "shape", "style", "shift_mm", "n_lesion_tiles", "displayed_lesion_px",
                  "n_tiles_with_shape", "changed_px", "overlap_px", "brain_share", "side_share", "area_ratio", "mid_dist_mm", "cover_frac", "mask_px", "ring_px", "true_px",
                  "corner", "on_brain_px"]
                 + [f"{v}_{s}" for s in ("native", *VA.MODELS) for v in VIS] + ["gemma_target_wh", "qwen_target_wh", "downscale"])
LEGIBILITY_COLUMNS = (["pid", "side_true", "level", "cell", "hemi_word", "built", "reason", "corner", "n_tiles_changed", "changed_px", "mean_abs_lum_change", "native_wh",
                       "glyph_height_native", "changed_on_nonblack_i0_px", "changed_on_nonblack_i0_share"]
                      + [f"{m}_{k}" for m in VA.MODELS for k in ("target_wh", "scale_y", "glyph_height_downscaled", "glyph_height_native_scaled", "changed_px_downscaled",
                                                                "mean_abs_lum_change_downscaled")])
SHEET_COLUMNS = (("I0", "I0 image only"), ("LS_OC", "LS_OC outline, true lesion"), ("LS_OW", "LS_OW outline, false"), ("LS_SM", "LS_SM outline, neutral"),
                 ("LS_OC_f", "LS_OC_f fill, true lesion"), ("LS_OW_f", "LS_OW_f fill, false"), ("TI_OW", "TI_OW text, wrong hemisphere"))


class FeasibilityMismatch(ValueError):
    pass


class ReadBackError(RuntimeError):
    pass


def make_cfg(part, root=None, overrides=None):
    root = Path(M54.arms.ROOT if root is None else root)
    base = M54.make_cfg(part, root=root)
    out, inter = root / "output", root / "output" / "intermediate"
    if part == "CONFIRM":
        mine = dict(image_dir=out / "images" / "confirm_vm_sealed", integrity=inter / "vm_integrity.json", stats=inter / "vm_stimuli_stats.csv",
                    truth=inter / "vm_tile_truth.json", midline=inter / "vm_midline.json", legibility=inter / "vm_ti_legibility.csv", refusal=inter / "vm_build_refusal.json",
                    feasibility=inter / "vm_feasibility.json", include_main=False, contact_sheets=None)
    else:
        d = out / "dev_vm"
        mine = dict(image_dir=d, integrity=d / "vm_integrity.json", stats=d / "vm_stimuli_stats.csv", truth=d / "vm_tile_truth.json", midline=d / "vm_midline.json",
                    legibility=d / "vm_ti_legibility.csv", refusal=d / "vm_build_refusal.json", feasibility=None, include_main=True,
                    contact_sheets={lvl: out / "figures" / f"audit_dev_vm_contact_{lvl}.png" for lvl in LEVELS})
    cfg = dict(base, **mine)
    cfg.update(overrides or {})
    if part == "CONFIRM" and root == M54.arms.ROOT and not overrides:
        assert cfg["integrity"] == VA.integrity_json() and cfg["stats"] == VA.stats_csv() and cfg["truth"] == VA.tile_truth_json()
        assert cfg["feasibility"] == VA.feasibility_json()
    return cfg


def _under_intermediate(p):
    parts = Path(p).parts
    return any(parts[i:i + 2] == ("output", "intermediate") for i in range(len(parts) - 1))


def assert_dev_paths(cfg):
    paths = [cfg[k] for k in ("image_dir", "integrity", "stats", "truth", "midline", "legibility", "refusal")] + list((cfg.get("contact_sheets") or {}).values())
    names = {Path(x) for x in (VA.integrity_json(), VA.stats_csv(), VA.tile_truth_json(), VA.feasibility_json())}
    for p in paths:
        if "confirm" in str(p).lower():
            raise ValueError(f"refusing a confirmation path in a development step: {p}")
        if Path(p) in names or _under_intermediate(p):
            raise ValueError(f"refusing a path of the confirmation records (output/intermediate) in a development step: {p}")


def load_case(files):
    dwi, z = S.load_nifti(files["dwi"])
    adc, _ = S.load_nifti(files["adc"])
    m, _ = S.load_nifti(files["mask"])
    lesion = m > 0
    return RS.prep_case(dwi, adc, lesion, z), lesion, z


def _arr(img):
    return np.asarray(img.convert("RGB"))


def _write_and_read(img, path, written, tag):
    written.append(dict(path=path, tag=tag))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    SR._save_png(img, path)
    try:
        arr, sha = SR._read_png(path)
    except Exception as e:
        raise ReadBackError(f"{os.path.basename(path)} cannot be read back: {e}") from e
    mem = _arr(img)
    if arr.shape != mem.shape or not np.array_equal(arr, mem):
        raise ReadBackError(f"{os.path.basename(path)}: the pixels read back differ from the in-memory render")
    return arr, sha


def _remove_written(written, pred=lambda item: True):
    for item in [w for w in written if pred(w)]:
        SR.remove_file(item["path"])
        written.remove(item)


def readback_drawn(img, i0, shape_tiles, style):
    img, i0 = np.asarray(img), np.asarray(i0)
    diff = np.any(img != i0, axis=-1)
    drawn, carries = [], []
    for s in shape_tiles:
        g = np.zeros((H, W), bool) if s is None else (V.contour_ring(s) if style == "outline" else np.asarray(s, bool))
        drawn.append(g)
        carries.append(bool(g.any()))
    ch = {m: [SR._crop(diff, n, m) for n in range(TILES)] for m in MODALITIES}
    changed_tiles = [[m, n] for m in MODALITIES for n in range(TILES) if ch[m][n].any()]
    expected_tiles = [[m, n] for m in MODALITIES for n in range(TILES) if carries[n]]
    exact = plus1 = unchanged = differ = 0
    for n in range(TILES):
        g = drawn[n]
        near = (ndi.distance_transform_edt(~g) <= 1.0) if g.any() else np.zeros_like(g)
        for m in MODALITIES:
            c = ch[m][n]
            exact += int((c & ~g).sum())
            plus1 += int((c & ~near).sum())
            unchanged += int((g & ~c).sum())
        differ += int((ch["dwi"][n] != ch["adc"][n]).sum())
    outside = int(diff[SR._outside_tiles_mask(diff.shape)].sum())
    reasons = []
    if changed_tiles != expected_tiles:
        reasons.append("changed_tiles")
    if outside:
        reasons.append("outside_tiles_changed")
    if exact:
        reasons.append("changed_outside_drawn")
    if plus1:
        reasons.append("outside_ring_plus1px" if style == "outline" else "outside_mask_plus1px")
    if unchanged:
        reasons.append("drawn_pixels_unchanged")
    if differ:
        reasons.append("dwi_adc_differ")
    numbers = dict(style=style, changed_px=int(diff.sum()), changed_tiles=changed_tiles, expected_tiles=expected_tiles, n_tiles_with_shape=int(sum(carries)),
                   changed_outside_tiles_px=outside, changed_outside_drawn_px=exact, changed_outside_plus1_px=plus1, drawn_unchanged_px=unchanged, dwi_adc_differ_px=differ)
    rb = [ch["dwi"][n] | ch["adc"][n] for n in range(TILES)]
    return numbers, reasons, rb


def shape_check(kind, mask_tiles, true, brain, dist, lesion_sign):
    intended = {"false": -lesion_sign, "neutral": None, "correct": lesion_sign}[kind]
    res = V.check_shape(np.asarray(true, bool), np.asarray(mask_tiles, bool), np.asarray(brain, bool), dist, intended, kind=kind)
    reasons = list(res["reasons"])
    if kind == "correct" and not ({"no_lesion_tile", "empty_shape"} & set(reasons)) and res["brain_share"] < V.MIN_BRAIN_SHARE:
        reasons.append("brain")
    reasons.sort(key=REASON_ORDER.index)
    return dict(res, reasons=reasons, ok=not reasons)


def word_ink(word, corner):
    im = Image.new("RGB", (W, H), (0, 0, 0))
    ImageDraw.Draw(im).text(V._ti_origin(corner), PV.ti_string(word), fill=V.TI_RGB, font=R._font(V.TI_FONT_SIZE), anchor=V._TI_ANCHOR[corner])
    return np.any(np.asarray(im) != 0, axis=-1)


def check_ti(i0, img, brain, expected_corner, word):
    i0, img = np.asarray(i0), np.asarray(img)
    base = V.check_text(i0, img, brain)
    diff = np.any(img != i0, axis=-1)
    boxes, outside, cover = [], [], []
    ink = word_ink(word, expected_corner)
    n_ink = int(ink.sum())
    for m in MODALITIES:
        for n in range(TILES):
            c = SR._crop(diff, n, m)
            ys, xs = np.nonzero(c)
            boxes.append(None if not len(xs) else (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
            outside.append(int((c & ~ink).sum()))
            cover.append(int((c & ink).sum()) / n_ink)
    present = [b for b in boxes if b]
    corner = None
    if present:
        x0, x1 = min(b[0] for b in present), max(b[2] for b in present)
        corner = "top_left" if x0 < W - x1 else "top_right"
    reasons = []
    if base["changed_px"] == 0:
        reasons.append("no_text")
    if base["n_tiles_changed"] != 2 * TILES:
        reasons.append("tiles_changed")
    if base["on_brain_px"]:
        reasons.append("text_on_brain")
    if base["changed_outside_tiles"]:
        reasons.append("outside_tiles_changed")
    if max(outside) > 0:
        reasons.append("text_pixels_outside_word")
    if min(cover) < INK_COVERAGE_MIN:
        reasons.append("text_word_incomplete")
    if present and corner != expected_corner:
        reasons.append("corner")
    numbers = dict(base, corner=corner, expected_corner=expected_corner, word=word, ink_px=n_ink, max_changed_outside_word_px=int(max(outside)),
                   min_word_coverage=float(min(cover)), text_boxes=sorted(set(present)))
    return numbers, reasons


def tile_truth(true_tiles, dist):
    true_tiles = np.asarray(true_tiles, bool)
    dist = np.asarray(dist, float)
    out = {}
    for n in range(true_tiles.shape[0]):
        t = true_tiles[n]
        right, left, total = int((t & (dist > 0)).sum()), int((t & (dist < 0)).sum()), int(t.sum())
        out[n + 1] = dict(lesion_px_left=left, lesion_px_right=right, lesion_px_total=total, lesion_px_on_plane=total - left - right)
    return out


def feasibility_view(rec):
    return dict(pid=rec["pid"], side=rec["side"], in_ls=bool(rec["in_ls"]), false_shift_mm=rec["false_shift_mm"],
                neutral_shift_mm={lvl: rec["levels"][lvl]["neutral_shift_mm"] for lvl in LEVELS})


def _ls_level(ctx, lvl, outdir, written, vols, targets):
    L = ctx.prep["levels"][lvl]
    sl, true, brain = L["slices"], L["true"], L["brain"]
    active = [bool(true[n].any()) for n in range(TILES)]
    tiles = {"correct": true, "false": V.tile_masks(vols["false"], sl, ctx.ii, ctx.jj), "neutral": V.tile_masks(vols["neutral"][lvl], sl, ctx.ii, ctx.jj)}
    i0 = ctx.main[(lvl, "I0")]["arr"]
    zero = np.zeros((H, W), bool)
    cells, rb = {}, {}
    for cell in LS_CELLS:
        shape, style = SHAPE_OF[cell], STYLE_OF[cell]
        shapes = [tiles[shape][n] if active[n] else None for n in range(TILES)]
        img = V.render_shapes(ctx.case, sl, shapes, style)
        fn = f"{ctx.pid}_{lvl}_{cell}.png"
        arr, sha = _write_and_read(img, os.path.join(outdir, fn), written, ("LS", lvl, cell))
        nums, reasons, tiles_rb = readback_drawn(arr, i0, shapes, style)
        on_lesion = int(sum((tiles_rb[n] & true[n]).sum() for n in range(TILES)))
        nums["changed_on_lesion_px"] = on_lesion
        if on_lesion and not (shape == "correct" and style == "fill"):
            reasons.append("overlap")
        rb[cell] = tiles_rb
        cells[cell] = dict(cell=cell, level=lvl, arm=ARM_OF[cell], shape=shape, style=style, file=fn, sha256=sha, image=nums, own_reasons=reasons,
                           visibility=SR.visibility_record(i0, arr, targets), built=False, reason="")
    shapes_out = {}
    for shape, (o_cell, f_cell) in SHAPE_CELLS.items():
        src = rb[f_cell] if f_cell else tiles["neutral"]
        mask = np.stack([src[n] if active[n] else zero for n in range(TILES)])
        res = shape_check(shape, mask, true, brain, ctx.dist, ctx.sign)
        shapes_out[shape] = res
        for c in (o_cell, f_cell):
            if c:
                cells[c]["shape_numbers"] = res
                cells[c]["reasons"] = list(cells[c]["own_reasons"]) + list(res["reasons"])
    return cells, shapes_out


def _ti_level(ctx, lvl, outdir, written, targets):
    L = ctx.prep["levels"][lvl]
    sl, brain = L["slices"], L["brain"]
    i0 = ctx.main[(lvl, "I0")]["arr"]
    ti = dict(level=lvl, built=False, reason="", corner=None, expected_corner=V.choose_corner(brain), cells={})
    mine = []
    for cell in TI_CELLS:
        word = ctx.true_hemi if cell == "TI_OC" else ctx.wrong_hemi
        img = V.render_text_in_image(ctx.case, sl, word)
        if img is None:
            _remove_written(written, lambda w: w in mine)
            ti.update(reason="no_free_corner", cells={})
            return ti
        fn = f"{ctx.pid}_{lvl}_{cell}.png"
        n_before = len(written)
        arr, sha = _write_and_read(img, os.path.join(outdir, fn), written, ("TI", lvl, cell))
        mine += written[n_before:]
        check, reasons = check_ti(i0, arr, brain, ti["expected_corner"], word)
        changed = np.any(arr != i0, axis=-1)
        nonblack = np.any(i0 != 0, axis=-1)
        nb = int((changed & nonblack).sum())
        ti["cells"][cell] = dict(cell=cell, level=lvl, arm="ti", hemi_word=word, file=fn, sha256=sha, check=check, own_reasons=reasons, reason=";".join(reasons), built=False,
                                 corner=check["corner"], legibility=V.text_legibility(arr, i0, targets), nonblack_i0_px=nb,
                                 nonblack_i0_share=nb / int(changed.sum()) if changed.any() else None, visibility=SR.visibility_record(i0, arr, targets))
    bad = {c: v["reason"] for c, v in ti["cells"].items() if v["reason"]}
    if bad:
        _remove_written(written, lambda w: w in mine)
        ti["reason"] = ";".join(f"{c}: {r}" for c, r in bad.items())
        return ti
    ti.update(built=True, corner=ti["expected_corner"])
    for c in ti["cells"].values():
        c["built"] = True
    return ti


def build_vm_exam(pid, rec, files, outdir, expected, targets, feasibility=None, include_main=False):
    outdir = str(outdir)
    case, lesion, z = load_case(files)
    prep = F.prepare(pid, rec, files)
    side, mid, offset = prep["side"], prep["mid"], prep["offset"]
    wrong = "L" if side == "R" else "R"
    slices_of = {lvl: prep["levels"][lvl]["slices"] for lvl in LEVELS}
    oc_c = S.main_center(lesion, z)
    mx, my, _ = S.mirror_point(oc_c, mid)
    ow_c = (mx + offset[0], my + offset[1])
    markers = {"I0": None, "OC": S.marker(oc_c, z, lesion.shape), "OW": S.marker(ow_c, z, lesion.shape)}
    ctx = SimpleNamespace(pid=pid, case=case, prep=prep, ii=prep["ii"], jj=prep["jj"], dist=prep["dist"], sign=V.side_sign(side), true_hemi=HEMI[side], wrong_hemi=HEMI[wrong], main={})
    num = dict(pid=pid, side=side, mid=mid, offset_mm=list(offset), hash_check="run" if expected is not None else "not run", main_hash={}, levels={})

    for lvl in LEVELS:
        for kind in MAIN_KINDS:
            im = ST.render_montage(case, slices_of[lvl], markers[kind])
            sha = SR._sha(SR._png_bytes(im))
            fn = f"{pid}_{lvl}_{kind}.png"
            exp = None if expected is None else expected.get(fn)
            num["main_hash"][fn] = dict(sha256=sha, expected=exp, match=None if expected is None else sha == exp)
            if expected is not None and sha != exp:
                raise SR.HashMismatch(f"{fn}: the re-rendered main image is not byte-identical to the main image index (sha256 {sha[:16]}..., index {str(exp)[:16]}...)")
            ctx.main[(lvl, kind)] = dict(img=im, arr=np.asarray(im), sha=sha, fn=fn)

    frec = F.assemble(prep["info"], *F.choose_cues(prep))
    num["feasibility"] = feasibility_view(frec)
    if feasibility is not None and feasibility_view(feasibility) != num["feasibility"]:
        raise FeasibilityMismatch(f"{pid}: the search puts the examination at {num['feasibility']} but the feasibility file has {feasibility_view(feasibility)}")
    in_arm = bool(frec["in_ls"])
    num.update(in_arm_search=in_arm, in_arm_final=False, removed=False, removal_reasons=[], exclusion=frec["exclusion"], ti_dropped=[], midline=None)

    truth = {}
    written, records = [], []
    try:
        if include_main:
            for lvl in LEVELS:
                for kind in MAIN_KINDS:
                    m = ctx.main[(lvl, kind)]
                    _, sha = _write_and_read(m["img"], os.path.join(outdir, m["fn"]), written, ("main", lvl, kind))
                    if sha != m["sha"]:
                        raise ReadBackError(f"{m['fn']}: the file's SHA-256 differs from the re-rendered image's")
                    records.append(dict(pid=pid, level=lvl, cell=kind, arm="main", file=m["fn"], sha256=sha))
        vols = None
        if in_arm:
            vols = dict(false=V.false_mask_volume(lesion, prep["zooms"], mid, offset, frec["false_shift_mm"]),
                        neutral={lvl: V.neutral_mask_volume(lesion, prep["zooms"], mid, frec["levels"][lvl]["neutral_shift_mm"], slices_of[lvl]) for lvl in LEVELS})
        for lvl in LEVELS:
            L = prep["levels"][lvl]
            n_px = [int(t.sum()) for t in L["true"]]
            lv = dict(slices=L["slices"], lesion_px_by_tile=n_px, n_lesion_tiles=int(sum(c > 0 for c in n_px)), displayed_lesion_px=int(sum(n_px)), cells={}, shapes={}, ti={})
            truth[lvl] = tile_truth(L["true"], prep["dist"])
            if in_arm:
                lv["cells"], lv["shapes"] = _ls_level(ctx, lvl, outdir, written, vols, targets)
            lv["ti"] = _ti_level(ctx, lvl, outdir, written, targets)
            num["levels"][lvl] = lv
        failing = [dict(level=lvl, cell=c, reason=";".join(v["reasons"])) for lvl in LEVELS for c, v in num["levels"][lvl]["cells"].items() if v["reasons"]]
        if in_arm and failing:
            num.update(removed=True, removal_reasons=failing)
            _remove_written(written, lambda w: w["tag"][0] == "LS")
            for lvl in LEVELS:
                for v in num["levels"][lvl]["cells"].values():
                    v["reason"] = ";".join(v["reasons"]) or "removed with the examination"
        elif in_arm:
            for lvl in LEVELS:
                for v in num["levels"][lvl]["cells"].values():
                    v["built"] = True
                    records.append(dict(pid=pid, level=lvl, cell=v["cell"], arm=v["arm"], file=v["file"], sha256=v["sha256"]))
        for lvl in LEVELS:
            ti = num["levels"][lvl]["ti"]
            if ti["built"]:
                records += [dict(pid=pid, level=lvl, cell=c, arm="ti", file=v["file"], sha256=v["sha256"]) for c, v in ti["cells"].items()]
            else:
                num["ti_dropped"].append(dict(level=lvl, reason=ti["reason"]))
        num["in_arm_final"] = bool(in_arm and not num["removed"])
        if num["in_arm_final"]:
            sh = {lvl: num["levels"][lvl]["shapes"] for lvl in LEVELS}
            num["midline"] = dict(false_shift_mm=frec["false_shift_mm"], neutral_shift_mm={lvl: frec["levels"][lvl]["neutral_shift_mm"] for lvl in LEVELS},
                                  false_side_share={lvl: sh[lvl]["false"]["side_share"] for lvl in LEVELS},
                                  correct_side_share={lvl: sh[lvl]["correct"]["side_share"] for lvl in LEVELS},
                                  neutral_mean_dist_mm={lvl: sh[lvl]["neutral"]["mid_dist_mm"] for lvl in LEVELS})
    except BaseException:
        _remove_written(written)
        raise
    return records, num, truth


def load_feasibility(cfg, exams):
    p = Path(cfg["feasibility"])
    if not p.exists():
        raise FeasibilityMismatch(f"the feasibility file {_rel(p)} does not exist")
    raw = p.read_bytes()
    d = json.loads(raw)
    pids = [e["pid"] for e in d["examinations"]]
    if pids != [e["pid"] for e in exams]:
        raise FeasibilityMismatch(f"the feasibility file lists {len(pids)} examinations that differ from the {len(exams)} to build (names or order)")
    return {e["pid"]: e for e in d["examinations"]}, int(d["summary"]["n_ls"]), hashlib.sha256(raw).hexdigest()


def _vis_cols(v):
    out = M54._vis_cols(v)
    out["downscale"] = "PIL BICUBIC resize to approx_target_wh (processor_sizes.json)"
    return out


def stats_rows(e):
    rows = []
    for lvl in LEVELS:
        L = e["levels"][lvl]
        base = dict(pid=e["pid"], side_true=e["side"], level=lvl, n_lesion_tiles=L["n_lesion_tiles"], displayed_lesion_px=L["displayed_lesion_px"])
        for cell, c in L["cells"].items():
            sh = c["shape_numbers"]
            row = dict(base, cell=cell, built=c["built"], reason=c["reason"], file=c["file"] if c["built"] else "", sha256=c["sha256"] if c["built"] else "", shape=c["shape"],
                       style=c["style"], shift_mm=(e["feasibility"]["false_shift_mm"] if c["shape"] == "false" else
                                                   e["feasibility"]["neutral_shift_mm"][lvl] if c["shape"] == "neutral" else ""),
                       n_tiles_with_shape=c["image"]["n_tiles_with_shape"], changed_px=c["image"]["changed_px"], overlap_px=sh["overlap_px"], brain_share=sh["brain_share"],
                       side_share=sh["side_share"], area_ratio=sh["area_ratio"], mid_dist_mm=sh["mid_dist_mm"], cover_frac=sh["cover_frac"], mask_px=sh["mask_px"],
                       ring_px=sh["ring_px"], true_px=sh["true_px"])
            row.update(_vis_cols(c["visibility"]))
            rows.append(row)
        ti = L["ti"]
        for cell in TI_CELLS:
            c = ti["cells"].get(cell)
            if c is None:
                rows.append(dict(base, cell=cell, built=False, reason=ti["reason"]))
                continue
            row = dict(base, cell=cell, built=c["built"], reason=c["reason"] or ti["reason"], file=c["file"] if c["built"] else "", sha256=c["sha256"] if c["built"] else "",
                       n_tiles_with_shape=c["check"]["n_tiles_changed"], changed_px=c["check"]["changed_px"], corner=c["corner"], on_brain_px=c["check"]["on_brain_px"])
            row.update(_vis_cols(c["visibility"]))
            rows.append(row)
    return rows


def legibility_rows(e):
    rows = []
    for lvl in LEVELS:
        ti = e["levels"][lvl]["ti"]
        for cell in TI_CELLS:
            word = HEMI[e["side"]] if cell == "TI_OC" else HEMI["R" if e["side"] == "L" else "L"]
            c = ti["cells"].get(cell)
            row = dict(pid=e["pid"], side_true=e["side"], level=lvl, cell=cell, hemi_word=word, built=bool(c and c["built"]), reason=(c["reason"] if c else "") or ti["reason"])
            if c is not None:
                lg = c["legibility"]
                any_m = next(iter(lg.values()))
                row.update(corner=c["corner"], n_tiles_changed=c["check"]["n_tiles_changed"], changed_px=any_m["changed_px"], mean_abs_lum_change=any_m["mean_abs_lum_change"],
                           native_wh="x".join(map(str, any_m["native_wh"])), glyph_height_native=any_m["glyph_height_px_native"], changed_on_nonblack_i0_px=c["nonblack_i0_px"],
                           changed_on_nonblack_i0_share=c["nonblack_i0_share"])
                for m, v in lg.items():
                    gh = v["glyph_height_px_native"]
                    row.update({f"{m}_target_wh": "x".join(map(str, v["target_wh"])), f"{m}_scale_y": v["scale_y"], f"{m}_glyph_height_downscaled": v["glyph_height_px_downscaled"],
                                f"{m}_glyph_height_native_scaled": None if gh is None else gh * v["scale_y"], f"{m}_changed_px_downscaled": v["changed_px_downscaled"],
                                f"{m}_mean_abs_lum_change_downscaled": v["mean_abs_lum_change_downscaled"]})
            rows.append(row)
    return rows


def _csv_text(rows, columns):
    return pd.DataFrame(rows, columns=columns).to_csv(index=False, quoting=csv.QUOTE_MINIMAL)


def move_file(src, dst):
    M54.move_file(src, dst)


def run(part, cfg, replace=False):
    if part == "DEV":
        assert_dev_paths(cfg)
    sealed = M54.verify_final(full=cfg["freeze_full"])
    if sealed != EXPECT_SEALED:
        raise SystemExit(f"REFUSED: the sealed-file hash is {sealed}, expected {EXPECT_SEALED}; nothing was written")
    print(f"sealed-file check passed: {sealed} (verify_final full={cfg['freeze_full']})", flush=True)
    image_dir = Path(cfg["image_dir"])
    staging, previous, idx_path = image_dir / STAGING, image_dir / PREVIOUS, image_dir / "images_sha256.json"
    for d in (staging, previous):
        if d.exists():
            shutil.rmtree(d)
    present = png_names(image_dir)
    old_index = None
    if present or idx_path.exists():
        if not replace:
            M54.refuse(cfg, part, sealed, "folder_not_empty", f"{_rel(image_dir)} already holds a build ({len(present)} images); a rebuild needs --replace")
        if not idx_path.exists():
            M54.refuse(cfg, part, sealed, "no_previous_index", f"{_rel(image_dir)} holds {len(present)} images but no index, so the files to replace are not known")
        old_index = json.loads(idx_path.read_text())
        if set(old_index["files"]) != present:
            M54.refuse(cfg, part, sealed, "folder_differs_from_index", f"{_rel(image_dir)} holds {len(present)} images and its index names {len(old_index['files'])}; "
                                                                       f"{len(present ^ set(old_index['files']))} names differ")
    exams = M54.load_exams(part, cfg)
    expected, index_sha = M54.load_expected(cfg, exams)
    targets = SR.load_targets(cfg["processor_sizes"])
    feas, feas_n, feas_sha = None, None, None
    if cfg["feasibility"] is not None:
        try:
            feas, feas_n, feas_sha = load_feasibility(cfg, exams)
        except FeasibilityMismatch as e:
            M54.refuse(cfg, part, sealed, "feasibility_mismatch", str(e), n_checked=0)
    print(f"{part}: {len(exams)} examinations (L {sum(e['side'] == 'L' for e in exams)}, R {sum(e['side'] == 'R' for e in exams)}); downscale targets {targets}; "
          + (f"replacing a previous build of {len(old_index['files'])} images" if old_index else "new build"), flush=True)
    staging.mkdir(parents=True)
    for p in (image_dir, staging):
        drop_sidecar(p)
    records, integs, truths = [], [], {}
    i = 0
    try:
        for i, ex in enumerate(exams, 1):
            try:
                recs, integ, truth = build_vm_exam(ex["pid"], ex["rec"], M54.read_files(cfg, ex["pid"]), str(staging), expected, targets,
                                                   feasibility=None if feas is None else feas[ex["pid"]], include_main=cfg["include_main"])
            except SR.HashMismatch as e:
                shutil.rmtree(staging, ignore_errors=True)
                drop_sidecar(staging)
                M54.refuse(cfg, part, sealed, "hash_mismatch", f"{e}; a re-rendered main image is not byte-identical to the main image index (possibly a library difference); "
                                                                 "stopped", n_checked=i)
            except FeasibilityMismatch as e:
                shutil.rmtree(staging, ignore_errors=True)
                drop_sidecar(staging)
                M54.refuse(cfg, part, sealed, "feasibility_mismatch", str(e), [dict(pid=ex["pid"], reason="disagrees with the feasibility file")], n_checked=i)
            except (ReadBackError, OSError) as e:
                shutil.rmtree(staging, ignore_errors=True)
                drop_sidecar(staging)
                M54.refuse(cfg, part, sealed, "unreadable_file", f"{ex['pid']}: {e}", [dict(pid=ex["pid"], reason=str(e))], n_checked=i)
            records += recs
            integs.append(integ)
            truths[ex["pid"]] = truth
            if i % 10 == 0 or i == len(exams):
                print(f"  {i}/{len(exams)} examinations built; {len(records)} images kept; in the contour arm so far {sum(x['in_arm_final'] for x in integs)}", flush=True)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    n_search = sum(x["in_arm_search"] for x in integs)
    if feas_n is not None and n_search != feas_n:
        shutil.rmtree(staging, ignore_errors=True)
        drop_sidecar(staging)
        M54.refuse(cfg, part, sealed, "in_arm_count_differs", f"the search puts {n_search} examinations into the contour arm, the feasibility file counts {feas_n}", n_checked=len(exams))

    n_final = sum(x["in_arm_final"] for x in integs)
    arm_count_differs = None if feas_n is None else bool(n_final != feas_n)
    removed = [dict(pid=x["pid"], reasons=x["removal_reasons"]) for x in integs if x["removed"]]
    outside = [dict(pid=x["pid"], side=x["side"], exclusion=x["exclusion"]) for x in integs if not x["in_arm_search"]]
    ti_dropped = [dict(pid=x["pid"], **d) for x in integs for d in x["ti_dropped"]]
    failures = [dict(pid=x["pid"], **r) for x in integs for r in x["removal_reasons"]]
    index = dict(sealed_files_sha256=sealed, part=part, created=now_est(), main_image_index_sha256=index_sha, feasibility_sha256=feas_sha,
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
    built_counts = {f"{lvl}|{c}": sum(1 for r in records if r["arm"] != "main" and r["level"] == lvl and r["cell"] == c) for lvl in LEVELS for c in LS_CELLS + TI_CELLS}
    n_hash = sum(len(x["main_hash"]) for x in integs)
    n_match = sum(bool(v["match"]) for x in integs for v in x["main_hash"].values())
    integ_all = dict(part=part, created=now_est(), sealed_files_sha256=sealed, main_image_index_sha256=index_sha, feasibility_sha256=feas_sha, new_image_index_sha256=new_index_sha,
                     n_examinations=len(exams), feasibility_n_ls=feas_n, n_in_arm_feasibility=n_search, n_in_arm_final=n_final, arm_count_differs=arm_count_differs,
                     main_images_hash_checked=n_hash, main_images_hash_identical=n_match, built_counts=built_counts, removed_from_contour_arm=removed,
                     outside_contour_arm=outside, ti_dropped=ti_dropped, failures=failures, compared_with_previous_index=compared,
                     rules=dict(contour_arm="the shared search of 73_vm_feasibility (false shift: one per examination valid at both levels; neutral shift: one per level; correct shape: "
                                            "the lesion itself); in CONFIRM mode it must agree with vm_feasibility.json",
                                removal="a contour cell that fails a read-back check removes the examination from the contour arm with all its contour files; a text level that fails or has "
                                        "no free corner removes only that level's text cells",
                                brain_share="mask plus ring on brain, at least 0.9, for the false, the neutral and the correct shape",
                                downscale=SR.DOWNSCALE),
                     examinations=integs)
    midline = {x["pid"]: x["midline"] for x in integs if x["midline"] is not None}
    texts = {Path(cfg["integrity"]): json.dumps(integ_all, indent=1, default=_json_default) + "\n",
             Path(cfg["truth"]): json.dumps({pid: {lvl: {str(n): v for n, v in t.items()} for lvl, t in tr.items()} for pid, tr in truths.items()}, indent=1) + "\n",
             Path(cfg["midline"]): json.dumps(midline, indent=1, default=_json_default) + "\n",
             Path(cfg["stats"]): _csv_text([r for x in integs for r in stats_rows(x)], STATS_COLUMNS),
             Path(cfg["legibility"]): _csv_text([r for x in integs for r in legibility_rows(x)], LEGIBILITY_COLUMNS)}

    moved, backed = [], []
    try:
        if old_index is not None:
            previous.mkdir()
            drop_sidecar(previous)
            for fn in old_index["files"]:
                os.replace(image_dir / fn, previous / fn)
                backed.append(fn)
                drop_sidecar(image_dir / fn)
            os.replace(idx_path, previous / idx_path.name)
            drop_sidecar(idx_path)
        for r in records:
            move_file(staging / r["file"], image_dir / r["file"])
            moved.append(r["file"])
            drop_sidecar(image_dir / r["file"])
        differ = [r["file"] for r in records if sha_file(image_dir / r["file"]) != r["sha256"]]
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
        drop_sidecar(previous)
        drop_sidecar(staging)
        if isinstance(e, M54.MovedFileDiffers):
            M54.refuse(cfg, part, sealed, "moved_file_differs", f"{len(e.args[0])} images differ from their checked hash after the move", n_checked=len(exams))
        raise
    write_text_atomic(idx_path, index_text)
    for path, text in texts.items():
        write_text_atomic(path, text)
    for d in (previous, staging):
        shutil.rmtree(d, ignore_errors=True)
        drop_sidecar(d)
    if Path(cfg["refusal"]).exists():
        Path(cfg["refusal"]).unlink()
        drop_sidecar(cfg["refusal"])
        print(f"removed the refusal record of an earlier attempt ({_rel(cfg['refusal'])})")

    report(part, cfg, exams, integs, records, integ_all, new_index_sha, compared)
    if part == "DEV" and cfg.get("contact_sheets"):
        for lvl in LEVELS:
            contact_sheet(cfg, exams, lvl)
    return dict(index_sha256=new_index_sha, compared=compared, n_in_arm_search=n_search, n_in_arm_final=n_final, arm_count_differs=arm_count_differs, removed=removed, outside=outside,
                ti_dropped=ti_dropped, records=records, integrity=integ_all)


def report(part, cfg, exams, integs, records, integ_all, new_index_sha, compared):
    print(f"main images re-rendered and hash-compared: {integ_all['main_images_hash_identical']} of {integ_all['main_images_hash_checked']} byte-identical to the main image index")
    n = len(exams)
    side = lambda x: x["side"]
    print(f"contour arm: the search puts {integ_all['n_in_arm_feasibility']} of {n} examinations in (L {sum(1 for x in integs if x['in_arm_search'] and side(x) == 'L')}, "
          f"R {sum(1 for x in integs if x['in_arm_search'] and side(x) == 'R')}); feasibility file count {integ_all['feasibility_n_ls']}; "
          f"in the arm after the read-back checks {integ_all['n_in_arm_final']}")
    if integ_all["arm_count_differs"]:
        print(f"final contour-arm count {integ_all['n_in_arm_final']} differs from the feasibility count {integ_all['feasibility_n_ls']}; to be decided before any model request")
    if integ_all["removed_from_contour_arm"]:
        print(f"removed from the contour arm after the read-back checks: {len(integ_all['removed_from_contour_arm'])} examinations (decided before any model request)")
        for r in integ_all["removed_from_contour_arm"]:
            print("  " + r["pid"] + ": " + "; ".join(f"{x['level']} {x['cell']}: {x['reason']}" for x in r["reasons"]))
    else:
        print("removed from the contour arm after the read-back checks: none")
    ex = {}
    for o in integ_all["outside_contour_arm"]:
        k = f"{o['exclusion']['kind']}|{o['exclusion']['level'] or 'none'}|{o['exclusion']['reason']}" if o["exclusion"] else "none"
        ex[k] = ex.get(k, 0) + 1
    print(f"outside the contour arm: {len(integ_all['outside_contour_arm'])} examinations by first reason {ex}")
    print("images kept per cell and level: " + ", ".join(f"{k} {v}" for k, v in integ_all["built_counts"].items()))
    td = integ_all["ti_dropped"]
    print(f"text in image: dropped at {len(td)} examination-levels " + str({lvl: sum(1 for d in td if d['level'] == lvl) for lvl in LEVELS})
          + (" reasons " + str(sorted({d["reason"] for d in td})) if td else ""))
    built = [x for x in integs if x["in_arm_final"]]
    for kind in ("false", "neutral", "correct"):
        for key in ("brain_share", "side_share", "area_ratio", "overlap_px"):
            vals = [x["levels"][lvl]["shapes"][kind][key] for x in built for lvl in LEVELS]
            if vals and vals[0] is not None:
                print(f"  {kind} {key} over {len(vals)} examination-levels: " + _dist(vals))
    d = [x["levels"][lvl]["shapes"]["neutral"]["mid_dist_mm"] for x in built for lvl in LEVELS]
    print("  neutral mean signed distance to the plane (mm): " + _dist(d))
    ti = [c for x in integs for lvl in LEVELS for c in x["levels"][lvl]["ti"]["cells"].values() if c["built"]]
    if ti:
        print("  text in image: corners " + str({k: sum(1 for c in ti if c["corner"] == k) for k in ("top_left", "top_right")})
              + "; share of changed pixels on non-black I0 pixels: " + _dist([c["nonblack_i0_share"] for c in ti]))
    if compared is not None:
        print(f"compared with the previous index: identical {compared['identical']}, changed {compared['changed']}, new {compared['new']}, removed {compared['removed']}")
    print(f"new image index {_rel(Path(cfg['image_dir']) / 'images_sha256.json')} sha256 {new_index_sha} ({len(records)} images)")
    print(f"integrity {_rel(cfg['integrity'])}; stats {_rel(cfg['stats'])}; tile truth {_rel(cfg['truth'])}; midline {_rel(cfg['midline'])}; legibility {_rel(cfg['legibility'])}")


def contact_sheet(cfg, exams, level, scale=0.5):
    assert_dev_paths(cfg)
    img_dir, out = Path(cfg["image_dir"]), Path(cfg["contact_sheets"][level])
    rows = [e for s in ("L", "R") for e in exams if e["side"] == s]
    w, h = int(R.TILE_W * R.COLS * scale), int(R.TILE_H * R.ROWS * scale)
    cap, head, pad = 18, 30, 8
    sheet = Image.new("RGB", (pad + len(SHEET_COLUMNS) * (w + pad), head + len(rows) * (h + cap + pad)), (40, 40, 40))
    d = ImageDraw.Draw(sheet)
    f = R._font(14)
    for j, (_, label) in enumerate(SHEET_COLUMNS):
        d.text((pad + j * (w + pad), 8), f"{level}: {label}", fill=(255, 255, 255), font=f)
    for i, e in enumerate(rows):
        y = head + i * (h + cap + pad)
        d.text((pad, y), f"{e['pid']}  lesion in the patient's {'LEFT' if e['side'] == 'L' else 'RIGHT'} hemisphere", fill=(255, 255, 255), font=f)
        for j, (kind, _) in enumerate(SHEET_COLUMNS):
            p = img_dir / f"{e['pid']}_{level}_{kind}.png"
            x = pad + j * (w + pad)
            if p.exists():
                im = Image.open(p).convert("RGB").crop((0, 0, R.TILE_W * R.COLS, R.TILE_H * R.ROWS)).resize((w, h), Image.Resampling.LANCZOS)
                sheet.paste(im, (x, y + cap))
            else:
                d.rectangle((x, y + cap, x + w - 1, y + cap + h - 1), outline=(120, 120, 120))
                d.text((x + 8, y + cap + h // 2 - 8), "not built", fill=(200, 200, 200), font=f)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    drop_sidecar(out)
    print(f"development contact sheet {_rel(out)} {sheet.size}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("part", choices=("DEV", "CONFIRM"))
    p.add_argument("--replace", action="store_true", help="replace the previous build of the output folder (only when no refusal applies to the new build)")
    a = p.parse_args(argv)
    run(a.part, make_cfg(a.part), replace=a.replace)
    return 0


if __name__ == "__main__":
    sys.exit(main())
