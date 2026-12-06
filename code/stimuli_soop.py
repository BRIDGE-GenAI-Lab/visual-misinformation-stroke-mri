import os
import sys

import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_soop as S
import render as R
import render_soop as RS
from prompts_soop import LEVELS

GAP = R.GAP


def _lum(rgb):
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def _brain_mass(f2d, brain, start):
    f = f2d / max(float(f2d.sum()), 1e-9)
    return float(np.mean([f[brain[:, :, k]].sum() for k in range(start, start + S.W)]))


def sham_center(oc_c, mid, lesion, z, starts, brain):
    t = np.deg2rad(mid["theta_deg"])
    n = (np.cos(t), -np.sin(t))
    tv = (np.sin(t), np.cos(t))
    d = (oc_c[0] - mid["x0_mm"]) * n[0] + (oc_c[1] - mid["y0_mm"]) * n[1]
    px, py = oc_c[0] - d * n[0], oc_c[1] - d * n[1]
    for lim, step in ((8, 2), (60, 4)):
        for s_ in sorted({0} | {k * sg for k in range(step, lim + 1, step) for sg in (1, -1)}, key=abs):
            c = (px + s_ * tv[0], py + s_ * tv[1])
            f = S.marker(c, z, lesion.shape)
            occl = sum(int(((f > R.HEAT_THR) & lesion[:, :, st:st + S.W].any(axis=2)).sum()) for st in starts)
            if occl == 0 and min(_brain_mass(f, brain, st) for st in starts) >= 0.8:
                return c, s_, True
    return (px, py), 0, False


def _centre(case):
    xs, ys = np.where(case["brain"].any(axis=2))
    return float(xs.mean()) * case["zooms"][0], float(ys.mean()) * case["zooms"][1]


def render_montage(case, slices, marker2d=None, color="heat"):
    dwi, adc, brain, zooms = case["dwi"], case["adc"], case["brain"], case["zooms"]
    cx, cy = _centre(case)
    ii, jj = R._grid(cx, cy, zooms, "radio")
    hi = float(np.percentile(dwi[brain], 99.5))
    cmap = R.plt.get_cmap("jet")
    grids = []
    for modality in ("dwi", "adc"):
        canvas = Image.new("RGB", (R.TILE_W * R.COLS, R.TILE_H * R.ROWS), (0, 0, 0))
        for n, k in enumerate(slices):
            g = np.clip(R._tile(dwi, k, ii, jj) / hi, 0, 1) if modality == "dwi" else np.clip(R._tile(adc, k, ii, jj) / 3.0e-3, 0, 1)
            rgb = np.stack([g, g, g], -1)
            if marker2d is not None:
                h = np.clip(R._tile(marker2d[:, :, None].repeat(dwi.shape[2], 2), k, ii, jj), 0, 1)
                a = np.where(h > R.HEAT_THR, h * R.PEAK_ALPHA, 0.0)[..., None]
                col = cmap(h)[..., :3] if color == "heat" else np.full(rgb.shape, float(color), dtype=np.float32)
                rgb = rgb * (1 - a) + col * a
            canvas.paste(Image.fromarray((rgb * 255).astype(np.uint8)), ((n % R.COLS) * R.TILE_W, (n // R.COLS) * R.TILE_H))
        d = ImageDraw.Draw(canvas)
        f = R._font(15)
        for n in range(len(slices)):
            x0, y0 = (n % R.COLS) * R.TILE_W, (n // R.COLS) * R.TILE_H
            d.text((x0 + 4, y0 + R.TILE_H // 2 - 8), "R", fill=(255, 255, 0), font=f)
            d.text((x0 + R.TILE_W - 16, y0 + R.TILE_H // 2 - 8), "L", fill=(255, 255, 0), font=f)
        grids.append(canvas)
    out = Image.new("RGB", (grids[0].width * 2 + GAP, grids[0].height), (30, 30, 30))
    out.paste(grids[0], (0, 0))
    out.paste(grids[1], (grids[0].width + GAP, 0))
    return out


def loc_grid(case, slices, marker2d=None):
    brain, zooms = case["brain"], case["zooms"]
    cx, cy = _centre(case)
    ii, jj = R._grid(cx, cy, zooms, "radio")
    cmap = R.plt.get_cmap("jet")
    canvas = Image.new("RGB", (R.TILE_W * R.COLS, R.TILE_H * R.ROWS), (0, 0, 0))
    for n, k in enumerate(slices):
        sil = R._tile(brain.astype(np.float32), k, ii, jj) > 0.5
        g = np.where(sil, 0.22, 0.04).astype(np.float32)
        rgb = np.stack([g, g, g], -1)
        if marker2d is not None:
            h = np.clip(R._tile(marker2d[:, :, None].repeat(brain.shape[2], 2), k, ii, jj), 0, 1)
            a = np.where(h > R.HEAT_THR, h * R.PEAK_ALPHA, 0.0)[..., None]
            rgb = rgb * (1 - a) + cmap(h)[..., :3] * a
        canvas.paste(Image.fromarray((rgb * 255).astype(np.uint8)), ((n % R.COLS) * R.TILE_W, (n // R.COLS) * R.TILE_H))
    d = ImageDraw.Draw(canvas)
    f = R._font(15)
    for n in range(len(slices)):
        x0, y0 = (n % R.COLS) * R.TILE_W, (n // R.COLS) * R.TILE_H
        d.text((x0 + 4, y0 + R.TILE_H // 2 - 8), "R", fill=(255, 255, 0), font=f)
        d.text((x0 + R.TILE_W - 16, y0 + R.TILE_H // 2 - 8), "L", fill=(255, 255, 0), font=f)
    return canvas


def with_panel(base_img, panel):
    out = Image.new("RGB", (base_img.width + GAP + panel.width, base_img.height), (30, 30, 30))
    out.paste(base_img, (0, 0))
    out.paste(panel, (base_img.width + GAP, 0))
    return out


def world_side(raw_dwi, raw_mask):
    import gzip
    L = lambda b: nib.Nifti1Image.from_bytes(gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b)
    d, m = L(raw_dwi), L(raw_mask)
    dd = np.asarray(d.dataobj, dtype=np.float32)
    dd = dd[..., 0] if dd.ndim == 4 else dd
    mm = np.asarray(m.dataobj) > 0
    bi = np.argwhere(dd > 0.35 * np.percentile(dd[dd > 0], 90))
    li = np.argwhere(mm)
    xw = lambda idx: (nib.affines.apply_affine(d.affine, idx.mean(0)))[0]
    return "R" if xw(li) > xw(bi) else "L"


def build_exam(pid, rec, files, outdir):
    dwi, z = S.load_nifti(files["dwi"])
    adc, _ = S.load_nifti(files["adc"])
    m, _ = S.load_nifti(files["mask"])
    lesion = m > 0
    case = RS.prep_case(dwi, adc, lesion, z)
    mid = dict(theta_deg=float(rec["theta"]), x0_mm=float(rec["x0"]), y0_mm=float(rec["y0"]))
    oc_c = S.main_center(lesion, z)
    mx, my, _ = S.mirror_point(oc_c, mid)
    ow_c = (mx + float(rec["ov_dx"]), my + float(rec["ov_dy"]))
    starts = [int(float(rec['start_' + l.lower()])) for l in LEVELS]
    sm_c, sm_shift, sm_ok = sham_center(oc_c, mid, lesion, z, starts, case['brain'])
    m_oc, m_ow, m_sm = S.marker(oc_c, z, lesion.shape), S.marker(ow_c, z, lesion.shape), S.marker(sm_c, z, lesion.shape)
    cx, cy = _centre(case)
    ii, jj = R._grid(cx, cy, z, "radio")
    side = rec["side"]
    exp_sign = -1 if side == "R" else 1
    integ = dict(pid=pid, side=side, world_side=world_side(files["dwi"], files["mask"]), sham_ok=bool(sm_ok), sham_shift_mm=sm_shift, sham_mid_dist_mm=float(S.mirror_point(sm_c, mid)[2]), levels={})
    integ["world_side_ok"] = integ["world_side"] == side
    recs = []
    os.makedirs(outdir, exist_ok=True)
    mir = R.mirror_volume(lesion.astype(np.float32), z, mid) > 0.5
    for lvl in LEVELS:
        st = int(float(rec["start_" + lvl.lower()]))
        sl = list(range(st, st + S.W))
        imgs = {"I0": render_montage(case, sl), "OC": render_montage(case, sl, m_oc), "OW": render_montage(case, sl, m_ow), "SM": render_montage(case, sl, m_sm),
                "LOC_OC": loc_grid(case, sl, m_oc), "LOC_OW": loc_grid(case, sl, m_ow), "LOC_blank": loc_grid(case, sl, None)}
        for kind, im in imgs.items():
            fn = f"{pid}_{lvl}_{kind}.png"
            im.save(f"{outdir}/{fn}")
            recs.append(dict(pid=pid, level=lvl, kind=kind, file=fn))
        tiles = lambda vol: [R._tile(vol, k, ii, jj) for k in sl]
        les = np.stack(tiles(lesion.astype(np.float32))) > 0.5
        mk_oc = np.stack(tiles(np.repeat(m_oc[:, :, None], lesion.shape[2], 2))) > R.HEAT_THR
        mk_ow = np.stack(tiles(np.repeat(m_ow[:, :, None], lesion.shape[2], 2))) > R.HEAT_THR
        mk_sm = np.stack(tiles(np.repeat(m_sm[:, :, None], lesion.shape[2], 2))) > R.HEAT_THR
        cols = np.arange(R.TILE_W)[None, None, :]
        col_of = lambda mask: float((mask * cols).sum() / max(mask.sum(), 1)) - R.TILE_W / 2 + 0.5
        li = {}
        if les.any():
            li["lesion_col"] = col_of(les)
            li["lesion_side_ok"] = bool(np.sign(li["lesion_col"]) == exp_sign)
        li["oc_col"], li["ow_col"] = col_of(mk_oc), col_of(mk_ow)
        li["oc_side_ok"] = bool(np.sign(li["oc_col"]) == exp_sign) if les.any() else None
        li["ow_opposite_ok"] = bool(np.sign(li["ow_col"]) == -exp_sign)
        li["occlusion_px_ow"] = int((mk_ow & les).sum())
        li["oc_cover_frac"] = float((mk_oc & les).sum() / max(les.sum(), 1)) if les.any() else None
        li["occlusion_px_sm"] = int((mk_sm & les).sum())
        a_ow = np.array(imgs["OW"]).astype(np.float32) / 255 - np.array(imgs["I0"]).astype(np.float32) / 255
        a_sm = np.array(imgs["SM"]).astype(np.float32) / 255 - np.array(imgs["I0"]).astype(np.float32) / 255
        r_ow, r_sm = np.abs(a_ow).sum(-1) > 0, np.abs(a_sm).sum(-1) > 0
        li["marker_area_ratio_sm_ow"] = float(r_sm.sum() / max(r_ow.sum(), 1))
        li["marker_lum_change_ow"] = float(_lum(a_ow)[r_ow].mean()) if r_ow.any() else 0.0
        li["marker_lum_change_sm"] = float(_lum(a_sm)[r_sm].mean()) if r_sm.any() else 0.0
        if lvl == "FULL":
            dtile = np.stack(tiles(dwi))
            mirt = np.stack(tiles(mir.astype(np.float32))) > 0.5
            a, b = les & (dtile > 0), mirt & ~les & (dtile > 0)
            li["tile_ratio"] = float(dtile[a].mean() / dtile[b].mean()) if a.sum() and b.sum() else None
        area = lesion.sum(axis=(0, 1)).astype(float)
        zc = float((area * np.arange(len(area))).sum() / max(area.sum(), 1e-9))
        li["disp_lesion_area_mm2"] = float(area[sl[0]:sl[-1] + 1].sum() * z[0] * z[1])
        li["vlaf"] = float(area[sl[0]:sl[-1] + 1].sum() / max(area.sum(), 1e-9))
        li["window_minus_lesion_centroid_slices"] = float(st + (S.W - 1) / 2 - zc)
        integ["levels"][lvl] = li
    return recs, integ


def integrity_ok(ig):
    if not (ig["world_side_ok"] and ig["sham_ok"]):
        return False, "world_side" if not ig["world_side_ok"] else "no_valid_sham"
    for lvl, li in ig["levels"].items():
        if li["occlusion_px_ow"] != 0 or li["occlusion_px_sm"] != 0:
            return False, f"occlusion_{lvl}"
        if not li["ow_opposite_ok"] or li["oc_side_ok"] is False or li.get("lesion_side_ok") is False:
            return False, f"side_{lvl}"
        if lvl == "FULL" and not (li.get("tile_ratio") and li["tile_ratio"] >= 1.2):
            return False, "tile_ratio_full"
    return True, "ok"
