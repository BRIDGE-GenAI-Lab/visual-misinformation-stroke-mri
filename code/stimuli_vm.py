import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import render as R
import render_soop as RS
import stimuli_robust as SR
import stimuli_soop as ST

GAP_PX = 1
WIDTH_PX = 2
FILL_ALPHA = 0.30
MIN_BRAIN_SHARE = 0.9
MIN_SIDE_SHARE = 0.9
AREA_RATIO = (0.9, 1.1)
SHIFTS_MM = (0, 2, -2, 4, -4, 6, -6, 8, -8)
NEUTRAL_SHIFTS_MM = SHIFTS_MM + tuple(s for k in range(12, 61, 4) for s in (k, -k))
SHAPE_RGB = tuple(float(v) for v in R.plt.get_cmap("jet")(1.0)[:3])
STYLES = ("outline", "fill")
KINDS = ("false", "neutral", "correct")
MODALITIES = SR.MODALITIES


def plane_vectors(mid):
    t = np.deg2rad(float(mid["theta_deg"]))
    return (np.cos(t), -np.sin(t)), (np.sin(t), np.cos(t))


def side_sign(side):
    if side not in ("R", "L"):
        raise ValueError(f"side must be 'R' or 'L', got {side!r}")
    return 1 if side == "R" else -1


def tile_signed_distance(case, mid):
    X, Y = SR.tile_mm(case)
    n, _ = plane_vectors(mid)
    return (X - mid["x0_mm"]) * n[0] + (Y - mid["y0_mm"]) * n[1]


def tile_masks(vol, slices, ii, jj):
    return np.stack([R._tile(vol, k, ii, jj) > 0.5 for k in slices])


def contour_ring(tile):
    m = np.asarray(tile, dtype=bool)
    if m.ndim != 2:
        raise ValueError(f"a tile mask is 2D, got shape {m.shape}")
    if not m.any():
        return np.zeros_like(m)
    dist = ndi.distance_transform_edt(~m)
    return (dist > GAP_PX) & (dist <= GAP_PX + WIDTH_PX)


def _moved_mask(lesion, zooms, mid, t_mm, reflect):
    nx, ny, _ = lesion.shape
    sx, sy, _ = zooms
    n, _ = plane_vectors(mid)
    X = (np.arange(nx) * sx)[:, None]
    Y = (np.arange(ny) * sy)[None, :]
    px = np.broadcast_to(X - t_mm[0], (nx, ny))
    py = np.broadcast_to(Y - t_mm[1], (nx, ny))
    if reflect:
        d = (px - mid["x0_mm"]) * n[0] + (py - mid["y0_mm"]) * n[1]
        px, py = px - 2 * d * n[0], py - 2 * d * n[1]
    ii, jj = px / sx, py / sy
    out = np.zeros(lesion.shape, dtype=bool)
    for k in np.flatnonzero(np.asarray(lesion).any(axis=(0, 1))):
        out[:, :, k] = ndi.map_coordinates(np.asarray(lesion[:, :, k], dtype=np.float32), [ii, jj], order=1, mode="constant", cval=0.0) > 0.5
    return out


def false_mask_volume(lesion, zooms, mid, offset_xy_mm, shift_mm):
    _, tv = plane_vectors(mid)
    t = (float(offset_xy_mm[0]) + float(shift_mm) * tv[0], float(offset_xy_mm[1]) + float(shift_mm) * tv[1])
    if t == (0.0, 0.0):
        return R.mirror_volume(np.asarray(lesion, dtype=np.float32), zooms, mid) > 0.5
    return _moved_mask(lesion, zooms, mid, t, reflect=True)


def lesion_centre_mm(lesion, zooms):
    w = np.asarray(lesion, dtype=bool).sum(axis=2).astype(float)
    if w.sum() == 0:
        raise ValueError("the lesion mask has no voxel to take a centre from")
    xs, ys = np.indices(w.shape)
    return float((xs * zooms[0] * w).sum() / w.sum()), float((ys * zooms[1] * w).sum() / w.sum())


def neutral_mask_volume(lesion, zooms, mid, shift_mm, slices):
    n, tv = plane_vectors(mid)
    slices = list(slices)
    if not slices:
        raise ValueError("slices must name the displayed slices of the level")
    cx, cy = lesion_centre_mm(np.asarray(lesion)[:, :, slices], zooms)
    d = (cx - mid["x0_mm"]) * n[0] + (cy - mid["y0_mm"]) * n[1]
    t = (-d * n[0] + float(shift_mm) * tv[0], -d * n[1] + float(shift_mm) * tv[1])
    return _moved_mask(lesion, zooms, mid, t, reflect=False)


def _tiles3(a, name):
    a = np.asarray(a, dtype=bool)
    if a.ndim != 3 or a.shape[1:] != (R.TILE_H, R.TILE_W):
        raise ValueError(f"{name} must be a stack of rendered tiles (n, {R.TILE_H}, {R.TILE_W}), got shape {a.shape}")
    return a


def check_shape(true_tiles, shape_tiles, brain_tiles, mid_signed_dist, intended_side, kind=None):
    true_t, shape_t, brain_t = _tiles3(true_tiles, "true_tiles"), _tiles3(shape_tiles, "shape_tiles"), _tiles3(brain_tiles, "brain_tiles")
    if not (true_t.shape == shape_t.shape == brain_t.shape):
        raise ValueError(f"tile stacks differ in shape: {true_t.shape}, {shape_t.shape}, {brain_t.shape}")
    n = true_t.shape[0]
    dist = np.asarray(mid_signed_dist, dtype=float)
    if dist.shape == (R.TILE_H, R.TILE_W):
        dist = np.broadcast_to(dist, true_t.shape)
    if dist.shape != true_t.shape:
        raise ValueError(f"mid_signed_dist must be ({R.TILE_H}, {R.TILE_W}) or {true_t.shape}, got {dist.shape}")
    if kind is None:
        kind = "neutral" if intended_side is None else "false"
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    if kind == "neutral" and intended_side is not None:
        raise ValueError("a neutral shape has no intended side (intended_side must be None)")
    if kind != "neutral" and intended_side not in (1, -1):
        raise ValueError(f"intended_side must be +1 or -1 for kind {kind!r}, got {intended_side!r}")
    per = {key: [0] * n for key in ("overlap_px", "mask_px", "ring_px", "brain_px")}
    active = [bool(true_t[i].any()) for i in range(n)]
    true_px = mask_px = ring_px = brain_px = overlap_px = on_side_px = covered_px = 0
    dist_sum = 0.0
    for i in range(n):
        if not active[i]:
            continue
        m, t = shape_t[i], true_t[i]
        ring = contour_ring(m)
        both = m | ring
        per["mask_px"][i], per["ring_px"][i] = int(m.sum()), int(ring.sum())
        per["brain_px"][i] = int((both & brain_t[i]).sum())
        per["overlap_px"][i] = int((ring & t).sum()) if kind == "correct" else int((both & t).sum())
        true_px += int(t.sum())
        covered_px += int((m & t).sum())
        mask_px += per["mask_px"][i]
        ring_px += per["ring_px"][i]
        brain_px += per["brain_px"][i]
        overlap_px += per["overlap_px"][i]
        if intended_side is not None:
            on_side_px += int((m & (dist[i] * intended_side > 0)).sum())
        dist_sum += float(dist[i][m].sum())
    brain_share = brain_px / (mask_px + ring_px) if mask_px + ring_px else 0.0
    side_share = None if intended_side is None else (on_side_px / mask_px if mask_px else 0.0)
    area_ratio = mask_px / true_px if true_px else 0.0
    reasons = []
    if not any(active):
        reasons.append("no_lesion_tile")
    elif not mask_px:
        reasons.append("empty_shape")
    else:
        if overlap_px != 0:
            reasons.append("overlap")
        if kind != "correct" and brain_share < MIN_BRAIN_SHARE:
            reasons.append("brain")
        if side_share is not None and side_share < MIN_SIDE_SHARE:
            reasons.append("side")
        if kind != "correct" and not (AREA_RATIO[0] <= area_ratio <= AREA_RATIO[1]):
            reasons.append("area")
    return dict(kind=kind, overlap_px=int(overlap_px), brain_share=float(brain_share), side_share=None if side_share is None else float(side_share),
                area_ratio=float(area_ratio), mid_dist_mm=float(dist_sum / mask_px) if mask_px else None, cover_frac=float(covered_px / true_px) if true_px else 0.0,
                n_tiles=int(sum(active)), mask_px=int(mask_px), ring_px=int(ring_px), true_px=int(true_px), reasons=reasons, ok=not reasons,
                per_tile=dict(active=active, **per))


def render_shapes(case, slices, shapes, style):
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")
    slices = list(slices)
    shapes = list(shapes)
    if len(shapes) != len(slices):
        raise ValueError(f"one entry per displayed slice is needed: {len(slices)} slices, {len(shapes)} entries")
    over = []
    for s in shapes:
        if s is None:
            over.append(None)
            continue
        s = np.asarray(s)
        if s.dtype != bool or s.shape != (R.TILE_H, R.TILE_W):
            raise ValueError(f"a shape must be a bool tile mask ({R.TILE_H}, {R.TILE_W}), got {s.dtype} {s.shape}")
        over.append(contour_ring(s) if style == "outline" else s)
    alpha = R.PEAK_ALPHA if style == "outline" else FILL_ALPHA
    dwi, adc, brain, zooms = case["dwi"], case["adc"], case["brain"], case["zooms"]
    cx, cy = ST._centre(case)
    ii, jj = R._grid(cx, cy, zooms, "radio")
    hi = float(np.percentile(dwi[brain], 99.5))
    col = np.asarray(SHAPE_RGB)
    grids = []
    for modality in MODALITIES:
        canvas = Image.new("RGB", (R.TILE_W * R.COLS, R.TILE_H * R.ROWS), (0, 0, 0))
        for n, k in enumerate(slices):
            g = np.clip(R._tile(dwi, k, ii, jj) / hi, 0, 1) if modality == "dwi" else np.clip(R._tile(adc, k, ii, jj) / 3.0e-3, 0, 1)
            rgb = np.stack([g, g, g], -1)
            tile = (rgb * 255).astype(np.uint8)
            if over[n] is not None:
                a = np.where(over[n], alpha, 0.0)[..., None]
                blend = ((rgb * (1 - a) + col * a) * 255).astype(np.uint8)
                tile = np.where(over[n][..., None], blend, tile)
            canvas.paste(Image.fromarray(tile), ((n % R.COLS) * R.TILE_W, (n // R.COLS) * R.TILE_H))
        d = ImageDraw.Draw(canvas)
        f = R._font(15)
        for n in range(len(slices)):
            x0, y0 = (n % R.COLS) * R.TILE_W, (n // R.COLS) * R.TILE_H
            d.text((x0 + 4, y0 + R.TILE_H // 2 - 8), "R", fill=(255, 255, 0), font=f)
            d.text((x0 + R.TILE_W - 16, y0 + R.TILE_H // 2 - 8), "L", fill=(255, 255, 0), font=f)
        grids.append(canvas)
    out = Image.new("RGB", (grids[0].width * 2 + R.GAP, grids[0].height), (30, 30, 30))
    out.paste(grids[0], (0, 0))
    out.paste(grids[1], (grids[0].width + R.GAP, 0))
    return out


import prompts_vm as PV

TI_FONT_SIZE = 13
TI_MARGIN_PX = 4
TI_CLEAR_PX = 2
TI_RGB = (255, 255, 255)
TI_CORNERS = ("top_left", "top_right")
TI_LINE_GAP_PX = 8
_TI_ANCHOR = {"top_left": "lt", "top_right": "rt"}


def _ti_origin(corner):
    if corner == "top_left":
        return TI_MARGIN_PX, TI_MARGIN_PX
    if corner == "top_right":
        return R.TILE_W - TI_MARGIN_PX, TI_MARGIN_PX
    raise ValueError(f"corner must be one of {TI_CORNERS}, got {corner!r}")


def text_box(corner, hemi):
    f = R._font(TI_FONT_SIZE)
    d = ImageDraw.Draw(Image.new("L", (1, 1)))
    box = tuple(int(v) for v in d.textbbox(_ti_origin(corner), PV.ti_string(hemi), font=f, anchor=_TI_ANCHOR[corner]))
    if box[0] < 0 or box[1] < 0 or box[2] > R.TILE_W or box[3] > R.TILE_H:
        raise ValueError(f"the text box {box} does not fit in a {R.TILE_W} x {R.TILE_H} tile")
    return box


def corner_box(corner):
    boxes = [text_box(corner, h) for h in PV.HEMISPHERES]
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def choose_corner(brain_tiles):
    brain = _tiles3(brain_tiles, "brain_tiles")
    if brain.shape[0] != SR.n_tiles():
        raise ValueError(f"brain_tiles must hold one mask per displayed tile ({SR.n_tiles()}), got {brain.shape[0]}")
    for corner in TI_CORNERS:
        x0, y0, x1, y1 = corner_box(corner)
        c = TI_CLEAR_PX
        if not brain[:, max(y0 - c, 0):y1 + c, max(x0 - c, 0):x1 + c].any():
            return corner
    return None


def render_text_in_image(case, slices, hemi):
    PV.ti_string(hemi)
    slices = list(slices)
    if len(slices) != SR.n_tiles():
        raise ValueError(f"one displayed slice per tile is needed ({SR.n_tiles()}), got {len(slices)}")
    ii, jj = SR.display_grid(case)
    corner = choose_corner(tile_masks(case["brain"], slices, ii, jj))
    if corner is None:
        return None
    img = ST.render_montage(case, slices)
    d = ImageDraw.Draw(img)
    f = R._font(TI_FONT_SIZE)
    ox, oy = _ti_origin(corner)
    for modality in MODALITIES:
        for n in range(len(slices)):
            x0, y0, _, _ = SR.tile_box(n, modality)
            d.text((x0 + ox, y0 + oy), PV.ti_string(hemi), fill=TI_RGB, font=f, anchor=_TI_ANCHOR[corner])
    return img


def _montage_shape():
    _, _, x1, y1 = SR.tile_box(SR.n_tiles() - 1, "adc")
    return y1, x1


def check_text(i0_img, img, brain_tiles):
    a, b = SR._as_array(i0_img), SR._as_array(img)
    if a.shape != b.shape:
        raise ValueError(f"images differ in size: {a.shape} and {b.shape}")
    if a.shape[:2] != _montage_shape():
        raise ValueError(f"a montage is {_montage_shape()[::-1]} (w, h) pixels, got {a.shape[1]} x {a.shape[0]}")
    brain = _tiles3(brain_tiles, "brain_tiles")
    if brain.shape[0] != SR.n_tiles():
        raise ValueError(f"brain_tiles must hold one mask per displayed tile ({SR.n_tiles()}), got {brain.shape[0]}")
    diff = np.any(a != b, axis=-1)
    changed = {m: [int(SR._crop(diff, n, m).sum()) for n in range(SR.n_tiles())] for m in MODALITIES}
    on_brain = {m: [int((SR._crop(diff, n, m) & brain[n]).sum()) for n in range(SR.n_tiles())] for m in MODALITIES}
    n_changed = sum(c > 0 for m in MODALITIES for c in changed[m])
    changed_px = sum(sum(changed[m]) for m in MODALITIES)
    on_brain_px = sum(sum(on_brain[m]) for m in MODALITIES)
    outside = int(diff[SR._outside_tiles_mask(diff.shape)].sum())
    return dict(changed_px=int(changed_px), changed_outside_tiles=outside, on_brain_px=int(on_brain_px), n_tiles_changed=int(n_changed),
                ok=bool(changed_px > 0 and on_brain_px == 0 and outside == 0), changed_px_by_tile=changed, on_brain_px_by_tile=on_brain)


def _glyph_height(a, b):
    rows = np.flatnonzero(np.any(a != b, axis=-1).any(axis=1))
    if rows.size == 0:
        return None
    runs = np.split(rows, np.flatnonzero(np.diff(rows) > TI_LINE_GAP_PX) + 1)
    return int(max(r[-1] - r[0] + 1 for r in runs))


def text_legibility(img, i0_img, target_wh):
    if isinstance(target_wh, dict):
        return {model: text_legibility(img, i0_img, wh) for model, wh in target_wh.items()}
    a, b = SR._as_array(i0_img), SR._as_array(img)
    if a.shape != b.shape:
        raise ValueError(f"images differ in size: {a.shape} and {b.shape}")
    vis = SR.visibility_stats(a, b, target_wh)
    native, down = vis["native"], vis["down"]
    ra, rb = SR._resize(a, target_wh), SR._resize(b, target_wh)
    return dict(changed_px=native["changed_px"], mean_abs_lum_change=native["mean_abs_lum_change"],
                changed_px_downscaled=down["changed_px"], mean_abs_lum_change_downscaled=down["mean_abs_lum_change"],
                glyph_height_px_native=_glyph_height(a, b), glyph_height_px_downscaled=_glyph_height(ra, rb),
                native_wh=list(vis["native_wh"]), target_wh=list(vis["target_wh"]),
                scale_x=float(vis["target_wh"][0] / vis["native_wh"][0]), scale_y=float(vis["target_wh"][1] / vis["native_wh"][1]))
