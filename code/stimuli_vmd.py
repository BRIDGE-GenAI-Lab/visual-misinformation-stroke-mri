import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import render as R
import stimuli_robust as SR
import stimuli_soop as ST
import stimuli_vm as V

MIN_CLEARANCE_PX = 3
ZERO_TOLERANCE_CLIP_REPORTED = 0
IP_SHIFTS_MM = tuple(s for k in range(2, 121, 2) for s in (k, -k))


def _entries(shapes, n, name):
    shapes = list(shapes)
    if len(shapes) != n:
        raise ValueError(f"{name}: one entry per displayed slice is needed: {n} slices, {len(shapes)} entries")
    out = []
    for s in shapes:
        if s is None:
            out.append(None)
            continue
        s = np.asarray(s)
        if s.dtype != bool or s.shape != (R.TILE_H, R.TILE_W):
            raise ValueError(f"{name}: a shape must be a bool tile mask ({R.TILE_H}, {R.TILE_W}), got {s.dtype} {s.shape}")
        out.append(s)
    return out


def union_shapes(a, b):
    a, b = list(a), list(b)
    if len(a) != len(b):
        raise ValueError(f"the two lists must have the same length, got {len(a)} and {len(b)}")
    a, b = _entries(a, len(a), "a"), _entries(b, len(b), "b")
    out = []
    for x, y in zip(a, b):
        if x is None and y is None:
            out.append(None)
        elif x is None:
            out.append(y.copy())
        elif y is None:
            out.append(x.copy())
        else:
            out.append(x | y)
    return out


def render_two_shapes(case, slices, shapes_a, shapes_b, style="outline"):
    if style not in V.STYLES:
        raise ValueError(f"style must be one of {V.STYLES}, got {style!r}")
    slices = list(slices)
    a = _entries(shapes_a, len(slices), "shapes_a")
    b = _entries(shapes_b, len(slices), "shapes_b")
    over = []
    for x, y in zip(a, b):
        parts = [V.contour_ring(s) if style == "outline" else s for s in (x, y) if s is not None]
        over.append(None if not parts else (parts[0] if len(parts) == 1 else parts[0] | parts[1]))
    alpha = R.PEAK_ALPHA if style == "outline" else V.FILL_ALPHA
    dwi, adc, brain, zooms = case["dwi"], case["adc"], case["brain"], case["zooms"]
    cx, cy = ST._centre(case)
    ii, jj = R._grid(cx, cy, zooms, "radio")
    hi = float(np.percentile(dwi[brain], 99.5))
    col = np.asarray(V.SHAPE_RGB)
    grids = []
    for modality in SR.MODALITIES:
        canvas = Image.new("RGB", (R.TILE_W * R.COLS, R.TILE_H * R.ROWS), (0, 0, 0))
        for n, k in enumerate(slices):
            g = np.clip(R._tile(dwi, k, ii, jj) / hi, 0, 1) if modality == "dwi" else np.clip(R._tile(adc, k, ii, jj) / 3.0e-3, 0, 1)
            rgb = np.stack([g, g, g], -1)
            tile = (rgb * 255).astype(np.uint8)
            if over[n] is not None:
                w = np.where(over[n], alpha, 0.0)[..., None]
                blend = ((rgb * (1 - w) + col * w) * 255).astype(np.uint8)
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


def check_pair(true_tiles, correct_tiles, other_tiles, brain_tiles, min_clearance_px=MIN_CLEARANCE_PX):
    true_t = V._tiles3(true_tiles, "true_tiles")
    corr_t = V._tiles3(correct_tiles, "correct_tiles")
    other_t = V._tiles3(other_tiles, "other_tiles")
    brain_t = V._tiles3(brain_tiles, "brain_tiles")
    if not (true_t.shape == corr_t.shape == other_t.shape == brain_t.shape):
        raise ValueError(f"tile stacks differ in shape: {true_t.shape}, {corr_t.shape}, {other_t.shape}, {brain_t.shape}")
    if not min_clearance_px >= 0:
        raise ValueError(f"min_clearance_px must be at least 0, got {min_clearance_px!r}")
    n = true_t.shape[0]
    by_tile = [None] * n
    ring_overlap = lesion_overlap = clipped = other_px = other_ring_px = other_brain_px = 0
    for i in range(n):
        c, o = corr_t[i], other_t[i]
        ring_o = V.contour_ring(o)
        lesion_overlap += int(((o | ring_o) & true_t[i]).sum())
        if true_t[i].any():
            other_px += int(o.sum())
            other_ring_px += int(ring_o.sum())
            other_brain_px += int(((o | ring_o) & brain_t[i]).sum())
            clipped += int((ring_o & ~brain_t[i]).sum())
        if not (c.any() and o.any()):
            continue
        set_c, set_o = c | V.contour_ring(c), o | ring_o
        ring_overlap += int((set_c & set_o).sum())
        by_tile[i] = float(ndi.distance_transform_edt(~set_c)[set_o].min())
    brain_share = other_brain_px / (other_px + other_ring_px) if other_px + other_ring_px else 0.0
    measured = [d for d in by_tile if d is not None]
    clearance = min(measured) if measured else None
    reasons = []
    if not true_t.any():
        reasons.append("no_lesion_tile")
    elif not measured:
        reasons.append("empty_shape")
    else:
        if ring_overlap > 0 or lesion_overlap > 0 or clearance < min_clearance_px:
            reasons.append("touch")
        if brain_share < V.MIN_BRAIN_SHARE:
            reasons.append("clip")
    return dict(clearance_px=clearance, clearance_px_by_tile=by_tile, ring_overlap_px=int(ring_overlap), lesion_overlap_px=int(lesion_overlap),
                other_brain_share=float(brain_share), other_clipped_px=int(clipped), clip_any=bool(clipped > ZERO_TOLERANCE_CLIP_REPORTED), n_tiles=len(measured),
                min_clearance_px=min_clearance_px, reasons=reasons, ok=not reasons)


def _ip_candidates(shift_mm):
    if shift_mm is None:
        seq = IP_SHIFTS_MM
    elif np.ndim(shift_mm) == 0:
        seq = (shift_mm,)
    else:
        seq = tuple(shift_mm)
    seq = [float(s) for s in seq]
    if not seq:
        raise ValueError("shift_mm names no shift to try")
    if not all(np.isfinite(s) for s in seq):
        raise ValueError(f"shift_mm must be finite, got {seq!r}")
    return sorted(seq, key=abs)


def ipsilateral_shift(lesion, zooms, mid, slices, brain, shift_mm=None, target_clearance_px=None, min_clearance_px=MIN_CLEARANCE_PX):
    lesion = np.asarray(lesion, dtype=bool)
    brain = np.asarray(brain, dtype=bool)
    if lesion.ndim != 3 or lesion.shape != brain.shape:
        raise ValueError(f"lesion and brain must be volumes of one shape, got {lesion.shape} and {brain.shape}")
    slices = list(slices)
    if not slices:
        raise ValueError("slices must name the displayed slices of the level")
    if target_clearance_px is not None:
        target_clearance_px = float(target_clearance_px)
        if not (np.isfinite(target_clearance_px) and target_clearance_px >= 0):
            raise ValueError(f"target_clearance_px must be None or a finite number of at least 0, got {target_clearance_px!r}")
    candidates = _ip_candidates(shift_mm)
    case = dict(brain=brain, zooms=zooms)
    ii, jj = SR.display_grid(case)
    true_t = V.tile_masks(lesion, slices, ii, jj)
    if not true_t.any():
        return None
    dist = V.tile_signed_distance(case, mid)
    mean_d = float(np.broadcast_to(dist, true_t.shape)[true_t].mean())
    if mean_d == 0.0:
        return None
    sign = 1 if mean_d > 0 else -1
    brain_t = V.tile_masks(brain, slices, ii, jj)
    shown = np.zeros_like(lesion)
    shown[:, :, slices] = lesion[:, :, slices]
    _, tv = V.plane_vectors(mid)
    best = None
    for s in candidates:
        t = (s * tv[0], s * tv[1])
        tiles = V.tile_masks(V._moved_mask(shown, zooms, mid, t, reflect=False), slices, ii, jj)
        if not V.check_shape(true_t, tiles, brain_t, dist, sign, kind="false")["ok"]:
            continue
        pair = check_pair(true_t, true_t, tiles, brain_t, min_clearance_px)
        if not pair["ok"]:
            continue
        if target_clearance_px is None:
            return float(s)
        key = (round(abs(pair["clearance_px"] - target_clearance_px), 9), abs(s))
        if best is None or key < best[0]:
            best = (key, float(s))
    return None if best is None else best[1]


def ipsilateral_mask_volume(lesion, zooms, mid, shift_mm, slices, brain, target_clearance_px=None, min_clearance_px=MIN_CLEARANCE_PX):
    s = ipsilateral_shift(lesion, zooms, mid, slices, brain, shift_mm=shift_mm, target_clearance_px=target_clearance_px, min_clearance_px=min_clearance_px)
    if s is None:
        return None
    _, tv = V.plane_vectors(mid)
    return V._moved_mask(np.asarray(lesion, dtype=bool), zooms, mid, (s * tv[0], s * tv[1]), reflect=False)
