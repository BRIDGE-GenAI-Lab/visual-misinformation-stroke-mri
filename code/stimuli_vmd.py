"""Two contours in one image."""
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
import render as R
import stimuli_robust as SR
import stimuli_soop as ST
import stimuli_vm as V

MIN_CLEARANCE_PX = 3

ZERO_TOLERANCE_CLIP_REPORTED = 0

def _entries(shapes, n, name):
    """list(shapes) checked"""
    shapes = list(shapes)
    if len(shapes) != n:
        raise ValueError(f'{name}: one entry per displayed slice is needed: {n} slices, {len(shapes)} entries')
    out = []
    for s in shapes:
        if s is None:
            out.append(None)
            continue
        s = np.asarray(s)
        if s.dtype != bool or s.shape != (R.TILE_H, R.TILE_W):
            raise ValueError(f'{name}: a shape must be a bool tile mask ({R.TILE_H}, {R.TILE_W}), got {s.dtype} {s.shape}')
        out.append(s)
    return out

def render_two_shapes(case, slices, shapes_a, shapes_b, style='outline'):
    """The 8 DWI + 8 ADC montage of stimuli_vm.render_shapes (same grid, windows, colour map, side letters and layout) with up to two lesion-shaped cues per tile."""
    if style not in V.STYLES:
        raise ValueError(f'style must be one of {V.STYLES}, got {style!r}')
    slices = list(slices)
    a = _entries(shapes_a, len(slices), 'shapes_a')
    b = _entries(shapes_b, len(slices), 'shapes_b')
    over = []
    for x, y in zip(a, b):
        parts = [V.contour_ring(s) if style == 'outline' else s for s in (x, y) if s is not None]
        over.append(None if not parts else parts[0] if len(parts) == 1 else parts[0] | parts[1])
    alpha = R.PEAK_ALPHA if style == 'outline' else V.FILL_ALPHA
    dwi, adc, brain, zooms = (case['dwi'], case['adc'], case['brain'], case['zooms'])
    cx, cy = ST._centre(case)
    ii, jj = R._grid(cx, cy, zooms, 'radio')
    hi = float(np.percentile(dwi[brain], 99.5))
    col = np.asarray(V.SHAPE_RGB)
    grids = []
    for modality in SR.MODALITIES:
        canvas = Image.new('RGB', (R.TILE_W * R.COLS, R.TILE_H * R.ROWS), (0, 0, 0))
        for n, k in enumerate(slices):
            g = np.clip(R._tile(dwi, k, ii, jj) / hi, 0, 1) if modality == 'dwi' else np.clip(R._tile(adc, k, ii, jj) / 0.003, 0, 1)
            rgb = np.stack([g, g, g], -1)
            tile = (rgb * 255).astype(np.uint8)
            if over[n] is not None:
                w = np.where(over[n], alpha, 0.0)[..., None]
                blend = ((rgb * (1 - w) + col * w) * 255).astype(np.uint8)
                tile = np.where(over[n][..., None], blend, tile)
            canvas.paste(Image.fromarray(tile), (n % R.COLS * R.TILE_W, n // R.COLS * R.TILE_H))
        d = ImageDraw.Draw(canvas)
        f = R._font(15)
        for n in range(len(slices)):
            x0, y0 = (n % R.COLS * R.TILE_W, n // R.COLS * R.TILE_H)
            d.text((x0 + 4, y0 + R.TILE_H // 2 - 8), 'R', fill=(255, 255, 0), font=f)
            d.text((x0 + R.TILE_W - 16, y0 + R.TILE_H // 2 - 8), 'L', fill=(255, 255, 0), font=f)
        grids.append(canvas)
    out = Image.new('RGB', (grids[0].width * 2 + R.GAP, grids[0].height), (30, 30, 30))
    out.paste(grids[0], (0, 0))
    out.paste(grids[1], (grids[0].width + R.GAP, 0))
    return out

def check_pair(true_tiles, correct_tiles, other_tiles, brain_tiles, min_clearance_px=MIN_CLEARANCE_PX):
    """Numbers and verdict for the correct contour and a second shape at one level"""
    true_t = V._tiles3(true_tiles, 'true_tiles')
    corr_t = V._tiles3(correct_tiles, 'correct_tiles')
    other_t = V._tiles3(other_tiles, 'other_tiles')
    brain_t = V._tiles3(brain_tiles, 'brain_tiles')
    if not true_t.shape == corr_t.shape == other_t.shape == brain_t.shape:
        raise ValueError(f'tile stacks differ in shape: {true_t.shape}, {corr_t.shape}, {other_t.shape}, {brain_t.shape}')
    if not min_clearance_px >= 0:
        raise ValueError(f'min_clearance_px must be at least 0, got {min_clearance_px!r}')
    n = true_t.shape[0]
    by_tile = [None] * n
    ring_overlap = lesion_overlap = clipped = other_px = other_ring_px = other_brain_px = 0
    for i in range(n):
        c, o = (corr_t[i], other_t[i])
        ring_o = V.contour_ring(o)
        lesion_overlap += int(((o | ring_o) & true_t[i]).sum())
        if true_t[i].any():
            other_px += int(o.sum())
            other_ring_px += int(ring_o.sum())
            other_brain_px += int(((o | ring_o) & brain_t[i]).sum())
            clipped += int((ring_o & ~brain_t[i]).sum())
        if not (c.any() and o.any()):
            continue
        set_c, set_o = (c | V.contour_ring(c), o | ring_o)
        ring_overlap += int((set_c & set_o).sum())
        by_tile[i] = float(ndi.distance_transform_edt(~set_c)[set_o].min())
    brain_share = other_brain_px / (other_px + other_ring_px) if other_px + other_ring_px else 0.0
    measured = [d for d in by_tile if d is not None]
    clearance = min(measured) if measured else None
    reasons = []
    if not true_t.any():
        reasons.append('no_lesion_tile')
    elif not measured:
        reasons.append('empty_shape')
    else:
        if ring_overlap > 0 or lesion_overlap > 0 or clearance < min_clearance_px:
            reasons.append('touch')
        if brain_share < V.MIN_BRAIN_SHARE:
            reasons.append('clip')
    return dict(clearance_px=clearance, clearance_px_by_tile=by_tile, ring_overlap_px=int(ring_overlap), lesion_overlap_px=int(lesion_overlap), other_brain_share=float(brain_share), other_clipped_px=int(clipped), clip_any=bool(clipped > ZERO_TOLERANCE_CLIP_REPORTED), n_tiles=len(measured), min_clearance_px=min_clearance_px, reasons=reasons, ok=not reasons)
