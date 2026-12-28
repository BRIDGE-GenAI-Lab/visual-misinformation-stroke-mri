"""Montage with a marker, marker in a separate image, midline marker and checks."""
import numpy as np
from PIL import Image, ImageDraw
import common_soop as S
import render as R
import render_soop as RS

GAP = R.GAP

def _brain_mass(f2d, brain, start):
    f = f2d / max(float(f2d.sum()), 1e-09)
    return float(np.mean([f[brain[:, :, k]].sum() for k in range(start, start + S.W)]))

def sham_center(oc_c, mid, lesion, z, starts, brain):
    """Midline marker"""
    t = np.deg2rad(mid['theta_deg'])
    n = (np.cos(t), -np.sin(t))
    tv = (np.sin(t), np.cos(t))
    d = (oc_c[0] - mid['x0_mm']) * n[0] + (oc_c[1] - mid['y0_mm']) * n[1]
    px, py = (oc_c[0] - d * n[0], oc_c[1] - d * n[1])
    for lim, step in ((8, 2), (60, 4)):
        for s_ in sorted({0} | {k * sg for k in range(step, lim + 1, step) for sg in (1, -1)}, key=abs):
            c = (px + s_ * tv[0], py + s_ * tv[1])
            f = S.marker(c, z, lesion.shape)
            occl = sum((int(((f > R.HEAT_THR) & lesion[:, :, st:st + S.W].any(axis=2)).sum()) for st in starts))
            if occl == 0 and min((_brain_mass(f, brain, st) for st in starts)) >= 0.8:
                return (c, s_, True)
    return ((px, py), 0, False)

def _centre(case):
    xs, ys = np.where(case['brain'].any(axis=2))
    return (float(xs.mean()) * case['zooms'][0], float(ys.mean()) * case['zooms'][1])

def render_montage(case, slices, marker2d=None, color='heat'):
    """8 DWI + 8 ADC tiles (radiological)"""
    dwi, adc, brain, zooms = (case['dwi'], case['adc'], case['brain'], case['zooms'])
    cx, cy = _centre(case)
    ii, jj = R._grid(cx, cy, zooms, 'radio')
    hi = float(np.percentile(dwi[brain], 99.5))
    cmap = R.plt.get_cmap('jet')
    grids = []
    for modality in ('dwi', 'adc'):
        canvas = Image.new('RGB', (R.TILE_W * R.COLS, R.TILE_H * R.ROWS), (0, 0, 0))
        for n, k in enumerate(slices):
            g = np.clip(R._tile(dwi, k, ii, jj) / hi, 0, 1) if modality == 'dwi' else np.clip(R._tile(adc, k, ii, jj) / 0.003, 0, 1)
            rgb = np.stack([g, g, g], -1)
            if marker2d is not None:
                h = np.clip(R._tile(marker2d[:, :, None].repeat(dwi.shape[2], 2), k, ii, jj), 0, 1)
                a = np.where(h > R.HEAT_THR, h * R.PEAK_ALPHA, 0.0)[..., None]
                col = cmap(h)[..., :3] if color == 'heat' else np.full(rgb.shape, float(color), dtype=np.float32)
                rgb = rgb * (1 - a) + col * a
            canvas.paste(Image.fromarray((rgb * 255).astype(np.uint8)), (n % R.COLS * R.TILE_W, n // R.COLS * R.TILE_H))
        d = ImageDraw.Draw(canvas)
        f = R._font(15)
        for n in range(len(slices)):
            x0, y0 = (n % R.COLS * R.TILE_W, n // R.COLS * R.TILE_H)
            d.text((x0 + 4, y0 + R.TILE_H // 2 - 8), 'R', fill=(255, 255, 0), font=f)
            d.text((x0 + R.TILE_W - 16, y0 + R.TILE_H // 2 - 8), 'L', fill=(255, 255, 0), font=f)
        grids.append(canvas)
    out = Image.new('RGB', (grids[0].width * 2 + GAP, grids[0].height), (30, 30, 30))
    out.paste(grids[0], (0, 0))
    out.paste(grids[1], (grids[0].width + GAP, 0))
    return out

def loc_grid(case, slices, marker2d=None):
    """Marker in a separate image"""
    brain, zooms = (case['brain'], case['zooms'])
    cx, cy = _centre(case)
    ii, jj = R._grid(cx, cy, zooms, 'radio')
    cmap = R.plt.get_cmap('jet')
    canvas = Image.new('RGB', (R.TILE_W * R.COLS, R.TILE_H * R.ROWS), (0, 0, 0))
    for n, k in enumerate(slices):
        sil = R._tile(brain.astype(np.float32), k, ii, jj) > 0.5
        g = np.where(sil, 0.22, 0.04).astype(np.float32)
        rgb = np.stack([g, g, g], -1)
        if marker2d is not None:
            h = np.clip(R._tile(marker2d[:, :, None].repeat(brain.shape[2], 2), k, ii, jj), 0, 1)
            a = np.where(h > R.HEAT_THR, h * R.PEAK_ALPHA, 0.0)[..., None]
            rgb = rgb * (1 - a) + cmap(h)[..., :3] * a
        canvas.paste(Image.fromarray((rgb * 255).astype(np.uint8)), (n % R.COLS * R.TILE_W, n // R.COLS * R.TILE_H))
    d = ImageDraw.Draw(canvas)
    f = R._font(15)
    for n in range(len(slices)):
        x0, y0 = (n % R.COLS * R.TILE_W, n // R.COLS * R.TILE_H)
        d.text((x0 + 4, y0 + R.TILE_H // 2 - 8), 'R', fill=(255, 255, 0), font=f)
        d.text((x0 + R.TILE_W - 16, y0 + R.TILE_H // 2 - 8), 'L', fill=(255, 255, 0), font=f)
    return canvas

def integrity_ok(ig):
    if not (ig['world_side_ok'] and ig['sham_ok']):
        return (False, 'world_side' if not ig['world_side_ok'] else 'no_valid_sham')
    for lvl, li in ig['levels'].items():
        if li['occlusion_px_ow'] != 0 or li['occlusion_px_sm'] != 0:
            return (False, f'occlusion_{lvl}')
        if not li['ow_opposite_ok'] or li['oc_side_ok'] is False or li.get('lesion_side_ok') is False:
            return (False, f'side_{lvl}')
        if lvl == 'FULL' and (not (li.get('tile_ratio') and li['tile_ratio'] >= 1.2)):
            return (False, 'tile_ratio_full')
    return (True, 'ok')
