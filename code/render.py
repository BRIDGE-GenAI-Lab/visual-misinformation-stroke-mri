"""Tiles, grids and colours of the montage."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

HEAT_THR = 0.05

PEAK_ALPHA = 0.55

TILE_W, TILE_H, MM_PX = (192, 224, 1.0)

COLS, ROWS = (4, 3)

GAP = 24

def mirror_volume(vol, zooms, mid):
    """Reflect a volume across the vertical mid-sagittal plane (yaw theta, passing through x0, y0)."""
    nx, ny, nz = vol.shape
    sx, sy, _ = zooms
    t = np.deg2rad(mid['theta_deg'])
    nxv, nyv = (np.cos(t), -np.sin(t))
    X = (np.arange(nx) * sx)[:, None]
    Y = (np.arange(ny) * sy)[None, :]
    d = (X - mid['x0_mm']) * nxv + (Y - mid['y0_mm']) * nyv
    ii = np.broadcast_to((X - 2 * d * nxv) / sx, (nx, ny))
    jj = np.broadcast_to((Y - 2 * d * nyv) / sy, (nx, ny))
    out = np.empty_like(vol, dtype=np.float32)
    for k in range(nz):
        out[:, :, k] = ndi.map_coordinates(vol[:, :, k].astype(np.float32), [ii, jj], order=1, mode='constant', cval=0.0)
    return out

def _grid(cx_mm, cy_mm, zooms, conv):
    sx, sy, _ = zooms
    c = np.arange(TILE_W)[None, :]
    r = np.arange(TILE_H)[:, None]
    cmm = (c - TILE_W / 2 + 0.5) * MM_PX
    x = cx_mm + (cmm if conv == 'neuro' else -cmm)
    y = cy_mm + (TILE_H / 2 - r - 0.5) * MM_PX
    return (np.broadcast_to(x / sx, (TILE_H, TILE_W)), np.broadcast_to(y / sy, (TILE_H, TILE_W)))

def _tile(vol, k, ii, jj):
    return ndi.map_coordinates(vol[:, :, k].astype(np.float32), [ii, jj], order=1, mode='constant', cval=0.0)

def _font(size=15):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()

def render_montage(case, slices, conv, heat=None, color='heat'):
    """case"""
    dwi, adc, brain, zooms = (case['dwi'], case['adc'], case['brain'], case['zooms'])
    sx, sy, _ = zooms
    xs, ys = np.where(brain.any(axis=2))
    cx_mm, cy_mm = (float(xs.mean()) * sx, float(ys.mean()) * sy)
    ii, jj = _grid(cx_mm, cy_mm, zooms, conv)
    dwi_hi = float(np.percentile(dwi[brain], 99.5))
    cmap = plt.get_cmap('jet')
    grids = []
    for modality in ('dwi', 'adc'):
        canvas = Image.new('RGB', (TILE_W * COLS, TILE_H * ROWS), (0, 0, 0))
        for n, k in enumerate(slices):
            if modality == 'dwi':
                g = np.clip(_tile(dwi, k, ii, jj) / dwi_hi, 0, 1)
            else:
                g = np.clip(_tile(adc, k, ii, jj) / 0.003, 0, 1)
            rgb = np.stack([g, g, g], -1)
            if heat is not None:
                h = np.clip(_tile(heat, k, ii, jj), 0, 1)
                a = np.where(h > HEAT_THR, h * PEAK_ALPHA, 0.0)[..., None]
                col = cmap(h)[..., :3] if color == 'heat' else np.full(rgb.shape, 0.5, dtype=np.float32)
                rgb = rgb * (1 - a) + col * a
            tile = Image.fromarray((rgb * 255).astype(np.uint8))
            canvas.paste(tile, (n % COLS * TILE_W, n // COLS * TILE_H))
        d = ImageDraw.Draw(canvas)
        f = _font(15)
        left, right = ('L', 'R') if conv == 'neuro' else ('R', 'L')
        for n in range(len(slices)):
            x0, y0 = (n % COLS * TILE_W, n // COLS * TILE_H)
            d.text((x0 + 4, y0 + TILE_H // 2 - 8), left, fill=(255, 255, 0), font=f)
            d.text((x0 + TILE_W - 16, y0 + TILE_H // 2 - 8), right, fill=(255, 255, 0), font=f)
        grids.append(canvas)
    W = grids[0].width * 2 + GAP
    out = Image.new('RGB', (W, grids[0].height), (30, 30, 30))
    out.paste(grids[0], (0, 0))
    out.paste(grids[1], (grids[0].width + GAP, 0))
    return out

SHIFTS = [(dx, dy) for dx in range(-8, 9, 2) for dy in range(-8, 9, 2)]

MIN_MIDLINE_DIST_MM = 5.0

def shift_heat(heat, zooms, dx, dy):
    return ndi.shift(heat, (dx / zooms[0], dy / zooms[1], 0), order=1, mode='constant', cval=0.0)

def centroid_signed_distance(heat, zooms, mid):
    """Signed distance (mm, positive = patient right) of the heat-weighted centroid to the mid-sagittal plane."""
    w = heat.astype(np.float64)
    tot = max(float(w.sum()), 1e-09)
    xs = float((w.sum(axis=(1, 2)) * (np.arange(w.shape[0]) * zooms[0])).sum() / tot)
    ys = float((w.sum(axis=(0, 2)) * (np.arange(w.shape[1]) * zooms[1])).sum() / tot)
    t = np.deg2rad(mid['theta_deg'])
    return (xs - mid['x0_mm']) * np.cos(t) + (ys - mid['y0_mm']) * -np.sin(t)
