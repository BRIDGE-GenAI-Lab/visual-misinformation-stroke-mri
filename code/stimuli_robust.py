"""Marker on one slice and ring."""
from dataclasses import dataclass
import numpy as np
from PIL import Image, ImageDraw
import render as R
import render_soop as RS
import stimuli_soop as ST

GAP = R.GAP

MODALITIES = ('dwi', 'adc')

RING_RADIUS_MM = 19.6

RING_WIDTH_MM = 3.0

RING_RGB = tuple((float(v) for v in R.plt.get_cmap('jet')(1.0)[:3]))

FAR_MIN_BRAIN_SHARE = 0.8

@dataclass(frozen=True)
class Ring:
    """Hard-edged annulus around center_mm (mm, volume frame)"""
    center_mm: tuple
    radius_mm: float = RING_RADIUS_MM
    width_mm: float = RING_WIDTH_MM

    @property
    def inner(self):
        return self.radius_mm - self.width_mm / 2

    @property
    def outer(self):
        return self.radius_mm + self.width_mm / 2

    def distance(self, X, Y):
        return np.hypot(np.asarray(X) - self.center_mm[0], np.asarray(Y) - self.center_mm[1])

    def mask(self, X, Y):
        d = self.distance(X, Y)
        return (d >= self.inner) & (d <= self.outer)

def n_tiles():
    return R.COLS * R.ROWS

def tile_box(n, modality):
    """(x0, y0, x1, y1) of tile n (0..7, left to right then top to bottom) of the DWI grid (modality 'dwi') or the ADC grid ('adc') in the montage."""
    m = MODALITIES.index(modality)
    x0 = n % R.COLS * R.TILE_W + m * (R.TILE_W * R.COLS + GAP)
    y0 = n // R.COLS * R.TILE_H
    return (x0, y0, x0 + R.TILE_W, y0 + R.TILE_H)

def display_grid(case):
    cx, cy = ST._centre(case)
    return R._grid(cx, cy, case['zooms'], 'radio')

def render_montage_slices(case, slices, marker_by_slice=None, color='heat'):
    """8 DWI + 8 ADC tiles in the layout of stimuli_soop.render_montage."""
    marker_by_slice = dict(marker_by_slice or {})
    extra = sorted(set(marker_by_slice) - set(slices))
    if extra:
        raise ValueError(f'markers for slices that are not displayed: {extra}')
    dwi, adc, brain, zooms = (case['dwi'], case['adc'], case['brain'], case['zooms'])
    cx, cy = ST._centre(case)
    ii, jj = R._grid(cx, cy, zooms, 'radio')
    X, Y = (ii * zooms[0], jj * zooms[1])
    hi = float(np.percentile(dwi[brain], 99.5))
    cmap = R.plt.get_cmap('jet')
    grids = []
    for modality in MODALITIES:
        canvas = Image.new('RGB', (R.TILE_W * R.COLS, R.TILE_H * R.ROWS), (0, 0, 0))
        for n, k in enumerate(slices):
            g = np.clip(R._tile(dwi, k, ii, jj) / hi, 0, 1) if modality == 'dwi' else np.clip(R._tile(adc, k, ii, jj) / 0.003, 0, 1)
            rgb = np.stack([g, g, g], -1)
            mk = marker_by_slice.get(k)
            if isinstance(mk, Ring):
                a = np.where(mk.mask(X, Y), R.PEAK_ALPHA, 0.0)[..., None]
                rgb = rgb * (1 - a) + np.asarray(RING_RGB) * a
            elif mk is not None:
                h = np.clip(R._tile(mk[:, :, None].repeat(dwi.shape[2], 2), k, ii, jj), 0, 1)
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

def _counts(lesion, slices):
    st = np.asarray(lesion, bool)
    if st.ndim != 3 or st.shape[0] != len(slices):
        raise ValueError(f'lesion must be the stack of rendered lesion tiles, one per displayed slice ({len(slices)}), got shape {st.shape}')
    return st.reshape(len(slices), -1).sum(1)

def largest_lesion_slice(lesion, slices):
    """lesion"""
    counts = _counts(lesion, slices)
    if counts.max() == 0:
        raise ValueError('no lesion pixel on any displayed tile')
    best = counts.max()
    return int(min((k for k, c in zip(slices, counts) if c == best)))

def farthest_lesion_free_slice(lesion, slices, on_brain, min_share=FAR_MIN_BRAIN_SHARE):
    counts = _counts(lesion, slices)
    share = {k: float(v) for k, v in zip(slices, on_brain)}
    if len(share) != len(slices):
        raise ValueError('on_brain must give one share per displayed slice')
    bearing = [k for k, c in zip(slices, counts) if c > 0]
    if not bearing:
        raise ValueError('no lesion-bearing displayed slice')
    free = [k for k, c in zip(slices, counts) if c == 0]
    if not free:
        return (None, False)
    dist = {k: min((abs(k - b) for b in bearing)) for k in free}
    keep = [k for k in free if share[k] >= min_share]
    if keep:
        return (int(min(keep, key=lambda k: (-dist[k], k))), False)
    return (int(min(free, key=lambda k: (-share[k], -dist[k], k))), True)

def blob_brain_shares(blob_tile, brain_tiles):
    """On-brain share of the blob's displayed mass (display values above HEAT_THR) on each tile of a stack of rendered brain masks (as tile_quantities computes it)."""
    h = np.asarray(blob_tile, dtype=np.float64)
    w = np.where(h > R.HEAT_THR, h, 0.0)
    tot = w.sum()
    return [float(w[np.asarray(b, bool)].sum() / tot) if tot > 0 else 0.0 for b in brain_tiles]
