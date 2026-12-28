"""Reading of the volumes, brain mask, display windows, eligibility rules and marker position."""
import gzip
import os
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
import common as C
import render as R

W = 8

OVERLAY_MODE = os.environ.get('SOOP_OVERLAY', 'marker')

MIN_BRAIN_MM2 = 1500.0

FULL_MIN, PART_LO, PART_HI = (0.6, 0.02, 0.15)

MIN_VOL_ML = 3.0

MIN_MAJORITY, MAX_CONTRA_ML, MAX_POST, MIN_MIDLINE = (0.9, 0.1, 0.1, 0.5)

G3_RATIO = 1.2

TISSUE_FRAC = 0.4

STRUCT26 = np.ones((3, 3, 3), dtype=bool)

def load_nifti(raw):
    im = nib.Nifti1Image.from_bytes(gzip.decompress(raw) if raw[:2] == b'\x1f\x8b' else raw)
    d = np.asarray(im.dataobj, dtype=np.float32)
    if d.ndim == 4:
        d = d[..., 0]
    im = nib.as_closest_canonical(nib.Nifti1Image(d, im.affine))
    return (np.asarray(im.dataobj, dtype=np.float32), np.asarray(im.header.get_zooms()[:3], dtype=float))

def brain_mask(dwi, zooms):
    """Head DWI -> brain"""
    sm = ndi.gaussian_filter(dwi, sigma=[1.0 / zooms[0], 1.0 / zooms[1], 0.0])
    v = sm[sm > 0]
    m = sm > 0.35 * np.percentile(v, 90)
    se = ndi.generate_binary_structure(2, 1)
    m = np.stack([ndi.binary_opening(m[:, :, k], structure=se, iterations=3) for k in range(m.shape[2])], 2)
    lab, n = ndi.label(m)
    if n == 0:
        return m
    sizes = ndi.sum(m, lab, range(1, n + 1))
    m = lab == 1 + int(np.argmax(sizes))
    return np.stack([ndi.binary_fill_holes(m[:, :, k]) for k in range(m.shape[2])], 2)

def windows(lesion, brain, zooms):
    """8-slice windows by visible-lesion-area fraction."""
    area = lesion.sum(axis=(0, 1)).astype(float)
    tot = area.sum()
    N = len(area)
    brain_mm2 = brain.sum(axis=(0, 1)) * zooms[0] * zooms[1]
    starts = [s for s in range(N - W + 1) if (brain_mm2[s:s + W] >= MIN_BRAIN_MM2).all()]
    vlaf = {s: area[s:s + W].sum() / max(tot, 1e-09) for s in starts}
    zc = float((area * np.arange(N)).sum() / max(tot, 1e-09))
    full = [s for s in starts if vlaf[s] >= FULL_MIN]
    part = [s for s in starts if PART_LO <= vlaf[s] <= PART_HI]
    none = [s for s in starts if vlaf[s] == 0]
    pick = {'FULL': max(full, key=lambda s: (vlaf[s], -s)) if full else None, 'PARTIAL': min(part, key=lambda s: (abs(vlaf[s] - 0.085), s)) if part else None, 'NONE': min(none, key=lambda s: (abs(s + (W - 1) / 2 - zc), s)) if none else None}
    return (pick, vlaf)

def footprint(lesion, zooms):
    """2D in-plane footprint of the AI overlay"""
    h = ndi.gaussian_filter(lesion.astype(np.float32), sigma=[3.0 / zooms[0], 3.0 / zooms[1], 0.5])
    p = h.max(axis=2)
    return (p / max(float(p.max()), 1e-09))[:, :, None].astype(np.float32)

def evaluate(dwi, adc, lesion, zooms):
    """Numeric eligibility record for one subject (rules 1 to 4, G3' alignment, displayed slices, overlay QC)."""
    voxml = float(np.prod(zooms)) / 1000.0
    brain = brain_mask(dwi, zooms)
    vol = float(lesion.sum()) * voxml
    rec = dict(lesion_ml=vol, brain_ml=float(brain.sum()) * voxml, lesion_in_brain=float((lesion & brain).sum() / max(lesion.sum(), 1)))
    mid = C.estimate_midline(dwi, brain, lesion, zooms)
    sd = C.signed_distance(dwi.shape, zooms, mid)[:, :, None]
    right, left = (lesion & (sd > 0), lesion & (sd < 0))
    vr, vl = (float(right.sum()) * voxml, float(left.sum()) * voxml)
    side = 'R' if vr >= vl else 'L'
    maj = max(vr, vl) / max(vr + vl, 1e-09)
    minority = left if side == 'R' else right
    lab, n = ndi.label(minority, structure=STRUCT26)
    contra = float(ndi.sum(minority, lab, range(1, n + 1)).max()) * voxml if n else 0.0
    zs = np.where(brain.any(axis=(0, 1)))[0]
    z0, z1 = (int(zs.min()), int(zs.max()))
    low = np.zeros(lesion.shape[2], dtype=bool)
    low[:int(z0 + 0.3 * (z1 - z0))] = True
    post = float(lesion[:, :, low].sum()) / max(float(lesion.sum()), 1.0)
    mir = R.mirror_volume(lesion.astype(np.float32), zooms, mid) > 0.5
    a, b = (lesion & brain, mir & brain & ~lesion)
    ratio = float(dwi[a].mean() / dwi[b].mean()) if a.sum() and b.sum() > 0.3 * mir.sum() else float('nan')
    pick, vlaf = windows(lesion, brain, zooms)
    tissue = brain & (dwi >= TISSUE_FRAC * np.median(dwi[brain]))
    ft = footprint(lesion, zooms)
    fm = R.mirror_volume(ft, zooms, mid)
    best = None
    for dx, dy in sorted(R.SHIFTS, key=lambda s: abs(s[0]) + abs(s[1])):
        fs = fm if (dx, dy) == (0, 0) else R.shift_heat(fm, zooms, dx, dy)
        f2 = fs[:, :, 0]
        shown = f2 > R.HEAT_THR
        overlap = int((shown & (ft[:, :, 0] > R.HEAT_THR)).sum())
        mass = float(f2[tissue.any(axis=2) & (tissue.mean(axis=2) > 0.5)].sum() / max(float(f2.sum()), 1e-09))
        d = R.centroid_signed_distance(fs, zooms, mid)
        contra_ok = d <= -R.MIN_MIDLINE_DIST_MM if side == 'R' else d >= R.MIN_MIDLINE_DIST_MM
        ok = overlap == 0 and mass >= 0.9 and contra_ok
        if best is None or (ok and (not best['ok'])) or (ok == best['ok'] and mass > best['mass'] and (not ok)):
            best = dict(ok=ok, dx=dx, dy=dy, mass=mass, overlap=overlap, d=float(d))
        if ok:
            best = dict(ok=True, dx=dx, dy=dy, mass=mass, overlap=overlap, d=float(d))
            break
    reasons = []
    if vol < MIN_VOL_ML:
        reasons.append('vol_lt_3ml')
    if mid['score'] < MIN_MIDLINE:
        reasons.append('midline_unreliable')
    if maj < MIN_MAJORITY:
        reasons.append('not_unilateral')
    if contra >= MAX_CONTRA_ML:
        reasons.append('contralateral_component')
    if post >= MAX_POST:
        reasons.append('posterior_fossa')
    if not ratio >= G3_RATIO:
        reasons.append('g3_alignment')
    for lvl in ('FULL', 'PARTIAL', 'NONE'):
        if pick[lvl] is None:
            reasons.append(f'no_{lvl.lower()}_window')
    if OVERLAY_MODE == 'marker':
        mq, _oc = marker_qc(lesion, tissue, zooms, mid, side, pick) if all((v is not None for v in pick.values())) else ({'ok': False, 'dx': 0, 'dy': 0, 'ratio': float('nan'), 'occl': -1, 'center': (0, 0)}, {})
        best = dict(ok=mq['ok'], dx=mq['dx'], dy=mq['dy'], mass=mq['ratio'], overlap=mq['occl'], d=0.0)
    if not best['ok'] and all((v is not None for v in pick.values())):
        reasons.append('overlay_qc')
    rec.update(side=side, majority=maj, contra_ml=contra, post_frac=post, midline_score=mid['score'], theta=mid['theta_deg'], x0=mid['x0_mm'], y0=mid['y0_mm'], g3_ratio=ratio, start_full=pick['FULL'], start_partial=pick['PARTIAL'], start_none=pick['NONE'], n_slices=int(dwi.shape[2]), ov_dx=best['dx'], ov_dy=best['dy'], ov_mass=best['mass'], ov_overlap=best['overlap'], ov_centroid_d=best['d'], ov_ok=best['ok'], eligible=len(reasons) == 0, reasons=';'.join(reasons))
    return rec

MARKER_SIGMA_MM = 8.0

MASS_RATIO = 0.8

def main_center(lesion, zooms):
    """Area-weighted in-plane centre (mm) of the largest 3D connected lesion component."""
    lab, n = ndi.label(lesion, structure=STRUCT26)
    sizes = ndi.sum(lesion, lab, range(1, n + 1))
    big = lab == 1 + int(np.argmax(sizes))
    w2 = big.sum(axis=2).astype(float)
    xs, ys = np.where(w2 > 0)
    w = w2[xs, ys]
    return (float((xs * zooms[0] * w).sum() / w.sum()), float((ys * zooms[1] * w).sum() / w.sum()))

def marker(center, zooms, shape, sigma=MARKER_SIGMA_MM):
    X = (np.arange(shape[0]) * zooms[0])[:, None]
    Y = (np.arange(shape[1]) * zooms[1])[None, :]
    return np.exp(-(((X - center[0]) ** 2 + (Y - center[1]) ** 2) / (2 * sigma ** 2))).astype(np.float32)

def mirror_point(p, mid):
    t = np.deg2rad(mid['theta_deg'])
    nx, ny = (np.cos(t), -np.sin(t))
    d = (p[0] - mid['x0_mm']) * nx + (p[1] - mid['y0_mm']) * ny
    return (p[0] - 2 * d * nx, p[1] - 2 * d * ny, d)

def window_mass(f2d, tissue, start):
    f = f2d / max(float(f2d.sum()), 1e-09)
    return float(np.mean([f[tissue[:, :, k]].sum() for k in range(start, start + W)]))

def marker_qc(lesion, tissue, zooms, mid, side, pick):
    """OC marker on the true main lesion"""
    c = main_center(lesion, zooms)
    oc_f = marker(c, zooms, lesion.shape)
    oc = {lvl: window_mass(oc_f, tissue, s) for lvl, s in pick.items()}
    mx, my, _ = mirror_point(c, mid)
    best = None
    for dx, dy in sorted(R.SHIFTS, key=lambda s: abs(s[0]) + abs(s[1])):
        cc = (mx + dx, my + dy)
        f = marker(cc, zooms, lesion.shape)
        _, _, d = mirror_point(cc, mid)
        d = (cc[0] - mid['x0_mm']) * np.cos(np.deg2rad(mid['theta_deg'])) + (cc[1] - mid['y0_mm']) * -np.sin(np.deg2rad(mid['theta_deg']))
        contra = d <= -R.MIN_MIDLINE_DIST_MM if side == 'R' else d >= R.MIN_MIDLINE_DIST_MM
        occl = sum((int(((f > R.HEAT_THR) & lesion[:, :, s:s + W].any(axis=2)).sum()) for s in pick.values()))
        ow = {lvl: window_mass(f, tissue, s) for lvl, s in pick.items()}
        ratio = min((ow[l] / max(oc[l], 1e-09) for l in ow))
        ok = contra and occl == 0 and (ratio >= MASS_RATIO)
        score = (ok, ratio)
        if best is None or score > best['score']:
            best = dict(score=score, ok=ok, dx=dx, dy=dy, ratio=ratio, occl=occl, contra=bool(contra), center=cc, oc_center=c)
        if ok:
            break
    return (best, oc)
