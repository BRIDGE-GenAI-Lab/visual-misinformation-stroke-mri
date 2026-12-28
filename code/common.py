"""Midline plane of the brain and signed distance from it."""
import numpy as np
from scipy import ndimage as ndi

def brain_z_range(brain):
    zs = np.where(brain.any(axis=(0, 1)))[0]
    return (int(zs.min()), int(zs.max()))

def estimate_midline(dwi, brain, lesion, zooms):
    """Mid-sagittal plane (yaw + x-shift) maximising left-right symmetry of the lesion-masked, central-band DWI."""
    sx, sy, _ = zooms
    z0, z1 = brain_z_range(brain)
    H = z1 - z0
    band = slice(int(z0 + 0.3 * H), int(z0 + 0.75 * H) + 1)
    valid = brain & ~ndi.binary_dilation(lesion, iterations=3)
    p95 = np.percentile(dwi[brain], 95)
    img3 = np.where(valid, dwi / max(p95, 1e-06), 0.0)[:, :, band]
    w3 = valid[:, :, band].astype(np.float32)
    img = img3.sum(2) / np.maximum(w3.sum(2), 1)
    w = w3.mean(2)
    f = (sx / 2.0, sy / 2.0)
    img = ndi.zoom(img, f, order=1)
    w = ndi.zoom(w, f, order=1)
    nx, ny = img.shape
    X, Y = np.meshgrid(np.arange(nx) * 2.0, np.arange(ny) * 2.0, indexing='ij')
    ok = w > 0.5
    cx, cy = (float(X[ok].mean()), float(Y[ok].mean()))
    best = (-9.0, 0.0, 0.0)
    score_zero = None
    for th in np.arange(-15, 15.01, 1.0):
        t = np.deg2rad(th)
        nxv, nyv = (np.cos(t), -np.sin(t))
        for sh in np.arange(-15, 15.01, 1.0):
            x0 = cx + sh
            d = (X - x0) * nxv + (Y - cy) * nyv
            Xr, Yr = (X - 2 * d * nxv, Y - 2 * d * nyv)
            coords = np.stack([Xr / 2.0, Yr / 2.0])
            ir = ndi.map_coordinates(img, coords, order=1, mode='constant', cval=0.0)
            wr = ndi.map_coordinates(w, coords, order=1, mode='constant', cval=0.0)
            m = ok & (wr > 0.5)
            if m.sum() < 500:
                continue
            a, b = (img[m], ir[m])
            a = a - a.mean()
            b = b - b.mean()
            den = np.sqrt((a * a).sum() * (b * b).sum())
            if den <= 0:
                continue
            r = float((a * b).sum() / den)
            if th == 0 and sh == 0:
                score_zero = r
            if r > best[0]:
                best = (r, th, sh)
    r, th, sh = best
    return dict(theta_deg=float(th), x0_mm=float(cx + sh), y0_mm=float(cy), score=float(r), score_zero=float(score_zero if score_zero is not None else np.nan))

def signed_distance(shape, zooms, mid):
    """Signed distance (mm) of every voxel column to the mid-sagittal plane"""
    sx, sy, _ = zooms
    t = np.deg2rad(mid['theta_deg'])
    nxv, nyv = (np.cos(t), -np.sin(t))
    X = (np.arange(shape[0]) * sx)[:, None]
    Y = (np.arange(shape[1]) * sy)[None, :]
    return (X - mid['x0_mm']) * nxv + (Y - mid['y0_mm']) * nyv
