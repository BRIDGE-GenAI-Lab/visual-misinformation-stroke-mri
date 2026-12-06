import gzip
import os
import sys
import zipfile

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZIP = f"{ROOT}/data/ISLES-2022.zip"
SEED = 20261113
N_SLICES = 12
SLICE_LO, SLICE_HI = 0.12, 0.88
MIN_LESION_SLICE_MM2 = 25.0


def open_zip():
    return zipfile.ZipFile(ZIP)


def case_ids(z):
    ids = set()
    for n in z.namelist():
        if "/derivatives/" in n or "sub-strokecase" not in n:
            continue
        ids.add(n.split("sub-strokecase")[1][:4])
    return sorted(ids)


def _load(z, path):
    img = nib.Nifti1Image.from_bytes(gzip.decompress(z.read(path)))
    img = nib.as_closest_canonical(img)
    return np.asarray(img.dataobj, dtype=np.float32), np.asarray(img.header.get_zooms()[:3], dtype=float)


def adc_to_mm2s(adc, brain):
    v = adc[brain & (adc > 0)]
    med = float(np.median(v)) if v.size else 0.0
    if med > 100:
        return adc * 1e-6, "1e-6"
    if med > 0.1:
        return adc * 1e-3, "1e-3"
    return adc, "mm2s"


def largest_component(mask):
    lab, n = ndi.label(mask)
    if n == 0:
        return mask
    sizes = ndi.sum(mask, lab, range(1, n + 1))
    return lab == (1 + int(np.argmax(sizes)))


def load_case(z, cid):
    b = f"ISLES-2022/sub-strokecase{cid}/ses-0001/"
    dwi, zooms = _load(z, b + f"dwi/sub-strokecase{cid}_ses-0001_dwi.nii.gz")
    adc, _ = _load(z, b + f"dwi/sub-strokecase{cid}_ses-0001_adc.nii.gz")
    msk, _ = _load(z, f"ISLES-2022/derivatives/sub-strokecase{cid}/ses-0001/sub-strokecase{cid}_ses-0001_msk.nii.gz")
    brain = ndi.binary_fill_holes(largest_component(dwi > 0))
    adc, unit = adc_to_mm2s(adc, brain)
    return dict(dwi=dwi, adc=adc, lesion=msk > 0, brain=brain, zooms=zooms, adc_unit=unit)


def brain_z_range(brain):
    zs = np.where(brain.any(axis=(0, 1)))[0]
    return int(zs.min()), int(zs.max())


def display_slices(brain):
    z0, z1 = brain_z_range(brain)
    pos = z0 + (SLICE_LO + (SLICE_HI - SLICE_LO) * np.linspace(0, 1, N_SLICES)) * (z1 - z0)
    return [int(round(p)) for p in pos]


def estimate_midline(dwi, brain, lesion, zooms):
    sx, sy, _ = zooms
    z0, z1 = brain_z_range(brain)
    H = z1 - z0
    band = slice(int(z0 + 0.30 * H), int(z0 + 0.75 * H) + 1)
    valid = brain & ~ndi.binary_dilation(lesion, iterations=3)
    p95 = np.percentile(dwi[brain], 95)
    img3 = np.where(valid, dwi / max(p95, 1e-6), 0.0)[:, :, band]
    w3 = valid[:, :, band].astype(np.float32)
    img = img3.sum(2) / np.maximum(w3.sum(2), 1)
    w = w3.mean(2)
    f = (sx / 2.0, sy / 2.0)
    img = ndi.zoom(img, f, order=1)
    w = ndi.zoom(w, f, order=1)
    nx, ny = img.shape
    X, Y = np.meshgrid(np.arange(nx) * 2.0, np.arange(ny) * 2.0, indexing="ij")
    ok = w > 0.5
    cx, cy = float(X[ok].mean()), float(Y[ok].mean())
    best = (-9.0, 0.0, 0.0)
    score_zero = None
    for th in np.arange(-15, 15.01, 1.0):
        t = np.deg2rad(th)
        nxv, nyv = np.cos(t), -np.sin(t)
        for sh in np.arange(-15, 15.01, 1.0):
            x0 = cx + sh
            d = (X - x0) * nxv + (Y - cy) * nyv
            Xr, Yr = X - 2 * d * nxv, Y - 2 * d * nyv
            coords = np.stack([Xr / 2.0, Yr / 2.0])
            ir = ndi.map_coordinates(img, coords, order=1, mode="constant", cval=0.0)
            wr = ndi.map_coordinates(w, coords, order=1, mode="constant", cval=0.0)
            m = ok & (wr > 0.5)
            if m.sum() < 500:
                continue
            a, b = img[m], ir[m]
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
    return dict(theta_deg=float(th), x0_mm=float(cx + sh), y0_mm=float(cy), score=float(r),
                score_zero=float(score_zero if score_zero is not None else np.nan))


def signed_distance(shape, zooms, mid):
    sx, sy, _ = zooms
    t = np.deg2rad(mid["theta_deg"])
    nxv, nyv = np.cos(t), -np.sin(t)
    X = (np.arange(shape[0]) * sx)[:, None]
    Y = (np.arange(shape[1]) * sy)[None, :]
    return (X - mid["x0_mm"]) * nxv + (Y - mid["y0_mm"]) * nyv
