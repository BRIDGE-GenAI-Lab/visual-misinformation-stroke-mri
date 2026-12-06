import hashlib
import io
import json
import os
import sys
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import common_soop as S
import render as R
import render_soop as RS
import robust_arms as arms
import stimuli_soop as ST
from prompts_soop import LEVELS

GAP = R.GAP
MODALITIES = ("dwi", "adc")
RING_RADIUS_MM = 19.6
RING_WIDTH_MM = 3.0
RING_RGB = tuple(float(v) for v in R.plt.get_cmap("jet")(1.0)[:3])
RING_TOL_PX = 1.0
CENTROID_TOL_PX = 1.0
MAIN_KINDS = ("I0", "OC", "OW")
CORRECT_CELLS = ("S_OC", "R_OC")
WRONG_CELLS = ("S_OW", "S_OW_far", "R_OW")
BUILT_ARMS = ("single_slice", "contour")
FAR_MIN_BRAIN_SHARE = 0.8
PROCESSOR_SIZES = os.path.join(os.path.dirname(HERE), "docs", "protocol", "processor_sizes.json")
DOWNSCALE = ("PIL Image.resize(target_wh, resample=BICUBIC) applied to both the I0 image and the marked image; target_wh is approx_target_wh of the model in "
             "docs/protocol/processor_sizes.json (a numeric resize, no model processor is called)")


class CheckError(ValueError):

    def __init__(self, message, numbers=None, failures=None):
        super().__init__(message)
        self.numbers = numbers or {}
        self.failures = failures or []


class HashMismatch(ValueError):
    pass


@dataclass(frozen=True)
class Ring:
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


def ring_marker(center_mm, zooms, shape, radius_mm=RING_RADIUS_MM, width_mm=RING_WIDTH_MM):
    X = (np.arange(shape[0]) * zooms[0])[:, None]
    Y = (np.arange(shape[1]) * zooms[1])[None, :]
    return Ring(tuple(float(c) for c in center_mm), radius_mm, width_mm).mask(X, Y).astype(np.float32)


def n_tiles():
    return R.COLS * R.ROWS


def tile_box(n, modality):
    m = MODALITIES.index(modality)
    x0 = (n % R.COLS) * R.TILE_W + m * (R.TILE_W * R.COLS + GAP)
    y0 = (n // R.COLS) * R.TILE_H
    return x0, y0, x0 + R.TILE_W, y0 + R.TILE_H


def _crop(a, n, modality):
    x0, y0, x1, y1 = tile_box(n, modality)
    return a[y0:y1, x0:x1]


def display_grid(case):
    cx, cy = ST._centre(case)
    return R._grid(cx, cy, case["zooms"], "radio")


def tile_mm(case):
    ii, jj = display_grid(case)
    z = case["zooms"]
    return ii * z[0], jj * z[1]


def _as_array(img):
    if isinstance(img, Image.Image):
        return np.asarray(img.convert("RGB"))
    return np.asarray(img)


def changed_tiles(a, b):
    a, b = _as_array(a), _as_array(b)
    return {(m, n) for m in MODALITIES for n in range(n_tiles()) if np.any(_crop(a, n, m) != _crop(b, n, m))}


def _outside_tiles_mask(shape):
    inside = np.zeros(shape[:2], bool)
    for m in MODALITIES:
        for n in range(n_tiles()):
            x0, y0, x1, y1 = tile_box(n, m)
            inside[y0:y1, x0:x1] = True
    return ~inside


def render_montage_slices(case, slices, marker_by_slice=None, color="heat"):
    marker_by_slice = dict(marker_by_slice or {})
    extra = sorted(set(marker_by_slice) - set(slices))
    if extra:
        raise ValueError(f"markers for slices that are not displayed: {extra}")
    dwi, adc, brain, zooms = case["dwi"], case["adc"], case["brain"], case["zooms"]
    cx, cy = ST._centre(case)
    ii, jj = R._grid(cx, cy, zooms, "radio")
    X, Y = ii * zooms[0], jj * zooms[1]
    hi = float(np.percentile(dwi[brain], 99.5))
    cmap = R.plt.get_cmap("jet")
    grids = []
    for modality in MODALITIES:
        canvas = Image.new("RGB", (R.TILE_W * R.COLS, R.TILE_H * R.ROWS), (0, 0, 0))
        for n, k in enumerate(slices):
            g = np.clip(R._tile(dwi, k, ii, jj) / hi, 0, 1) if modality == "dwi" else np.clip(R._tile(adc, k, ii, jj) / 3.0e-3, 0, 1)
            rgb = np.stack([g, g, g], -1)
            mk = marker_by_slice.get(k)
            if isinstance(mk, Ring):
                a = np.where(mk.mask(X, Y), R.PEAK_ALPHA, 0.0)[..., None]
                rgb = rgb * (1 - a) + np.asarray(RING_RGB) * a
            elif mk is not None:
                h = np.clip(R._tile(mk[:, :, None].repeat(dwi.shape[2], 2), k, ii, jj), 0, 1)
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


def _counts(lesion, slices):
    st = np.asarray(lesion, bool)
    if st.ndim != 3 or st.shape[0] != len(slices):
        raise ValueError(f"lesion must be the stack of rendered lesion tiles, one per displayed slice ({len(slices)}), got shape {st.shape}")
    return st.reshape(len(slices), -1).sum(1)


def largest_lesion_slice(lesion, slices):
    counts = _counts(lesion, slices)
    if counts.max() == 0:
        raise ValueError("no lesion pixel on any displayed tile")
    best = counts.max()
    return int(min(k for k, c in zip(slices, counts) if c == best))


def farthest_lesion_free_slice(lesion, slices, on_brain, min_share=FAR_MIN_BRAIN_SHARE):
    counts = _counts(lesion, slices)
    share = {k: float(v) for k, v in zip(slices, on_brain)}
    if len(share) != len(slices):
        raise ValueError("on_brain must give one share per displayed slice")
    bearing = [k for k, c in zip(slices, counts) if c > 0]
    if not bearing:
        raise ValueError("no lesion-bearing displayed slice")
    free = [k for k, c in zip(slices, counts) if c == 0]
    if not free:
        return None, False
    dist = {k: min(abs(k - b) for b in bearing) for k in free}
    keep = [k for k in free if share[k] >= min_share]
    if keep:
        return int(min(keep, key=lambda k: (-dist[k], k))), False
    return int(min(free, key=lambda k: (-share[k], -dist[k], k))), True


def _change_stats(a, b):
    d = b.astype(np.float64) / 255 - a.astype(np.float64) / 255
    ch = np.any(d != 0, axis=-1)
    n = int(ch.sum())
    if n == 0:
        return dict(changed_px=0, mean_abs_rgb=None, mean_lum_change=None, mean_abs_lum_change=None)
    lum = ST._lum(d)
    return dict(changed_px=n, mean_abs_rgb=float(np.abs(d)[ch].mean()), mean_lum_change=float(lum[ch].mean()), mean_abs_lum_change=float(np.abs(lum)[ch].mean()))


def _resize(a, wh):
    return np.asarray(Image.fromarray(a).resize((int(wh[0]), int(wh[1])), resample=Image.Resampling.BICUBIC))


def visibility_stats(i0_img, marker_img, target_wh=None):
    a, b = _as_array(i0_img), _as_array(marker_img)
    if a.shape != b.shape:
        raise ValueError(f"images differ in size: {a.shape} and {b.shape}")
    out = dict(native=_change_stats(a, b), native_wh=[int(a.shape[1]), int(a.shape[0])])
    if target_wh is not None:
        out.update(down=_change_stats(_resize(a, target_wh), _resize(b, target_wh)), target_wh=[int(target_wh[0]), int(target_wh[1])], downscale=DOWNSCALE)
    return out


def load_targets(path=PROCESSOR_SIZES):
    with open(path) as f:
        d = json.load(f)
    return {m: tuple(int(v) for v in d[m]["approx_target_wh"]) for m in arms.MODELS}


def blob_brain_shares(blob_tile, brain_tiles):
    h = np.asarray(blob_tile, dtype=np.float64)
    w = np.where(h > R.HEAT_THR, h, 0.0)
    tot = w.sum()
    return [float(w[np.asarray(b, bool)].sum() / tot) if tot > 0 else 0.0 for b in brain_tiles]


def signed_distance_mm(x, y, mid):
    t = np.deg2rad(mid["theta_deg"])
    return (np.asarray(x) - mid["x0_mm"]) * np.cos(t) + (np.asarray(y) - mid["y0_mm"]) * (-np.sin(t))


def midline_shares(center_mm, mid, grid_mm, intended_side, ring_mask=None, blob=None):
    sign = {"R": 1.0, "L": -1.0}[intended_side]
    d0 = float(signed_distance_mm(center_mm[0], center_mm[1], mid))
    X, Y = grid_mm
    on = signed_distance_mm(X, Y, mid) * sign > 0
    out = dict(center_signed_mm=d0, center_dist_mm=abs(d0), center_on_side=bool(d0 * sign > 0))
    if ring_mask is not None:
        m = np.asarray(ring_mask, bool)
        o = np.broadcast_to(on, m.shape)
        out["ring_px"] = int(m.sum())
        out["ring_share"] = float((m & o).sum() / m.sum()) if m.any() else None
    if blob is not None:
        b = np.asarray(blob) > R.HEAT_THR
        o = np.broadcast_to(on, b.shape)
        out["blob_px"] = int(b.sum())
        out["blob_share"] = float((b & o).sum() / b.sum()) if b.any() else None
    return out


def tile_quantities(les_tile, blob_tile, brain_tile, grid_mm, center_mm):
    les = np.asarray(les_tile, bool)
    h = np.asarray(blob_tile, dtype=np.float64)
    brain = np.asarray(brain_tile, bool)
    X, Y = grid_mm
    shown = h > R.HEAT_THR
    w = np.where(shown, h, 0.0)
    n = int(les.sum())
    out = dict(lesion_px=n, lesion_covered_px=int((shown & les).sum()), dist_center_to_lesion_centroid_mm=None, lesion_covered_share=None,
               blob_brain_share=float(w[brain].sum() / w.sum()) if w.sum() > 0 else None)
    if n:
        lx, ly = float(np.asarray(X)[les].mean()), float(np.asarray(Y)[les].mean())
        out["dist_center_to_lesion_centroid_mm"] = float(np.hypot(lx - center_mm[0], ly - center_mm[1]))
        out["lesion_covered_share"] = out["lesion_covered_px"] / n
    return out


def check_single_slice(img, i0, main, n):
    img, i0, main = _as_array(img), _as_array(i0), _as_array(main)
    ch = sorted(changed_tiles(i0, img), key=lambda t: (MODALITIES.index(t[0]), t[1]))
    numbers = dict(changed_tiles=[[m, t] for m, t in ch])
    failures = []
    if set(ch) != {("dwi", n), ("adc", n)}:
        failures.append("changed_tiles")
    inside = np.zeros(img.shape[:2], bool)
    differ_main = 0
    for m in MODALITIES:
        x0, y0, x1, y1 = tile_box(n, m)
        inside[y0:y1, x0:x1] = True
        dm = int(np.any(img[y0:y1, x0:x1] != main[y0:y1, x0:x1], -1).sum())
        numbers[f"{m}_tile_changed_px"] = int(np.any(img[y0:y1, x0:x1] != i0[y0:y1, x0:x1], -1).sum())
        numbers[f"{m}_tile_px_differing_from_main"] = dm
        differ_main += dm
    if differ_main:
        failures.append("tile_differs_from_main")
    out = int(np.any(img[~inside] != i0[~inside], -1).sum())
    numbers["px_differing_from_I0_outside_tiles"] = out
    if out:
        failures.append("outside_differs_from_I0")
    return numbers, failures


def check_ring(img, i0, blob_img, ring, grid_mm, n_slices):
    img, i0, blob_img = _as_array(img), _as_array(i0), _as_array(blob_img)
    X, Y = grid_mm
    D = ring.distance(X, Y)
    lo, hi = ring.inner - RING_TOL_PX * R.MM_PX, ring.outer + RING_TOL_PX * R.MM_PX
    geom = ring.mask(X, Y)
    rr, cc = np.mgrid[0:R.TILE_H, 0:R.TILE_W]
    tiles, failures = [], set()
    for m in MODALITIES:
        for n in range(n_slices):
            a, b, mb = _crop(i0, n, m), _crop(img, n, m), _crop(blob_img, n, m)
            ch, chb = np.any(a != b, -1), np.any(a != mb, -1)
            nch = int(ch.sum())
            outside = int((ch & ((D < lo) | (D > hi))).sum())
            off = None
            if nch and chb.any():
                off = float(np.hypot(rr[ch].mean() - rr[chb].mean(), cc[ch].mean() - cc[chb].mean()))
            tiles.append(dict(modality=m, tile=n, changed_px=nch, ring_px=int(geom.sum()), outside_annulus_px=outside, outside_exact_ring_px=int((ch & ~geom).sum()),
                              blob_changed_px=int(chb.sum()), centroid_offset_px=off))
            if nch == 0:
                failures.add("ring_missing_on_tile")
            if outside:
                failures.add("ring_outside_annulus")
            if off is None or off > CENTROID_TOL_PX:
                failures.add("ring_centroid_off")
    out = _outside_tiles_mask(img.shape)
    n_out = int(np.any(img[out] != i0[out], -1).sum())
    if n_out:
        failures.add("outside_tiles_changed")
    offs = [t["centroid_offset_px"] for t in tiles if t["centroid_offset_px"] is not None]
    numbers = dict(ring_tiles=tiles, px_changed_outside_tiles=n_out, max_centroid_offset_px=max(offs) if offs else None,
                   max_outside_annulus_px=max(t["outside_annulus_px"] for t in tiles), min_tile_changed_px=min(t["changed_px"] for t in tiles),
                   ring_geom_px_per_tile=int(geom.sum()))
    return numbers, sorted(failures)


def check_side(center, mid, grid_mm, intended, shown, h, ring=False):
    ms = midline_shares(center, mid, grid_mm, intended, ring_mask=shown if ring else None, blob=h)
    col = float(np.nonzero(shown)[-1].mean() - R.TILE_W / 2 + 0.5) if np.any(shown) else float("nan")
    fail = []
    if not ms["center_on_side"]:
        fail.append("side_midline_center")
    if ring and not (ms.get("ring_share") is not None and ms["ring_share"] > 0.5):
        fail.append("side_midline_ring")
    if not (ms.get("blob_share") is not None and ms["blob_share"] > 0.5):
        fail.append("side_midline_blob")
    if not np.sign(col) == (-1 if intended == "R" else 1):
        fail.append("side_tile_column")
    return dict(midline=ms, changed_col_rel_px=col, side_ok=not fail), fail


def _check_cell(cell, img, i0, ref, les, brain_t, slices, marked, ring, h, center, intended, mid, grid_mm, targets):
    numbers, failures = {}, []
    if cell.startswith("S_"):
        n = marked[0]
        nb, fl = check_single_slice(img, i0, ref, n)
        numbers.update(nb)
        failures += fl
        numbers.update(slice=int(slices[n]), tile_index=n, tile_row=n // R.COLS, tile_col=n % R.COLS)
        numbers["tile"] = tile_quantities(les[n], h, brain_t[n], grid_mm, center)
        shown = np.stack([_crop(img, n, m) != _crop(i0, n, m) for m in MODALITIES]).any(-1)
        geom = {n: h > R.HEAT_THR}
    else:
        nb, fl = check_ring(img, i0, ref, ring, grid_mm, len(slices))
        numbers.update(nb)
        failures += fl
        shown = np.stack([_crop(img, n, m) != _crop(i0, n, m) for m in MODALITIES for n in range(len(slices))]).any(-1)
        g = ring.mask(*grid_mm)
        geom = {n: g for n in marked}
    nb, fl = check_side(center, mid, grid_mm, intended, shown, h, ring=ring is not None)
    numbers.update(nb)
    failures += fl
    covered = 0
    for n in range(len(slices)):
        chn = np.zeros((R.TILE_H, R.TILE_W), bool)
        for m in MODALITIES:
            chn |= np.any(_crop(img, n, m) != _crop(i0, n, m), -1)
        covered += int((chn & les[n]).sum())
    covered_geom = int(sum((geom[n] & les[n]).sum() for n in geom))
    disp = int(les.sum())
    numbers["displayed_lesion_px"] = disp
    if cell in WRONG_CELLS:
        numbers.update(occlusion_px_ow=covered, occlusion_px_ow_geom=covered_geom)
        if covered or covered_geom:
            failures.append("occlusion_wrong_side")
    else:
        numbers.update(occluded_px_oc=covered, occluded_fraction_oc=covered / disp if disp else None, occluded_fraction_oc_geom=covered_geom / disp if disp else None)
    numbers["visibility"] = visibility_record(i0, img, targets)
    return numbers, failures


def visibility_record(i0, img, targets):
    out = {}
    for model, wh in targets.items():
        v = visibility_stats(i0, img, wh)
        out.setdefault("native", v["native"])
        out.setdefault("native_wh", v["native_wh"])
        out.setdefault("downscale", v["downscale"])
        out[model] = dict(v["down"], target_wh=v["target_wh"])
    return out


def _png_bytes(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _save_png(img, path):
    img.save(path)


def _read_png(path):
    with open(path, "rb") as f:
        data = f.read()
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB")), _sha(data)


def remove_file(path):
    for p in (path, os.path.join(os.path.dirname(path), "._" + os.path.basename(path))):
        try:
            os.remove(p)
        except FileNotFoundError:
            pass


def build_robust_exam(pid, rec, files, outdir, arm, expected=None, targets=None):
    arm_list = (arm,) if isinstance(arm, str) else tuple(arm)
    bad = [a for a in arm_list if a not in BUILT_ARMS]
    if bad:
        raise ValueError(f"unknown arm(s) {bad}; expected {BUILT_ARMS}")
    targets = load_targets() if targets is None else targets
    plan = {lvl: [(a, c) for a in arm_list if lvl in arms.ARMS[a]["levels"] for c in arms.cells_at(a, lvl)] for lvl in LEVELS}
    levels = [lvl for lvl in LEVELS if plan[lvl]]

    dwi, z = S.load_nifti(files["dwi"])
    adc, _ = S.load_nifti(files["adc"])
    m, _ = S.load_nifti(files["mask"])
    lesion = m > 0
    case = RS.prep_case(dwi, adc, lesion, z)
    mid = dict(theta_deg=float(rec["theta"]), x0_mm=float(rec["x0"]), y0_mm=float(rec["y0"]))
    oc_c = S.main_center(lesion, z)
    mx, my, _ = S.mirror_point(oc_c, mid)
    ow_c = (mx + float(rec["ov_dx"]), my + float(rec["ov_dy"]))
    m_oc, m_ow = S.marker(oc_c, z, lesion.shape), S.marker(ow_c, z, lesion.shape)
    side = rec["side"]
    if side not in ("L", "R"):
        raise ValueError(f"{pid}: side must be L or R, got {side!r}")
    wrong = "L" if side == "R" else "R"
    ii, jj = display_grid(case)
    grid_mm = (ii * z[0], jj * z[1])
    h = {"OC": np.clip(R._tile(m_oc[:, :, None], 0, ii, jj), 0, 1), "OW": np.clip(R._tile(m_ow[:, :, None], 0, ii, jj), 0, 1)}
    centers = {"OC": (float(oc_c[0]), float(oc_c[1])), "OW": (float(ow_c[0]), float(ow_c[1]))}
    slices_of = {lvl: list(range(int(float(rec["start_" + lvl.lower()])), int(float(rec["start_" + lvl.lower()])) + S.W)) for lvl in levels}
    num = dict(pid=pid, side=side, arms=list(arm_list), mid=mid, oc_center_mm=list(centers["OC"]), ow_center_mm=list(centers["OW"]),
               hash_check="run" if expected is not None else "not run", main_hash={}, levels={}, cells={}, failures=[], visibility_main={})

    main = {}
    for lvl in levels:
        for kind, mk in (("I0", None), ("OC", m_oc), ("OW", m_ow)):
            im = ST.render_montage(case, slices_of[lvl], mk)
            sha = _sha(_png_bytes(im))
            fn = f"{pid}_{lvl}_{kind}.png"
            exp = None if expected is None else expected.get(fn)
            num["main_hash"][fn] = dict(sha256=sha, expected=exp, match=None if expected is None else sha == exp)
            if expected is not None and sha != exp:
                raise HashMismatch(f"{fn}: the re-rendered main image is not byte-identical to the main image index (sha256 {sha[:16]}..., index {str(exp)[:16]}...)")
            main[(lvl, kind)] = np.asarray(im)

    written, records = [], []
    try:
        for lvl in levels:
            sl = slices_of[lvl]
            les = np.stack([R._tile(lesion.astype(np.float32), k, ii, jj) > 0.5 for k in sl])
            brain_t = np.stack([R._tile(case["brain"].astype(np.float32), k, ii, jj) > 0.5 for k in sl])
            counts = les.reshape(len(sl), -1).sum(1)
            L = dict(slices=sl, lesion_px_by_tile=[int(c) for c in counts], lesion_vox_by_slice=[int(lesion[:, :, k].sum()) for k in sl],
                     n_lesion_tiles=int((counts > 0).sum()), displayed_lesion_px=int(counts.sum()))
            cells_here = [c for _, c in plan[lvl]]
            i0 = main[(lvl, "I0")]
            for kind in ("OC", "OW"):
                num["visibility_main"][f"{lvl}|{kind}"] = visibility_record(i0, main[(lvl, kind)], targets)
            chosen = far = None
            if any(c.startswith("S_") for c in cells_here):
                chosen = largest_lesion_slice(les, sl) if counts.any() else None
                L["chosen"] = None if chosen is None else dict(slice=chosen, tile_index=sl.index(chosen), row=sl.index(chosen) // R.COLS,
                                                                col=sl.index(chosen) % R.COLS, lesion_px=int(counts[sl.index(chosen)]))
                if "S_OW_far" in cells_here:
                    on_brain = blob_brain_shares(h["OW"], brain_t)
                    L["on_brain_ow_by_tile"] = on_brain
                    far, fallback = farthest_lesion_free_slice(les, sl, on_brain) if counts.any() else (None, False)
                    bearing = [k for k, c in zip(sl, counts) if c > 0]
                    L["far"] = None if far is None else dict(slice=far, tile_index=sl.index(far), row=sl.index(far) // R.COLS, col=sl.index(far) % R.COLS,
                                                             min_slice_distance=min(abs(far - b) for b in bearing), on_brain_share=on_brain[sl.index(far)],
                                                             far_fallback=int(fallback), lesion_vox_on_slice=int(lesion[:, :, far].sum()))
            num["levels"][lvl] = L
            for a, cell in plan[lvl]:
                kind = "OC" if cell in CORRECT_CELLS else "OW"
                C = dict(pid=pid, level=lvl, cell=cell, arm=a, kind=kind, intended_side=side if kind == "OC" else wrong, built=False, reason="")
                num["cells"][f"{lvl}|{cell}"] = C
                ring = None
                if cell.startswith("S_"):
                    k = far if cell == "S_OW_far" else chosen
                    if k is None:
                        C["reason"] = "no_lesion_free_displayed_slice" if cell == "S_OW_far" else "no_lesion_pixel_on_displayed_tiles"
                        num["failures"].append(dict(pid=pid, level=lvl, cell=cell, reason=C["reason"]))
                        continue
                    spec = {k: m_oc if kind == "OC" else m_ow}
                    marked = [sl.index(k)]
                else:
                    ring = Ring(centers[kind])
                    spec = {k: ring for k in sl}
                    marked = list(range(len(sl)))
                fn = f"{pid}_{lvl}_{cell}.png"
                path = os.path.join(outdir, fn)
                os.makedirs(outdir, exist_ok=True)
                _save_png(render_montage_slices(case, sl, spec), path)
                written.append(path)
                img, sha = _read_png(path)
                numbers, failures = _check_cell(cell, img, i0, main[(lvl, kind)], les, brain_t, sl, marked, ring, h[kind], centers[kind], C["intended_side"],
                                                mid, grid_mm, targets)
                C.update(numbers)
                C.update(file=fn, sha256=sha)
                if failures:
                    C["reason"] = ";".join(failures)
                    num["failures"].append(dict(pid=pid, level=lvl, cell=cell, reason=C["reason"]))
                    continue
                C["built"] = True
                records.append(dict(pid=pid, level=lvl, cell=cell, arm=a, file=fn, sha256=sha))
        shares = {c: num["cells"][f"PARTIAL|{c}"].get("midline", {}).get("ring_share") for c in ("R_OC", "R_OW") if f"PARTIAL|{c}" in num["cells"]}
        num["midline_ring_share"] = shares
        num["midline_ring_share_min"] = min(shares.values()) if len(shares) == 2 and None not in shares.values() else None
        if num["failures"]:
            raise CheckError(f"{pid}: " + "; ".join(f"{f['level']} {f['cell']}: {f['reason']}" for f in num["failures"]), num, list(num["failures"]))
    except BaseException:
        for p in written:
            remove_file(p)
        raise
    return records, num
