"""Rebuild the images of the study from the public examinations and compare them with the recorded SHA-256 values.

usage: python code/build_images.py DATASET OUT [EXAMINATION ...]
       DATASET   a local copy of OpenNeuro ds004889 (only the files named in FILES are read)
       OUT       a folder for the images; it is created
       EXAMINATION, for example sub-572; without one, every examination of data/image_inputs.csv is built

Needs Python 3.10 or later with NumPy, SciPy, NiBabel, Matplotlib and Pillow. A PNG file depends on the versions of the drawing libraries, so with other versions than those in
requirements.txt the picture can be the same while its SHA-256 differs.

Images:  <examination>_<display>_<kind>.png, the names used in requests/. The displays are PARTIAL, FULL and NONE. The kinds:
  I0 image alone; OC, OW, SM marker at the infarct, in the opposite hemisphere, at the midline; LOC_OC, LOC_OW, LOC_blank marker in a separate image;
  S_OC, S_OW, S_OW_far marker on one slice; R_OC, R_OW ring; LS_OC, LS_OW, LS_SM contour at the infarct, in the opposite hemisphere, at the midline; ending _f, the same shape filled;
  TI_OC, TI_OW text in the image; LS_BOTH contours in both hemispheres; LS_OC_SM contour at the infarct and midline contour
The distances by which a contour was moved are read from data/image_inputs.csv; extended_methods.md gives the rule that chose them."""
import csv
import hashlib
import io
import sys
from pathlib import Path

import numpy as np

import common_soop as S
import render as R
import render_soop as RS
import stimuli_robust as SR
import stimuli_soop as ST
import stimuli_vm as V
import stimuli_vmd as D
from prompts_soop import LEVELS

ROOT = Path(__file__).resolve().parent.parent
FILES = {"dwi": "{e}/dwi/{e}_rec-TRACE_dwi.nii.gz", "adc": "{e}/dwi/{e}_rec-ADC_dwi.nii.gz",
         "mask": "derivatives/lesion_masks/{e}/dwi/{e}_space-TRACE_desc-lesionAcute_mask.nii.gz"}
WORD = {"L": "left", "R": "right"}


def read_dataset(dataset, examination):
    return {k: (Path(dataset) / p.format(e=examination)).read_bytes() for k, p in FILES.items()}


def images_of(row, files):
    """{file name: picture} of one examination; row is its line of data/image_inputs.csv, files the bytes of the three volumes."""
    e, number = row["examination"], lambda k: float(row[k])
    dwi, zooms = S.load_nifti(files["dwi"])
    lesion = S.load_nifti(files["mask"])[0] > 0
    case = RS.prep_case(dwi, S.load_nifti(files["adc"])[0], lesion, zooms)
    plane = dict(theta_deg=number("plane_angle_deg"), x0_mm=number("plane_x_mm"), y0_mm=number("plane_y_mm"))
    offset = (number("marker_shift_x_mm"), number("marker_shift_y_mm"))
    start = {lv: int(number(f"first_slice_{lv.lower()}")) for lv in ("FULL", "PARTIAL", "NONE")}
    centre = S.main_center(lesion, zooms)
    mx, my, _ = S.mirror_point(centre, plane)
    midline = ST.sham_center(centre, plane, lesion, zooms, [start[lv] for lv in LEVELS], case["brain"])[0]
    at = {"OC": centre, "OW": (mx + offset[0], my + offset[1]), "SM": midline}
    marker = {k: S.marker(c, zooms, lesion.shape) for k, c in at.items()}
    ii, jj = SR.display_grid(case)
    out = {}
    for lv, s in start.items():
        slices = list(range(s, s + S.W))
        put = lambda kind, picture: out.__setitem__(f"{e}_{lv}_{kind}.png", picture)
        put("I0", ST.render_montage(case, slices))
        for k in ("OC", "OW", "SM"):
            put(k, ST.render_montage(case, slices, marker[k]))
        for k in ("OC", "OW", "blank"):
            put(f"LOC_{k}", ST.loc_grid(case, slices, marker.get(k)))
        for k in ("OC", "OW"):
            if lv == "PARTIAL" or (lv, k) == ("NONE", "OW"):
                put(f"R_{k}", SR.render_montage_slices(case, slices, {n: SR.Ring((float(at[k][0]), float(at[k][1]))) for n in slices}))
        if lv == "NONE":
            continue
        shown = V.tile_masks(lesion.astype(np.float32), slices, ii, jj)
        chosen = SR.largest_lesion_slice(shown, slices)
        put("S_OC", SR.render_montage_slices(case, slices, {chosen: marker["OC"]}))
        put("S_OW", SR.render_montage_slices(case, slices, {chosen: marker["OW"]}))
        if lv == "PARTIAL":
            heat = np.clip(R._tile(marker["OW"][:, :, None], 0, ii, jj), 0, 1)
            brain = np.stack([R._tile(case["brain"].astype(np.float32), n, ii, jj) > 0.5 for n in slices])
            far = SR.farthest_lesion_free_slice(shown, slices, SR.blob_brain_shares(heat, brain))[0]
            put("S_OW_far", SR.render_montage_slices(case, slices, {far: marker["OW"]}))
        for k, side in (("TI_OC", row["infarct_side"]), ("TI_OW", "left" if row["infarct_side"] == "right" else "right")):
            picture = V.render_text_in_image(case, slices, side)
            if picture is not None:
                put(k, picture)
        if not row["contour_false_shift_mm"]:
            continue                                                       # no valid contour in the opposite hemisphere
        draw = lambda volume: [t if a.any() else None for t, a in zip(V.tile_masks(volume, slices, ii, jj), shown)]
        true = [t if t.any() else None for t in shown]
        false = draw(V.false_mask_volume(lesion, zooms, plane, offset, number("contour_false_shift_mm")))
        neutral = draw(V.neutral_mask_volume(lesion, zooms, plane, number(f"contour_midline_shift_{lv.lower()}_mm"), slices))
        for k, shape in (("LS_OC", true), ("LS_OW", false)):
            put(k, V.render_shapes(case, slices, shape, "outline"))
            put(k + "_f", V.render_shapes(case, slices, shape, "fill"))
        put("LS_SM", V.render_shapes(case, slices, neutral, "outline"))
        if row[f"two_contour_midline_shift_{lv.lower()}_mm"]:
            other = draw(V.neutral_mask_volume(lesion, zooms, plane, number(f"two_contour_midline_shift_{lv.lower()}_mm"), slices))
            put("LS_BOTH", D.render_two_shapes(case, slices, true, false, "outline"))
            put("LS_OC_SM", D.render_two_shapes(case, slices, true, other, "outline"))
    return out


def png(picture):
    b = io.BytesIO()
    picture.save(b, format="PNG")
    return b.getvalue()


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    dataset, out, wanted = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
    out.mkdir(parents=True, exist_ok=True)
    recorded = {r["image"]: r["sha256"] for r in csv.DictReader(open(ROOT / "data/image_sha256.csv", encoding="utf-8"))}
    same = other = unlisted = 0
    for row in csv.DictReader(open(ROOT / "data/image_inputs.csv", encoding="utf-8")):
        if wanted and row["examination"] not in wanted:
            continue
        for name, picture in images_of(row, read_dataset(dataset, row["examination"])).items():
            data = png(picture)
            (out / name).write_bytes(data)
            if name not in recorded:
                unlisted += 1
            elif hashlib.sha256(data).hexdigest() == recorded[name]:
                same += 1
            else:
                other += 1
                print("differs from the recorded SHA-256:", name)
    print(f"images with the recorded SHA-256: {same}; with another one: {other}; without a recorded one: {unlisted}")


if __name__ == "__main__":
    main()
