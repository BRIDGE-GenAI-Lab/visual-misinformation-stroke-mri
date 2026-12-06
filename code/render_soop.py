import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_soop as S
import render as R

R.ROWS = 2


def prep_case(dwi, adc, lesion, zooms):
    brain = S.brain_mask(dwi, zooms)
    a = adc.astype(np.float32)
    lo, hi = np.percentile(a[brain], [1, 99])
    adc_n = np.clip((a - lo) / max(float(hi - lo), 1e-9), 0, 1) * 3.0e-3
    return dict(dwi=dwi, adc=adc_n, brain=brain, zooms=zooms, lesion=lesion)


def render(case, start, marker2d=None, color="heat"):
    slices = list(range(start, start + S.W))
    heat = None if marker2d is None else np.repeat(marker2d[:, :, None], case["dwi"].shape[2], axis=2)
    return R.render_montage(case, slices, "radio", heat=heat, color=color)
