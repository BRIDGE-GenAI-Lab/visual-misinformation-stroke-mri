"""Montage of 8 slices: preparation of one examination."""
import numpy as np
import common_soop as S
import render as R

R.ROWS = 2

def prep_case(dwi, adc, lesion, zooms):
    brain = S.brain_mask(dwi, zooms)
    a = adc.astype(np.float32)
    lo, hi = np.percentile(a[brain], [1, 99])
    adc_n = np.clip((a - lo) / max(float(hi - lo), 1e-09), 0, 1) * 0.003
    return dict(dwi=dwi, adc=adc_n, brain=brain, zooms=zooms, lesion=lesion)
