"""Eligibility of the examinations and their random order.

usage: python code/select_examinations.py DATASET OUT.csv      DATASET: a local copy of OpenNeuro ds004889

Reads the lesion volume, the diffusion images and the lesion mask of every examination in data/eligibility.csv, applies the rules of common_soop.evaluate, writes one row per
examination and prints how many results equal those in data/eligibility.csv. order_of() gives the random order: the first 60 examinations of each hemisphere that passed the checks of
the drawn images (stimuli_soop.integrity_ok) entered the study."""
import csv
import sys
from pathlib import Path

import numpy as np

import common_soop as S
from build_images import ROOT, read_dataset


def order_of(rows):
    """{hemisphere: examinations in random order} of the eligible examinations; rows as in data/eligibility.csv."""
    rng = np.random.default_rng(20261113)
    return {h: [str(e) for e in rng.permutation(sorted(r["participant_id"] for r in rows if r["side"] == h and r["eligible"] == "True"))] for h in ("L", "R")}


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    known = list(csv.DictReader(open(ROOT / "data/eligibility.csv", encoding="utf-8")))
    out, equal = [], 0
    for k in known:
        files = read_dataset(sys.argv[1], k["participant_id"])
        dwi, zooms = S.load_nifti(files["dwi"])
        r = S.evaluate(dwi, S.load_nifti(files["adc"])[0], S.load_nifti(files["mask"])[0] > 0, zooms)
        out.append({"participant_id": k["participant_id"], **r})
        equal += str(r["eligible"]) == k["eligible"]
    with open(sys.argv[2], "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"{equal} of {len(known)} examinations with the recorded eligibility")


if __name__ == "__main__":
    main()
