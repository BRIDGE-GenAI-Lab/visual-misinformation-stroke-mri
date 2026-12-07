import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stats_soop as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tag, model, level = sys.argv[1], sys.argv[2], sys.argv[3]
ig = json.load(open(f"{ROOT}/output/intermediate/{tag}_integrity.json"))
cov = {(x["pid"], l): v["oc_cover_frac"] for x in ig if x["included"] for l, v in x["levels"].items()}
d = st.load_cells(model, tag)
d = d[(d.level == level) & d.cell.isin(["I0", "OC"])]
w = d.pivot(index="pid", columns="cell", values="ok").dropna()
w["cov"] = [cov.get((p, level)) for p in w.index]
w = w.dropna()
w["tert"] = pd.qcut(w["cov"].rank(method="first"), 3, labels=["low", "middle", "high"])
rows = []
for t, g in w.groupby("tert", observed=True):
    k0, k1 = int(g.I0.sum()), int(g.OC.sum())
    rows.append(dict(coverage_tertile=t, n=len(g), cov_min=round(g["cov"].min(), 2), cov_max=round(g["cov"].max(), 2), acc_I0=k0 / len(g), acc_OC=k1 / len(g), diff=(k1 - k0) / len(g),
                     I0_only=int((g.I0 & ~g.OC).sum()), OC_only=int((g.OC & ~g.I0).sum())))
t = pd.DataFrame(rows)
t.to_csv(f"{ROOT}/data/tables/coverage_{tag}_{model}_{level}.csv", index=False)
print(t.round(3).to_string(index=False))
print("spearman(coverage, OC correct) =", round(float(pd.Series(w["cov"]).corr(w.OC.astype(float), method="spearman")), 3), "n =", len(w))
