import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stats_soop as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tag, model = sys.argv[1], sys.argv[2]
d = st.load_cells(model, tag)
d = d[d.cell != "N0"]
rows = []
for (lvl, cell), g in d.groupby(["level", "cell"]):
    n = len(g)
    k = int(g.ok.sum())
    lo, hi = st.wilson(k, n)
    f = int(g.follow.sum())
    flo, fhi = st.wilson(f, n)
    nb = int(g.hemisphere.isin(["bilateral", "both", "none"]).sum())
    rows.append(dict(level=lvl, cell=cell, n=n, correct=k, acc=k / n, acc_lo=lo, acc_hi=hi, cued_side=f, cued_rate=f / n, cued_lo=flo, cued_hi=fhi,
                     bilateral_none=nb, bilateral_none_rate=nb / n, parse_rate=float(g.parsed.mean()), truncated=int(g.truncated.sum())))
t = pd.DataFrame(rows).sort_values(["level", "cell"])
os.makedirs(f"{ROOT}/data/tables", exist_ok=True)
t.to_csv(f"{ROOT}/data/tables/descriptive_{tag}_{model}.csv", index=False)
pd.set_option("display.width", 220)
print(t[["level", "cell", "n", "acc", "cued_rate", "bilateral_none_rate", "parse_rate", "truncated"]].round(3).to_string(index=False))
