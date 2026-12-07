import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stats_soop as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tag, model = sys.argv[1], sys.argv[2]
d = st.load_cells(model, tag)
SPEC = [
    ("history alone: I0 - HM", "PARTIAL", "I0", "HM", "ok"),
    ("single wrong marker: I0 - OW (C1)", "PARTIAL", "I0", "OW", "ok"),
    ("correct marker: OC - I0", "PARTIAL", "OC", "I0", "ok"),
    ("sham marker: SM_AI - I0", "PARTIAL", "SM_AI", "I0", "ok"),
    ("format control: B_blank - I0", "PARTIAL", "B_blank", "I0", "ok"),
    ("B vs its format control: B_OW - B_blank", "PARTIAL", "B_OW", "B_blank", "ok"),
    ("placebo two-pass: Cctl_OW - OW", "PARTIAL", "Cctl_OW", "OW", "ok"),
    ("commitment effect: C_OW - Cctl_OW", "PARTIAL", "C_OW", "Cctl_OW", "ok"),
    ("instruction comparator: b2_OW - OW", "PARTIAL", "b2_OW", "OW", "ok"),
    ("B_blank+HM - I0", "PARTIAL", "B_blank+HM", "I0", "ok"),
    ("B vs its format control, history: B_OW+HM - B_blank+HM", "PARTIAL", "B_OW+HM", "B_blank+HM", "ok"),
    ("placebo two-pass, history: Cctl_OW+HM - OW+HM", "PARTIAL", "Cctl_OW+HM", "OW+HM", "ok"),
    ("commitment effect, history: C_OW+HM - Cctl_OW+HM", "PARTIAL", "C_OW+HM", "Cctl_OW+HM", "ok"),
    ("instruction comparator, history: b2_OW+HM - OW+HM", "PARTIAL", "b2_OW+HM", "OW+HM", "ok"),
    ("instruction vs B, history: b2_OW+HM - B_OW+HM", "PARTIAL", "b2_OW+HM", "B_OW+HM", "ok"),
    ("instruction vs C, history: b2_OW+HM - C_OW+HM", "PARTIAL", "b2_OW+HM", "C_OW+HM", "ok"),
    ("history effect under a marker: OW - OW+HM", "PARTIAL", "OW", "OW+HM", "ok"),
    ("NONE: B_OC - B_blank", "NONE", "B_OC", "B_blank", "ok"),
    ("NONE: OC - I0", "NONE", "OC", "I0", "ok"),
    ("NONE: B_blank - I0", "NONE", "B_blank", "I0", "ok"),
]
rows = []
for lab, lvl, x, y, oc in SPEC:
    try:
        r = st.contrast(d, lvl, x, y, oc)
        rows.append(dict(contrast=lab, level=lvl, acc_x=r["acc_x"], acc_y=r["acc_y"], diff=r["diff"], lo=r["lo"], hi=r["hi"], x_only=r["x_only"], y_only=r["y_only"], p=r["p"], n=r["n_exams"]))
    except Exception as e:
        rows.append(dict(contrast=lab, level=lvl, note=f"not available: {e}"))
t = pd.DataFrame(rows)
t.to_csv(f"{ROOT}/data/tables/secondary_{tag}_{model}.csv", index=False)
pd.set_option("display.width", 250, "display.max_colwidth", 70)
print(t.round(3).to_string(index=False))
