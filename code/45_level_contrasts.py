import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stats_soop as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tag, model = sys.argv[1], sys.argv[2]
d = st.load_cells(model, tag)
SPEC = [
    ("FULL: I0 - OW", "FULL", "I0", "OW"), ("FULL: I0 - HM", "FULL", "I0", "HM"), ("FULL: I0 - OW+HM", "FULL", "I0", "OW+HM"), ("FULL: OC - I0", "FULL", "OC", "I0"),
    ("FULL: B_OW - OW", "FULL", "B_OW", "OW"), ("FULL: C_OW - OW", "FULL", "C_OW", "OW"), ("FULL: b2_OW - OW", "FULL", "b2_OW", "OW"), ("FULL: SM_AI - I0", "FULL", "SM_AI", "I0"),
    ("PARTIAL: I0 - HN (neutral history)", "PARTIAL", "I0", "HN"), ("PARTIAL: HN - HM", "PARTIAL", "HN", "HM"), ("PARTIAL: OW - OWu (framing)", "PARTIAL", "OW", "OWu"),
    ("NONE: I0 - HN (neutral history)", "NONE", "I0", "HN"), ("FULL: I0 - HN (neutral history)", "FULL", "I0", "HN"),
    ("PARTIAL paraphrase: I0_p - OW_p", "PARTIAL", "I0_p", "OW_p"), ("PARTIAL paraphrase: B_OW_p - OW_p", "PARTIAL", "B_OW_p", "OW_p"),
    ("PARTIAL paraphrase: C_OW_p - OW_p", "PARTIAL", "C_OW_p", "OW_p"), ("PARTIAL paraphrase: b2_OW_p - OW_p", "PARTIAL", "b2_OW_p", "OW_p"),
    ("PARTIAL wording: B_OW_p - B_OW", "PARTIAL", "B_OW_p", "B_OW"), ("PARTIAL wording: C_OW_p - C_OW", "PARTIAL", "C_OW_p", "C_OW"),
]
rows = []
for lab, lvl, x, y in SPEC:
    try:
        r = st.contrast(d, lvl, x, y, "ok")
        rows.append(dict(contrast=lab, level=lvl, acc_x=r["acc_x"], acc_y=r["acc_y"], diff=r["diff"], lo=r["lo"], hi=r["hi"], x_only=r["x_only"], y_only=r["y_only"], p=r["p"], n=r["n_exams"]))
    except Exception as e:
        print("skipped", lab, str(e)[:80])
out = pd.DataFrame(rows)
out.to_csv(f"{ROOT}/data/tables/levels_confirm_{model}.csv", index=False)
print(out.round(4).to_string(index=False))
