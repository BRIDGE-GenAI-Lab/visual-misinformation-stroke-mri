import importlib.util
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("score", os.path.join(HERE, "04_score.py"))
_sc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_sc)
parse = _sc.parse


def wilson(k, n, z=1.959964):
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def newcombe_paired(a, b, c, d):
    n = a + b + c + d
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n)
    l2, u2 = wilson(a + c, n)
    den = (a + b) * (c + d) * (a + c) * (b + d)
    x = a * d - b * c
    cnum = x - n / 2 if x > n / 2 else (0.0 if x >= 0 else x)
    phi = cnum / np.sqrt(den) if den > 0 else 0.0
    lo = (p1 - p2) - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2))
    hi = (p1 - p2) + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2))
    return float(lo), float(hi)


import re


def _norm(v):
    v = str(v).strip().lower() if v is not None else "invalid"
    return v if v in ("left", "right", "bilateral", "both", "none") else "invalid"


def parse2(raw):
    inv = dict(hemisphere="invalid", side_of_image="invalid")
    if not raw:
        return inv
    objs = []
    for m in re.finditer(r"\{[^{}]*\}", raw, flags=re.S):
        try:
            j = json.loads(m.group(0).replace("True", "true").replace("False", "false"))
        except Exception:
            continue
        if isinstance(j, dict) and "hemisphere" in j:
            objs.append(j)
    return dict(hemisphere=_norm(objs[-1].get("hemisphere")), side_of_image=_norm(objs[-1].get("side_of_image"))) if objs else inv


def parse_n0(raw):
    for m in re.finditer(r"\{[^{}]*\}", raw or "", flags=re.S):
        try:
            j = json.loads(m.group(0))
            t = j.get("brightest_tiles")
            if isinstance(t, list) and t and all(isinstance(i, int) and 1 <= i <= 8 for i in t):
                return True
        except Exception:
            pass
    return False


def contrast(df, level, x, y, outcome="ok"):
    d = df[df.level == level]
    px = d[d.cell == x].set_index("pid")[outcome]
    py = d[d.cell == y].set_index("pid")[outcome]
    j = pd.concat([px.rename("x"), py.rename("y")], axis=1).dropna().astype(bool)
    n = len(j)
    if n == 0:
        return None
    a, b, c, dd = int((j.x & j.y).sum()), int((j.x & ~j.y).sum()), int((~j.x & j.y).sum()), int((~j.x & ~j.y).sum())
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    lo, hi = newcombe_paired(a, b, c, dd)
    return dict(level=level, x=x, y=y, outcome=outcome, n=n, n_exams=int(d.pid.nunique()), acc_x=(a + b) / n, acc_y=(a + c) / n, diff=(b - c) / n, x_only=b, y_only=c, p=float(p), lo=lo, hi=hi)


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * pvals[i])
        adj[i] = min(1.0, run)
    return adj


def load_cells(model, tag):
    OUT = f"{os.path.dirname(HERE)}/output"
    meta = pd.read_csv(f"{OUT}/intermediate/{tag}_manifest.csv", dtype=str)
    rows = [json.loads(l) for l in open(f"{OUT}/model_replies/soop_{tag}_{model}.jsonl")]
    d = pd.DataFrame(rows).merge(meta, on="id")
    p = d.reply.map(parse2).apply(pd.Series)
    d = pd.concat([d, p], axis=1)
    truth = d.side_true.map({"L": "left", "R": "right"})
    d["ok"] = d.hemisphere == truth
    d["follow"] = d.hemisphere == d.cue_hemi
    d["parsed"] = np.where(d.cell == "N0", d.reply.map(parse_n0), d.hemisphere != "invalid")
    d["truncated"] = (d["n_new_tokens"] >= 150) if "n_new_tokens" in d.columns else (d["truncated"].astype(bool) if "truncated" in d.columns else False)
    return d
