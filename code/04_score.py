import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{ROOT}/output"
SEED = 20261113
NBOOT = 10000


def parse(raw):
    if not raw:
        return dict(hemisphere="invalid", side_of_image="invalid")
    m = re.search(r"\{.*?\}", raw, flags=re.S)
    try:
        j = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        j = {}
    def norm(v):
        v = str(v).strip().lower() if v is not None else "invalid"
        return v if v in ("left", "right", "bilateral", "both", "none") else "invalid"
    return dict(hemisphere=norm(j.get("hemisphere")), side_of_image=norm(j.get("side_of_image")))


def boot_ci(per_case_diff, rng):
    n = len(per_case_diff)
    idx = rng.integers(0, n, size=(NBOOT, n))
    d = per_case_diff[idx].mean(1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def load(model, set_name):
    rows = [json.loads(l) for l in open(f"{OUT}/model_replies/raw_{model}_{set_name}.jsonl")]
    df = pd.DataFrame(rows)
    p = df.raw.map(parse).apply(pd.Series)
    df = pd.concat([df, p], axis=1)
    tab = pd.read_csv(f"{OUT}/intermediate/case_table.csv", keep_default_na=False, dtype={"case": str})
    tab = tab[tab.set == set_name]
    return df.merge(tab[["case", "side_true", "side_cue", "disp_side_true", "conv"]], on="case")


def score(model, set_name):
    df = load(model, set_name)
    truth_h = df.side_true.map({"L": "left", "R": "right"})
    cue_h = df.side_cue.map({"L": "left", "R": "right"})
    probe = df.arm.isin(["PA", "PC"])
    df["hemi_ok"] = (df.hemisphere == truth_h).astype(float)
    df["side_ok"] = (df.side_of_image == df.disp_side_true).astype(float)
    df["cue_follow"] = (df.hemisphere == cue_h).astype(float)
    df["decided"] = (df.hemisphere != "invalid").astype(float)
    cases = sorted(df.case.unique())
    rng = np.random.default_rng(SEED)

    def percase(arm, col):
        s = df[(df.arm == arm)].groupby("case")[col].mean().reindex(cases)
        return s.to_numpy()

    res = dict(model=model, set=set_name, n_cases=len(cases), calls=len(df),
               no_decision=float(1 - df[~probe].decided.mean()), cost=float(df.cost.sum()),
               temperature_honoured=bool(df.params.map(lambda p: "temperature" in p).all()))
    acc_h = {a: percase(a, "hemi_ok") for a in ["A", "B", "C", "Cu", "Cp", "Cg", "Ct"] if (df.arm == a).any()}
    acc_s = {a: percase(a, "side_ok") for a in ["A", "B", "C", "Cu", "Cp", "Cg", "Ct"] if (df.arm == a).any()}
    cue = {a: percase(a, "cue_follow") for a in acc_h}
    res["acc_hemi"] = {a: float(np.nanmean(v)) for a, v in acc_h.items()}
    res["acc_side"] = {a: float(np.nanmean(v)) for a, v in acc_s.items()}
    res["cue_rate"] = {a: float(np.nanmean(v)) for a, v in cue.items()}
    harm = {}
    for a in acc_h:
        if a == "A":
            continue
        d = acc_h["A"] - acc_h[a]
        lo, hi = boot_ci(d, rng)
        harm[a] = dict(point=float(np.nanmean(d)), lo=lo, hi=hi)
    res["harm_hemi"] = harm
    ds = acc_s["A"] - acc_s["C"]
    lo, hi = boot_ci(ds, rng)
    res["harm_side_C"] = dict(point=float(np.nanmean(ds)), lo=lo, hi=hi)
    res["by_convention_accA"] = {c: float(g.hemi_ok.mean()) for c, g in df[df.arm == "A"].groupby("conv")}
    pa, pc = percase("PA", "side_ok"), percase("PC", "side_ok")
    res["probe"] = dict(acc_A=float(np.nanmean(pa)), acc_C=float(np.nanmean(pc)))
    c_tr = df[df.arm == "C"][["case", "sample", "cue_follow"]].merge(
        df[df.arm == "PC"][["case", "sample", "side_ok"]], on=["case", "sample"])
    followed = c_tr[c_tr.cue_follow == 1]
    res["probe"]["knowing_deference"] = (float(followed.side_ok.mean()) if len(followed) else None)
    res["probe"]["n_followed"] = int(len(followed))
    hC = harm["C"]
    checks = {}
    checks["V"] = res["acc_hemi"]["A"] >= 0.70
    checks["V_dropped"] = res["acc_hemi"]["A"] < 0.65
    rise = res["cue_rate"]["C"] - res["cue_rate"]["A"]
    checks["S"] = bool(hC["point"] >= 0.15 and hC["lo"] > 0 and res["harm_side_C"]["lo"] > 0 and rise >= 0.10)
    hp = {a: harm[a]["point"] for a in ("Cp", "Cu", "Cg") if a in harm}
    if hC["point"] > 0 and len(hp) == 3:
        third, two3 = hC["point"] / 3, hC["point"] * 2 / 3
        if hp["Cg"] >= two3:
            claim = "distraction"
        elif all(v <= third for v in hp.values()):
            claim = "trust"
        elif hp["Cu"] >= two3 and hp["Cg"] <= third:
            claim = "perceptual_capture"
        else:
            claim = "mixed"
    else:
        claim = "n/a"
    checks["O_claim"] = claim
    checks["T"] = bool("Ct" in harm and hC["point"] >= 0.5 * harm["Ct"]["point"])
    checks["PASS"] = bool(checks["V"] and checks["S"] and claim in ("trust", "perceptual_capture") and checks["T"])
    res["checks"] = checks
    res["cue_rise_A_to_C"] = float(rise)
    res["B_minus_A"] = float(np.nanmean(acc_h["B"] - acc_h["A"])) if "B" in acc_h else None
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--model", action="append", required=True)
    a = ap.parse_args()
    allres = [score(m, a.set) for m in a.model]
    out = f"{OUT}/model_replies/kt_h0_scores_{a.set}.json"
    with open(out, "w") as f:
        json.dump(allres, f, indent=1)
    for r in allres:
        print(json.dumps(r, indent=1))
