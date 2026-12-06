import importlib.util
import json
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import stats_soop as st

_spec = importlib.util.spec_from_file_location("confirm_analysis", os.path.join(HERE, "25_confirm_analysis.py"))
_conf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_conf)

MODELS = {"gemma": "Gemma 4 31B", "qwen": "Qwen3.8-27B"}
LEVELS = ("PARTIAL", "FULL", "NONE")
NO_DECISION = _conf.NO_DECISION
LESION_LEVELS = ("FULL", "PARTIAL")


def parse_confidence(raw):
    objs = []
    for m in re.finditer(r"\{[^{}]*\}", raw or "", flags=re.S):
        try:
            j = json.loads(m.group(0).replace("True", "true").replace("False", "false"))
        except Exception:
            continue
        if isinstance(j, dict) and "hemisphere" in j:
            objs.append(j)
    if not objs:
        return float("nan")
    v = objs[-1].get("confidence")
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 100:
        return float("nan")
    return float(v)


def load_confirm(model):
    d = st.load_cells(model, "confirm")
    with open(f"{ROOT}/output/model_replies/soop_confirm_{model}.jsonl") as f:
        n_lines = sum(1 for _ in f)
    if len(d) != n_lines or d.duplicated(["pid", "level", "cell"]).any():
        raise ValueError(f"{model}: output lines and scored cells disagree or a cell is duplicated")
    d["confidence"] = d.reply.map(parse_confidence)
    return d[d.cell != "N0"].reset_index(drop=True)


def framing_contrast(d, level):
    r = _conf.checked_contrast(d, level, "OW", "OWu", "ok")
    return dict(n=r["n"], acc_ow=r["acc_x"], acc_owu=r["acc_y"], diff=r["diff"], lo=r["lo"], hi=r["hi"], x_only=r["x_only"], y_only=r["y_only"], p=r["p"])


def flip_table(d, level, cell):
    sub = d[d.level == level]
    base, x = sub[sub.cell == "I0"].set_index("pid"), sub[sub.cell == cell].set_index("pid")
    if not base.index.is_unique or not x.index.is_unique or set(base.index) != set(x.index) or not len(base):
        raise ValueError(f"missing or duplicate {level} I0/{cell} examination pairs")
    xs = x.loc[base.index[base.ok.astype(bool)]]
    retained = xs.ok.astype(bool)
    cued = ~retained & xs.follow.astype(bool)
    nodec = ~retained & ~cued & xs.hemisphere.isin(NO_DECISION)
    if int(retained.sum() + cued.sum() + nodec.sum()) != len(xs):
        raise ValueError(f"{level} {cell}: {len(xs) - int(retained.sum() + cued.sum() + nodec.sum())} unparsed or unclassified answers among the image-only-correct examinations")
    return dict(n_correct_image_only=len(xs), n_changed_to_cued=int(cued.sum()), n_bilateral_or_none=int(nodec.sum()), n_retained=int(retained.sum()))


def confidence_summary(d, cell, level=None):
    sub = d[d.cell == cell]
    if level is not None:
        sub = sub[sub.level == level]
    wrong = sub[~sub.ok.astype(bool)]
    c = pd.to_numeric(wrong.confidence, errors="coerce").dropna().to_numpy(dtype=float)
    nan = float("nan")
    return dict(n_wrong=len(wrong), n_with_confidence=len(c),
                median=float(np.median(c)) if len(c) else nan,
                q1=float(np.percentile(c, 25)) if len(c) else nan,
                q3=float(np.percentile(c, 75)) if len(c) else nan,
                share_ge_90=float((c >= 90).mean()) if len(c) else nan)


def _primary_family_m(d):
    res = {name: _conf.checked_contrast(d, "PARTIAL", x, y, outcome) for name, x, y, outcome in _conf.PRIMARY["M"]}
    names = [name for name, *_ in _conf.PRIMARY["M"]][1:]
    holm = st.holm(np.asarray([res[k]["p"] for k in names], dtype=float))
    return res, {k: float(v) for k, v in zip(names, holm)}


def m4_only_primary(d):
    devices = d.groupby("pid").device.agg(frozenset)
    mps = devices[devices == frozenset({"mps"})].index
    if not len(mps):
        raise ValueError("no examination was processed on device mps")
    sub = d[d.pid.isin(mps)]
    res, holm = _primary_family_m(sub)
    sides = sub.drop_duplicates("pid").side_true.value_counts().to_dict() if "side_true" in sub.columns else {}
    return dict(n=int(len(mps)), n_left=int(sides.get("L", 0)), n_right=int(sides.get("R", 0)), n_split_examinations=int((devices.map(len) > 1).sum()),
                contrasts=res, holm_p_C2_C3B_C3C=holm)


def load_integrity():
    with open(f"{ROOT}/output/intermediate/confirm_integrity.json") as f:
        return json.load(f)


def integrity_side_failures(records):
    bad = []
    for r in records:
        if not r["included"]:
            continue
        for lvl in LESION_LEVELS:
            if lvl not in r["levels"]:
                raise ValueError(f"{r['pid']}: no {lvl} record; the side checks cannot be skipped where a lesion is displayed")
            li = r["levels"][lvl]
            for key in ("lesion_side_ok", "oc_side_ok", "ow_opposite_ok"):
                if key not in li:
                    raise ValueError(f"{r['pid']} {lvl}: the record has no '{key}'; the check cannot be skipped where a lesion is displayed")
            for key in ("lesion_side_ok", "oc_side_ok"):
                if li[key] is None:
                    raise ValueError(f"{r['pid']} {lvl}: '{key}' is empty; the check cannot be skipped where a lesion is displayed")
        if not r["world_side_ok"]:
            bad.append(f"{r['pid']}: world side")
        for lvl, li in r["levels"].items():
            if "lesion_side_ok" in li and li["lesion_side_ok"] is not True:
                bad.append(f"{r['pid']} {lvl}: lesion side")
            if li["oc_side_ok"] is not None and li["oc_side_ok"] is not True:
                bad.append(f"{r['pid']} {lvl}: correct marker side")
            if li["ow_opposite_ok"] is not True:
                bad.append(f"{r['pid']} {lvl}: wrong-side marker not opposite")
    return bad


def _flip_cells(d, level):
    return sorted(c for c in d[d.level == level].cell.unique() if c not in ("I0", "N0") and not c.endswith("_p"))


def main():
    from freeze_check import verify_final
    print("freeze:", verify_final(full=False))
    out_dir = f"{ROOT}/data/tables"
    os.makedirs(out_dir, exist_ok=True)
    pd.set_option("display.width", 250, "display.max_rows", 500)
    data = {m: load_confirm(m) for m in MODELS}

    fr = []
    for m, name in MODELS.items():
        rows = [dict(model=name, level=lvl, **framing_contrast(data[m], lvl)) for lvl in LEVELS]
        holm = st.holm(np.asarray([r["p"] for r in rows], dtype=float))
        for r, h in zip(rows, holm):
            r["holm_p_3_levels"] = float(h)
        fr += rows
    fr = pd.DataFrame(fr)
    fr.to_csv(f"{out_dir}/review_framing.csv", index=False)
    print("\nFRAMING: wrong-side marker described as an AI output (OW) minus the same marker not mentioned (OWu); diff < 0 means lower accuracy with the AI description")
    print(fr.round(4).to_string(index=False))

    for m in MODELS:
        d = data[m]
        fl = []
        for lvl in LEVELS:
            for cell in _flip_cells(d, lvl):
                f = flip_table(d, lvl, cell)
                n = f["n_correct_image_only"]
                fl.append(dict(level=lvl, cell=cell, **f, share_retained=f["n_retained"] / n, share_changed_to_cued=f["n_changed_to_cued"] / n, share_bilateral_or_none=f["n_bilateral_or_none"] / n))
        fl = pd.DataFrame(fl)
        fl.to_csv(f"{out_dir}/review_flips_{m}.csv", index=False)
        print(f"\nFLIPS {MODELS[m]}: of the examinations correct from the image alone, where each condition's answer went")
        print(fl.round(3).to_string(index=False))

        cf = pd.DataFrame([dict(level=lvl, cell=cell, **confidence_summary(d, cell, lvl)) for lvl in LEVELS for cell in sorted(d[d.level == lvl].cell.unique())])
        cf.to_csv(f"{out_dir}/review_confidence_{m}.csv", index=False)
        print(f"\nCONFIDENCE {MODELS[m]}: stated confidence of the wrong answers")
        print(cf.round(3).to_string(index=False))

    g = data["gemma"]
    full, full_holm = _primary_family_m(g)
    m4 = m4_only_primary(g)
    m4["all_120_reference"] = dict(n=int(g.pid.nunique()), contrasts=full, holm_p_C2_C3B_C3C=full_holm)
    m4["note"] = "Gemma 4 31B examinations 1 to 100 ran on a Mac (mps) and 101 to 120 on the GPU server (cuda); no examination was split. Contrasts as defined for family M at PARTIAL."
    with open(f"{out_dir}/review_m4only_gemma.json", "w") as f:
        json.dump(m4, f, indent=2, allow_nan=False)
    print(f"\nM4-ONLY family M, Gemma 4 31B, n = {m4['n']} examinations ({m4['n_left']} left, {m4['n_right']} right), split examinations: {m4['n_split_examinations']}")
    for label, block in (("mps only", m4), ("all 120", m4["all_120_reference"])):
        print(f"  {label}:")
        for k, r in block["contrasts"].items():
            print(f"    {k:4s} {r['x']:>5s} - {r['y']:<6s} [{r['outcome']:6s}] acc {r['acc_x']:.3f} vs {r['acc_y']:.3f}  diff {r['diff']:+.3f} (95% CI {r['lo']:+.3f} to {r['hi']:+.3f})  x_only {r['x_only']} y_only {r['y_only']}  exact P {r['p']:.3g}"
                  + (f"  Holm P {block['holm_p_C2_C3B_C3C'][k]:.3g}" if k in block['holm_p_C2_C3B_C3C'] else ""))


if __name__ == "__main__":
    main()
