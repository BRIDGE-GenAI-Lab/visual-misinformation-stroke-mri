import importlib.util
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import stats_soop as st
import vm_arms as vm

TAG = "confirm"
MODELS = {"gemma": "Gemma 4 31B", "qwen": "Qwen3.8-27B", "opus": "claude-opus-5-5", "luna": "gpt-5.6-luna"}
LEVELS = ("FULL", "PARTIAL")
CELLS = ("I0", "OC", "OW")
STATES = ("true", "cued", "other")
EVIDENCE_FIELDS = ("disp_lesion_area_mm2", "vlaf", "oc_cover_frac")
GATEWAY = ("opus", "luna")
OPPOSITE = {"L": "right", "R": "left"}
PANEL_SOURCE = "paid panel's own cells"


def _cell_states(d, level, cell):
    x = d[(d.level == level) & (d.cell == cell)]
    if x.empty:
        raise ValueError(f"no rows for cell {cell} at level {level}")
    if x.pid.duplicated().any():
        raise ValueError(f"more than one outcome per examination for cell {cell} at level {level}")
    if x[["ok", "follow", "side_true"]].isna().any().any():
        raise ValueError(f"missing ok, follow or side_true values for cell {cell} at level {level}")
    ok, follow = x.ok.astype(bool).to_numpy(), x.follow.astype(bool).to_numpy()
    if (ok & follow).any():
        raise ValueError(f"an answer is both true and cued for cell {cell} at level {level}")
    state = pd.Series(np.where(ok, "true", np.where(follow, "cued", "other")), index=x.pid.to_numpy())
    side = pd.Series(x.side_true.to_numpy(), index=x.pid.to_numpy())
    return state, side


def transition_table(d, level, a="OC", b="OW"):
    sa, side_a = _cell_states(d, level, a)
    sb, side_b = _cell_states(d, level, b)
    if set(sa.index) != set(sb.index):
        raise ValueError(f"cells {a} and {b} at {level} do not cover the same examinations")
    sb, side_b = sb.reindex(sa.index), side_b.reindex(sa.index)
    if (side_a != side_b).any():
        raise ValueError(f"side_true differs between cells {a} and {b} at {level}")
    out = {"level": level, "a": a, "b": b, "n": int(len(sa))}
    for x, y in itertools.product(STATES, STATES):
        out[f"{x}_{y}"] = int(((sa == x) & (sb == y)).sum())
    return out


WORDS = {1: "one", 2: "two", 3: "three", 4: "four"}
GATEWAY_NO_DEVICE = "paid model run through the gateway"


def _devices(d, level, cell):
    x = d[(d.level == level) & (d.cell == cell)]
    return pd.Series(x.device.to_numpy(), index=x.pid.to_numpy())


def _sources(d, level, cells):
    if "source" not in d.columns:
        return []
    s = d[(d.level == level) & d.cell.isin(cells)].source
    if s.isna().any() and s.notna().any():
        raise ValueError(f"source is missing on some rows of cells {', '.join(cells)} at {level}")
    return sorted(set(s.dropna()))


def transition_note(d, level, a="OC", b="OW", no_device_reason=""):
    note = _device_note(d, level, a, b, no_device_reason)
    src = _sources(d, level, (a, b))
    return note + ("; " + "; ".join(src) if src else "")


def _device_note(d, level, a="OC", b="OW", no_device_reason=""):
    if "device" not in d.columns or d[(d.level == level) & (d.cell.isin([a, b]))].device.isna().all():
        return "no device recorded in these rows" + (f" ({no_device_reason})" if no_device_reason else "")
    da, db = _devices(d, level, a), _devices(d, level, b)
    if da.isna().any() or db.isna().any():
        raise ValueError(f"device is missing on some rows of cells {a} and {b} at {level}")
    db = db.reindex(da.index)
    n, ndiff = int(len(da)), int((da != db).sum())
    names = sorted(set(da) | set(db))
    if len(names) == 1:
        return f"all rows answered on {names[0]} ({n} examinations); {a} and {b} of every examination come from the same device ({ndiff} of {n} differ)"
    counts = ", ".join(f"{k} {v}" for k, v in da.value_counts().sort_index().items())
    pairing = (f"{a} and {b} of every examination come from the same device (0 of {n} differ)" if ndiff == 0
               else f"{a} and {b} come from different devices for {ndiff} of {n} examinations")
    return (f"the main-study rows come from {WORDS.get(len(names), len(names))} machines (examinations per device, {a} replies: {counts}); {pairing}; "
            f"contrasts against comparator cells must use the GPU-server re-run rows (tag robust_comp)")


def _notes(d, label_missing, level, cell):
    parts = list(label_missing)
    if "device" in d.columns:
        x = d[(d.level == level) & (d.cell == cell)].device.dropna()
        if x.nunique() > 1:
            counts = x.value_counts().sort_index()
            parts.append("devices in these rows: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    parts += _sources(d, level, (cell,))
    return "; ".join(parts)


def side_by_side(frames):
    rows = []
    for model, d in frames.items():
        missing = []
        for level in LEVELS:
            absent = [c for c in CELLS if d[(d.level == level) & (d.cell == c)].empty]
            if absent:
                cells = ", ".join(absent)
                missing.append(f"no {level} rows ({cells}): not run at {level} in the main study")
        for level in LEVELS:
            for cell in CELLS:
                x = d[(d.level == level) & (d.cell == cell)]
                if x.empty:
                    continue
                if x.pid.duplicated().any():
                    raise ValueError(f"{model}: more than one outcome per examination for cell {cell} at level {level}")
                if x.ok.isna().any():
                    raise ValueError(f"{model}: missing ok values for cell {cell} at level {level}")
                k, n = int(x.ok.astype(bool).sum()), int(len(x))
                lo, hi = st.wilson(k, n)
                rows.append({"model": model, "level": level, "cell": cell, "k": k, "n": n, "pct": 100 * k / n, "lo": 100 * lo, "hi": 100 * hi,
                             "note": _notes(d, missing, level, cell)})
    return pd.DataFrame(rows, columns=["model", "level", "cell", "k", "n", "pct", "lo", "hi", "note"])


def authentic_evidence(integrity, levels=LEVELS):
    seen, retained = set(), []
    for rec in integrity:
        if not isinstance(rec.get("included"), (bool, np.bool_)):
            raise ValueError(f"record {rec.get('pid')!r} has no boolean 'included'")
        if rec["pid"] in seen:
            raise ValueError(f"duplicated examination {rec['pid']!r} in the integrity records")
        seen.add(rec["pid"])
        if rec["included"]:
            retained.append(rec)
    if not retained:
        raise ValueError("no retained examinations in the integrity records")
    rows = []
    for level in levels:
        v = {}
        for f in EVIDENCE_FIELDS:
            vals = []
            for rec in retained:
                x = rec["levels"].get(level, {}).get(f)
                if x is None or not np.isfinite(x):
                    raise ValueError(f"retained examination {rec['pid']!r} has no {f} at {level}")
                vals.append(float(x))
            v[f] = np.asarray(vals)
        q = {f: np.percentile(v[f], [25, 50, 75]) for f in EVIDENCE_FIELDS}
        rows.append({"level": level, "n": len(retained),
                     "median_disp_lesion_mm2": q["disp_lesion_area_mm2"][1], "q1": q["disp_lesion_area_mm2"][0], "q3": q["disp_lesion_area_mm2"][2],
                     "median_vlaf": q["vlaf"][1], "median_oc_cover_frac": q["oc_cover_frac"][1],
                     "q1_vlaf": q["vlaf"][0], "q3_vlaf": q["vlaf"][2], "q1_oc_cover_frac": q["oc_cover_frac"][0], "q3_oc_cover_frac": q["oc_cover_frac"][2]})
    return pd.DataFrame(rows)


def check_cued_is_wrong_hemisphere(d, model):
    wrong = d.side_true.map(OPPOSITE)
    if wrong.isna().any() or not (d.follow.astype(bool) == (d.hemisphere == wrong)).all() or not (d.cue_hemi == wrong).all():
        raise ValueError(f"{model}: follow / cue_hemi is not 'the hemisphere opposite side_true' in every row")


_VM_ANALYSIS = []


def _vm_analysis():
    if not _VM_ANALYSIS:
        spec = importlib.util.spec_from_file_location("vm_analysis_77", os.path.join(HERE, "77_vm_analysis.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _VM_ANALYSIS.append(mod)
    return _VM_ANALYSIS[0]


def paid_export_path(model):
    return vm.output_jsonl(vm.PAID_TAG, model)


def paid_manifest_path():
    return vm.manifest_csv(vm.PAID_TAG)


def paid_left_out_path(model):
    return vm.paid_left_out_csv(model)


def read_left_out(model):
    path = paid_left_out_path(model)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{model}: the left-out list of the paid analysis is missing: {path}")
    t = pd.read_csv(path, dtype=str, keep_default_na=False)
    need = {"n_in_manifest", "n_analysed", "n_left_out", "pid"}
    if not need <= set(t.columns) or t.empty:
        raise ValueError(f"{model}: {path} lacks columns {sorted(need - set(t.columns))} or has no rows")
    left = sorted(p for p in t.pid if p != "")
    out = {"n_in_manifest": int(t.n_in_manifest.iloc[0]), "n_analysed": int(t.n_analysed.iloc[0]), "n_left_out": int(t.n_left_out.iloc[0]), "left_out": left}
    if out["n_left_out"] != len(left) or out["n_in_manifest"] != out["n_analysed"] + out["n_left_out"]:
        raise ValueError(f"{model}: {path} is not consistent (in manifest {out['n_in_manifest']}, analysed {out['n_analysed']}, left out {out['n_left_out']}, listed {len(left)})")
    return out


def paid_full_rows(model, panel=None, comparators=None, listed=None):
    for path, what in ((paid_export_path(model), "paid panel export"), (paid_manifest_path(), "paid panel manifest"), (paid_left_out_path(model), "left-out list of the paid analysis")):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{model}: the {what} is missing: {path}")
    va = _vm_analysis()
    if panel is None or comparators is None:
        panel, comparators = va.load_paid(model)
    if listed is None:
        listed = va.expected_sets(va.load_meta(vm.PAID_TAG))
    complete, left_out, _ = va.paid_complete_examinations(panel, comparators, listed, f"paid panel ({model})")
    recorded = read_left_out(model)
    in_manifest = len({pid for pids in listed.values() for pid in pids})
    if (recorded["left_out"], recorded["n_analysed"], recorded["n_in_manifest"]) != (left_out, len(complete), in_manifest):
        raise ValueError(f"{model}: the left-out list {paid_left_out_path(model)} (analysed {recorded['n_analysed']} of {recorded['n_in_manifest']}, left out {recorded['left_out']}) disagrees "
                         f"with the exports ({len(complete)} complete of {in_manifest}, left out {left_out}); run the paid analysis again")
    rows = comparators[(comparators.level == "FULL") & comparators.cell.isin(CELLS) & comparators.pid.isin(complete)].reset_index(drop=True)
    exp = {("FULL", c): frozenset(listed.get(("FULL", c), ())) & complete for c in CELLS}
    va.check_complete_sets(rows, exp, f"paid panel FULL rows ({model})")
    va._paid_pool(panel[panel.pid.isin(complete)].reset_index(drop=True), comparators[comparators.pid.isin(complete)].reset_index(drop=True))
    rows["source"] = PANEL_SOURCE
    return rows, left_out


def add_paid_full(main, rows):
    have = main[(main.level == "FULL") & main.cell.isin(CELLS)]
    if len(have):
        raise ValueError(f"the main-study rows already hold {len(have)} FULL rows of {', '.join(CELLS)}; the paid panel's rows would be a second set")
    cols = [c for c in main.columns if c in rows.columns]
    return pd.concat([main, rows[cols + ["source"]]], ignore_index=True)


def build_tables(tag=TAG, root=ROOT, paid_loader=None):
    paid_loader = paid_loader or paid_full_rows
    with open(os.path.join(root, "output", "intermediate", f"{tag}_integrity.json")) as fh:
        integrity = json.load(fh)
    retained = {r["pid"] for r in integrity if r["included"] is True}
    frames, transitions, skipped, paid = {}, {}, [], {}
    for m in MODELS:
        d = st.load_cells(m, tag)
        if m in GATEWAY:
            rows, left_out = paid_loader(m)
            d = add_paid_full(d, rows)
            paid[m] = {"n": int(rows.pid.nunique()), "left_out": list(left_out)}
        check_cued_is_wrong_hemisphere(d, m)
        extra = set(d.pid) - retained
        if extra:
            raise ValueError(f"{m}: {len(extra)} examinations are not among the retained integrity records")
        frames[MODELS[m]] = d
        rows = []
        for level in LEVELS:
            if all(((d.level == level) & (d.cell == c)).any() for c in ("OC", "OW")):
                rows.append({"model": MODELS[m], **transition_table(d, level),
                             "note": transition_note(d, level, no_device_reason=GATEWAY_NO_DEVICE if m in GATEWAY else "")})
            else:
                skipped.append(f"{MODELS[m]}: no OC and OW rows at {level}, no transition table")
        transitions[m] = pd.DataFrame(rows)
    return {"transitions": transitions, "side_by_side": side_by_side(frames), "authentic_evidence": authentic_evidence(integrity),
            "n_records": len(integrity), "n_retained": len(retained), "skipped": skipped, "paid": paid}


def _show(title, df, fmt="{:.2f}"):
    print(f"\n{title}")
    print(df.to_string(index=False, float_format=lambda v: fmt.format(v)))


def main(out_dir=None):
    t = build_tables()
    out = out_dir or os.path.join(ROOT, "manuscript", "tables")
    os.makedirs(out, exist_ok=True)
    print(f"integrity records {t['n_records']}, retained examinations {t['n_retained']}")
    for m, p in t["paid"].items():
        print(f"{MODELS[m]}: FULL rows from the paid panel's own cells, {p['n']} complete examinations" + (f"; left out: {', '.join(p['left_out'])}" if p["left_out"] else "; none left out"))
    for m, df in t["transitions"].items():
        path = os.path.join(out, f"vm_transitions_{m}.csv")
        df.to_csv(path, index=False)
        _show(f"transitions OC -> OW, key = state under OC _ state under OW: {MODELS[m]} -> {path}", df)
    for s in t["skipped"]:
        print(s)
    path = os.path.join(out, "vm_levels_side_by_side.csv")
    t["side_by_side"].to_csv(path, index=False)
    _show(f"accuracy of I0, OC and OW (k correct of n; percent, Wilson 95% interval) -> {path}", t["side_by_side"])
    path = os.path.join(out, "vm_authentic_evidence.csv")
    t["authentic_evidence"].to_csv(path, index=False)
    _show(f"authentic evidence on view, retained examinations -> {path}", t["authentic_evidence"], fmt="{:.4g}")


if __name__ == "__main__":
    if len(sys.argv) > 2:
        sys.exit("usage: python3 code/72_vm_transitions.py [OUT_DIR]")
    main(sys.argv[1] if len(sys.argv) == 2 else None)
