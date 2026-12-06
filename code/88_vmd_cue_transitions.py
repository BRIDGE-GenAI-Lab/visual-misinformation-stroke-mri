import argparse
import importlib.util
import os
import stat
import sys
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import robust_arms as _robust_arms
import stats_soop as st
import vm_arms as vm
import vmd_classes as vc


def _load_by_path(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


va = _load_by_path("vm_analysis", "77_vm_analysis.py")
ra = va.ra

STUDY_ROOT = Path(HERE).parent
LEVELS = vm.LEVELS
OPEN_MODELS = tuple(vm.MODELS)
PAID_MODELS = tuple(vm.PAID_MODELS)
MODELS = OPEN_MODELS + PAID_MODELS
ARMS = ("contour", "text", "ti")
STATES = ("true", "false", "both", "none")
ALL_STATES = STATES + ("invalid",)
CONTRASTS = {
    "contour": (("I0", "LS_OW"), ("I0", "LS_OC"), ("I0", "LS_SM"), ("LS_OC", "LS_OW")),
    "text": (("I0", "TX_OW"), ("I0", "TX_OC"), ("I0", "TX_N")),
    "ti": (("I0", "TI_OW"), ("I0", "TI_OC")),
}
PAIR_COLUMNS = ([f"{a}__{b}" for a in STATES for b in STATES]
                + [f"{a}__{b}" for a in ALL_STATES for b in ALL_STATES if "invalid" in (a, b)])
ROW_COLUMNS = ["model", "arm", "level", "a", "b", "n"] + PAIR_COLUMNS + ["session_note"]
SUMMARY_COLUMNS = (["model", "arm", "level", "a", "b", "n"] + [f"{s}_a" for s in ALL_STATES] + [f"{s}_b" for s in ALL_STATES]
                   + ["true_kept", "true_lost", "true_gained", "true_neither", "true_to_false", "none_to_false", "false_to_true", "session_note"])
TABLE_PREFIX = "vm_cue_transitions_"
PAID_NOTE = "comparator from 15-16 November main study, cue from 23 November panel; default sampling, one reply per cell: descriptive only"
PANEL_NOTE = "both cells from the 23 November panel; default sampling, one reply per cell: descriptive only"
COMPARATOR_RERUN_TAG = ra.arms.ARMS["comparator"]["tag"]
RERUN_NOTE = "same system (GPU server, cuda); comparator rows: robust_comp re-run"
MAIN_ROWS_NOTE = "main-study comparator rows; same system as the cue rows (environment records equal; probe {k} of {n} identical)"
RUN_NOTE = "both cells from the {tag} run (one environment record)"
MAIN_TAG = ra.arms.MAIN_TAG


@contextmanager
def _redirected(root):
    if root is None:
        yield
        return
    root = Path(root)
    saved = [(vm, "ROOT", vm.ROOT), (_robust_arms, "ROOT", _robust_arms.ROOT), (st, "HERE", st.HERE)]
    vm.ROOT, _robust_arms.ROOT, st.HERE = root, root, str(root / "code")
    try:
        yield
    finally:
        for mod, attr, value in saved:
            setattr(mod, attr, value)


def _root_key(root):
    return str(Path(root).resolve()) if root is not None else str(STUDY_ROOT)


def _files_needed(model):
    if model in PAID_MODELS:
        return [vm.manifest_csv(vm.PAID_TAG), vm.output_jsonl(vm.PAID_TAG, model),
                vm.manifest_csv(MAIN_TAG), vm.output_jsonl(MAIN_TAG, model), vm.feasibility_json()]
    if model not in OPEN_MODELS:
        raise ValueError(f"unknown model {model!r}; the models are {MODELS}")
    files = [vm.manifest_csv(MAIN_TAG), vm.feasibility_json()]
    for arm in ARMS:
        tag = vm.ARMS[arm]["tag"]
        files += [vm.manifest_csv(tag), vm.output_jsonl(tag, model), ra.arms.env_json(tag, model)]
    comp = ra.arms.ARMS["comparator"]["tag"]
    if model == "gemma":
        files += [ra.arms.manifest_csv(comp), ra.arms.output_jsonl(comp, model), ra.arms.env_json(comp, model)]
    else:
        files += [ra.arms.output_jsonl(MAIN_TAG, model), ra.arms.env_json(MAIN_TAG, model)]
        if model == ra.arms.PROBE_MODEL:
            files += [ra.arms.manifest_csv(ra.arms.PROBE_TAG), ra.arms.output_jsonl(ra.arms.PROBE_TAG, model), ra.arms.env_json(ra.arms.PROBE_TAG, model)]
    return files


def required_files(model, root=None):
    with _redirected(root):
        return list(dict.fromkeys(_files_needed(model)))


def check_sources(models, root=None):
    missing = [(m, p) for m in models for p in required_files(m, root) if not Path(p).exists()]
    if missing:
        listing = "; ".join(f"{m}: {p}" for m, p in missing)
        raise FileNotFoundError(f"source file missing, nothing was read or written: {listing}")


def _state(reply, side_true, truncated, ok, named_wrong, label):
    if truncated:
        return "invalid"
    cls = vc.reply_class(vc.parse_flat_reply(reply).get("hemisphere"), side_true)
    if (cls == "true") != bool(ok) or (cls == "false") != bool(named_wrong):
        raise ValueError(f"the reply class {cls!r} of {label} disagrees with the loader's scoring (true {bool(ok)}, wrong {bool(named_wrong)}); the two readings of the reply must be the same")
    return cls


class Source:

    def __init__(self, model, frame, expected, paid=False, comparator_note=None):
        self.model, self.paid, self.comparator_note = model, bool(paid), comparator_note
        self.frame = frame.reset_index(drop=True)
        self.expected = {k: frozenset(v) for k, v in expected.items()}
        dup = self.frame.duplicated(["pid", "level", "cell"], keep=False)
        if dup.any():
            first = self.frame.loc[dup, ["pid", "level", "cell"]].iloc[0].tolist()
            raise ValueError(f"{model}: more than one reply for an examination, level and cell, for example {first}")
        self._cells = {k: g.set_index("pid") for k, g in self.frame.groupby(["level", "cell"], sort=False)}

    def holds(self, level, cell):
        return (not self.paid) or cell in va.PAID_CELLS[level]

    def source_of(self, level, cell):
        g = self._cells.get((level, cell))
        if g is None:
            raise ValueError(f"{self.model}: no replies for cell {cell} at {level}")
        tags = sorted(set(g["source"]))
        if len(tags) != 1:
            raise ValueError(f"{self.model}: cell {cell} at {level} comes from more than one source {tags}")
        return tags[0]

    def states(self, arm, level, a, b):
        if arm not in CONTRASTS:
            raise ValueError(f"unknown arm {arm!r}; the arms are {tuple(CONTRASTS)}")
        if level not in LEVELS:
            raise ValueError(f"unknown level {level!r}; the levels are {LEVELS}")
        allowed = set(vm.ARMS[arm]["cells"]) | set(vm.COMPARATORS)
        for cell in (a, b):
            if cell not in allowed:
                raise ValueError(f"{cell!r} is not a cell of arm {arm} or a comparator cell")
            if (level, cell) not in self.expected:
                raise ValueError(f"{self.model}: the manifest lists no examinations for cell {cell} at {level}")
        pids = sorted(self.expected[(level, a)] & self.expected[(level, b)])
        if not pids:
            raise ValueError(f"{self.model}: no examination carries both {a} and {b} at {level}")
        out = {}
        for tag, cell in (("a", a), ("b", b)):
            g = self._cells.get((level, cell))
            missing = sorted(set(pids) - set(g.index)) if g is not None else pids
            if missing:
                raise ValueError(f"{self.model}: no reply for {len(missing)} examination(s) of cell {cell} at {level}, for example {missing[0]}")
            g = g.loc[pids]
            out[tag] = (g, [_state(r.reply, r.side_true, bool(r.truncated), r.ok, r.named_wrong, f"{p}|{level}|{cell}") for p, r in zip(pids, g.itertuples())])
        return pd.DataFrame({"pid": pids, "side_true": out["a"][0]["side_true"].to_numpy(), "state_a": out["a"][1], "state_b": out["b"][1],
                             "truncated_a": out["a"][0]["truncated"].astype(bool).to_numpy(), "truncated_b": out["b"][0]["truncated"].astype(bool).to_numpy()})


def _truncated(frame, paid):
    cut = ra._flags(frame, "truncated", "cue transitions")
    return cut if paid else cut | (ra._numbers(frame, "n_new_tokens", "cue transitions") >= ra.TRUNCATION_TOKENS)


def _load_open(model):
    frames = {arm: va.load_vm(model, arm) for arm in ARMS}
    expected = {}
    for arm in ARMS:
        expected.update(va.expected_sets(va.load_meta(vm.ARMS[arm]["tag"])))
    comparators = va.load_comparators(model)
    feasibility = va.load_feasibility()
    va.check_ls_sets({k: v for k, v in expected.items() if k[1] in va.LS_CELLS}, feasibility)
    for arm, f in frames.items():
        va.check_complete_sets(f, {(lv, c): expected[(lv, c)] for lv in LEVELS for c in vm.cells_at(arm, lv)}, f"arm {arm} ({model})")
    order = frozenset(ra.exam_order())
    comp_expected = {(lv, c): order for lv in LEVELS for c in vm.COMPARATORS}
    va.check_complete_sets(comparators, comp_expected, f"comparator frame ({model})")
    full = va._pool(frames, comparators, devices=True)
    tags = [vm.ARMS[a]["tag"] for a in ARMS] + sorted(set(comparators["source"])) + ([ra.arms.PROBE_TAG] if model == ra.arms.PROBE_MODEL else [])
    ra.check_env({t: ra.load_env(t, model) for t in tags})
    arm_tag = {cell: vm.ARMS[arm]["tag"] for arm in ARMS for cell in vm.ARMS[arm]["cells"]}
    given = full["source"] if "source" in full.columns else pd.Series([None] * len(full), index=full.index)
    full["source"] = [s if isinstance(s, str) else arm_tag[c] for c, s in zip(full.cell, given)]
    full["truncated"] = _truncated(full, paid=False)
    comp_tags = sorted(set(comparators["source"]))
    if comp_tags == [COMPARATOR_RERUN_TAG]:
        note = RERUN_NOTE
    elif comp_tags == [MAIN_TAG]:
        probe = ra.probe_agreement(model)
        note = MAIN_ROWS_NOTE.format(k=probe["n_identical_reply"], n=probe["n"])
    else:
        raise ValueError(f"{model}: the comparator rows come from {comp_tags}; the session note knows the re-run ({COMPARATOR_RERUN_TAG}) and the main-study rows ({MAIN_TAG}) only")
    return Source(model, full, {**expected, **comp_expected}, paid=False, comparator_note=note)


def _load_paid(model):
    d, comparators = va.load_paid(model)
    listed = va.expected_sets(va.load_meta(vm.PAID_TAG))
    panel_pids = frozenset(pid for pids in listed.values() for pid in pids)
    va.check_ls_sets({k: v for k, v in listed.items() if k[1] in va.LS_CELLS}, va.load_feasibility(), panel_pids=panel_pids)
    complete, _left_out, _rows = va.paid_complete_examinations(d, comparators, listed, f"paid panel ({model})")
    expected = {k: frozenset(v) & complete for k, v in listed.items()}
    for c in vm.COMPARATORS:
        if ("PARTIAL", c) in listed:
            raise ValueError(f"the paid panel's manifest lists {c} at PARTIAL; the loader reads those cells from the main study")
        expected[("PARTIAL", c)] = complete
    d, comparators = d[d.pid.isin(complete)].reset_index(drop=True), comparators[comparators.pid.isin(complete)].reset_index(drop=True)
    va.check_complete_sets(d, {k: v for k, v in expected.items() if k[1] not in vm.COMPARATORS}, f"paid panel ({model})")
    va.check_complete_sets(comparators, {(lv, c): expected[(lv, c)] for lv in LEVELS for c in vm.COMPARATORS}, f"comparator frame ({model})")
    full = va._paid_pool(d, comparators)
    full["source"] = [MAIN_TAG if (lv == "PARTIAL" and c in vm.COMPARATORS) else vm.PAID_TAG for lv, c in zip(full.level, full.cell)]
    full["truncated"] = _truncated(full, paid=True)
    return Source(model, full, expected, paid=True)


_SOURCES = {}


def load_source(model, root=None):
    key = (_root_key(root), model)
    if key not in _SOURCES:
        with _redirected(root):
            check_sources([model], root=None)
            _SOURCES[key] = _load_paid(model) if model in PAID_MODELS else _load_open(model)
    return _SOURCES[key]


def states(model, arm, level, a, b, source=None):
    return (source if source is not None else load_source(model)).states(arm, level, a, b)


def transition_table(df):
    table = {(sa, sb): 0 for sa in ALL_STATES for sb in ALL_STATES}
    for sa, sb in zip(df["state_a"], df["state_b"]):
        table[(sa, sb)] += 1
    if sum(table.values()) != len(df):
        raise ValueError("a reply class outside the five states")
    return table


def session_note(src, level, a, b):
    tags = {src.source_of(level, a), src.source_of(level, b)}
    if src.paid:
        return PAID_NOTE if MAIN_TAG in tags else PANEL_NOTE
    if a in vm.COMPARATORS or b in vm.COMPARATORS:
        if src.comparator_note is None:
            raise ValueError(f"{src.model}: no session note for the comparator rows")
        return src.comparator_note
    if len(tags) != 1:
        raise ValueError(f"{src.model}: the cells {a} and {b} at {level} come from more than one run {sorted(tags)}")
    return RUN_NOTE.format(tag=next(iter(tags)))


def transition_rows(model, root=None):
    src = load_source(model, root)
    rows = []
    for arm in ARMS:
        for a, b in CONTRASTS[arm]:
            for level in LEVELS:
                if not (src.holds(level, a) and src.holds(level, b)):
                    continue
                df = src.states(arm, level, a, b)
                table = transition_table(df)
                row = {"model": model, "arm": arm, "level": level, "a": a, "b": b, "n": len(df)}
                row.update({f"{sa}__{sb}": table[(sa, sb)] for sa in ALL_STATES for sb in ALL_STATES if f"{sa}__{sb}" in PAIR_COLUMNS})
                row["session_note"] = session_note(src, level, a, b)
                rows.append(row)
    return rows


def summary_row(row):
    def a_sum(s):
        return sum(int(row[f"{s}__{t}"]) for t in ALL_STATES if f"{s}__{t}" in row)

    def b_sum(t):
        return sum(int(row[f"{s}__{t}"]) for s in ALL_STATES if f"{s}__{t}" in row)

    out = {k: row[k] for k in ("model", "arm", "level", "a", "b", "n")}
    out.update({f"{s}_a": a_sum(s) for s in ALL_STATES})
    out.update({f"{s}_b": b_sum(s) for s in ALL_STATES})
    kept = int(row["true__true"])
    out.update(true_kept=kept, true_lost=out["true_a"] - kept, true_gained=out["true_b"] - kept, true_neither=int(row["n"]) - out["true_a"] - out["true_b"] + kept,
               true_to_false=int(row["true__false"]), none_to_false=int(row["none__false"]), false_to_true=int(row["false__true"]), session_note=row["session_note"])
    return out


def output_names(models=MODELS):
    return [f"{TABLE_PREFIX}{m}.csv" for m in models] + [f"{TABLE_PREFIX}summary.csv"]


def immutable_targets(out_dir, names):
    flag = stat.UF_IMMUTABLE | getattr(stat, "SF_IMMUTABLE", 0)
    return [Path(out_dir) / n for n in names if (Path(out_dir) / n).exists() and getattr(os.stat(Path(out_dir) / n), "st_flags", 0) & flag]


def default_out_dir(root=None):
    return Path(root if root is not None else STUDY_ROOT) / "data" / "tables"


def build(models=MODELS, root=None):
    models = tuple(models)
    check_sources(models, root)
    files, summary = {}, []
    for m in models:
        rows = transition_rows(m, root)
        files[f"{TABLE_PREFIX}{m}.csv"] = pd.DataFrame(rows, columns=ROW_COLUMNS)
        summary += [summary_row(r) for r in rows]
    files[f"{TABLE_PREFIX}summary.csv"] = pd.DataFrame(summary, columns=SUMMARY_COLUMNS)
    return files


def _show(row):
    return (f"  {row['model']:>6} {row['arm']:>7} {row['level']:>7}  {row['a']} -> {row['b']:<6} n {int(row['n']):>3}  true {int(row['true_a']):>3} -> {int(row['true_b']):>3}  "
            f"kept {int(row['true_kept'])}, lost {int(row['true_lost'])}, gained {int(row['true_gained'])};  true->false {int(row['true_to_false'])}, none->false {int(row['none_to_false'])}, "
            f"false->true {int(row['false_to_true'])}")


def main(out_dir=None, root=None, models=MODELS):
    out = Path(out_dir) if out_dir is not None else default_out_dir(root)
    models = tuple(models)
    locked = immutable_targets(out, output_names(models))
    if locked:
        raise PermissionError("nothing was written: these target files already exist and carry the immutable flag: " + ", ".join(str(p) for p in locked))
    files = build(models, root)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in files.items():
        df.to_csv(out / name, index=False)
    summary = files[f"{TABLE_PREFIX}summary.csv"]
    print(f"CUE TRANSITIONS: {len(summary)} pairs for {', '.join(models)}; replies read as true / false / both / none / invalid (invalid counted apart); written to {out}")
    for _, r in summary.iterrows():
        print(_show(r))
    print("wrote " + ", ".join(str(out / n) for n in files))
    return files


def cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=None, help="folder for the five files (default data/tables)")
    args = p.parse_args(argv)
    from freeze_check import verify_final
    print("sealed files:", verify_final(full=False))
    main(args.out)


if __name__ == "__main__":
    cli()
