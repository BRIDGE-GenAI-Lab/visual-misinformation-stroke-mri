import argparse
import importlib.util
import io
import json
import math
import os
import stat
import sys
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import fig_models_eight as fme
import stats_soop as st
import vm_arms as vm


def _load_by_path(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tr = _load_by_path("vm_transitions_for_gateway_models", "72_vm_transitions.py")
ct = _load_by_path("vmd_cue_transitions_for_gateway_models", "88_vmd_cue_transitions.py")
va = ct.va
tr._VM_ANALYSIS[:] = [va]

STUDY_ROOT = Path(HERE).parent
RAW_TAG = "vmd_gateway"
CONFIRM_TAG = f"{RAW_TAG}_confirm"
PANEL_TAG = f"{RAW_TAG}_panel"
GATEWAY_MODELS = {"luna6": "gpt-6-luna", "terra61": "gpt-6.1-terra", "sol62": "gpt-6.2-sol", "sonnet55": "claude-sonnet-5-5"}
TOKEN_CAP = 4000
EST = timezone(timedelta(hours=-5), "EST")
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")
NOTE_TAIL = "default sampling, one reply per cell: descriptive only"
PAID_NOTE = "comparator cell from the same model's main-study session ({confirm} EST), cue cell from its panel session ({panel} EST); " + NOTE_TAIL
PANEL_NOTE = "both cells from the same model's panel session ({panel} EST); " + NOTE_TAIL
EXPORT_FIELDS = ("id", "model", "reply", "truncated", "cost", "n_output_tokens")
SUMMARY_NAME = "vm_cue_transitions_summary_all.csv"
LEVELS_NAME = "vm_levels_side_by_side_all.csv"
CARRIED_NAMES = dict(tr.MODELS)
CARRIED_SUMMARY = "vm_cue_transitions_summary.csv"
CARRIED_LEVELS = "vm_levels_side_by_side.csv"
LEVELS_COLUMNS = list(tr.side_by_side({}).columns)
STUDY_MODELS = ("gemma", "qwen", "opus", "sonnet55", "luna", "luna6", "sol62")
assert STUDY_MODELS == tuple(m for m in fme.ORDER if m in STUDY_MODELS), "STUDY_MODELS must be in the order of the registry"
assert set(STUDY_MODELS) <= set(CARRIED_NAMES) | set(GATEWAY_MODELS), "every model of the study is carried over or built"
assert all(CARRIED_NAMES[m] == fme.name(m) for m in CARRIED_NAMES), "the names of the carried models are the names of the registry"
assert not set(GATEWAY_MODELS) & (set(vm.PAID_MODELS) | set(vm.MODELS) | set(tr.MODELS) | set(ct.MODELS)), "a short name must not be the name of another model of the study"
assert len(set(GATEWAY_MODELS.values())) == len(GATEWAY_MODELS)


def gateway_name(short):
    if short not in GATEWAY_MODELS:
        raise ValueError(f"unknown model {short!r}; the gateway models are {tuple(GATEWAY_MODELS)}")
    return GATEWAY_MODELS[short]


def refuse(msg):
    sys.exit("REFUSED: " + str(msg))


def _root(root=None):
    return Path(root if root is not None else STUDY_ROOT)


def export_path(short, which, root=None):
    gateway_name(short)
    if which not in ("confirm", "panel"):
        raise ValueError(f"unknown export {which!r}; the exports are confirm and panel")
    name = f"soop_confirm_{short}.jsonl" if which == "confirm" else f"soop_{vm.PAID_TAG}_{short}.jsonl"
    return _root(root) / "output" / "model_replies" / name


def attempts_path(short, which, root=None):
    tag = {"confirm": CONFIRM_TAG, "panel": PANEL_TAG}[which]
    return _root(root) / "output" / "model_replies" / f"attempts_{gateway_name(short)}_soop_{tag}.jsonl"


def left_out_path(short, root=None, left_out_dir=None):
    gateway_name(short)
    folder = Path(left_out_dir) if left_out_dir is not None else _root(root) / "data" / "tables"
    return folder / f"vm_paid_{short}_left_out.csv"


def integrity_path(root=None):
    return _root(root) / "output" / "intermediate" / f"{tr.TAG}_integrity.json"


def default_out_dir(root=None):
    return _root(root) / "data" / "tables"


def output_names(short):
    gateway_name(short)
    return [f"vm_transitions_{short}.csv", f"vm_cue_transitions_{short}.csv"]


def required_files(short, root=None, left_out_dir=None):
    gateway_name(short)
    with ct._redirected(root):
        files = [vm.manifest_csv(vm.MAIN_TAG), vm.manifest_csv(vm.PAID_TAG), vm.feasibility_json()]
    files += [export_path(short, "confirm", root), export_path(short, "panel", root), integrity_path(root), left_out_path(short, root, left_out_dir),
              attempts_path(short, "confirm", root), attempts_path(short, "panel", root)]
    return [Path(p) for p in dict.fromkeys(files)]


def check_sources(shorts, root=None, left_out_dir=None):
    missing = [(m, p) for m in shorts for p in required_files(m, root, left_out_dir) if not Path(p).exists()]
    if missing:
        raise FileNotFoundError("source file missing, nothing was read or written: " + "; ".join(f"{m}: {p}" for m, p in missing))


def _json_lines(path):
    out = []
    with open(path) as fh:
        for no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{Path(path).name} line {no} is not valid JSON ({e.msg})") from None
            if not isinstance(obj, dict):
                raise ValueError(f"{Path(path).name} line {no} is not a JSON object")
            out.append(obj)
    return out


def session_span(path):
    times = []
    for no, r in enumerate(_json_lines(path), 1):
        if "error" in r:
            continue
        t = r.get("t")
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or t < 0:
            raise ValueError(f"{Path(path).name}: the attempt time {t!r} of record {no} is not a finite number of at least 0")
        times.append(t)
    if not times:
        raise ValueError(f"{Path(path).name} holds no attempt line")
    return datetime.fromtimestamp(min(times), EST), datetime.fromtimestamp(max(times), EST)


def span_text(first, last):
    a, b = first.date(), last.date()
    if a == b:
        return f"{a.day} {MONTHS[a.month - 1]}"
    if (a.year, a.month) == (b.year, b.month):
        return f"{a.day}-{b.day} {MONTHS[a.month - 1]}"
    if a.year == b.year:
        return f"{a.day} {MONTHS[a.month - 1]} to {b.day} {MONTHS[b.month - 1]}"
    return f"{a.day} {MONTHS[a.month - 1]} {a.year} to {b.day} {MONTHS[b.month - 1]} {b.year}"


def session_notes(short, root=None):
    confirm = span_text(*session_span(attempts_path(short, "confirm", root)))
    panel = span_text(*session_span(attempts_path(short, "panel", root)))
    return PAID_NOTE.format(confirm=confirm, panel=panel), PANEL_NOTE.format(panel=panel)


def read_export(path, gateway):
    rows = _json_lines(path)
    for r in rows:
        miss = [k for k in EXPORT_FIELDS if k not in r]
        if miss:
            raise ValueError(f"the row {r.get('id')} of {Path(path).name} has no field {', '.join(miss)}")
        if r["model"] != gateway:
            raise ValueError(f"the row {r['id']} of {Path(path).name} names model {r['model']}, expected {gateway}")
    return rows


def _manifest_ids(path):
    t = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not {"id", "pid"} <= set(t.columns):
        raise ValueError(f"{Path(path).name} lacks the columns id and pid")
    return list(zip(t["id"], t["pid"]))


def _is_empty(reply):
    return not isinstance(reply, str) or not reply.strip()


def export_counts(rows, planned, name, only_complete=False):
    ids = [r["id"] for r in rows]
    have = set(ids)
    listed = {i for v in planned.values() for i in v}
    if only_complete:
        every = {i.split("|", 1)[1] for i in have}
        need = {p: {f"{p}|{c}" for c in every} for p in planned}
    else:
        need = {p: set(v) for p, v in planned.items()}
    complete = sorted(p for p in need if need[p] <= have)
    partial = {p: sorted(need[p] - have) for p in need if p not in complete and need[p] & have}
    never = [p for p in need if p not in complete and p not in partial]
    cut_flag = [bool(r["truncated"]) for r in rows]
    cut_cap = [isinstance(r["n_output_tokens"], (int, float)) and r["n_output_tokens"] >= TOKEN_CAP for r in rows]
    costs = [r["cost"] for r in rows if isinstance(r["cost"], (int, float)) and not isinstance(r["cost"], bool) and math.isfinite(r["cost"])]
    return {"name": name, "rows": len(rows), "ids": len(have), "duplicates": len(ids) - len(have), "not_in_manifest": sorted(have - listed), "examinations": len(need),
            "complete": len(complete), "partial": partial, "never_started": len(never), "truncated": sum(cut_flag), "token_cap": sum(cut_cap),
            "cut": sum(a or b for a, b in zip(cut_flag, cut_cap)), "empty": sum(_is_empty(r["reply"]) for r in rows),
            "null_cost": len(rows) - len(costs), "cost": sum(costs)}


def counts_lines(c):
    lines = [f"  {c['name']}: {c['rows']} rows, {c['ids']} ids; {c['examinations']} examinations: {c['complete']} complete, {len(c['partial'])} incomplete, {c['never_started']} not in the export; "
             f"ids not in the manifest {len(c['not_in_manifest'])}; ids that occur twice {c['duplicates']}",
             f"  {c['name']}: replies cut off by the truncated flag {c['truncated']}, by {TOKEN_CAP:,} output tokens or more {c['token_cap']}, by either {c['cut']}; empty replies {c['empty']}; "
             f"rows with a null or unreadable cost {c['null_cost']}; total cost {c['cost']:.4f} USD"]
    if c["partial"]:
        lines.append(f"  {c['name']}: incomplete examinations: " + ", ".join(f"{p} (missing {len(m)})" for p, m in c["partial"].items()))
    return lines


def _by_examination(pairs):
    out = {}
    for i, p in pairs:
        out.setdefault(p, set()).add(i)
    return out


def source_counts(short, root=None):
    gateway = gateway_name(short)
    with ct._redirected(root):
        confirm_manifest, panel_manifest = vm.manifest_csv(vm.MAIN_TAG), vm.manifest_csv(vm.PAID_TAG)
    panel = _by_examination(_manifest_ids(panel_manifest))
    main = _by_examination(_manifest_ids(confirm_manifest))
    out = []
    for which, listed, only_complete in (("confirm", main, True), ("panel", panel, False)):
        path = export_path(short, which, root)
        rows = read_export(path, gateway)
        c = export_counts(rows, {p: listed.get(p, set()) for p in panel}, path.name, only_complete=only_complete)
        if c["duplicates"]:
            raise ValueError(f"{path.name}: {c['duplicates']} ids occur twice")
        if c["not_in_manifest"]:
            raise ValueError(f"{path.name}: {len(c['not_in_manifest'])} ids are not in the manifest, for example {c['not_in_manifest'][0]}")
        if only_complete and c["partial"]:
            raise ValueError(f"{path.name}: the main-study export keeps complete examinations only, but these hold some of their requests: "
                             + ", ".join(f"{p} (missing {len(m)})" for p, m in c["partial"].items()))
        out.append(c)
    return out[0], out[1]


@contextmanager
def _gateway_model_known(short, paid_note, panel_note, root=None, left_out_dir=None):
    gateway = gateway_name(short)
    if short in vm.PAID_MODELS:
        raise ValueError(f"{short!r} is already a paid model of the study")
    patches = [(vm, "PAID_MODELS", vm.PAID_MODELS + (short,)),
               (ct, "PAID_MODELS", ct.PAID_MODELS + (short,)), (ct, "MODELS", ct.OPEN_MODELS + (short,)), (ct, "PAID_NOTE", paid_note), (ct, "PANEL_NOTE", panel_note), (ct, "_SOURCES", {}),
               (tr, "MODELS", {short: gateway}), (tr, "GATEWAY", (short,)), (tr, "paid_left_out_path", lambda model: left_out_path(model, root, left_out_dir))]
    saved = [(mod, attr, getattr(mod, attr)) for mod, attr, _ in patches]
    had_name, old_name = short in va.PAID_MODEL_NAMES, va.PAID_MODEL_NAMES.get(short)
    for mod, attr, value in patches:
        setattr(mod, attr, value)
    va.PAID_MODEL_NAMES[short] = gateway
    try:
        yield
    finally:
        for mod, attr, value in saved:
            setattr(mod, attr, value)
        if had_name:
            va.PAID_MODEL_NAMES[short] = old_name
        else:
            va.PAID_MODEL_NAMES.pop(short, None)


def build_model(short, root=None, left_out_dir=None):
    gateway = gateway_name(short)
    check_sources([short], root, left_out_dir)
    counts = source_counts(short, root)
    print(f"{short} ({gateway}): the exports of the model")
    for c in counts:
        for line in counts_lines(c):
            print(line)
    paid_note, panel_note = session_notes(short, root)
    with _gateway_model_known(short, paid_note, panel_note, root, left_out_dir):
        with ct._redirected(root):
            t = tr.build_tables(root=str(_root(root)))
        cue = ct.build((short,), root)
    if t["transitions"][short].empty:
        raise ValueError(f"{short}: no examination holds both OC and OW at FULL or at PARTIAL, so there is no transition table")
    return {"transitions": t["transitions"][short], "side_by_side": t["side_by_side"], "paid": t["paid"][short], "skipped": t["skipped"], "counts": counts,
            "cue": cue[f"{ct.TABLE_PREFIX}{short}.csv"], "cue_summary": cue[f"{ct.TABLE_PREFIX}summary.csv"], "notes": (paid_note, panel_note)}


def symlinked_paths(out_dir, names, root=None):
    out = Path(os.path.abspath(out_dir))
    base = Path(os.path.abspath(_root(root)))
    try:
        parts = out.relative_to(base).parts
    except ValueError:
        parts = ()
    bad, cur = [], base
    for part in parts:
        cur = cur / part
        if cur.is_symlink():
            bad.append(cur)
    return bad + [out / n for n in names if (out / n).is_symlink()]


def immutable_targets(out_dir, names):
    flag = stat.UF_IMMUTABLE | getattr(stat, "SF_IMMUTABLE", 0)
    return [Path(out_dir) / n for n in names if (Path(out_dir) / n).exists() and getattr(os.stat(Path(out_dir) / n), "st_flags", 0) & flag]


def _check_targets(out, names, root=None):
    linked = symlinked_paths(out, names, root)
    if linked:
        raise PermissionError("nothing was written: a result table is never written through a symbolic link; these paths are links: " + ", ".join(str(p) for p in linked))
    locked = immutable_targets(out, names)
    if locked:
        raise PermissionError("nothing was written: these target files already exist and carry the immutable flag: " + ", ".join(str(p) for p in locked))


def _write(files, out):
    out.mkdir(parents=True, exist_ok=True)
    for n, df in files.items():
        df.to_csv(out / n, index=False)
    print("wrote " + ", ".join(str(out / n) for n in files))


def _print_model(m):
    for lv in tr.LEVELS:
        row = m["transitions"][m["transitions"].level == lv]
        for _, r in row.iterrows():
            cells = ", ".join(f"{k} {int(r[k])}" for k in (f"{a}_{b}" for a in tr.STATES for b in tr.STATES))
            print(f"  transitions OC -> OW at {lv}, n {int(r['n'])}: {cells}")
    for s in m["skipped"]:
        print("  " + s)
    p = m["paid"]
    print(f"  FULL rows from the panel's own cells: {p['n']} complete examinations" + (f"; left out: {', '.join(p['left_out'])}" if p["left_out"] else "; none left out"))
    print(f"  session notes: {m['notes'][0]} | {m['notes'][1]}")
    for _, r in m["cue_summary"].iterrows():
        print(ct._show(r))


def tables(short, out_dir=None, root=None, left_out_dir=None):
    names = output_names(short)
    out = Path(out_dir) if out_dir is not None else default_out_dir(root)
    _check_targets(out, names, root)
    m = build_model(short, root, left_out_dir)
    files = dict(zip(names, [m["transitions"], m["cue"]]))
    _print_model(m)
    _write(files, out)
    return files


def _as_text(df):
    return pd.read_csv(io.StringIO(df.to_csv(index=False)), dtype=str, keep_default_na=False)


def carried_blocks(shorts, carried_dir=None, root=None):
    folder = Path(carried_dir) if carried_dir is not None else default_out_dir(root)
    out = {s: {} for s in shorts}
    for key, name, columns, label in (("levels", CARRIED_LEVELS, LEVELS_COLUMNS, lambda s: CARRIED_NAMES[s]), ("summary", CARRIED_SUMMARY, list(ct.SUMMARY_COLUMNS), lambda s: s)):
        path = folder / name
        if not path.is_file():
            raise FileNotFoundError(f"source file missing, nothing was read or written: {path}")
        table = pd.read_csv(path, dtype=str, keep_default_na=False)
        if list(table.columns) != columns:
            raise ValueError(f"{name} has the columns {list(table.columns)}, expected {columns}")
        for s in shorts:
            rows = table[table["model"] == label(s)].reset_index(drop=True)
            if rows.empty:
                raise ValueError(f"{name} has no rows for {s} ({label(s)})")
            out[s][key] = rows
    return out


def summary(shorts=None, out_dir=None, root=None, left_out_dir=None, carried_dir=None):
    shorts = list(STUDY_MODELS) if shorts is None else list(shorts)
    if not shorts:
        raise ValueError("no model named")
    if len(set(shorts)) != len(shorts):
        raise ValueError(f"a model is named twice: {shorts}")
    carried = [s for s in shorts if s in CARRIED_NAMES]
    built = [s for s in shorts if s not in CARRIED_NAMES]
    unknown = [s for s in built if s not in GATEWAY_MODELS]
    if unknown:
        raise ValueError(f"unknown model {unknown[0]!r}; the models are {(*CARRIED_NAMES, *GATEWAY_MODELS)}")
    names = [SUMMARY_NAME, LEVELS_NAME]
    out = Path(out_dir) if out_dir is not None else default_out_dir(root)
    _check_targets(out, names, root)
    if built:
        check_sources(built, root, left_out_dir)
    rows = carried_blocks(carried, carried_dir, root) if carried else {}
    levels, cues = [], []
    for s in shorts:
        if s in CARRIED_NAMES:
            levels.append(rows[s]["levels"])
            cues.append(rows[s]["summary"])
            print(f"{s} ({CARRIED_NAMES[s]}): {len(rows[s]['levels'])} rows of {CARRIED_LEVELS} and {len(rows[s]['summary'])} rows of {CARRIED_SUMMARY}, copied unchanged")
            continue
        m = build_model(s, root, left_out_dir)
        _print_model(m)
        levels.append(_as_text(m["side_by_side"]))
        cues.append(_as_text(m["cue_summary"]))
    files = {SUMMARY_NAME: pd.concat(cues, ignore_index=True), LEVELS_NAME: pd.concat(levels, ignore_index=True)}
    _write(files, out)
    return files


def cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("tables", help="write vm_transitions_<SHORT>.csv and vm_cue_transitions_<SHORT>.csv")
    t.add_argument("short", metavar="SHORT", choices=tuple(GATEWAY_MODELS))
    s = sub.add_parser("summary", help=f"write {SUMMARY_NAME} and {LEVELS_NAME} for the models named (default the seven models of the study)")
    s.add_argument("shorts", metavar="SHORT", nargs="*")
    s.add_argument("--carried-dir", default=None, help=f"folder of {CARRIED_LEVELS} and {CARRIED_SUMMARY}, whose rows of gemma, qwen, opus and luna are copied (default data/tables)")
    for x in (t, s):
        x.add_argument("--out-dir", default=None, help="folder for the result tables (default data/tables)")
        x.add_argument("--left-out-dir", default=None, help="folder of the left-out lists vm_paid_<SHORT>_left_out.csv (default data/tables)")
    args = p.parse_args(argv)
    if args.command == "summary":
        bad = [m for m in args.shorts if m not in CARRIED_NAMES and m not in GATEWAY_MODELS]
        if bad:
            p.error(f"unknown model {bad[0]!r}; the models are {(*CARRIED_NAMES, *GATEWAY_MODELS)}")
    try:
        if args.command == "tables":
            tables(args.short, args.out_dir, left_out_dir=args.left_out_dir)
        else:
            summary(args.shorts or None, args.out_dir, left_out_dir=args.left_out_dir, carried_dir=args.carried_dir)
    except (ValueError, FileNotFoundError, PermissionError) as e:
        refuse(str(e))


if __name__ == "__main__":
    cli()
