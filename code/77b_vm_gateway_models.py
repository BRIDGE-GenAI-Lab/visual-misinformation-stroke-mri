import argparse
import importlib.util
import json
import math
import os
import shutil
import stat
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import robust_arms as arms
import stats_soop as st
import vm_arms as vm


def _load_by_path(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


conf = _load_by_path("confirm_analysis_for_gateway_models", "25_confirm_analysis.py")
va = _load_by_path("vm_analysis_for_gateway_models", "77_vm_analysis.py")
pe = _load_by_path("vm_paid_export_for_gateway_models", "78_vm_paid_export.py")

STUDY_ROOT = Path(HERE).parent
GATEWAY_MODELS = {"luna6": "gpt-6-luna", "terra61": "gpt-6.1-terra", "sol62": "gpt-6.2-sol", "sonnet55": "claude-sonnet-5-5"}
RAW_TAG = "vmd_gateway"
ARM_TAG = {"confirm": f"{RAW_TAG}_confirm", "panel": f"{RAW_TAG}_panel"}
MAIN_TAG = "confirm"
PANEL_TAG = "vm_paid_panel"
EXPORT_FIELDS = tuple(pe.FIELDS)
CUT_OFF_TOKENS = 4000
NON_BUDGET_SHARE = 0.05
STOP_MARK = "NO" + "-" + "GO"
IN_FLIGHT = 4
MAIN_PROFILE = "option-d"
PAID_SUFFIXES = ("", "_cued", "_counts", "_channel", "_left_out")
assert not set(GATEWAY_MODELS) & set(vm.PAID_MODELS), "a short name must not be the name of another paid model of the study"
assert len(set(GATEWAY_MODELS.values())) == len(GATEWAY_MODELS)


def gateway_name(short):
    if short not in GATEWAY_MODELS:
        raise ValueError(f"unknown model {short!r}; the gateway models are {tuple(GATEWAY_MODELS)}")
    return GATEWAY_MODELS[short]


def _root(root=None):
    return Path(root if root is not None else STUDY_ROOT)


def _arm(arm):
    if arm not in ARM_TAG:
        raise ValueError(f"unknown arm {arm!r}; the arms are {tuple(ARM_TAG)}")
    return arm


def raw_path(short, arm, root=None):
    return _root(root) / "output" / "model_replies" / f"raw_{gateway_name(short)}_soop_{ARM_TAG[_arm(arm)]}.jsonl"


def export_path(short, arm, root=None):
    gateway_name(short)
    tag = MAIN_TAG if _arm(arm) == "confirm" else PANEL_TAG
    return _root(root) / "output" / "model_replies" / f"soop_{tag}_{short}.jsonl"


def manifest_path(arm, root=None):
    if _arm(arm) == "confirm":
        return _root(root) / "output" / "images" / "confirm_sealed" / "manifest_opus.jsonl"
    return _root(root) / "output" / "vm" / "paid_panel" / "manifest.jsonl"


def status_path(short, root=None):
    gateway_name(short)
    return _root(root) / "output" / "intermediate" / f"confirm_{short}_status.json"


def default_out_dir(root=None):
    return _root(root) / "data" / "tables"


def main_names(short):
    gateway_name(short)
    return [f"analysis_confirm_{short}.json", f"descriptive_confirm_{short}.csv", f"secondary_confirm_{short}.csv", f"coverage_confirm_{short}_PARTIAL.csv"]


def paid_names(short):
    gateway_name(short)
    return [f"vm_paid_{short}{suffix}.csv" for suffix in PAID_SUFFIXES]


def _is_immutable(path):
    flag = stat.UF_IMMUTABLE | getattr(stat, "SF_IMMUTABLE", 0)
    return Path(path).exists() and bool(getattr(os.stat(path), "st_flags", 0) & flag)


def _symlinked(paths, root=None):
    base = Path(os.path.abspath(_root(root)))
    bad = []
    for p in paths:
        p = Path(os.path.abspath(p))
        if p.is_symlink():
            bad.append(p)
        try:
            parts = p.parent.relative_to(base).parts
        except ValueError:
            parts = ()
        cur = base
        for part in parts:
            cur = cur / part
            if cur.is_symlink() and cur not in bad:
                bad.append(cur)
    return bad


def _guard(paths, force, root=None):
    paths = [Path(p) for p in paths]
    linked = _symlinked(paths, root)
    if linked:
        raise PermissionError("nothing was written: a result file is never written through a symbolic link; these paths are links: " + ", ".join(str(p) for p in linked))
    locked = [p for p in paths if _is_immutable(p)]
    if locked:
        raise PermissionError("nothing was written: these target files already exist and carry the immutable flag: " + ", ".join(str(p) for p in locked))
    present = [p for p in paths if p.exists()]
    if present and not force:
        raise PermissionError("nothing was written: these target files already exist (give --force to replace them): " + ", ".join(str(p) for p in present))


def _json_lines(path):
    out = []
    with open(path) as fh:
        for no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{Path(path).name} line {no} is not valid JSON ({e.msg})") from e
            if not isinstance(obj, dict):
                raise ValueError(f"{Path(path).name} line {no} is not a JSON object")
            out.append(obj)
    return out


def _manifest_ids(path):
    ids = []
    for r in _json_lines(path):
        if not isinstance(r.get("id"), str):
            raise ValueError(f"a line of {Path(path).name} has no id")
        ids.append(r["id"])
    return ids


def _reasoning_tokens(row, raw_name):
    v = row.get("reasoning_tokens")
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
        raise ValueError(f"the row {row.get('id')} of {raw_name} has reasoning_tokens {v!r}, which is neither a non-negative number nor null")
    return v


def _number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _is_empty(reply):
    return reply is None or (isinstance(reply, str) and not reply.strip())


def read_raw(short, arm, root=None):
    name = gateway_name(short)
    raw, manifest = raw_path(short, arm, root), manifest_path(arm, root)
    if not raw.exists():
        raise FileNotFoundError(f"{raw} does not exist")
    if not manifest.exists():
        raise FileNotFoundError(f"{manifest} does not exist")
    want = _manifest_ids(manifest)
    if not want:
        raise ValueError(f"{manifest.name} holds no ids")
    lines = _json_lines(raw)
    rows = []
    for r in lines:
        miss = [k for k in (*EXPORT_FIELDS, "n_new_tokens") if k not in r]
        if miss:
            raise ValueError(f"the row {r.get('id')} of {raw.name} has no field {', '.join(miss)}")
        if not isinstance(r["id"], str):
            raise ValueError(f"a row of {raw.name} has an id that is not text: {r['id']!r}")
        if r["model"] != name:
            raise ValueError(f"the row {r['id']} of {raw.name} names model {r['model']}, expected {name}")
        rows.append({**{k: r[k] for k in EXPORT_FIELDS}, "n_output_tokens": r["n_new_tokens"], "reasoning_tokens": _reasoning_tokens(r, raw.name)})
    have = {r["id"] for r in lines}
    outside = sorted(have - set(want))
    if outside:
        raise ValueError(f"{raw.name} holds {len(outside)} id(s) that are not in {manifest.name}, for example {outside[0]}")
    if len(have) != len(lines):
        seen, twice = set(), []
        for r in lines:
            if r["id"] in seen and r["id"] not in twice:
                twice.append(r["id"])
            seen.add(r["id"])
        raise ValueError(f"{raw.name} holds {len(lines) - len(have)} row(s) with an id that occurs twice, for example {twice[0]}")
    planned = list(dict.fromkeys(i.split("|")[0] for i in want))
    need = {p: [i for i in want if i.split("|")[0] == p] for p in planned}
    complete = [p for p in planned if all(i in have for i in need[p])]
    partial = {p: [i for i in need[p] if i not in have] for p in planned if any(i in have for i in need[p]) and p not in complete}
    never = [p for p in planned if p not in complete and p not in partial]
    return dict(rows=rows, n_raw=len(lines), planned=planned, need=need, complete=complete, partial=partial, never=never, raw=lines, name=name, raw_path=raw)


def _is_cut_off(row):
    tokens = row["n_output_tokens"]
    return bool(row["truncated"]) or (_number(tokens) and tokens >= CUT_OFF_TOKENS)


def counts_text(rows, label):
    flag = sum(bool(r["truncated"]) for r in rows)
    tokens = sum(_number(r["n_output_tokens"]) and r["n_output_tokens"] >= CUT_OFF_TOKENS for r in rows)
    either = sum(bool(_is_cut_off(r)) for r in rows)
    empty = sum(_is_empty(r["reply"]) for r in rows)
    no_tokens = sum(not _number(r["n_output_tokens"]) for r in rows)
    return (f"cut-off replies among the {len(rows)} {label}: by the truncated flag {flag}, by {CUT_OFF_TOKENS} output tokens or more {tokens}, either {either}; empty replies {empty}; "
            f"rows without a numeric output-token count {no_tokens}")


def cost_text(raw_rows):
    numeric = [r["cost"] for r in raw_rows if _number(r["cost"])]
    return f"total cost {sum(numeric):.4f} USD over {len(numeric)} rows with a cost; rows with a null or unreadable cost {len(raw_rows) - len(numeric)}"


def _print_examinations(rd, arm):
    what = "planned" if arm == "confirm" else "in the manifest"
    print(f"{len(rd['planned'])} examinations {what}: {len(rd['complete'])} complete, {len(rd['partial'])} partial, {len(rd['never'])} never started; ids not in the manifest 0; duplicate ids 0")
    if rd["partial"]:
        print("partial examinations: " + ", ".join(f"{p} (missing {len(m)})" for p, m in rd["partial"].items()))


def export_confirm(short, root=None, force=False):
    gateway_name(short)
    out, status_file = export_path(short, "confirm", root), status_path(short, root)
    _guard([out, status_file], force, root)
    rd = read_raw(short, "confirm", root)
    keep = set(rd["complete"])
    rows = [r for r in rd["rows"] if r["id"].split("|")[0] in keep]
    started = {r["id"].split("|")[0] for r in rd["raw"]}
    incomplete = [p for p in rd["planned"] if p in started and p not in keep]
    empty = [p for p in incomplete if any(r["id"].split("|")[0] == p and _is_empty(r["reply"]) for r in rd["raw"])]
    other = [p for p in incomplete if p not in empty]
    allowance = IN_FLIGHT if rd["never"] else 0
    non_budget = len(empty) + max(0, len(other) - allowance)
    over = non_budget / len(rd["planned"]) > NON_BUDGET_SHARE
    status = {"status": f"more than 5% of the planned examinations were dropped for reasons other than the budget ({non_budget} of {len(rd['planned'])})" if over else "ok",
              "complete": len(rd["complete"]), "planned": len(rd["planned"]), "non_budget_dropped": non_budget}
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    status_file.parent.mkdir(parents=True, exist_ok=True)
    with open(status_file, "w") as f:
        json.dump(status, f, indent=1)
    print(f"export-confirm {short} ({rd['name']}): {rd['n_raw']} rows read, {len(rows)} exported (complete examinations only) -> {out}")
    _print_examinations(rd, "confirm")
    print(f"examinations never started: {len(rd['never'])}; started but incomplete: {len(incomplete)} (empty first reply: {empty}; other, in flight at a stop or a request that got an error: {other})")
    print(f"dropped for reasons other than the budget stop: {non_budget} of {len(rd['planned'])} planned; status {status['status']!r} -> {status_file}")
    print(cost_text(rd["rows"]))
    print(counts_text(rd["rows"], "rows read"))
    print(counts_text(rows, "rows exported"))
    print(f"rows with a reasoning-token count: {sum(r['reasoning_tokens'] is not None for r in rows)} of the {len(rows)} rows exported")
    return rows


def export_panel(short, root=None, force=False):
    gateway_name(short)
    out = export_path(short, "panel", root)
    _guard([out], force, root)
    rd = read_raw(short, "panel", root)
    rows = rd["rows"]
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"export-panel {short} ({rd['name']}): {len(rows)} rows exported of {rd['n_raw']} raw rows -> {out}")
    _print_examinations(rd, "panel")
    print(cost_text(rows))
    print(counts_text(rows, "rows exported"))
    print(f"rows with a reasoning-token count: {sum(r['reasoning_tokens'] is not None for r in rows)}")
    return rows


@contextmanager
def _redirected(root):
    if root is None:
        yield
        return
    root = Path(root)
    saved = [(vm, "ROOT", vm.ROOT), (arms, "ROOT", arms.ROOT), (st, "HERE", st.HERE)]
    vm.ROOT = arms.ROOT = root
    st.HERE = str(root / "code")
    try:
        yield
    finally:
        for mod, attr, value in saved:
            setattr(mod, attr, value)


@contextmanager
def _paid_reader_knows(short, out_dir):
    gateway = gateway_name(short)
    out = Path(out_dir)
    saved_models, saved_names = vm.PAID_MODELS, dict(va.PAID_MODEL_NAMES)
    funcs = dict(zip(PAID_SUFFIXES, ("paid_results_csv", "paid_cued_csv", "paid_counts_csv", "paid_channel_csv", "paid_left_out_csv")))
    saved_funcs = {n: getattr(vm, n) for n in funcs.values()}
    vm.PAID_MODELS = saved_models + (short,)
    va.PAID_MODEL_NAMES[short] = gateway
    for suffix, fname in funcs.items():
        old = saved_funcs[fname]
        setattr(vm, fname, lambda model, old=old, suffix=suffix: out / f"vm_paid_{model}{suffix}.csv" if model == short else old(model))
    try:
        yield
    finally:
        vm.PAID_MODELS = saved_models
        va.PAID_MODEL_NAMES.clear()
        va.PAID_MODEL_NAMES.update(saved_names)
        for fname, func in saved_funcs.items():
            setattr(vm, fname, func)


def _check_sealed():
    from freeze_check import verify_final
    print("sealed files:", verify_final(full=False))


def _run_script(filename, args, stage):
    path = os.path.join(HERE, filename)
    with open(path) as f:
        source = f.read()
    fake = os.path.join(stage, "code", filename)
    namespace = {"__name__": "__main__", "__file__": fake}
    saved_argv, saved_path = sys.argv, list(sys.path)
    sys.argv = [fake, *args]
    try:
        exec(compile(source, path, "exec"), namespace)
    finally:
        sys.argv = saved_argv
        sys.path[:] = saved_path


def _need_files(short, root, *kinds):
    wanted = {"confirm": (export_path(short, "confirm", root), "export-confirm"), "panel": (export_path(short, "panel", root), "export-panel"),
              "status": (status_path(short, root), "export-confirm")}
    for kind in kinds:
        path, command = wanted[kind]
        if not path.exists():
            raise FileNotFoundError(f"{path} does not exist; run `77b_vm_gateway_models.py {command} {short}` first")


def run_main(short, out_dir=None, root=None, force=False):
    gateway = gateway_name(short)
    names = main_names(short)
    out = Path(out_dir) if out_dir is not None else default_out_dir(root)
    _guard([out / n for n in names], force, root)
    _need_files(short, root, "confirm", "status")
    base = _root(root)
    with open(status_path(short, root)) as f:
        status_in = json.load(f)
    contents = {}
    with _redirected(root):
        _check_sealed()
        meta = pd.read_csv(base / "output" / "intermediate" / f"{MAIN_TAG}_manifest.csv", dtype=str)
        with open(export_path(short, "confirm", root)) as f:
            lines = [json.loads(s) for s in f]
        ids = [r["id"] for r in lines]
        if len(ids) != len(set(ids)) or meta.id.duplicated().any() or not set(ids) <= set(meta.id):
            raise ValueError("duplicate or unmatched output/metadata IDs")
        d = st.load_cells(short, MAIN_TAG)
        if len(d) != len(lines):
            raise ValueError("metadata join changed row count")
        if "model" not in d.columns or (d["model"] != gateway).any():
            bad = sorted(set(d["model"]) - {gateway}) if "model" in d.columns else ["(no model field)"]
            raise ValueError(f"the model field of the output lines is {bad}, expected {gateway!r}")
        if status_in.get("status") != "ok":
            res = {"status": f"not analysed: {status_in.get('status')}"}
        else:
            try:
                res = conf.analyse(d, MAIN_PROFILE)
                res["status"] = res.get("status", "analysed")
            except ValueError as e:
                if not str(e).startswith(STOP_MARK):
                    raise
                res = {"status": "not analysed: " + str(e).removeprefix(STOP_MARK + ":").strip()}
        if res["status"] != "analysed":
            print(f"{short}: the analysis of the families stops here: {res['status']}")
        contents[names[0]] = json.dumps({"models": {short: res}}, indent=2, allow_nan=False, default=str).encode()
        with tempfile.TemporaryDirectory(prefix="vm_gateway_stage_") as stage:
            integrity = Path(stage) / "output" / "intermediate" / f"{MAIN_TAG}_integrity.json"
            integrity.parent.mkdir(parents=True)
            source = base / "output" / "intermediate" / f"{MAIN_TAG}_integrity.json"
            if not source.exists():
                raise FileNotFoundError(f"{source} does not exist")
            shutil.copyfile(source, integrity)
            for script, args, fname in (("35_descriptive_tables.py", [MAIN_TAG, short], names[1]), ("36_secondary_contrasts.py", [MAIN_TAG, short], names[2]),
                                        ("37_marker_coverage.py", [MAIN_TAG, short, "PARTIAL"], names[3])):
                _run_script(script, args, stage)
                made = Path(stage) / "data" / "tables" / fname
                if not made.exists():
                    raise ValueError(f"{script} did not write {fname}")
                contents[fname] = made.read_bytes()
    print(json.dumps({"models": {short: res}}, indent=2, allow_nan=False, default=str))
    out.mkdir(parents=True, exist_ok=True)
    written = {}
    for n in names:
        (out / n).write_bytes(contents[n])
        written[n] = out / n
    print("wrote " + ", ".join(str(p) for p in written.values()))
    return written


def run_paid(short, out_dir=None, root=None, force=False):
    gateway_name(short)
    names = paid_names(short)
    out = Path(out_dir) if out_dir is not None else default_out_dir(root)
    _guard([out / n for n in names], force, root)
    _need_files(short, root, "confirm", "panel")
    with _redirected(root):
        _check_sealed()
        with _paid_reader_knows(short, out):
            va.run_paid(short)
    return {n: out / n for n in names}


def cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    helps = {"export-confirm": "write output/model_replies/soop_confirm_<SHORT>.jsonl and the status file from the raw file",
             "export-panel": "write output/model_replies/soop_vm_paid_panel_<SHORT>.jsonl from the raw file",
             "main": "write the main-study analysis of one model", "paid": "write the five panel tables of one model"}
    for command, text in helps.items():
        s = sub.add_parser(command, help=text)
        s.add_argument("short", metavar="SHORT", choices=tuple(GATEWAY_MODELS))
        s.add_argument("--force", action="store_true", help="replace result files that exist (a file with the immutable flag is never replaced)")
        if command in ("main", "paid"):
            s.add_argument("--out-dir", default=None, help="folder for the result tables (default data/tables)")
    args = p.parse_args(argv)
    try:
        if args.command == "export-confirm":
            export_confirm(args.short, force=args.force)
        elif args.command == "export-panel":
            export_panel(args.short, force=args.force)
        elif args.command == "main":
            run_main(args.short, args.out_dir, force=args.force)
        else:
            run_paid(args.short, args.out_dir, force=args.force)
    except (ValueError, FileNotFoundError, PermissionError) as e:
        sys.exit("REFUSED: " + str(e))


if __name__ == "__main__":
    cli()
