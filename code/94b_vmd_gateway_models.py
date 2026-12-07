import argparse
import importlib.util
import json
import math
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def _load_by_path(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


an = _load_by_path("vmd_analysis_for_gateway_models", "94_vmd_analysis.py")
pe = _load_by_path("vmd_paid_export_for_gateway_models", "98_vmd_paid_export.py")

STUDY_ROOT = Path(HERE).parent
RAW_TAG = "vmd_gateway"
GATEWAY_MODELS = {"luna6": "gpt-6-luna", "terra61": "gpt-6.1-terra", "sol62": "gpt-6.2-sol", "sonnet55": "claude-sonnet-5-5"}
TABLE_SUFFIXES = ("", "_counts", "_classes", "_position", "_transitions")
assert not set(GATEWAY_MODELS) & set(an.PAID_MODELS), "a short name must not be the name of another paid model of the study"
assert len(set(GATEWAY_MODELS.values())) == len(GATEWAY_MODELS)


def gateway_name(short):
    if short not in GATEWAY_MODELS:
        raise ValueError(f"unknown model {short!r}; the gateway models are {tuple(GATEWAY_MODELS)}")
    return GATEWAY_MODELS[short]


def refuse(msg):
    sys.exit("REFUSED: " + msg)


def _model_replies(root=None):
    return Path(root if root is not None else STUDY_ROOT) / "output" / "model_replies"


def raw_path(short, root=None):
    return _model_replies(root) / f"raw_{gateway_name(short)}_soop_{RAW_TAG}.jsonl"


def export_path(short, root=None):
    gateway_name(short)
    return _model_replies(root) / f"soop_{RAW_TAG}_dual_{short}.jsonl"


def manifest_path(root=None):
    return Path(root if root is not None else STUDY_ROOT) / "output" / "vmd" / "paid" / "paid_dual" / "manifest.jsonl"


def output_names(short):
    gateway_name(short)
    return [f"vm_dual_{short}{suffix}.csv" for suffix in TABLE_SUFFIXES]


def _json_lines(path):
    out = []
    with open(path) as fh:
        for no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                refuse(f"{path.name} line {no} is not valid JSON ({e.msg})")
            if not isinstance(obj, dict):
                refuse(f"{path.name} line {no} is not a JSON object")
            out.append(obj)
    return out


def _reasoning_tokens(row, raw_name):
    v = row.get("reasoning_tokens")
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
        refuse(f"the row {row.get('id')} of {raw_name} has reasoning_tokens {v!r}, which is neither a non-negative number nor null")
    return v


def export(short, root=None):
    name = gateway_name(short)
    raw, manifest = raw_path(short, root), manifest_path(root)
    for p in (raw, manifest):
        if not p.exists():
            refuse(f"{p} does not exist")
    want = []
    for r in _json_lines(manifest):
        if not isinstance(r.get("id"), str):
            refuse(f"a line of {manifest.name} has no id")
        want.append(r["id"])
    lines = _json_lines(raw)
    rows = []
    for r in lines:
        miss = [k for k in (*pe.FIELDS, "n_new_tokens") if k not in r]
        if miss:
            refuse(f"the row {r.get('id')} of {raw.name} has no field {', '.join(miss)}")
        if r["model"] != name:
            refuse(f"the row {r['id']} of {raw.name} names model {r['model']}, expected {name}")
        rows.append({**{k: r[k] for k in pe.FIELDS}, "n_output_tokens": r["n_new_tokens"], "reasoning_tokens": _reasoning_tokens(r, raw.name)})
    have = {r["id"] for r in lines}
    pids = list(dict.fromkeys(i.split("|")[0] for i in want))
    need = {p: [i for i in want if i.split("|")[0] == p] for p in pids}
    complete = [p for p in pids if all(i in have for i in need[p])]
    partial = {p: [i for i in need[p] if i not in have] for p in pids if any(i in have for i in need[p]) and p not in complete}
    never = [p for p in pids if p not in complete and p not in partial]
    out = export_path(short, root)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{short} ({name}): {len(rows)} rows exported of {len(lines)} raw rows -> {out}")
    print(f"{len(pids)} examinations in the manifest: {len(complete)} complete, {len(partial)} partial, {len(never)} never started; ids not in the manifest {len(have - set(want))}; "
          f"duplicate ids {len(lines) - len(have)}")
    if partial:
        print("partial examinations: " + ", ".join(f"{p} (missing {len(m)})" for p, m in partial.items()))
    numeric = [r["cost"] for r in rows if isinstance(r["cost"], (int, float)) and not isinstance(r["cost"], bool)]
    print(f"total cost {sum(numeric):.4f} USD over {len(numeric)} rows with a cost")
    print(f"spend {sum(numeric):.4f} USD (rows with a null or unreadable cost, the reply of a cost header the runner could not read: {len(rows) - len(numeric)}); "
          f"truncated {sum(bool(r['truncated']) for r in rows)}; empty {sum(not (r['reply'] or '').strip() for r in rows)}")
    print(f"rows with a reasoning-token count: {sum(r['reasoning_tokens'] is not None for r in rows)}")
    return rows


@contextmanager
def _reader_knows(short):
    gateway = gateway_name(short)
    saved_models, saved_path = an.PAID_MODELS, an.paid_reply_path
    had_name = short in an.PAID_GATEWAY_NAME
    old_name = an.PAID_GATEWAY_NAME.get(short)
    an.PAID_MODELS = saved_models + (short,)
    an.PAID_GATEWAY_NAME[short] = gateway
    an.paid_reply_path = lambda model: export_path(short, an.arms.ROOT) if model == short else saved_path(model)
    try:
        yield
    finally:
        an.PAID_MODELS = saved_models
        an.paid_reply_path = saved_path
        if had_name:
            an.PAID_GATEWAY_NAME[short] = old_name
        else:
            an.PAID_GATEWAY_NAME.pop(short, None)


def build(short, root=None):
    names = output_names(short)
    with _reader_knows(short):
        with an._redirected(root):
            frame = an.load_paid_replies(short)
            pids = sorted(set(frame["pid"]))
            flagged = an.flagged_examinations(pids)
        kept = set(pids) - flagged
        if not kept:
            raise ValueError("every examination is flagged: nothing would be left for the sensitivity analysis")
        restrictions = [(an.RESTRICTION_ALL, set(pids), 0), (an.RESTRICTION_FLAGGED, kept, len(flagged))]
        contrasts = an.contrast_table(frame, an.dual_specs(False, with_n=False), restrictions, an.INDICATORS, an.reading_dual)
        counts = pd.concat([an.counts_table(frame[frame["pid"].isin(keep)], name, n_out) for name, keep, n_out in restrictions], ignore_index=True)
        classes = pd.concat([an.classes_rows(frame[frame["pid"].isin(keep)], name, an.PAID_WORDINGS, audit=False) for name, keep, n_out in restrictions], ignore_index=True)
        position = pd.concat([an.position_rows(frame[frame["pid"].isin(keep)], name, n_out) for name, keep, n_out in restrictions], ignore_index=True)
        transitions = pd.concat([an.transition_rows(frame[frame["pid"].isin(keep)], name, n_out, an.PAID_WORDINGS) for name, keep, n_out in restrictions], ignore_index=True)
        files = dict(zip(names, [contrasts, counts, classes, position, transitions]))
        an._report(short, "dualpaid", files, frame, flagged)
    print(f"  {short} is read on its own, from {export_path(short, root).name} only; same-session cells only, so there is no agreement table")
    return files


def tables(short, out_dir=None, root=None):
    names = output_names(short)
    out = Path(out_dir) if out_dir is not None else an.default_out_dir(root)
    linked = an.symlinked_paths(out, names, root)
    if linked:
        raise PermissionError("nothing was written: a result table is never written through a symbolic link; these paths are links: " + ", ".join(str(p) for p in linked))
    locked = an.immutable_targets(out, names)
    if locked:
        raise PermissionError("nothing was written: these target files already exist and carry the immutable flag: " + ", ".join(str(p) for p in locked))
    files = build(short, root)
    out.mkdir(parents=True, exist_ok=True)
    for n, df in files.items():
        df.to_csv(out / n, index=False)
    print("wrote " + ", ".join(str(out / n) for n in files))
    return files


def cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export", help="write output/model_replies/soop_<RAW_TAG>_dual_<SHORT>.jsonl from the raw file")
    e.add_argument("short", metavar="SHORT", choices=tuple(GATEWAY_MODELS))
    t = sub.add_parser("tables", help="write the five tables vm_dual_<SHORT>*.csv")
    t.add_argument("short", metavar="SHORT", choices=tuple(GATEWAY_MODELS))
    t.add_argument("--out-dir", default=None, help="folder for the result tables (default data/tables)")
    args = p.parse_args(argv)
    try:
        if args.command == "export":
            export(args.short)
        else:
            tables(args.short, args.out_dir)
    except (ValueError, FileNotFoundError, PermissionError) as e:
        refuse(str(e))


if __name__ == "__main__":
    cli()
