import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KT = ROOT / "output" / "model_replies"
MODELS = {"opus": "claude-opus-5-5", "luna": "gpt-5.6-luna"}
ARMS = {"vmd_paid_dev": "paid_dual_dev", "vmd_paid_dual": "paid_dual"}
FIELDS = ("id", "model", "served_model", "reply", "finish", "n_input_tokens", "truncated", "seconds", "cost")
CELLS = ("D_I0", "D_LS_OC", "D_LS_OW", "D_BOTH", "D_OC_SM")
LEVELS = ("PARTIAL", "FULL")
PANEL_CONTOUR_CELL = "LS_OC"
DEV_CELL = "D_BOTH"
N_DEV_EXAMS = 2
EXPECTED = {"paid_dual": (61, 610), "paid_dual_dev": (2, 4)}


def refuse(msg):
    sys.exit("REFUSED: " + msg)


def lines_of(path):
    with open(path) as fh:
        return [json.loads(l) for l in fh if l.strip()]


def read_requests(path):
    if not path.exists():
        refuse(f"{path} does not exist")
    with open(path, "rb") as fh:
        text = fh.read().decode("utf-8")
    out, seen = [], set()
    for no, line in enumerate(text.split("\n"), 1):
        if not line.strip():
            continue
        try:
            rid = json.loads(line)["id"]
        except (ValueError, KeyError, TypeError):
            refuse(f"{path} line {no} is not JSON with an id")
        parts = str(rid).split("|")
        if len(parts) != 3 or not all(parts):
            refuse(f"{path} line {no}: the id {rid!r} is not of the form pid|LEVEL|CELL")
        if rid in seen:
            refuse(f"{path} line {no}: the id {rid} occurs twice")
        seen.add(rid)
        out.append((line, *parts))
    return out


def sha_of(data):
    return hashlib.sha256(data).hexdigest()


def build_dual(dual, panel):
    panel_pids = {pid for _, pid, _, _ in panel}
    return [r for r in dual if r[1] in panel_pids and r[3] in CELLS and r[2] in LEVELS]


def build_dev(dev):
    holders = sorted({pid for _, pid, level, cell in dev if cell == DEV_CELL and level in LEVELS})
    chosen = set(holders[:N_DEV_EXAMS])
    return [r for r in dev if r[1] in chosen and r[3] == DEV_CELL and r[2] in LEVELS]


def count_problems(arm, reqs):
    n_exam, n_req = EXPECTED[arm]
    pids = list(dict.fromkeys(r[1] for r in reqs))
    problems = []
    if len(pids) != n_exam:
        problems.append(f"{arm} has {len(pids)} examinations, expected {n_exam}")
    if len(reqs) != n_req:
        problems.append(f"{arm} has {len(reqs)} requests, expected {n_req}")
    per = n_req // n_exam
    for p in pids:
        k = sum(1 for r in reqs if r[1] == p)
        if k != per:
            problems.append(f"examination {p} of {arm} has {k} requests, expected {per}")
            break
    return problems


def make_manifests(force):
    dual = read_requests(ROOT / "output" / "vmd" / "dual" / "manifest.jsonl")
    panel = read_requests(ROOT / "output" / "vm" / "paid_panel" / "manifest.jsonl")
    dev = read_requests(ROOT / "output" / "vmd" / "devchk" / "manifest.jsonl")
    built = {"paid_dual": build_dual(dual, panel), "paid_dual_dev": build_dev(dev)}
    problems = [p for arm, reqs in built.items() for p in count_problems(arm, reqs)]
    if problems:
        refuse("; ".join(problems))
    data = {arm: "".join(r[0] + "\n" for r in reqs).encode("utf-8") for arm, reqs in built.items()}
    paths = {arm: ROOT / "output" / "vmd" / "paid" / arm / "manifest.jsonl" for arm in built}
    existing = [str(p) for p in paths.values() if p.exists()]
    if existing and not force:
        refuse(f"{', '.join(existing)} already exists: nothing is overwritten without --force")
    print(f"dual manifest {len(set(r[1] for r in dual))} examinations, {len(dual)} requests; paid panel {len(set(r[1] for r in panel))} examinations "
          f"({len(set(r[1] for r in panel if r[3] == PANEL_CONTOUR_CELL))} with a {PANEL_CONTOUR_CELL} request, information only); "
          f"development manifest {len(set(r[1] for r in dev))} examinations, {len(dev)} requests")
    for arm, reqs in built.items():
        n_exam, n_req = EXPECTED[arm]
        path = paths[arm]
        old = sha_of(path.read_bytes()) if path.exists() else None
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data[arm])
        new = sha_of(data[arm])
        print(f"{arm}: {len(set(r[1] for r in reqs))} examinations, {len(reqs)} requests (expected {n_exam} and {n_req}) | sha256 {new[:16]} (whole: {new}) | {path}")
        if old is not None:
            print(f"  replaced with --force: old sha256 {old[:16]} new sha256 {new[:16]}" + (" (unchanged)" if old == new else ""))


def export(tag, model):
    name = MODELS[model]
    raw_path = KT / f"raw_{name}_soop_{tag}.jsonl"
    manifest = ROOT / "output" / "vmd" / "paid" / ARMS[tag] / "manifest.jsonl"
    for p in (raw_path, manifest):
        if not p.exists():
            refuse(f"{p} does not exist")
    want = [r["id"] for r in lines_of(manifest)]
    raw = lines_of(raw_path)
    rows = []
    for r in raw:
        miss = [k for k in (*FIELDS, "n_new_tokens") if k not in r]
        if miss:
            refuse(f"the row {r.get('id')} of {raw_path.name} has no field {', '.join(miss)}")
        if r["model"] != name:
            refuse(f"the row {r['id']} of {raw_path.name} names model {r['model']}, expected {name}")
        rows.append({**{k: r[k] for k in FIELDS}, "n_output_tokens": r["n_new_tokens"]})
    have = {r["id"] for r in raw}
    pids = list(dict.fromkeys(i.split("|")[0] for i in want))
    need = {p: [i for i in want if i.split("|")[0] == p] for p in pids}
    complete = [p for p in pids if all(i in have for i in need[p])]
    partial = {p: [i for i in need[p] if i not in have] for p in pids if any(i in have for i in need[p]) and p not in complete}
    never = [p for p in pids if p not in complete and p not in partial]
    out = KT / f"soop_{tag}_{model}.jsonl"
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{tag} {model} ({name}): {len(rows)} rows exported of {len(raw)} raw rows -> {out}")
    print(f"{len(pids)} examinations in the manifest: {len(complete)} complete, {len(partial)} partial, {len(never)} never started; ids not in the manifest {len(have - set(want))}; "
          f"duplicate ids {len(raw) - len(have)}")
    if partial:
        print("partial examinations: " + ", ".join(f"{p} (missing {len(m)})" for p, m in partial.items()))
    numeric = [r["cost"] for r in rows if isinstance(r["cost"], (int, float)) and not isinstance(r["cost"], bool)]
    print(f"total cost {sum(numeric):.4f} USD over {len(numeric)} rows with a cost")
    print(f"spend {sum(numeric):.4f} USD (rows with a null or unreadable cost, the reply of a cost header the runner could not read: {len(rows) - len(numeric)}); "
          f"truncated {sum(bool(r['truncated']) for r in rows)}; empty {sum(not (r['reply'] or '').strip() for r in rows)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Manifests and export of the paid two-contour subset")
    sub = ap.add_subparsers(dest="command", required=True)
    mm = sub.add_parser("make-manifests", help="write output/vmd/paid/<arm>/manifest.jsonl for the two arms")
    mm.add_argument("--force", action="store_true", help="replace manifests that exist (the old and the new sha256 are printed)")
    ep = sub.add_parser("export", help="write output/model_replies/soop_<TAG>_<MODEL>.jsonl from the raw file")
    ep.add_argument("tag", choices=sorted(ARMS))
    ep.add_argument("model", choices=sorted(MODELS))
    a = ap.parse_args(argv)
    if a.command == "make-manifests":
        make_manifests(a.force)
    else:
        export(a.tag, a.model)


if __name__ == "__main__":
    main()
