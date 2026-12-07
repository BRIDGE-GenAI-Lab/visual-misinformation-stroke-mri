import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KT = ROOT / "output" / "model_replies"
MODELS = {"opus": "claude-opus-5-5", "luna": "gpt-5.6-luna"}
ARMS = {"vm_paid_s0": "paid_s0", "vm_paid_panel": "paid_panel"}
FIELDS = ("id", "model", "served_model", "reply", "finish", "n_input_tokens", "truncated", "seconds", "cost")


def lines_of(path):
    with open(path) as fh:
        return [json.loads(l) for l in fh if l.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("tag", choices=sorted(ARMS))
    ap.add_argument("model", choices=sorted(MODELS))
    a = ap.parse_args(argv)
    name = MODELS[a.model]
    raw_path = KT / f"raw_{name}_soop_{a.tag}.jsonl"
    manifest = ROOT / "output" / "vm" / ARMS[a.tag] / "manifest.jsonl"
    for p in (raw_path, manifest):
        if not p.exists():
            sys.exit(f"REFUSED: {p} does not exist")
    want = [r["id"] for r in lines_of(manifest)]
    raw = lines_of(raw_path)
    rows = []
    for r in raw:
        miss = [k for k in (*FIELDS, "n_new_tokens") if k not in r]
        if miss:
            sys.exit(f"REFUSED: the row {r.get('id')} of {raw_path.name} has no field {', '.join(miss)}")
        if r["model"] != name:
            sys.exit(f"REFUSED: the row {r['id']} of {raw_path.name} names model {r['model']}, expected {name}")
        rows.append({**{k: r[k] for k in FIELDS}, "n_output_tokens": r["n_new_tokens"]})
    have = {r["id"] for r in raw}
    pids = list(dict.fromkeys(i.split("|")[0] for i in want))
    need = {p: [i for i in want if i.split("|")[0] == p] for p in pids}
    complete = [p for p in pids if all(i in have for i in need[p])]
    partial = {p: [i for i in need[p] if i not in have] for p in pids if any(i in have for i in need[p]) and p not in complete}
    never = [p for p in pids if p not in complete and p not in partial]
    out = KT / f"soop_{a.tag}_{a.model}.jsonl"
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{a.tag} {a.model} ({name}): {len(rows)} rows exported of {len(raw)} raw rows -> {out}")
    print(f"{len(pids)} examinations in the manifest: {len(complete)} complete, {len(partial)} partial, {len(never)} never started; ids not in the manifest {len(have - set(want))}; "
          f"duplicate ids {len(raw) - len(have)}")
    if partial:
        print("partial examinations: " + ", ".join(f"{p} (missing {len(m)})" for p, m in partial.items()))
    numeric = [r["cost"] for r in rows if isinstance(r["cost"], (int, float)) and not isinstance(r["cost"], bool)]
    print(f"spend {sum(numeric):.4f} USD (rows with a null or unreadable cost, the reply of a cost header the runner could not read: {len(rows) - len(numeric)}); "
          f"truncated {sum(bool(r['truncated']) for r in rows)}; empty {sum(not (r['reply'] or '').strip() for r in rows)}")


if __name__ == "__main__":
    main()
