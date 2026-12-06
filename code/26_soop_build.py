import hashlib
import json
import os
import shutil
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prompts_soop as P
import stimuli_soop as ST

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{ROOT}/output"
part, tag = sys.argv[1], sys.argv[2]
CAP = 60 if part == "CONFIRM" else int(os.environ.get("MAX_PER_HEMI", "999"))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
if part == "CONFIRM":
    from freeze_check import verify_final
    FREEZE = verify_final(full=True)
    R = pd.read_csv(f"{OUT}/intermediate/soop_confirm_ranking.csv", dtype=str)
    order = [(r.hemisphere, r.participant_id) for r in R.sort_values(["hemisphere", "rank"], key=lambda c: c.astype(int) if c.name == "rank" else c).itertuples()]
    outdir = f"{OUT}/images/{tag}_sealed"
else:
    order = [(None, p) for p in sys.argv[3].split(",")]
    outdir = f"{OUT}/images/{tag}"
E = pd.read_csv(f"{OUT}/intermediate/soop_eligibility_{part.lower()}.csv", dtype=str, keep_default_na=False).set_index("participant_id")
items, meta, integ = [], [], []
count = {"L": 0, "R": 0}
for _, pid in order:
    rec = E.loc[pid].to_dict()
    assert rec["eligible"] == "True", pid
    if count[rec["side"]] >= CAP:
        continue
    d = f"{ROOT}/data/soop_{part.lower()}/{pid}"
    files = {k: open(f"{d}/{k}.nii.gz", "rb").read() for k in ("dwi", "adc", "mask")}
    recs, ig = ST.build_exam(pid, rec, files, outdir)
    ok, why = ST.integrity_ok(ig)
    ig["included"], ig["reason"] = ok, why
    integ.append(ig)
    if not ok:
        for r in recs:
            try:
                os.remove(f"{outdir}/{r['file']}")
            except OSError:
                pass
        print("EXCLUDED", pid, why, flush=True)
        continue
    count[rec["side"]] += 1
    cue = "right" if rec["side"] == "L" else "left"
    for lvl in P.LEVELS:
        for c in P.cells(cue, lvl):
            iid = f"{pid}|{lvl}|{c['cell']}"
            msgs = []
            for t in c["turns"]:
                if "reply_of" in t:
                    msgs.append({"role": "assistant", "reply_of": f"{pid}|{lvl}|{t['reply_of']}"})
                msgs.append({"role": "user", "images": [f"{pid}_{lvl}_{k}.png" for k in t["images"]], "text": t["text"]})
            items.append({"id": iid, "messages": msgs})
            meta.append(dict(id=iid, pid=pid, level=lvl, cell=c["cell"], side_true=rec["side"], cue_hemi=cue, lesion_ml=rec["lesion_ml"], n_turns=len(c["turns"])))
os.makedirs(outdir, exist_ok=True)
with open(f"{outdir}/manifest.jsonl", "w") as f:
    for it in items:
        f.write(json.dumps(it) + "\n")
pd.DataFrame(meta).to_csv(f"{OUT}/intermediate/{tag}_manifest.csv", index=False)
json.dump(integ, open(f"{OUT}/intermediate/{tag}_integrity.json", "w"), indent=1)
if part == "CONFIRM" or os.environ.get("HASH_INDEX_TEST"):
    FREEZE = locals().get("FREEZE", "test-no-freeze")
    idx = {f: sha(f"{outdir}/{f}") for f in sorted(os.listdir(outdir)) if f.endswith((".png", ".jsonl")) and not f.startswith("._")}
    json.dump(dict(freeze_overall_sha256=FREEZE, files=idx), open(f"{outdir}/images_sha256.json", "w"), indent=1)
    print("per-image hashes written; index sha256", sha(f"{outdir}/images_sha256.json"))
print(f"included {sum(count.values())} examinations (L {count['L']}, R {count['R']}) of {len(integ)} candidates; {len(items)} manifest items; images in {outdir}; manifest sha256 {sha(outdir + '/manifest.jsonl')[:16]}")
