import glob
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()


def verify_final(full=False):
    fm = f"{ROOT}/docs/protocol/freeze_manifest_FINAL.json"
    txt = f"{ROOT}/docs/protocol/FINAL_OVERALL_SHA256.txt"
    if not (os.path.exists(fm) and os.path.exists(txt)):
        sys.exit("REFUSED: freeze_manifest_FINAL.json or FINAL_OVERALL_SHA256.txt is missing (the approval and the final freeze come first)")
    man = json.load(open(fm))
    body = {k: v for k, v in man.items() if k != "overall_sha256"}
    overall = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    if overall != man.get("overall_sha256") or overall != open(txt).read().strip():
        sys.exit("REFUSED: the FINAL manifest does not match its recorded overall hash")
    empty = [g for g in ("docs", "code", "data", "external") if not man["files"].get(g)]
    if empty:
        sys.exit(f"REFUSED: freeze groups are empty: {empty}")
    bad = []
    for grp, files in man["files"].items():
        for p, h in files.items():
            path = os.path.expanduser(p) if p.startswith("~") else f"{ROOT}/{p}"
            if not os.path.exists(path) or sha(path) != h:
                bad.append(p)
    if bad:
        sys.exit(f"REFUSED: files changed since the final freeze: {bad}")
    if full:
        tree = hashlib.sha256()
        for f in sorted(glob.glob(f"{ROOT}/data/soop_confirm/*/*.nii.gz")):
            tree.update((os.path.relpath(f, ROOT) + ":" + sha(f)).encode())
        if tree.hexdigest() != man.get("confirm_nifti_tree_sha256"):
            sys.exit("REFUSED: the CONFIRM NIfTI files changed since the final freeze")
    return overall
