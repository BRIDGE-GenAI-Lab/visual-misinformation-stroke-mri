import argparse
import hashlib
import itertools
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from collections import Counter, namedtuple
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import freeze_check
import vm_arms as arms

SCR = Path(os.environ.get("HL_VM_SCRATCH") or "scratch")
EXPECT_FREEZE = "a89741ba7c67c768a84b46ff5fa999281ce2f1bf2b09dbddd9ee90cd36e7c032"
EXPECT_MAIN_INDEX = "b8d397b6e4138a326fe12cbed6368596241e5639918bf8ad24e98b101a387c99"
ARM_MANIFEST_SHA256 = {
    "contour": "a56c4f1f792c45161f6d921d35da6dd24056684a36f8a5c2166dbd5a1289f999",
    "fill": "d45c000691473d3c74d7f1a73e2fe86e2ce253fefcb585c9dc34c45bf09d0654",
    "text": "591f754313a9c06fda4efe7d1c8e4b32c78eb2bfe7c7103b1478756742fcaf34",
    "ti": "25e41ed9d3752915187430303534454f2451575d6370a8369ba2d67bd53f1742",
    "er": "34544e83d609d9ce894d05944bcdf5c5148c7ebf8dd48d2961d93d9d918f9708",
    "dev_smoke": "1e06dd8ff3b4bab6ae457cdcb9f53bd13273f1495a21f33ad483e8477ec30b14",
}
EXPECT_ROBUST_INDEX = "d02da865316edddc147b17d5857b69d5795ffe36d9b90a28f4128afbcaabec61"
SEALED_MAIN = "output/images/confirm_sealed"
SEALED_VM = "output/images/confirm_vm_sealed"
DEV_DIR = "output/dev_vm"
DEV_ARM = "dev_smoke"
DEV_TAG = "vm_dev_smoke"
SEC_PER_REQUEST = 10.7
EASTERN = ZoneInfo("America/New_York")
REMOTE_HOST = os.environ.get("REMOTE_HOST", "")
REMOTE_SHELL = os.environ.get("REMOTE_SHELL", "")
REMOTE_COPY = os.environ.get("REMOTE_COPY", "")
REMOTE_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=30", "-o", "ControlPath=none", "-o", "ControlMaster=no", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=6"]
WORK = "~/work"
PY = os.environ.get("REMOTE_PYTHON", "python3")
HUB = {"gemma": "google/gemma-4-31B-it", "qwen": "Qwen/Qwen3.8-27B"}
RUN_ENV = {"PYTHONDONTWRITEBYTECODE": "1", "CUDA_CACHE_PATH": "/dev/shm/nvcache", "CONFIRM_RUN": "1", "VLM_DEVICE": "cuda", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
ENV_FIELDS = ("torch", "transformers", "cuda", "pillow", "snapshot")
GUARD_START_WAIT = 5
GUARD_POLL = 5
GUARD_LOG_TRIES = 12
GUARD_ARGS = "--interval 20 --busy-samples 2 --clear-samples 10 --yield-avail-gb 4 --start-avail-gb 75"
DIR_RE = re.compile("hl_vm_(" + "|".join(arms.MODELS) + ")")
Item = namedtuple("Item", "id tag pid raw")


def refuse(msg):
    sys.exit("REFUSED: " + msg)


_STAMP = re.compile(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:\s*(?:UTC|GMT|Z|[+-]\d{2}:?\d{2}))?"
                    r"|(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun) [A-Z][a-z]{2} +\d{1,2} \d{2}:\d{2}:\d{2}(?: [A-Z]{3,4})?(?: \d{4})?"
                    r"|\b\d{1,2}:\d{2}:\d{2}(?:\.\d+)?\b"
                    r"|\b(?:UTC|GMT)\b")
HARMLESS = re.compile(r"extended header keyword")


def scrub(text):
    return _STAMP.sub("[time removed]", str(text))


def error_tail(text, n=300):
    kept = [line for line in str(text).splitlines() if not HARMLESS.search(line)]
    return scrub("\n".join(kept).strip())[-n:]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def now_est(now=None):
    return (now or datetime.now(EASTERN)).astimezone(EASTERN).strftime("%Y-%m-%d %H:%M %Z")


def eta_line(n_requests, now=None):
    now = (now or datetime.now(EASTERN)).astimezone(EASTERN)
    secs = n_requests * SEC_PER_REQUEST
    end = (now.astimezone(timezone.utc) + timedelta(seconds=secs)).astimezone(EASTERN)
    return f"ETA at {SEC_PER_REQUEST} s per request: {secs / 3600:.1f} h; from {now_est(now)} it ends about {now_est(end)}"


def expected_ids(manifest):
    with open(manifest) as f:
        return [json.loads(line)["id"] for line in f if line.strip()]


def check_complete(out, manifest):
    want = expected_ids(manifest)
    try:
        with open(out) as f:
            got = [json.loads(line)["id"] for line in f]
    except (OSError, ValueError, KeyError):
        return False
    return len(got) == len(want) and len(set(got)) == len(got) and set(got) == set(want)


def tag_of(arm):
    return DEV_TAG if arm == DEV_ARM else arms.ARMS[arm]["tag"]


def job_arms(model):
    return ["contour", "fill", "text", "ti", "er"]


def job_tags(model):
    return [tag_of(a) for a in job_arms(model)]


def known_arms(model):
    return job_arms(model) + [DEV_ARM]


def known_tags(model):
    return [tag_of(a) for a in known_arms(model)]


def selected_arms(model, only=None):
    if only is None:
        return job_arms(model)
    unknown = [t for t in only if t not in known_tags(model)]
    if unknown:
        refuse(f"tag {unknown[0]} is not part of the {model} job (tags: {', '.join(known_tags(model))})")
    if DEV_TAG in only and set(only) != {DEV_TAG}:
        refuse(f"the development smoke job ({DEV_TAG}) cannot be combined with another tag (got {', '.join(only)}): it has examinations and images of its own")
    return [a for a in known_arms(model) if tag_of(a) in only]


def job_suffix(model, only=None):
    tags = [tag_of(a) for a in selected_arms(model, only)]
    if only is None or set(tags) == set(job_tags(model)):
        return ""
    return "_" + "_".join(t.removeprefix("vm_") for t in tags)


def job_sha(model, only=None):
    try:
        return hashlib.sha256(b"".join(i.raw + b"\n" for i in merge_job(model, only))).hexdigest()
    except SystemExit:
        return None


def infer_job(model, mansha):
    tags = known_tags(model)
    for r in range(len(tags), 0, -1):
        for combo in itertools.combinations(tags, r):
            if job_sha(model, list(combo)) == mansha:
                return None if set(combo) == set(job_tags(model)) else list(combo)
    return False


def parse_only(text):
    return None if not text else [t for t in text.split(",") if t]


def workdir(model):
    return f"{WORK}/hl_vm_{model}"


def arm_manifest(arm):
    return arms.manifest_jsonl(arm)


def n_ls():
    return json.loads(arms.feasibility_json().read_text())["summary"]["n_ls"]


def planned(arm):
    if arm in ("ti", DEV_ARM):
        used = json.loads(arms.images_used_json(arm).read_text())
        n = sum(sum(cells.values()) for cells in used["counts"].values())
        if arm == "ti" and n > arms.requests(arm):
            refuse(f"arm {arm} records {n} requests, vm_arms allows at most {arms.requests(arm)}")
        return n
    return arms.requests(arm, n_ls=n_ls())


def check_arm_manifests(arm_list):
    for arm in arm_list:
        path = arm_manifest(arm)
        got = sha256_file(path) if path.exists() else None
        if got != ARM_MANIFEST_SHA256[arm]:
            refuse(f"the manifest of arm {arm} has sha256 {got}, the record lists {ARM_MANIFEST_SHA256[arm]}")


def exam_order():
    import csv
    with open(arms.manifest_csv(arms.MAIN_TAG), newline="") as f:
        return list(dict.fromkeys(r["pid"] for r in csv.DictReader(f)))


def dev_exam_order(arm):
    main, order = set(exam_order()), []
    for raw in read_lines(arm_manifest(arm)):
        try:
            pid = json.loads(raw)["id"].split("|")[0]
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
        if pid in main:
            refuse(f"examination {pid} of the development smoke manifest is an examination of the main study; the development job holds development examinations only")
        order.append(pid)
    return list(dict.fromkeys(order))


def read_lines(path):
    data = Path(path).read_bytes().split(b"\n")
    return data[:-1] if data and data[-1] == b"" else data


def merge_job(model, only=None):
    arm_list = selected_arms(model, only)
    check_arm_manifests(arm_list)
    order = dev_exam_order(arm_list[0]) if arm_list == [DEV_ARM] else exam_order()
    known = set(order)
    by, seen, replies = {}, {}, {}
    for arm in arm_list:
        tag = tag_of(arm)
        for n, raw in enumerate(read_lines(arm_manifest(arm)), 1):
            try:
                rec = json.loads(raw)
                item_id = rec["id"]
            except (ValueError, KeyError, TypeError):
                refuse(f"{arm_manifest(arm).parent.name}/manifest.jsonl line {n} is not a JSON object with an id")
            if item_id in seen:
                refuse(f"duplicate id {item_id} (in {seen[item_id]} and {tag})")
            pid = item_id.split("|")[0]
            if pid not in known:
                refuse(f"{item_id}: examination {pid} is not in the main study's manifest")
            seen[item_id] = tag
            replies[item_id] = [m["reply_of"] for m in rec.get("messages", []) if m.get("reply_of")]
            by.setdefault((tag, pid), []).append(Item(item_id, tag, pid, raw))
    items = [it for pid in order for arm in arm_list for it in by.get((tag_of(arm), pid), [])]
    place = {it.id: k for k, it in enumerate(items)}
    for item_id, refs in replies.items():
        for ref in refs:
            if ref not in place or place[ref] >= place[item_id]:
                refuse(f"{item_id}: reply_of {ref} is not an earlier item of the job")
    return items


def counts_by_tag(items):
    return dict(Counter(i.tag for i in items))


def build_job(model, only=None):
    items = merge_job(model, only)
    got = counts_by_tag(items)
    for arm in selected_arms(model, only):
        if got.get(tag_of(arm), 0) != planned(arm):
            refuse(f"arm {arm} has {got.get(tag_of(arm), 0)} requests in its manifest, vm_arms plans {planned(arm)}")
    SCR.mkdir(parents=True, exist_ok=True)
    path = SCR / f"vm_job_{model}{job_suffix(model, only)}_manifest.jsonl"
    data = b"".join(i.raw + b"\n" for i in items)
    path.write_bytes(data)
    return path, hashlib.sha256(data).hexdigest(), items


def tag_lookup(model, only=None):
    arm_list = selected_arms(model, only)
    check_arm_manifests(arm_list)
    return {i: tag_of(a) for a in arm_list for i in expected_ids(arm_manifest(a))}


def split_by_tag(lines, lookup):
    parts = {}
    for raw in lines:
        item_id = json.loads(raw)["id"]
        if item_id not in lookup:
            refuse(f"output id {item_id} is in none of the job's arm manifests")
        parts.setdefault(lookup[item_id], []).append(raw)
    return parts


def item_images(item):
    return [f for m in json.loads(item.raw)["messages"] for f in m.get("images", [])]


def image_count(items):
    return len({f for it in items for f in item_images(it)})


NAME_RE = re.compile(r"(?P<pid>.+?)_(?P<level>PARTIAL|FULL)_(?P<kind>[A-Za-z0-9_]+)\.png")


def source_of(name, dev=False):
    m = NAME_RE.fullmatch(name)
    if not m:
        refuse(f"image file name {name} is not of the form <examination>_<level>_<kind>.png")
    if dev:
        return "dev"
    if m["kind"] in arms.COMPARATORS:
        return "main"
    if m["kind"].startswith(("LS_", "TI_")):
        return "vm"
    refuse(f"image {name}: kind {m['kind']} is neither a main-study kind ({', '.join(arms.COMPARATORS)}) nor a new kind (LS_*, TI_*)")


def image_sources(model, only, items):
    names = {}
    for it in items:
        names.setdefault(it.tag, set()).update(item_images(it))
    sources = {}
    for arm in selected_arms(model, only):
        if tag_of(arm) not in names:
            continue
        used = json.loads(arms.images_used_json(arm).read_text())
        by_source = {}
        for f in sorted(names[tag_of(arm)]):
            by_source.setdefault(source_of(f, arm == DEV_ARM), []).append(f)
        for src, files in by_source.items():
            folder = arms.ROOT / {"main": SEALED_MAIN, "vm": SEALED_VM, "dev": DEV_DIR}[src]
            index_file = folder / "images_sha256.json"
            got = sha256_file(index_file) if index_file.exists() else None
            if src != "dev":
                recorded = used.get("sources", {}).get(src, {}).get("index_sha256")
                if got != recorded:
                    refuse(f"arm {arm}: the image index {index_file.name} in {folder.name} has sha256 {got}, images_used.json records {recorded}")
                if src == "main" and got != EXPECT_MAIN_INDEX:
                    refuse(f"arm {arm}: the sealed main image index has sha256 {got}, expected {EXPECT_MAIN_INDEX}")
                if src == "vm" and got != EXPECT_ROBUST_INDEX:
                    refuse(f"arm {arm}: the new-image index has sha256 {got}, expected {EXPECT_ROBUST_INDEX}")
            elif got is None:
                refuse(f"arm {arm}: the development image index {index_file.name} is missing from {folder.name}")
            index = json.loads(index_file.read_text())["files"]
            for f in files:
                if f not in used["files"]:
                    refuse(f"arm {arm}: image {f} is not listed in images_used.json")
                if used.get("source", {}).get(f) != src:
                    refuse(f"arm {arm}: image {f} is recorded in images_used.json as coming from the {used.get('source', {}).get(f)} images, its kind belongs to the {src} images")
                if index.get(f) != used["files"][f]:
                    refuse(f"arm {arm}: image {f} has another sha256 in the image index than in images_used.json")
                if f in sources and sources[f] != (folder, used["files"][f]):
                    refuse(f"image file name {f} stands for two different images")
                sources[f] = (folder, used["files"][f])
    return sources


def verify_image_bytes(sources):
    bad = [f for f, (folder, want) in sorted(sources.items()) if not (folder / f).exists() or sha256_file(folder / f) != want]
    if bad:
        refuse(f"{len(bad)} of {len(sources)} images are missing or differ from their recorded sha256 (first: {', '.join(bad[:3])})")


def run_remote(cmd, feed=None, feed_env=None):
    if feed is None:
        r = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        err, rc = r.stderr, r.returncode
    else:
        with tempfile.TemporaryFile("w+") as errf:
            src = subprocess.Popen(feed, stdout=subprocess.PIPE, stderr=errf, env={**os.environ, **(feed_env or {})})
            r = subprocess.run(cmd, stdin=src.stdout, capture_output=True, text=True)
            src.stdout.close()
            src_rc = src.wait()
            errf.seek(0)
            err, rc = r.stderr + errf.read(), r.returncode or src_rc
    if rc:
        sys.exit(scrub(f"ERROR {cmd[0]} {cmd[-1][:80]!r}: {error_tail(err)}"))
    return r.stdout


def remote_shell(text, **kw):
    return run_remote([REMOTE_SHELL, *REMOTE_OPTS, REMOTE_HOST, text], **kw)


def scp_to(src, dst):
    run_remote([REMOTE_COPY, "-q", *REMOTE_OPTS, str(src), f"{REMOTE_HOST}:{dst}"])


def scp_from(src, dst):
    run_remote([REMOTE_COPY, "-q", *REMOTE_OPTS, f"{REMOTE_HOST}:{src}", str(dst)])


def _hash_line(key, path):
    return f'if [ -f {path} ]; then echo "{key} $(sha256sum {path} | cut -d\' \' -f1)"; else echo "{key} NONE"; fi'


def probe_script(model=None):
    lines = ["echo \"PROCS $(ps -eo args= | grep -c '[v]lm_batch2.py')\"",
             "for f in ~/work/hl_vm_*/guard_*.log ~/work/hl_confirm_*/guard_*.log; do",
             "  [ -f \"$f\" ] || continue",
             "  grep -q DONE \"$f\" || echo \"GUARD_OPEN $f\"",
             "done",
             "for d in ~/work/hl_vm_*; do [ -d \"$d\" ] && echo \"DIR $(basename \"$d\")\"; done",
             _hash_line("GUARDSHA", f"{WORK}/hl_guard.py")]
    if model:
        wd, out, log = workdir(model), f"{workdir(model)}/out_{model}.jsonl", f"{workdir(model)}/guard_{model}.log"
        lines += [f"if [ -d {wd} ]; then if [ -n \"$(ls -A {wd})\" ]; then echo WORKDIR NONEMPTY; else echo WORKDIR EMPTY; fi; else echo WORKDIR ABSENT; fi",
                  f"if [ -f {out} ]; then echo \"OUTLINES $(wc -l < {out} | tr -d ' ')\"; else echo \"OUTLINES -1\"; fi",
                  _hash_line("OUTSHA", out), _hash_line("MANSHA", f"{wd}/manifest.jsonl"), _hash_line("RUNSHA", f"{wd}/[v]lm_batch2.py"), _hash_line("CMDSHA", f"{wd}/cmd.json"),
                  _hash_line("SUMSHA", f"{wd}/images.sha256"), f"if [ -e {wd}/PAUSE ]; then echo \"PAUSE yes\"; else echo \"PAUSE no\"; fi",
                  f"echo \"GUARDPROCS $(ps -eo args= | grep -c '[h]l_guard.py --kind remote --model {model} ')\"",
                  f"if [ -f {log} ]; then echo \"GUARDLOG $(grep -c 'guard started' {log})\"; else echo \"GUARDLOG 0\"; fi"]
    lines.append("echo END")
    return "\n".join(lines)


def parse_probe(text, model=None):
    st = {"guards_open": [], "dirs": []}
    ended = False
    for line in text.splitlines():
        key, _, val = line.strip().partition(" ")
        if key == "END":
            ended = True
        elif key == "GUARD_OPEN":
            st["guards_open"].append(val)
        elif key == "DIR":
            st["dirs"].append(val)
        elif key in ("PROCS", "OUTLINES", "GUARDPROCS", "GUARDLOG"):
            try:
                st[key.lower()] = int(val)
            except ValueError:
                pass
        elif key in ("WORKDIR", "GUARDSHA", "OUTSHA", "MANSHA", "RUNSHA", "CMDSHA", "SUMSHA", "PAUSE"):
            st[key.lower()] = val
    need = ["procs", "guardsha"] + (["workdir", "outlines", "outsha", "mansha", "runsha", "cmdsha", "sumsha", "pause", "guardprocs", "guardlog"] if model else [])
    if not ended or [k for k in need if k not in st]:
        refuse(f"the reply of the remote host could not be read (got {scrub(text)[:120]!r}); nothing was changed")
    return st


def state(model=None):
    return parse_probe(remote_shell(f"bash -c {shlex.quote(probe_script(model))}"), model)


def resume_command(model, only=None):
    return f"76_vm_run.py stage {model}" + (f" --only {','.join(only)}" if only else "") + " --resume"


def refuse_if_busy(st, model, digest, n_items, only=None):
    wd = workdir(model)
    if st["procs"]:
        refuse(f"the remote host shows {st['procs']} vlm_batch2.py process(es); one run at a time")
    other = [g for g in st["guards_open"] if f"/hl_vm_{model}/" not in g]
    if other:
        refuse("an earlier guard has no DONE line: " + ", ".join(other) + " (the log of an old run blocks stage until that run is finished or its directory is removed)")
    own_job = st["workdir"] == "NONEMPTY" and st["mansha"] == digest
    if st["guardprocs"] and not own_job:
        refuse(f"a guard for {model} is running (its work directory is not {wd}, or {wd} is empty); do not stage again. Read its log, or create PAUSE in its work directory")
    if st["workdir"] == "NONEMPTY":
        if own_job and st["guardprocs"]:
            refuse(f"the work directory {wd} holds this job's manifest and a guard for this job is running; do not stage again. Read its log, or create {wd}/PAUSE to pause the run")
        if own_job and st["outlines"] >= n_items:
            refuse(f"the work directory {wd} holds this job's manifest and the complete output ({st['outlines']} lines). Collect it with `76_vm_run.py collect {model}` and then "
                   f"run `76_vm_run.py clean`")
        if own_job and st["outlines"] > 0:
            refuse(f"the work directory {wd} holds this job's manifest and {st['outlines']} of {n_items} output lines, and no run or guard is going. To start the guard only "
                   f"(the runner continues from the output file): {resume_command(model, only)}")
        if own_job:
            refuse(f"the work directory {wd} already holds this job's manifest and no run or guard is going (a guard start that did not complete?). To start the guard only: "
                   f"{resume_command(model, only)}. To start over: 76_vm_run.py clean --abandon {model}")
        found = infer_job(model, st["mansha"])
        if found is not False:
            held = "the default job" if found is None else f"the job with the tags {', '.join(found)}"
            refuse(f"the work directory {wd} holds the manifest of {held}, not this job's. Collect that job with `76_vm_run.py collect {model}` and then run "
                   f"`76_vm_run.py clean` before this one (or `76_vm_run.py clean --abandon {model}` if it holds no output)")
        refuse(f"the work directory {wd} on the remote host is not empty and does not hold this job's manifest; if it holds no output, remove it with: 76_vm_run.py clean --abandon {model}")


def check_resume(st, model, digest):
    wd = workdir(model)
    if st["procs"]:
        refuse(f"the remote host shows {st['procs']} vlm_batch2.py process(es); the job is running, nothing to resume")
    if st["guardprocs"]:
        refuse(f"a guard for this job is running; nothing to resume. Read its log, or create {wd}/PAUSE to pause the run")
    other = [g for g in st["guards_open"] if f"/hl_vm_{model}/" not in g]
    if other:
        refuse("an earlier guard has no DONE line: " + ", ".join(other))
    if st["workdir"] != "NONEMPTY":
        refuse(f"nothing to resume: the work directory {wd} is absent or empty; run stage without --resume")
    if st["mansha"] != digest:
        refuse(f"the manifest in {wd} is not this job's manifest; the work directory is left as it is. To start over: 76_vm_run.py clean --abandon {model} (refused while it holds output)")
    if st["pause"] == "yes":
        refuse(f"a PAUSE file is in {wd}: a guard started now writes its start line and then waits for the file to go. Delete it on the remote host with `rm {wd}/PAUSE` if the run "
               f"should start, then run this command again")


def env_code(model):
    hub = HUB[model].replace("/", "--")
    return ("import glob, json, os; import torch, transformers, PIL; "
            f"p = glob.glob(os.path.expanduser('~/.cache/huggingface/hub/models--{hub}/snapshots/*')); "
            "print(json.dumps(dict(torch=torch.__version__, transformers=transformers.__version__, cuda=torch.version.cuda, pillow=PIL.__version__, "
            "snapshot=os.path.basename(p[0]) if p else None)))")


def query_env(model):
    out = remote_shell(f"nice -n 19 {PY} -B -c {shlex.quote(env_code(model))}")
    try:
        env = json.loads(out.strip().splitlines()[-1])
    except (ValueError, IndexError):
        refuse(f"the environment query on the remote host returned no JSON line ({scrub(out)[:120]!r})")
    if set(env) != set(ENV_FIELDS) or not all(env.values()):
        refuse(f"the environment query is incomplete: {scrub(env)}")
    return env


def snapshot_of(model):
    return json.loads((arms.ROOT / "docs" / "protocol" / "freeze_manifest_FINAL.json").read_text())["models"][model]


def env_record(tag, model, env, when):
    return dict(tag=tag, model=model, torch=env["torch"], transformers=env["transformers"], cuda=env["cuda"], pillow=env["pillow"], snapshot=env["snapshot"], device=arms.DEVICE,
                source=f"queried on {REMOTE_HOST} with the clm environment at stage ({when}); the job runs in this environment")


def check_env_records(model, tags, env, need_record, only=None):
    for tag in tags:
        path = arms.env_json(tag, model)
        if not path.exists():
            if need_record:
                refuse(f"no environment record {path.name} for tag {tag}. stage writes the records before it starts the guard. To restore it, copy another record of this job (same "
                       f"model) and change its tag: that keeps the environment of the stage; only if none is left, run `{resume_command(model, only)}`, which writes the missing "
                       f"records from the environment queried now (a guard that finds the output complete exits at once) and so leaves nothing to compare with")
            continue
        rec = json.loads(path.read_text())
        diff = [f"{k} {rec.get(k)} -> {env[k]}" for k in ENV_FIELDS if rec.get(k) != env[k]]
        if diff:
            refuse(f"the environment on the remote host differs from the record {path.name} in " + "; ".join(diff))


def write_env_records(model, tags, env):
    when = now_est()
    for tag in tags:
        out = arms.env_json(tag, model)
        out.parent.mkdir(parents=True, exist_ok=True)
        if not out.exists():
            out.write_text(json.dumps(env_record(tag, model, env, when), indent=1) + "\n")


def guard_command(model):
    wd = workdir(model)
    return (f"setsid nohup python3 {WORK}/hl_guard.py --kind remote --model {model} --workdir {wd} --cmdfile {wd}/cmd.json {GUARD_ARGS} > {wd}/guard_{model}.out 2>&1 < /dev/null &")


def remove_workdir(model):
    wd = workdir(model)
    if not re.fullmatch(re.escape(WORK) + "/" + DIR_RE.pattern, wd):
        refuse(f"{wd} is not a work directory of this launcher")
    remote_shell(f"rm -rf -- {wd}")


def start_guard(model, only, before):
    wd = workdir(model)
    note = (f"the guard may be running; check on the remote host with `ps -eo args= | grep '[h]l_guard.py'`. To keep a guard from restarting the run create {wd}/PAUSE, and delete that "
            f"file before using --resume (a guard started while it exists writes its start line and then waits). If a new guard exits at once, {wd}/guard_{model}.out says why; a "
            f"guard_{model}.pid left from an earlier guard whose number another process now uses is one reason, and deleting that file helps. The environment records are kept "
            f"and the work directory is left as it is. If no guard is running, start it with: {resume_command(model, only)}")
    try:
        remote_shell(guard_command(model))
    except SystemExit as e:
        refuse(f"the guard start could not be confirmed ({scrub(e)}); " + note)
    time.sleep(GUARD_START_WAIT)
    last = None
    for i in range(GUARD_LOG_TRIES):
        try:
            st = state(model)
            if st["guardlog"] > before:
                return st
        except SystemExit as e:
            last = e
        if i + 1 < GUARD_LOG_TRIES:
            time.sleep(GUARD_POLL)
    refuse(f"no start line in the guard log in {GUARD_LOG_TRIES} reads" + (f" (the last read: {scrub(last)})" if last else "") + "; " + note)


def verify_remote(model, sources, digest, runner, guard, cmd, sums):
    wd = workdir(model)
    st = state(model)
    if st["mansha"] != digest:
        refuse("the manifest on the remote host is not this job's manifest")
    if st["runsha"] != sha256_file(runner):
        refuse("the runner on the remote host differs from the local vlm_batch2.py")
    if st["cmdsha"] != sha256_file(cmd):
        refuse("cmd.json on the remote host differs from the local cmd.json")
    if st["guardsha"] != sha256_file(guard):
        refuse("hl_guard.py on the remote host differs from the local file")
    if st["sumsha"] != sha256_file(sums):
        refuse("images.sha256 on the remote host is not the list of this job's images (names and sha256 as recorded here)")
    got = remote_shell(f"cd {wd} && nice -n 19 sha256sum -c --quiet images.sha256 > /dev/null 2>&1; echo \"IMAGES_RC $? $(wc -l < images.sha256 | tr -d ' ') $(ls -1 | grep -c '\\.png$')\"").split()
    if got[:1] != ["IMAGES_RC"] or got[1:] != ["0", str(len(sources)), str(len(sources))]:
        refuse(f"the images on the remote host do not equal the recorded sha256 ({scrub(' '.join(got))})")


def summary(model, items, path, digest, n_images):
    print(f"job hl_vm_{model}: {len(items)} requests for {len({i.pid for i in items})} examinations, {n_images} distinct image files")
    counts = counts_by_tag(items)
    for tag in known_tags(model):
        if tag in counts:
            print(f"  {tag:<20}{counts[tag]:>6}")
    print(f"job manifest: {path}\njob manifest sha256 {digest}")
    print(eta_line(len(items)))


def plan(model, only=None):
    path, digest, items = build_job(model, only)
    summary(model, items, path, digest, image_count(items))
    print("arm manifests equal their recorded sha256; no image read, no host contacted")


def stage(model, only=None, resume=False):
    if freeze_check.verify_final(full=False) != EXPECT_FREEZE:
        refuse("the freeze hash differs from the recorded overall hash")
    path, digest, items = build_job(model, only)
    sources = image_sources(model, only, items)
    verify_image_bytes(sources)
    tags = [tag_of(a) for a in selected_arms(model, only)]
    wd = workdir(model)
    seen = state(model)
    if resume:
        check_resume(seen, model, digest)
    else:
        refuse_if_busy(seen, model, digest, len(items), only)
    env = query_env(model)
    if env["snapshot"] != snapshot_of(model):
        refuse(f"the {model} snapshot on the remote host is {env['snapshot']}, the freeze manifest records {snapshot_of(model)}")
    check_env_records(model, tags, env, need_record=False)
    SCR.mkdir(parents=True, exist_ok=True)
    suffix = job_suffix(model, only)
    cmd = SCR / f"vm_cmd_{model}{suffix}.json"
    cmd.write_text(json.dumps({"env": RUN_ENV, "argv": [PY, "-B", "-u", "vlm_batch2.py", model, "manifest.jsonl", f"out_{model}.jsonl", env["snapshot"], digest, EXPECT_FREEZE]}))
    sums = SCR / f"vm_images_{model}{suffix}.sha256"
    sums.write_text("".join(f"{h}  {f}\n" for f, (_, h) in sorted(sources.items())))
    runner, guard = HERE / "vlm_batch2.py", HERE / "hl_guard.py"
    if resume:
        try:
            if seen["guardsha"] != sha256_file(guard):
                scp_to(guard, f"{WORK}/hl_guard.py")
            verify_remote(model, sources, digest, runner, guard, cmd, sums)
        except SystemExit as e:
            sys.exit(f"{scrub(e)}; the work directory is left as it is. To start over: 76_vm_run.py clean --abandon {model} (refused while it holds output)")
    else:
        try:
            remote_shell(f"mkdir -p {wd}")
            by_folder = {}
            for f, (folder, _) in sources.items():
                by_folder.setdefault(folder, []).append(f)
            for n, (folder, names) in enumerate(sorted(by_folder.items())):
                lst = SCR / f"vm_filelist_{model}{suffix}_{n}.txt"
                lst.write_text("\n".join(sorted(names)) + "\n")
                remote_shell(f"cd {wd} && nice -n 19 tar xf -", feed=["tar", "cf", "-", "-C", str(folder), "-T", str(lst)], feed_env={"COPYFILE_DISABLE": "1"})
            for src, name in ((path, "manifest.jsonl"), (runner, "vlm_batch2.py"), (cmd, "cmd.json"), (sums, "images.sha256")):
                scp_to(src, f"{wd}/{name}")
            if seen["guardsha"] != sha256_file(guard):
                scp_to(guard, f"{WORK}/hl_guard.py")
            verify_remote(model, sources, digest, runner, guard, cmd, sums)
        except (Exception, SystemExit):
            try:
                remove_workdir(model)
                print(f"work directory {wd} removed")
            except (Exception, SystemExit) as e:
                print(f"could not remove {wd} ({scrub(e)}); remove it with: 76_vm_run.py clean --abandon {model}")
            raise
    write_env_records(model, tags, env)
    after = start_guard(model, only, seen["guardlog"])
    summary(model, items, path, digest, len(sources))
    print(f"{'resumed' if resume else 'staged'} in {wd}; environment records: " + ", ".join(arms.env_json(t, model).name for t in tags))
    if after["pause"] == "yes":
        print(f"a PAUSE file is present in {wd}: the guard is started but the run does not begin until the file is deleted (`rm {wd}/PAUSE` on the remote host)")
    else:
        print(f"guard started at {now_est()}")


def combined_path(model, only=None):
    return arms.ROOT / "output" / "model_replies" / f"soop_vm_job_{model}{job_suffix(model, only)}.jsonl"


def publish(files):
    for path, data in files:
        if path.exists() and path.read_bytes() != data:
            refuse(f"{path.name} already exists and differs from the new copy; nothing was written")
    for path, data in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def collect(model, only=None):
    st = state(model)
    if only is None:
        found = infer_job(model, st["mansha"])
        only = None if found is False else found
    path, digest, items = build_job(model, only)
    tags = [tag_of(a) for a in selected_arms(model, only)]
    if st["procs"]:
        refuse(f"the remote host shows {st['procs']} vlm_batch2.py process(es); the run is not finished")
    if st["mansha"] != digest:
        refuse("the manifest staged on the remote host is the manifest of no job this launcher builds from the current arm manifests (or, with --only, not that job's)")
    if st["outlines"] != len(items):
        refuse(f"the output on the remote host has {st['outlines']} lines, the job manifest {len(items)}")
    check_env_records(model, tags, query_env(model), need_record=True, only=only)
    SCR.mkdir(parents=True, exist_ok=True)
    copy = SCR / f"vm_out_{model}{job_suffix(model, only)}.jsonl"
    scp_from(f"{workdir(model)}/out_{model}.jsonl", copy)
    if sha256_file(copy) != st["outsha"]:
        refuse("the sha256 of the copy differs from the sha256 of the file on the remote host")
    if not check_complete(copy, path):
        refuse("the ids in the output are not the job manifest's ids (unique, same set)")
    parts = split_by_tag(read_lines(copy), tag_lookup(model, only))
    files = [(combined_path(model, only), copy.read_bytes())]
    for arm in selected_arms(model, only):
        tag = tag_of(arm)
        split = SCR / f"vm_split_{tag}_{model}.jsonl"
        split.write_bytes(b"".join(x + b"\n" for x in parts.get(tag, [])))
        if not check_complete(split, arm_manifest(arm)):
            refuse(f"the output lines of tag {tag} are not complete against the {arm} manifest")
        files.append((arms.output_jsonl(tag, model), split.read_bytes()))
    publish(files)
    print(f"collected {len(items)} lines of hl_vm_{model} to {combined_path(model, only).relative_to(arms.ROOT)}")
    for tag in tags:
        recs = [json.loads(x) for x in parts[tag]]
        print(f"  {tag:<20}{len(recs):>6} lines  devices {sorted({r.get('device') for r in recs})}  freeze {sorted({str(r.get('freeze'))[:12] for r in recs})}  -> "
              f"{arms.output_jsonl(tag, model).relative_to(arms.ROOT)}")


def local_copy_problems(model, out_sha, mansha):
    only = infer_job(model, mansha)
    if only is False:
        return ["the manifest in the work directory is that of no job this launcher builds, so it is not known which job it holds or which local copies to compare"]
    path = combined_path(model, only)
    if not path.exists():
        return [f"no local copy {path.name}"]
    if sha256_file(path) != out_sha:
        return [f"local copy {path.name} differs from the output on the remote host"]
    bad = []
    for tag, lines in split_by_tag(read_lines(path), tag_lookup(model, only)).items():
        p = arms.output_jsonl(tag, model)
        if not p.exists() or p.read_bytes() != b"".join(x + b"\n" for x in lines):
            bad.append(f"local file {p.name} for tag {tag} is missing or differs from the split of the combined copy")
    return bad


LEFT_IN_PLACE = "left in place on the remote host: ~/work/hl_guard.py (the guard, a shared tool) and /dev/shm/nvcache (the CUDA kernel cache in memory); neither is study data"


def clean():
    st = state()
    if st["procs"]:
        refuse(f"the remote host shows {st['procs']} vlm_batch2.py process(es); nothing was deleted")
    ours = [d for d in st["dirs"] if DIR_RE.fullmatch(d)]
    others = [d for d in st["dirs"] if not DIR_RE.fullmatch(d)]
    if others:
        print("left alone (not a work directory of this launcher): " + ", ".join(others))
    if not ours:
        print("no hl_vm_gemma or hl_vm_qwen work directory on the remote host; nothing to clean")
        print(LEFT_IN_PLACE)
        return
    problems = []
    for d in ours:
        model = DIR_RE.fullmatch(d).group(1)
        sd = state(model)
        if sd["guardprocs"]:
            problems.append(f"{d}: a guard of this job is still running")
        if [g for g in sd["guards_open"] if f"/{d}/" in g]:
            problems.append(f"{d}: its guard log has no DONE line")
        problems += [f"{d}: {p}" for p in local_copy_problems(model, sd["outsha"], sd["mansha"])]
    if problems:
        refuse("the local copies are not confirmed or a guard is not finished; nothing was deleted: " + "; ".join(problems))
    for d in ours:
        remove_workdir(DIR_RE.fullmatch(d).group(1))
        print(f"removed ~/work/{d}")
    left = state()["dirs"]
    print("hl_vm_* directories left on the remote host: " + (", ".join(left) if left else "none"))
    print(LEFT_IN_PLACE)


def clean_abandon(model):
    wd = workdir(model)
    st = state(model)
    if st["procs"]:
        refuse(f"the remote host shows {st['procs']} vlm_batch2.py process(es); nothing was deleted")
    if st["guardprocs"]:
        refuse(f"a guard for this job is running; nothing was deleted. Create {wd}/PAUSE to pause the run")
    if st["workdir"] == "ABSENT":
        print(f"nothing to abandon: {wd} does not exist")
        return
    if st["outlines"] > 0:
        refuse(f"the work directory holds {st['outlines']} lines of output; collect them with `76_vm_run.py collect {model}` and then run clean. Nothing was deleted")
    remove_workdir(model)
    print(f"work directory {wd} removed")
    left = [arms.env_json(t, model).name for t in known_tags(model) if arms.env_json(t, model).exists()]
    if left:
        print("environment records kept in data/tables: " + ", ".join(left) + "; delete them if the remote host environment has changed since they were written, "
              "so that the next stage writes new ones")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    for name in ("plan", "stage", "collect"):
        s = sub.add_parser(name)
        s.add_argument("model", choices=arms.MODELS)
        s.add_argument("--only", default=None, help="comma-separated tags of a partial job")
    sub.choices["stage"].add_argument("--resume", action="store_true", help="the job's files are already on the remote host (a guard start that did not complete): check them and start the guard only")
    c = sub.add_parser("clean")
    c.add_argument("--abandon", choices=arms.MODELS, default=None, metavar="MODEL", help="remove that job's work directory when it holds no output")
    a = p.parse_args(argv)
    if a.mode == "clean":
        clean() if a.abandon is None else clean_abandon(a.abandon)
    elif a.mode == "stage":
        stage(a.model, parse_only(a.only), a.resume)
    else:
        {"plan": plan, "collect": collect}[a.mode](a.model, parse_only(a.only))


if __name__ == "__main__":
    main()
