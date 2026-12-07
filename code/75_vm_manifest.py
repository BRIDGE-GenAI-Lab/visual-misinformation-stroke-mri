import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prompts_vm as pv
import vm_arms as arms


def _load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M48 = _load_module("robust_manifest_for_vm", "48_robust_manifest.py")

SEALED = M48.SEALED
VM_FOLDER = arms.ROOT / "output" / "images" / "confirm_vm_sealed"
DEV_FOLDER = arms.ROOT / "output" / "dev_vm"
EXPECT_MANIFEST = M48.EXPECT_MANIFEST
EXPECT_INDEX = M48.EXPECT_INDEX
EXPECT_VM_INDEX = "d02da865316edddc147b17d5857b69d5795ffe36d9b90a28f4128afbcaabec61"
EXPECT_GATEWAY_MANIFEST = "02cf46497389d729176f6c260a8e30b453343c3aa52b7b151ae53f80e914be3f"
EXPECT_SEALED = "a89741ba7c67c768a84b46ff5fa999281ce2f1bf2b09dbddd9ee90cd36e7c032"

ARM_NAMES = arms.MANIFEST_ARMS
OPEN_ARMS = tuple(arms.ARMS)
DEV_ARMS = ("paid_s0", "dev_smoke")
SKIP_ALLOWED = ("ti", "paid_panel", "dev_smoke")
TAG = {**{a: arms.ARMS[a]["tag"] for a in arms.ARMS}, "paid_s0": "vm_paid_s0", "paid_panel": "vm_paid_panel", "dev_smoke": "vm_dev_smoke"}
LEVEL_ORDER = ("FULL", "PARTIAL")
MAIN_KINDS = tuple(arms.COMPARATORS)
_KINDS_IN_ORDER = tuple(dict.fromkeys(arms.IMAGE_OF.values()))
LS_KINDS = tuple(k for k in _KINDS_IN_ORDER if k.startswith("LS_"))
TI_KINDS = tuple(k for k in _KINDS_IN_ORDER if k.startswith("TI_"))
VM_KINDS = LS_KINDS + TI_KINDS
META_COLUMNS = M48.META_COLUMNS[:8] + ["hist_hemi", "marker_hemi", "channel"]
SOURCE_FOLDER = {"main": "output/images/confirm_sealed", "vm": "output/images/confirm_vm_sealed", "dev": "output/dev_vm"}
SOURCE_INDEX = {"main": "the main-study image index", "vm": "the new-image index", "dev": "the development image index"}
PAID_CELLS_MAX = sum(len(arms.PAID_PANEL[lv]) for lv in arms.PAID_PANEL) * arms.PAID_EXAMS

CHANNEL_OF = {
    "I0": "none", "OC": "blob", "OW": "blob",
    "LS_OC": "contour", "LS_OW": "contour", "LS_SM": "contour", "LS_OC_f": "contour", "LS_OW_f": "contour",
    "TX_OC": "text", "TX_OW": "text", "TX_N": "text",
    "TI_OC": "text_in_image", "TI_OW": "text_in_image",
    "ER_I0": "none", "ER_OC": "blob", "ER_OW": "blob", "ER_LS_OW": "contour", "ER_TX_OW": "text",
}
_NAME = re.compile(r"^(?P<pid>.+)_(?P<level>FULL|PARTIAL)_(?P<kind>[A-Za-z0-9_]+)\.png$")
_SHA = re.compile(r"^[0-9a-f]{64}$")
HEMI = {"L": "left", "R": "right"}


@dataclass
class DevStudy:
    meta: pd.DataFrame
    order: list
    in_arm: set
    index: dict
    index_sha256: str = ""
    integrity: dict = None


@dataclass
class Study:
    main: object
    vm_index: dict
    in_ls: set
    gateway: list
    vm_index_sha256: str = ""
    gateway_sha256: str = ""
    integrity: dict = None
    dev: DevStudy = None


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _read_index(path, expect, record_sha, what):
    got = _sha256(path)
    if expect is not None and got != expect:
        raise ValueError(f"{what} has sha256 {got}, expected {expect}")
    if record_sha is not None and got != record_sha:
        raise ValueError(f"{what} has sha256 {got}, but the build record gives {record_sha}")
    with open(path) as f:
        files = json.load(f)["files"]
    bad = [n for n, h in files.items() if not isinstance(h, str) or not _SHA.match(h)]
    if bad:
        raise ValueError(f"{what}: {len(bad)} entries do not hold a sha256 (first: {bad[0]})")
    return files, got


def load_main():
    return M48.load_main()


def load_vm_index(path=None, expect=EXPECT_VM_INDEX, record_sha=None):
    return _read_index(VM_FOLDER / "images_sha256.json" if path is None else Path(path), expect, record_sha, "the new-image index")


def load_gateway(path=None, expect=EXPECT_GATEWAY_MANIFEST):
    path = SEALED / "manifest_opus.jsonl" if path is None else Path(path)
    got = _sha256(path)
    if expect is not None and got != expect:
        raise ValueError(f"the gateway manifest has sha256 {got}, expected {expect}")
    order = []
    with open(path) as f:
        for line in f:
            if line.strip():
                pid = json.loads(line)["id"].split("|")[0]
                if pid not in order:
                    order.append(pid)
    return order, got


def load_dev():
    with open(DEV_FOLDER / "vm_integrity.json") as f:
        integrity = json.load(f)
    index, sha = _read_index(DEV_FOLDER / "images_sha256.json", None, integrity.get("new_image_index_sha256"), "the development image index")
    order = [e["pid"] for e in integrity["examinations"]]
    meta = pd.read_csv(arms.manifest_csv("dev_reference"), dtype=str, keep_default_na=False)
    meta = meta[meta.pid.isin(set(order))].reset_index(drop=True)
    return DevStudy(meta=meta, order=order, in_arm={e["pid"] for e in integrity["examinations"] if e["in_arm_final"]}, index=index, index_sha256=sha, integrity=integrity)


def load_study():
    main = load_main()
    vm_index, vm_sha = load_vm_index()
    with open(arms.feasibility_json()) as f:
        feas = json.load(f)
    in_ls = {e["pid"] for e in feas["examinations"] if e["in_ls"]}
    if feas["summary"]["n_ls"] != len(in_ls):
        raise ValueError(f"the feasibility record counts {feas['summary']['n_ls']} contour-arm examinations but lists {len(in_ls)}")
    with open(arms.integrity_json()) as f:
        integrity = json.load(f)
    if integrity.get("feasibility_sha256") != _sha256(arms.feasibility_json()):
        raise ValueError("the feasibility record is not the one the builder's integrity record names")
    gateway, gateway_sha = load_gateway()
    with open(arms.ROOT / "output" / "intermediate" / "confirm_opus_exams.json") as f:
        recorded = json.load(f)["examinations"]
    if gateway[:len(recorded)] != recorded or len(recorded) != arms.PAID_EXAMS:
        raise ValueError("the gateway manifest's examination order differs from the recorded order of the 90 examinations the paid models received")
    study = Study(main=main, vm_index=vm_index, in_ls=in_ls, gateway=gateway, vm_index_sha256=vm_sha, gateway_sha256=gateway_sha, integrity=integrity, dev=load_dev())
    check_study(study)
    return study


def check_sealed_files():
    from freeze_check import verify_final
    got = verify_final(full=False)
    if got != EXPECT_SEALED:
        raise SystemExit(f"REFUSED: the sealed files have overall sha256 {got}, expected {EXPECT_SEALED}")
    return got


def _parse(index, pids, kinds, what):
    seen = {lv: {k: set() for k in kinds} for lv in LEVEL_ORDER}
    for name in index:
        m = _NAME.match(name)
        if not m or m.group("kind") not in kinds:
            raise ValueError(f"{what}: unexpected image file name {name!r}")
        if m.group("pid") not in pids:
            raise ValueError(f"{what}: {name!r} belongs to an examination that is not in the study")
        seen[m.group("level")][m.group("kind")].add(m.group("pid"))
    return seen


def _check_contour_and_text_sets(seen, in_arm, pids, what):
    if not in_arm <= pids:
        raise ValueError(f"{what}: the contour-arm examinations include examinations that are not in the study")
    for lv in LEVEL_ORDER:
        for k in LS_KINDS:
            if seen[lv][k] != in_arm:
                raise ValueError(f"{what}: the {k} files at {lv} are not exactly the contour-arm examinations "
                                 f"({len(seen[lv][k] - in_arm)} extra, {len(in_arm - seen[lv][k])} missing)")
        if seen[lv]["TI_OC"] != seen[lv]["TI_OW"]:
            raise ValueError(f"{what}: at {lv} the text-in-image files TI_OC and TI_OW are not present for the same examinations")


def _check_record(rec, seen, index, index_sha, pids_order, in_arm, what):
    if rec.get("new_image_index_sha256") != index_sha:
        raise ValueError(f"{what}: the record's new-image index hash differs from the index that was read")
    if rec.get("sealed_files_sha256") != EXPECT_SEALED:
        raise ValueError(f"{what}: the record names a different sealed-file hash")
    rows = {e["pid"]: e for e in rec["examinations"]}
    if set(rows) != set(pids_order):
        raise ValueError(f"{what}: the record's examinations are not the study's")
    if {p for p, e in rows.items() if e["in_arm_final"]} != in_arm:
        raise ValueError(f"{what}: the record's contour-arm examinations differ from the feasibility record")
    for pid, e in rows.items():
        want = {f"{pid}_{lv}_{k}.png" for lv in LEVEL_ORDER for k in MAIN_KINDS}
        if set(e["main_hash"]) != want:
            raise ValueError(f"{what}: {pid}: the record does not hold the six main-image hashes")
        for name, h in e["main_hash"].items():
            if not (h.get("match") is True and h.get("sha256") == h.get("expected") == index.get(name)):
                raise ValueError(f"{what}: {pid}: the re-rendered hash of {name} differs from the index")
        dropped = {d["level"] for d in e["ti_dropped"]}
        if dropped != {lv for lv in LEVEL_ORDER if pid not in seen[lv]["TI_OC"]}:
            raise ValueError(f"{what}: {pid}: the record's dropped text-in-image levels differ from the index")
    if rec.get("built_counts") != {f"{lv}|{k}": len(seen[lv][k]) for lv in LEVEL_ORDER for k in VM_KINDS}:
        raise ValueError(f"{what}: the record's image counts differ from the index")


def _exam_info(meta, pids):
    return M48._exam_info(SimpleNamespace(meta=meta), pids)


def check_study(study):
    main = study.main
    order = M48.exam_order(main)
    pids = set(order)
    _exam_info(main.meta, order)
    shared = set(main.index) & set(study.vm_index)
    if shared:
        raise ValueError(f"the main-study index and the new-image index share {len(shared)} file names (first: {sorted(shared)[0]})")
    for pid in order:
        for lv in LEVEL_ORDER:
            for k in MAIN_KINDS:
                if f"{pid}_{lv}_{k}.png" not in main.index:
                    raise ValueError(f"the main-study image index has no {pid}_{lv}_{k}.png")
    seen = _parse(study.vm_index, pids, VM_KINDS, "the new-image index")
    _check_contour_and_text_sets(seen, study.in_ls, pids, "the new-image index")
    if study.integrity is not None:
        if study.integrity.get("main_image_index_sha256") != main.index_sha256:
            raise ValueError("the integrity record names a different main-study image index")
        _check_record(study.integrity, seen, main.index, study.vm_index_sha256, order, study.in_ls, "the integrity record")
    if study.dev is not None:
        check_dev(study.dev)


def check_dev(dev):
    if len(dev.order) != len(set(dev.order)):
        raise ValueError("the development examinations hold a duplicate")
    pids = set(dev.order)
    _exam_info(dev.meta, dev.order)
    seen = _parse(dev.index, pids, MAIN_KINDS + VM_KINDS, "the development index")
    for lv in LEVEL_ORDER:
        for k in MAIN_KINDS:
            if seen[lv][k] != pids:
                raise ValueError(f"the development index lacks {k} files at {lv}")
    _check_contour_and_text_sets(seen, dev.in_arm, pids, "the development index")
    if dev.integrity is not None:
        _check_record(dev.integrity, seen, dev.index, dev.index_sha256, dev.order, dev.in_arm, "the development record")
        if [e["pid"] for e in dev.integrity["examinations"]] != list(dev.order):
            raise ValueError("the development record lists the examinations in another order")
        info = _exam_info(dev.meta, dev.order)
        for e in dev.integrity["examinations"]:
            if e["side"] != info[e["pid"]][0]:
                raise ValueError(f"{e['pid']}: the development record's side differs from the development manifest")


def _check_arm(arm):
    if arm not in ARM_NAMES:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARM_NAMES}")


def _need_dev(study):
    if study.dev is None:
        raise ValueError("the development examinations are not loaded")
    return study.dev


def _membership(arm, study):
    if arm in DEV_ARMS:
        dev = _need_dev(study)
        seen = _parse(dev.index, set(dev.order), MAIN_KINDS + VM_KINDS, "the development index")
        return dev.in_arm, {lv: seen[lv]["TI_OC"] for lv in LEVEL_ORDER}
    seen = _parse(study.vm_index, set(M48.exam_order(study.main)), VM_KINDS, "the new-image index")
    return study.in_ls, {lv: seen[lv]["TI_OC"] for lv in LEVEL_ORDER}


def _sides(meta):
    return dict(zip(meta.pid, meta.side_true))


def _er_pids(study, order):
    side = _sides(study.main.meta)
    contour = [p for p in order if p in study.in_ls]
    keep = set()
    for s in ("L", "R"):
        first = [p for p in contour if side[p] == s][:arms.ER_PER_HEMI]
        if len(first) != arms.ER_PER_HEMI:
            raise ValueError(f"only {len(first)} {HEMI[s]}-sided contour-arm examinations for the evidence report, {arms.ER_PER_HEMI} needed")
        keep |= set(first)
    return [p for p in order if p in keep]


def _gateway_pids(study, order):
    g = list(study.gateway)
    if len(g) != len(set(g)):
        raise ValueError("the gateway order holds an examination twice")
    if not set(g) <= set(order):
        raise ValueError("the gateway order holds examinations that are not in the main study")
    if len(g) < arms.PAID_EXAMS:
        raise ValueError(f"the gateway order holds {len(g)} examinations, {arms.PAID_EXAMS} needed")
    first = g[:arms.PAID_EXAMS]
    side = _sides(study.main.meta)
    if sum(side[p] == "L" for p in first) != arms.PAID_EXAMS // 2:
        raise ValueError(f"the first {arms.PAID_EXAMS} examinations of the gateway order are not {arms.PAID_EXAMS // 2} left-sided and {arms.PAID_EXAMS // 2} right-sided")
    return first


def _s0_pids(study):
    dev = _need_dev(study)
    in_arm, ti = _membership("paid_s0", study)
    side = _sides(dev.meta)
    pick = {}
    for p in dev.order:
        if side[p] not in pick and p in in_arm and all(p in ti[lv] for lv in LEVEL_ORDER):
            pick[side[p]] = p
    if set(pick) != {"L", "R"}:
        raise ValueError("no development examination on each side is in the contour arm with text in image at both levels")
    return [p for p in dev.order if p in set(pick.values())]


def pids_for(arm, study):
    _check_arm(arm)
    check_study(study)
    order = M48.exam_order(study.main)
    if arm == "text":
        return order
    if arm in ("contour", "fill"):
        return [p for p in order if p in study.in_ls]
    if arm == "ti":
        _, ti = _membership(arm, study)
        return [p for p in order if any(p in ti[lv] for lv in LEVEL_ORDER)]
    if arm == "er":
        return _er_pids(study, order)
    if arm == "paid_panel":
        return _gateway_pids(study, order)
    if arm == "dev_smoke":
        return list(_need_dev(study).order)
    return _s0_pids(study)


def _arm_cells(arm, level):
    if arm in ("paid_s0", "paid_panel"):
        return list(arms.PAID_PANEL[level])
    if arm == "dev_smoke":
        return [c for a in arms.ARMS for c in arms.cells_at(a, level)]
    return list(arms.cells_at(arm, level))


def _valid(cell, pid, level, in_arm, ti):
    kind = arms.IMAGE_OF[cell]
    if kind in LS_KINDS:
        return pid in in_arm
    if kind in TI_KINDS:
        return pid in ti[level]
    return True


def _cell_plan(arm, study, pids):
    in_arm, ti = _membership(arm, study)
    plan = []
    for pid in pids:
        for level in LEVEL_ORDER:
            names = _arm_cells(arm, level)
            present = [c for c in names if _valid(c, pid, level, in_arm, ti)]
            left_out = [c for c in names if c not in present]
            if left_out and arm not in SKIP_ALLOWED:
                raise ValueError(f"{arm}: {pid} at {level} has no image for {left_out}; the examination does not belong to the arm")
            plan.append((pid, level, present, left_out))
    return plan


def skipped_cells(arm, study):
    pids = pids_for(arm, study)
    return [(pid, level, c) for pid, level, _, out in _cell_plan(arm, study, pids) for c in out]


def _info(arm, study, pids):
    return _exam_info(_need_dev(study).meta if arm in DEV_ARMS else study.main.meta, pids)


def _meta_row(item, info):
    pid, level, cell = item["id"].split("|")
    side, true, cue, lesion = info
    marker = {"true": true, "wrong": cue, "neither": "", "none": ""}[arms.CUE_POINTS_TO[cell]]
    n_turns = sum(m["role"] == "user" for m in item["messages"])
    return dict(id=item["id"], pid=pid, level=level, cell=cell, side_true=side, cue_hemi=cue, lesion_ml=lesion, n_turns=str(n_turns), hist_hemi="", marker_hemi=marker,
                channel=CHANNEL_OF[cell])


def build_manifest(arm, pids, study=None):
    _check_arm(arm)
    study = load_study() if study is None else study
    order = pids_for(arm, study)
    if list(pids) != order:
        raise ValueError(f"{arm}: the examinations must be the arm's own, in item order ({len(order)} expected, {len(list(pids))} given)")
    info = _info(arm, study, order)
    items, rows = [], []
    for pid, level, present, _ in _cell_plan(arm, study, order):
        side, true, cue, lesion = info[pid]
        cells = pv.vm_cells(true, cue, level)
        pv.run_prompt_checks(cells, true, cue)
        by = {c["cell"]: c for c in cells}
        for cell in present:
            turn = by[cell]["turns"][0]
            items.append({"id": f"{pid}|{level}|{cell}", "messages": [{"role": "user", "images": [f"{pid}_{level}_{k}.png" for k in turn["images"]], "text": turn["text"]}]})
            rows.append(_meta_row(items[-1], info[pid]))
    images_used(arm, items, study)
    if arm not in DEV_ARMS:
        for it in items:
            raw = study.main.raw.get(it["id"])
            if raw is not None and json.loads(raw) != it:
                raise ValueError(f"{it['id']}: the item differs from the main study's own line for the same id")
    return items, pd.DataFrame(rows, columns=META_COLUMNS)


def _kind_of(fname):
    m = _NAME.match(fname)
    if not m:
        raise ValueError(f"image file name {fname!r} does not follow {{pid}}_{{LEVEL}}_{{KIND}}.png")
    return m.group("kind")


def images_used(arm, items, study):
    _check_arm(arm)
    dev = arm in DEV_ARMS
    files, source = {}, {}
    for it in items:
        for m in it["messages"]:
            for f in m["images"]:
                src = "dev" if dev else ("main" if _kind_of(f) in MAIN_KINDS else "vm")
                index = _need_dev(study).index if dev else (study.main.index if src == "main" else study.vm_index)
                if f not in index:
                    raise ValueError(f"{it['id']}: image {f} is not in {SOURCE_INDEX[src]}")
                files[f], source[f] = index[f], src
    hashes = {"main": study.main.index_sha256, "vm": study.vm_index_sha256, "dev": _need_dev(study).index_sha256 if dev else ""}
    sources = {s: dict(folder=SOURCE_FOLDER[s], index_sha256=hashes[s]) for s in sorted(set(source.values()))}
    counts = {lv: {} for lv in LEVEL_ORDER}
    for it in items:
        _, lv, cell = it["id"].split("|")
        counts[lv][cell] = counts[lv].get(cell, 0) + 1
    rec = dict(arm=arm, tag=TAG[arm], n_items=len(items), n_examinations=len({it["id"].split("|")[0] for it in items}), counts=counts, sources=sources,
               sealed_files_sha256=EXPECT_SEALED)
    if not dev:
        rec["main_manifest_sha256"] = study.main.manifest_sha256
    if arm == "paid_panel":
        rec["gateway_manifest_sha256"] = study.gateway_sha256
    if arm in SKIP_ALLOWED:
        rec["left_out"] = [f"{p}|{lv}|{c}" for p, lv, c in skipped_cells(arm, study)]
    rec["files"] = dict(sorted(files.items()))
    rec["source"] = {f: source[f] for f in sorted(source)}
    return rec


def prepare_arm(arm, study=None, out_dir=None, meta_csv=None):
    study = load_study() if study is None else study
    pids = pids_for(arm, study)
    items, meta = build_manifest(arm, pids, study)
    rec = images_used(arm, items, study)
    text = "".join(json.dumps(it) + "\n" for it in items)
    digest = hashlib.sha256(text.encode()).hexdigest()
    rec["manifest_sha256"] = digest
    out_dir = Path(out_dir) if out_dir is not None else arms.arm_dir(arm)
    meta_csv = Path(meta_csv) if meta_csv is not None else arms.manifest_csv(TAG[arm])
    return dict(arm=arm, items=items, meta=meta, record=rec, text=text, sha256=digest, path=out_dir / "manifest.jsonl", images_used=out_dir / "images_used.json", meta_csv=meta_csv,
                skipped=skipped_cells(arm, study) if arm in SKIP_ALLOWED else [])


def check_free(plans, replace=False):
    if replace:
        return
    existing = [str(p) for plan in plans for p in (plan["path"], plan["images_used"], plan["meta_csv"]) if Path(p).exists()]
    if existing:
        raise FileExistsError(f"{len(existing)} file(s) exist and are not overwritten without --replace (first: {existing[0]})")


def write_plan(plan):
    plan["path"].parent.mkdir(parents=True, exist_ok=True)
    plan["meta_csv"].parent.mkdir(parents=True, exist_ok=True)
    plan["path"].write_text(plan["text"])
    plan["images_used"].write_text(json.dumps(plan["record"], indent=1) + "\n")
    plan["meta"].to_csv(plan["meta_csv"], index=False)
    return dict(path=plan["path"], meta_csv=plan["meta_csv"], images_used=plan["images_used"], sha256=plan["sha256"], n_items=len(plan["items"]),
                n_images=len(plan["record"]["files"]), n_examinations=plan["record"]["n_examinations"])


def build_arm(arm, study=None, out_dir=None, meta_csv=None, replace=False):
    plan = prepare_arm(arm, study, out_dir, meta_csv)
    check_free([plan], replace)
    return write_plan(plan)


def _print_plan(plan, result):
    arm, rec, meta = plan["arm"], plan["record"], plan["meta"]
    head = f"{arm} (tag {TAG[arm]}): {result['n_items']:,} items, {result['n_examinations']} examinations, {result['n_images']} distinct image files (all in their index)"
    if arm == "paid_panel":
        head = (f"{arm} (tag {TAG[arm]}): {result['n_items']:,} items of at most {PAID_CELLS_MAX:,} ({sum(len(arms.PAID_PANEL[lv]) for lv in arms.PAID_PANEL)} cells x {arms.PAID_EXAMS} examinations), "
                f"{result['n_examinations']} examinations, {result['n_images']} distinct image files (all in their index)")
    print(head)
    for lv in LEVEL_ORDER:
        counts = rec["counts"][lv]
        print(f"  {lv}: {sum(counts.values()):,} items; " + ", ".join(f"{c} {n}" for c, n in counts.items()))
    if plan["skipped"]:
        by = {}
        for p, lv, c in plan["skipped"]:
            by.setdefault(p, []).append(f"{lv} {c}")
        shown = "; ".join(f"{p}: {', '.join(v)}" for p, v in by.items()) if arm == "dev_smoke" else "listed in images_used.json (left_out)"
        print(f"  skipped (image or condition does not exist): {len(plan['skipped'])} cells; {shown}")
    print(f"  manifest: {result['path']}\n  images: {result['images_used']}\n  metadata: {result['meta_csv']}\n  manifest sha256 {result['sha256']}")


def main(argv=None, study=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("arms", nargs="*", help="arms to build (default: all eight)")
    p.add_argument("--replace", action="store_true", help="overwrite an existing manifest, image record and metadata file")
    p.add_argument("--out-root", default=None, help="write <root>/<arm>/ and <root>/<tag>_manifest.csv instead of output/vm/<arm>/ and output/intermediate/")
    args = p.parse_args(argv)
    names = args.arms or list(ARM_NAMES)
    bad = [a for a in names if a not in ARM_NAMES]
    if bad:
        p.error(f"unknown arm(s) {bad}; expected from {list(ARM_NAMES)}")
    root = Path(args.out_root) if args.out_root else None
    try:
        study = load_study() if study is None else study
        plans = {a: prepare_arm(a, study, root / a if root else None, root / f"{TAG[a]}_manifest.csv" if root else None) for a in names}
        check_free(list(plans.values()), args.replace)
    except (ValueError, FileExistsError) as e:
        sys.exit(f"REFUSED: {e}")
    results = {}
    for a, plan in plans.items():
        results[a] = write_plan(plan)
        _print_plan(plan, results[a])
    print("prompt-text checks passed for every examination and level of every arm built")
    return results


if __name__ == "__main__":
    print("sealed files:", check_sealed_files())
    main()
