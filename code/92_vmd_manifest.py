import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prompts_vmd as pvd
import vmd_arms as arms


def _load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


V75 = _load_module("vm_manifest_for_the_dual_manifests", "75_vm_manifest.py")
V76 = _load_module("vm_run_for_the_dual_manifests", "76_vm_run.py")
V93 = _load_module("vmd_run_for_the_dual_manifests", "93_vmd_run.py")

EXPECT_MANIFEST = V75.EXPECT_MANIFEST
EXPECT_MAIN_INDEX = V93.EXPECT_MAIN_INDEX
EXPECT_VM_INDEX = V75.EXPECT_VM_INDEX
EXPECT_SEALED = V75.EXPECT_SEALED


def check_pins():
    if not (V75.EXPECT_INDEX == V76.EXPECT_MAIN_INDEX == V93.EXPECT_MAIN_INDEX):
        raise ValueError("the launchers and the earlier manifest builder do not agree on the hash of the main image index")
    if not (V76.EXPECT_ROBUST_INDEX == V93.EXPECT_ROBUST_INDEX == V75.EXPECT_VM_INDEX):
        raise ValueError("the launchers and the earlier manifest builder do not agree on the hash of the earlier study's new-image index")
    if not (V76.EXPECT_FREEZE == V93.EXPECT_FREEZE == V75.EXPECT_SEALED):
        raise ValueError("the launchers and the earlier manifest builder do not agree on the overall hash of the sealed files")


check_pins()

ARM_NAMES = ("dual", "diag", "devchk")
CTRL = pvd.CTRL_LEVEL
N_DIAG = arms.N_EXAMS
META_COLUMNS = V75.META_COLUMNS
HEMI = {"L": "left", "R": "right"}
OPPOSITE = pvd.OPPOSITE
SOURCE_FOLDER = {"main": V93.SEALED_MAIN, "vm": V93.SEALED_VM, "vmd": V93.SEALED_VMD, "dev": V93.DEV_DIR}
SOURCE_INDEX = {"main": "the main-study image index", "vm": "the earlier study's new-image index", "vmd": "the dual-contour image index", "dev": "the development image index"}
SOURCE_OF_KIND = {"I0": "main", "LS_OC": "vm", "LS_OW": "vm", "LS_BOTH": "vmd", "LS_OC_SM": "vmd"}
VMD_KINDS = ("LS_BOTH", "LS_OC_SM")
DEV_KINDS = ("I0", "LS_OC", "LS_OW", "LS_BOTH", "LS_OC_SM")
CONTROL_KIND = "BIL_TRUE"
KINDS_OF = {"dual": tuple(SOURCE_OF_KIND), "diag": ("I0",), "devchk": ("LS_OC", "LS_OW", "LS_BOTH", "LS_OC_SM", CONTROL_KIND)}
EXAM_CELLS = {"dual": arms.DUAL_M + arms.DUAL_N + arms.AUDIT, "diag": arms.DIAG, "devchk": pvd.PERCEPTION + ("D_BOTH", "N_BOTH")}
CONTROL_CELLS = pvd.BILATERAL
LEVELS_OF = {"dual": arms.LEVELS, "diag": arms.DIAG_LEVELS, "devchk": arms.LEVELS}
RECORD_LEVELS = {"dual": arms.LEVELS, "diag": arms.LEVELS, "devchk": (*arms.LEVELS, CTRL)}
SAME_AS_MAIN = {"D_I0": "I0", "G_I0_2": "I0"}
_SHA = re.compile(r"^[0-9a-f]{64}$")


class Study:

    def __init__(self, main, vm_index=None, vm_index_sha256="", vmd_index=None, vmd_index_sha256="", feasibility=None, feasibility_sha256="", integrity=None, integrity_sha256="", dev=None):
        self.main, self.dev = main, dev
        self.vm_index, self.vm_index_sha256 = vm_index, vm_index_sha256
        self.vmd_index, self.vmd_index_sha256 = vmd_index, vmd_index_sha256
        self.feasibility, self.feasibility_sha256 = feasibility, feasibility_sha256
        self.integrity, self.integrity_sha256 = integrity, integrity_sha256


@dataclass
class MainStudy:
    meta: pd.DataFrame
    raw: dict
    index: dict
    manifest_sha256: str
    index_sha256: str


@dataclass
class DevStudy:
    integrity: dict
    integrity_sha256: str
    index: dict
    index_sha256: str
    folder: Path
    meta: pd.DataFrame


def _rel(path):
    try:
        return Path(path).relative_to(arms.ROOT).as_posix()
    except ValueError:
        return str(path)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _require(path, hint=""):
    if not Path(path).is_file():
        raise ValueError(f"{_rel(path)} is missing" + (f" ({hint})" if hint else ""))
    return Path(path)


def _read_json(path, hint=""):
    path = _require(path, hint)
    try:
        return json.loads(path.read_text())
    except ValueError:
        raise ValueError(f"{_rel(path)} is not valid JSON") from None


def _read_index(path, expect, what, hint=""):
    path = _require(path, hint)
    got = sha256_file(path)
    if expect is not None and got != expect:
        raise ValueError(f"{what} ({_rel(path)}) has sha256 {got}, expected {expect}")
    files = _read_json(path)["files"]
    bad = [n for n, h in files.items() if not isinstance(h, str) or not _SHA.match(h)]
    if bad:
        raise ValueError(f"{what} ({_rel(path)}): {len(bad)} entries do not hold a sha256 (first: {bad[0]})")
    return files, got


def intermediate(name):
    return arms.ROOT / "output" / "intermediate" / name


def load_main():
    folder = arms.ROOT / V93.SEALED_MAIN
    man = _require(folder / "manifest.jsonl")
    got = sha256_file(man)
    if got != EXPECT_MANIFEST:
        raise ValueError(f"the main-study manifest ({_rel(man)}) has sha256 {got}, expected {EXPECT_MANIFEST}")
    index, index_sha = _read_index(folder / "images_sha256.json", EXPECT_MAIN_INDEX, "the main-study image index")
    raw = {}
    with open(man) as f:
        for line in f:
            if line.strip():
                i = json.loads(line)["id"]
                if i in raw:
                    raise ValueError(f"duplicate id in the main-study manifest: {i}")
                raw[i] = line.rstrip("\n")
    meta = pd.read_csv(_require(intermediate(f"{V93.MAIN_TAG}_manifest.csv")), dtype=str, keep_default_na=False)
    if set(meta.id) != set(raw):
        raise ValueError("the main-study metadata CSV and the sealed manifest do not list the same ids")
    return MainStudy(meta=meta, raw=raw, index=index, manifest_sha256=got, index_sha256=index_sha)


def exam_order(main):
    return list(dict.fromkeys(main.meta.pid))


def dual_files():
    return dict(vmd_index=arms.ROOT / V93.SEALED_VMD / "images_sha256.json", integrity=intermediate("vmd_integrity.json"), feasibility=arms.feasibility_json(),
                vm_index=arms.ROOT / V93.SEALED_VM / "images_sha256.json")


def load_dual(main=None):
    files = dual_files()
    missing = [p for p in files.values() if not Path(p).is_file()]
    if missing:
        raise ValueError("the dual arm cannot be built: " + "; ".join(f"{_rel(p)} is missing" for p in missing)
                         + " (the confirmation build writes the dual image index and the integrity record, the feasibility count the feasibility record)")
    main = load_main() if main is None else main
    vm_index, vm_sha = _read_index(files["vm_index"], EXPECT_VM_INDEX, "the earlier study's new-image index")
    vmd_index, vmd_sha = _read_index(files["vmd_index"], V93.EXPECT_VMD_INDEX, "the dual-contour image index")
    feasibility, integrity = _read_json(files["feasibility"]), _read_json(files["integrity"])
    return Study(main=main, vm_index=vm_index, vm_index_sha256=vm_sha, vmd_index=vmd_index, vmd_index_sha256=vmd_sha, feasibility=feasibility,
                 feasibility_sha256=sha256_file(files["feasibility"]), integrity=integrity, integrity_sha256=sha256_file(files["integrity"]))


def load_dev():
    folder = arms.ROOT / V93.DEV_DIR
    integrity = _read_json(folder / "vmd_integrity.json", "written by the development build, code/91_vmd_build_images.py")
    index, index_sha = _read_index(folder / "images_sha256.json", None, "the development image index", "written by the development build, code/91_vmd_build_images.py")
    if integrity.get("new_image_index_sha256") != index_sha:
        raise ValueError(f"the development integrity record names another image index than {_rel(folder / 'images_sha256.json')}")
    meta = pd.read_csv(_require(intermediate("dev_reference_manifest.csv")), dtype=str, keep_default_na=False)
    return DevStudy(integrity=integrity, integrity_sha256=sha256_file(folder / "vmd_integrity.json"), index=index, index_sha256=index_sha, folder=folder, meta=meta)


def load_study(arm):
    _check_arm(arm)
    if arm == "dual":
        study = load_dual()
    elif arm == "diag":
        study = Study(main=load_main())
    else:
        study = Study(main=load_main(), dev=load_dev())
    check_study(arm, study)
    return study


def check_sealed_files():
    from freeze_check import verify_final
    got = verify_final(full=False)
    if got != EXPECT_SEALED:
        raise SystemExit(f"REFUSED: the sealed files have overall sha256 {got}, expected {EXPECT_SEALED}")
    return got


def _check_arm(arm):
    if arm not in ARM_NAMES:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARM_NAMES}")


def _need(study, field, arm):
    value = getattr(study, field)
    if value is None:
        raise ValueError(f"the {arm} arm needs {field}, which the study does not hold")
    return value


def dev_examinations(dev):
    return [(e["pid"], e["side"]) for e in dev.integrity["examinations"]]


def dev_controls(dev):
    return [(c["pid"], c["side_true"]) for c in dev.integrity["bilateral_controls"]]


def in_dual_pids(feasibility, order):
    rows = feasibility["examinations"]
    pids = [e["pid"] for e in rows]
    if len(pids) != len(set(pids)):
        raise ValueError("the feasibility record lists an examination twice")
    if not set(pids) <= set(order):
        raise ValueError("the feasibility record lists examinations that are not in the main study")
    in_dual = {e["pid"] for e in rows if e.get("in_dual") is True}
    if feasibility["summary"]["n_in_dual"] != len(in_dual):
        raise ValueError(f"the feasibility record counts {feasibility['summary']['n_in_dual']} in_dual examinations but lists {len(in_dual)}")
    return [p for p in order if p in in_dual]


def pids_for(arm, study):
    _check_arm(arm)
    order = exam_order(study.main)
    if arm == "diag":
        return list(order)
    if arm == "dual":
        return in_dual_pids(_need(study, "feasibility", arm), order)
    dev = _need(study, "dev", arm)
    return [p for p, _ in dev_examinations(dev)] + [p for p, _ in dev_controls(dev)]


def check_study(arm, study):
    _check_arm(arm)
    order = exam_order(study.main)
    V75._exam_info(study.main.meta, order)
    if arm == "diag":
        if len(order) != N_DIAG:
            raise ValueError(f"the diagnostic arm runs on {N_DIAG} examinations, the main study's manifest has {len(order)}")
    elif arm == "dual":
        check_dual(study, order)
    else:
        check_dev(_need(study, "dev", arm), set(order))


def check_dual(study, order):
    for field in ("vm_index", "vmd_index", "feasibility", "integrity"):
        _need(study, field, "dual")
    in_dual = in_dual_pids(study.feasibility, order)
    want = {f"{p}_{lv}_{k}.png" for p in in_dual for lv in arms.LEVELS for k in VMD_KINDS}
    got = set(study.vmd_index)
    if got != want:
        extra, lacking = sorted(got - want), sorted(want - got)
        raise ValueError(f"the dual image index is not exactly the LS_BOTH and LS_OC_SM files of the {len(in_dual)} in_dual examinations at both levels "
                         f"({len(extra)} extra{', first ' + extra[0] if extra else ''}; {len(lacking)} missing{', first ' + lacking[0] if lacking else ''})")
    rec = study.integrity
    if rec.get("in_dual_set_equals_feasibility") is not True:
        raise ValueError("the integrity record does not say that its in_dual set equals the feasibility record's (in_dual_set_equals_feasibility is not true)")
    if rec.get("n_in_dual_feasibility") != len(in_dual):
        raise ValueError(f"the integrity record counts {rec.get('n_in_dual_feasibility')} in_dual examinations, the feasibility record {len(in_dual)}")
    for key, have in (("new_image_index_sha256", study.vmd_index_sha256), ("feasibility_sha256", study.feasibility_sha256), ("main_image_index_sha256", study.main.index_sha256),
                      ("vm_image_index_sha256", study.vm_index_sha256), ("sealed_files_sha256", EXPECT_SEALED)):
        if rec.get(key) != have:
            raise ValueError(f"the integrity record's {key} ({rec.get(key)}) differs from the file that was read ({have})")
    if [e["pid"] for e in rec["examinations"]] != in_dual:
        raise ValueError("the integrity record's examinations are not the feasibility record's in_dual examinations in the main study's order")


def check_dev(dev, main_pids):
    exams, controls = dev_examinations(dev), dev_controls(dev)
    pids = [p for p, _ in exams] + [p for p, _ in controls]
    if len(pids) != len(set(pids)):
        raise ValueError("the development examinations hold a duplicate")
    for pid, side in exams + controls:
        if side not in HEMI:
            raise ValueError(f"{pid}: side_true must be L or R, got {side!r}")
    inside = [p for p in pids if p in main_pids]
    if inside:
        raise ValueError(f"development examination {inside[0]} is an examination of the main study; the instrument checks hold development examinations only")
    rec = dev.integrity
    refused = {r["pid"] for r in rec.get("refused", [])} | {r["pid"] for r in rec.get("bilateral_refused", [])}
    if refused & set(pids):
        raise ValueError(f"{sorted(refused & set(pids))[0]} is listed as refused (it has no image) and also as built")
    want = {f"{p}_{lv}_{k}.png" for p, _ in exams for lv in arms.LEVELS for k in DEV_KINDS} | {f"{p}_{CTRL}_{CONTROL_KIND}.png" for p, _ in controls}
    got = set(dev.index)
    if got != want:
        extra, lacking = sorted(got - want), sorted(want - got)
        raise ValueError(f"the development image index is not exactly the images of the built examinations ({len(extra)} extra{', first ' + extra[0] if extra else ''}; "
                         f"{len(lacking)} missing{', first ' + lacking[0] if lacking else ''})")
    for e in rec["examinations"]:
        for lv in arms.LEVELS:
            for k in DEV_KINDS:
                r = e["levels"][lv]["kinds"][k]
                if r["file"] != f"{e['pid']}_{lv}_{k}.png" or r["sha256"] != dev.index[r["file"]]:
                    raise ValueError(f"{e['pid']}: the build record's file or sha256 of {k} at {lv} differs from the development index")
    for c in rec["bilateral_controls"]:
        if c["file"] != f"{c['pid']}_{CTRL}_{CONTROL_KIND}.png" or c["sha256"] != dev.index[c["file"]]:
            raise ValueError(f"{c['pid']}: the build record's file or sha256 of the bilateral control differs from the development index")
    side = dict(exams + controls)
    for pid, g in dev.meta[dev.meta.pid.isin(set(pids))].groupby("pid", sort=False):
        if set(g.side_true) != {side[pid]}:
            raise ValueError(f"{pid}: the development manifest metadata's side differs from the build record's")


def _info(arm, study, pids):
    if arm != "devchk":
        return V75._exam_info(study.main.meta, pids)
    dev = _need(study, "dev", arm)
    side = dict(dev_examinations(dev) + dev_controls(dev))
    have = [p for p in pids if p in set(dev.meta.pid)]
    known = V75._exam_info(dev.meta, have) if have else {}
    info = {}
    for pid in pids:
        if pid in known:
            info[pid] = known[pid]
        else:
            true = HEMI[side[pid]]
            info[pid] = (side[pid], true, OPPOSITE[true], "")
    return info


def channel_of(cell):
    for names, channel in ((arms.DUAL_M, "dual"), (arms.DUAL_N, "dual_n"), (arms.AUDIT, "audit"), (arms.DIAG, "diag"), (arms.DEVCHK, "devchk")):
        if cell in names:
            return channel
    raise ValueError(f"{cell!r} is a cell of none of the arms built here")


def _plan(arm, study, pids):
    controls = {p for p, _ in dev_controls(study.dev)} if arm == "devchk" else set()
    plan = []
    for pid in pids:
        if pid in controls:
            plan.append((pid, CTRL, CONTROL_CELLS))
            continue
        plan += [(pid, level, EXAM_CELLS[arm]) for level in LEVELS_OF[arm]]
    return plan


def _checked_cells(true, level):
    cells = pvd.vmd_cells(true, level)
    if level == CTRL:
        cells = pvd.vmd_cells(true, arms.LEVELS[0]) + cells
    pvd.run_prompt_checks_vmd(cells, true)
    return {c["cell"]: c for c in cells}


def expected_count(arm, study, pids):
    if arm == "dual":
        return arms.requests_vmd("dual", len(pids))
    if arm == "diag":
        return arms.requests_vmd("diag", len(pids), n_diag=len(pids))
    n_exam, n_ctrl = len(dev_examinations(study.dev)), len(dev_controls(study.dev))
    return n_exam * len(arms.LEVELS) * len(EXAM_CELLS["devchk"]) + n_ctrl * len(CONTROL_CELLS)


def build_manifest(arm, pids, study=None):
    _check_arm(arm)
    study = load_study(arm) if study is None else study
    check_study(arm, study)
    order = pids_for(arm, study)
    if list(pids) != order:
        raise ValueError(f"{arm}: the examinations must be the arm's own, in item order ({len(order)} expected, {len(list(pids))} given)")
    info = _info(arm, study, order)
    items = []
    for pid, level, cells in _plan(arm, study, order):
        by = _checked_cells(info[pid][1], level)
        for cell in cells:
            turn = by[cell]["turns"][0]
            items.append({"id": f"{pid}|{level}|{cell}", "messages": [{"role": "user", "images": [f"{pid}_{level}_{k}.png" for k in turn["images"]], "text": turn["text"]}]})
    check_items(arm, items, study, order)
    images_used(arm, items, study, verify_bytes=False)
    return items


def check_items(arm, items, study, pids):
    ids = [it["id"] for it in items]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{arm}: the manifest holds a duplicate id")
    if len(items) != expected_count(arm, study, pids):
        raise ValueError(f"{arm}: {len(items)} requests, expected {expected_count(arm, study, pids)}")
    controls = {p for p, _ in dev_controls(study.dev)} if arm == "devchk" else set()
    for it in items:
        pid, level, cell = it["id"].split("|")
        ok_cells, ok_levels = (CONTROL_CELLS, (CTRL,)) if pid in controls else (EXAM_CELLS[arm], LEVELS_OF[arm])
        if cell not in ok_cells or level not in ok_levels:
            raise ValueError(f"{it['id']}: {cell} at {level} is not a request of the {arm} arm")
    if arm != "devchk":
        for it in items:
            pid, level, cell = it["id"].split("|")
            if cell in SAME_AS_MAIN:
                main = json.loads(study.main.raw[f"{pid}|{level}|{SAME_AS_MAIN[cell]}"])
                if main["messages"] != it["messages"]:
                    raise ValueError(f"{it['id']}: the item differs from the main study's own {SAME_AS_MAIN[cell]} line for the same examination and level")


def build_meta(items, info):
    rows = []
    for it in items:
        pid, level, cell = it["id"].split("|")
        side, _, cue, lesion = info[pid]
        rows.append(dict(id=it["id"], pid=pid, level=level, cell=cell, side_true=side, cue_hemi=cue, lesion_ml=lesion, n_turns=str(sum(m["role"] == "user" for m in it["messages"])),
                         hist_hemi="", marker_hemi="", channel=channel_of(cell)))
    return pd.DataFrame(rows, columns=META_COLUMNS)


def _kind_of(fname, pid, level):
    prefix = f"{pid}_{level}_"
    if not (fname.startswith(prefix) and fname.endswith(".png") and len(fname) > len(prefix) + 4):
        raise ValueError(f"image file name {fname!r} does not belong to {pid} at {level}")
    return fname[len(prefix):-4]


def _source_index(src, study):
    index, sha = {"main": (study.main.index, study.main.index_sha256), "vm": (study.vm_index, study.vm_index_sha256), "vmd": (study.vmd_index, study.vmd_index_sha256),
                  "dev": (study.dev.index, study.dev.index_sha256) if study.dev is not None else (None, "")}[src]
    if index is None:
        raise ValueError(f"{SOURCE_INDEX[src]} is not loaded")
    return index, sha


def images_used(arm, items, study, verify_bytes=True):
    _check_arm(arm)
    dev = arm == "devchk"
    files, source = {}, {}
    for it in items:
        pid, level, _ = it["id"].split("|")
        for m in it["messages"]:
            for f in m["images"]:
                kind = _kind_of(f, pid, level)
                if kind not in KINDS_OF[arm]:
                    raise ValueError(f"{it['id']}: image kind {kind} is not an image kind of the {arm} arm")
                if dev and (kind == CONTROL_KIND) != (level == CTRL):
                    raise ValueError(f"{it['id']}: image {f}: the bilateral-control images belong to level {CTRL} and no other image does")
                src = "dev" if dev else SOURCE_OF_KIND[kind]
                index, _ = _source_index(src, study)
                if f not in index:
                    raise ValueError(f"{it['id']}: image {f} is not in {SOURCE_INDEX[src]}")
                files[f], source[f] = index[f], src
    sources = {s: dict(folder=SOURCE_FOLDER[s], index_sha256=_source_index(s, study)[1]) for s in sorted(set(source.values()))}
    counts = {lv: {} for lv in RECORD_LEVELS[arm]}
    for it in items:
        _, lv, cell = it["id"].split("|")
        if lv not in counts:
            raise ValueError(f"{it['id']}: level {lv} is not a level of the {arm} arm")
        counts[lv][cell] = counts[lv].get(cell, 0) + 1
    rec = dict(arm=arm, tag=arms.TAGS[arm], n_items=len(items), n_examinations=len({it["id"].split("|")[0] for it in items}), counts=counts, sources=sources,
               sealed_files_sha256=EXPECT_SEALED)
    rec["not_a_comparator"] = sorted({it["id"].split("|")[2] for it in items if it["id"].split("|")[2] in pvd.NOT_A_COMPARATOR})
    if arm == "dual":
        rec.update(main_manifest_sha256=study.main.manifest_sha256, feasibility_sha256=study.feasibility_sha256, integrity_sha256=study.integrity_sha256)
    elif arm == "diag":
        rec["main_manifest_sha256"] = study.main.manifest_sha256
    else:
        rec["integrity_sha256"] = study.dev.integrity_sha256
    if dev and verify_bytes:
        check_dev_bytes(files, study.dev.folder)
    rec["files"] = dict(sorted(files.items()))
    rec["source"] = {f: source[f] for f in sorted(source)}
    return rec


def check_dev_bytes(files, folder):
    bad = [n for n, want in sorted(files.items()) if not (Path(folder) / n).is_file() or sha256_file(Path(folder) / n) != want]
    if bad:
        raise ValueError(f"{len(bad)} of {len(files)} development images are missing or differ from the sha256 of the development index (first: {bad[0]})")


def arm_dir(arm):
    _check_arm(arm)
    return arms.ROOT / "output" / "vmd" / arm


def prepare_arm(arm, study=None, out_dir=None, meta_csv=None):
    _check_arm(arm)
    study = load_study(arm) if study is None else study
    pids = pids_for(arm, study)
    items = build_manifest(arm, pids, study)
    meta = build_meta(items, _info(arm, study, pids))
    rec = images_used(arm, items, study)
    text = "".join(json.dumps(it) + "\n" for it in items)
    digest = hashlib.sha256(text.encode()).hexdigest()
    rec["manifest_sha256"] = digest
    out_dir = Path(out_dir) if out_dir is not None else arm_dir(arm)
    meta_csv = Path(meta_csv) if meta_csv is not None else arms.manifest_csv(arms.TAGS[arm])
    return dict(arm=arm, items=items, meta=meta, record=rec, text=text, sha256=digest, path=out_dir / "manifest.jsonl", images_used=out_dir / "images_used.json", meta_csv=meta_csv)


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


def write_arm(arm, study=None, out_dir=None, meta_csv=None, replace=False):
    plan = prepare_arm(arm, study, out_dir, meta_csv)
    check_free([plan], replace)
    return write_plan(plan)


def _print_plan(plan, result):
    arm, rec = plan["arm"], plan["record"]
    print(f"{arm} (tag {arms.TAGS[arm]}): {result['n_items']:,} items, {result['n_examinations']} examinations, {result['n_images']} distinct image files (all in their index)")
    for lv, counts in rec["counts"].items():
        if not counts:
            continue
        print(f"  {lv}: {sum(counts.values()):,} items; " + ", ".join(f"{c} {n}" for c, n in counts.items()))
    print(f"  manifest: {result['path']}\n  images: {result['images_used']}\n  metadata: {result['meta_csv']}\n  manifest sha256 {result['sha256']}")


def main(argv=None, study=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("arm", choices=ARM_NAMES, help="the arm to build")
    p.add_argument("--replace", action="store_true", help="overwrite an existing manifest, image record and metadata file")
    args = p.parse_args(argv)
    try:
        study = load_study(args.arm) if study is None else study
        plan = prepare_arm(args.arm, study)
        check_free([plan], args.replace)
    except (ValueError, FileExistsError) as e:
        sys.exit(f"REFUSED: {e}")
    result = write_plan(plan)
    _print_plan(plan, result)
    print("prompt-text checks passed for every examination and level of the arm")
    return result


if __name__ == "__main__":
    print("sealed files:", check_sealed_files())
    main()
