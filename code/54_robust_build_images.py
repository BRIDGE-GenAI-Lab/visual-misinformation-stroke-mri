import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prompts_soop as ps
import robust_arms as arms
import stimuli_robust as SR
from freeze_check import verify_final

EXPECT_FREEZE = "a89741ba7c67c768a84b46ff5fa999281ce2f1bf2b09dbddd9ee90cd36e7c032"
EXPECT_INDEX = "b8d397b6e4138a326fe12cbed6368596241e5639918bf8ad24e98b101a387c99"
STAGING = "_staging"
PREVIOUS = "_previous"
LEVEL_ORDER = ("FULL", "PARTIAL", "NONE")
META_COLUMNS = ["id", "pid", "level", "cell", "side_true", "cue_hemi", "lesion_ml", "n_turns", "hist_hemi", "marker_hemi"]
TEXT_CELL = {"S_OC": "OC", "S_OW": "OW", "S_OW_far": "OW", "R_OC": "OC", "R_OW": "OW"}
HEMI = {"L": "left", "R": "right"}
DEV_PER_SIDE = 3
VIS = ("changed_px", "mean_abs_rgb", "mean_lum_change", "mean_abs_lum_change")
STATS_COLUMNS = (["pid", "side_true", "level", "cell", "built", "reason", "file", "sha256", "marked_slice", "tile_index", "tile_row", "tile_col",
                  "n_lesion_tiles", "displayed_lesion_px", "chosen_slice", "chosen_tile_index", "chosen_tile_row", "chosen_tile_col",
                  "far_slice", "far_tile_index", "far_tile_row", "far_tile_col", "far_min_slice_distance", "far_on_brain_share", "far_fallback",
                  "tile_lesion_px", "tile_dist_center_to_lesion_centroid_mm", "tile_lesion_covered_share", "blob_brain_share",
                  "center_signed_mm", "center_dist_mm", "ring_share", "blob_share", "side_ok", "occlusion_px_ow", "occluded_fraction_oc", "max_centroid_offset_px"]
                 + [f"{v}_{s}" for s in ("native", *arms.MODELS) for v in VIS] + ["gemma_target_wh", "qwen_target_wh", "downscale"])


def now_est():
    return datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M %Z")


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def drop_sidecar(path):
    p = Path(path)
    sc = p.parent / ("._" + p.name)
    if sc.exists():
        sc.unlink()


def make_cfg(part, root=arms.ROOT, overrides=None):
    root = Path(root)
    out, inter = root / "output", root / "output" / "intermediate"
    if part == "CONFIRM":
        cfg = dict(image_dir=out / "images" / "confirm_robust_sealed",
                   arm_dirs={a: out / "robust" / a for a in SR.BUILT_ARMS},
                   meta_csv={"single_slice": inter / f"{arms.ARMS['single_slice']['tag']}_manifest.csv", "contour": inter / f"{arms.ARMS['contour']['tag']}_manifest.csv"},
                   integrity=inter / "robust_integrity.json", midline=inter / f"{arms.ARMS['contour']['tag']}_midline.json", stats=inter / "robust_stimuli_stats.csv",
                   eligibility=inter / "soop_eligibility_confirm.csv", main_manifest=inter / "confirm_manifest.csv", data_dir=root / "data" / "soop_confirm",
                   index=out / "images" / "confirm_sealed" / "images_sha256.json", index_sha256=EXPECT_INDEX, reference_dir=None, n_exams=arms.N_EXAMS,
                   freeze_full=True, contact_sheet=None, refusal=inter / "robust_build_refusal.json")
    elif part == "DEV":
        d = out / "dev_robust"
        cfg = dict(image_dir=d, arm_dirs={a: d / a for a in SR.BUILT_ARMS},
                   meta_csv={"single_slice": d / f"{arms.ARMS['single_slice']['tag']}_manifest.csv", "contour": d / f"{arms.ARMS['contour']['tag']}_manifest.csv"},
                   integrity=d / "robust_integrity.json", midline=d / f"{arms.ARMS['contour']['tag']}_midline.json", stats=d / "robust_stimuli_stats.csv",
                   eligibility=inter / "soop_eligibility_dev.csv", main_manifest=inter / "dev_reference_manifest.csv", data_dir=root / "data" / "soop_dev",
                   index=None, index_sha256=None, reference_dir=out / "images" / "dev_reference", n_exams=2 * DEV_PER_SIDE, freeze_full=False,
                   contact_sheet=out / "figures" / "audit_dev_robust_contact.png", refusal=d / "robust_build_refusal.json")
    else:
        raise SystemExit(f"unknown partition {part!r}: DEV or CONFIRM")
    cfg.update(processor_sizes=Path(SR.PROCESSOR_SIZES))
    cfg.update(overrides or {})
    if part == "CONFIRM" and root == arms.ROOT and not overrides:
        assert cfg["meta_csv"]["single_slice"] == arms.manifest_csv("robust_single") and cfg["meta_csv"]["contour"] == arms.manifest_csv("robust_contour")
        assert cfg["midline"] == arms.midline_json("robust_contour")
    return cfg


def dev_only(path):
    if "confirm" in str(path).lower():
        raise ValueError(f"refusing a confirmation path in a development step: {path}")
    return path


def load_exams(part, cfg):
    meta = pd.read_csv(cfg["main_manifest"], dtype=str, keep_default_na=False)
    E = pd.read_csv(cfg["eligibility"], dtype=str, keep_default_na=False).set_index("participant_id")
    order = list(dict.fromkeys(meta.pid))
    if part == "DEV":
        firsts = meta.drop_duplicates("pid")
        pick = {s: list(firsts[firsts.side_true == s].pid[:DEV_PER_SIDE]) for s in ("L", "R")}
        keep = set(pick["L"]) | set(pick["R"])
        order = [p for p in order if p in keep]
    if len(order) != cfg["n_exams"]:
        raise SystemExit(f"REFUSED: {len(order)} examinations found, {cfg['n_exams']} expected")
    exams = []
    for pid in order:
        g = meta[meta.pid == pid]
        side = set(g.side_true)
        if len(side) != 1 or next(iter(side)) not in HEMI:
            raise SystemExit(f"REFUSED: {pid}: side_true is not one value L or R")
        side = side.pop()
        cue = "right" if side == "L" else "left"
        if "cue_hemi" in g and set(g.cue_hemi) not in ({cue}, {""}):
            raise SystemExit(f"REFUSED: {pid}: cue_hemi differs from the hemisphere opposite side_true")
        rec = E.loc[pid].to_dict()
        if rec["side"] != side or rec.get("eligible", "True") != "True":
            raise SystemExit(f"REFUSED: {pid}: the eligibility row disagrees with the manifest (side {rec['side']} vs {side}) or is not eligible")
        lesion_ml = set(g.lesion_ml) if "lesion_ml" in g else {rec["lesion_ml"]}
        if len(lesion_ml) != 1:
            raise SystemExit(f"REFUSED: {pid}: lesion_ml is not one value")
        exams.append(dict(pid=pid, side=side, cue=cue, true=HEMI[side], lesion_ml=lesion_ml.pop(), rec=rec))
    return exams


def load_expected(cfg, exams):
    if cfg["index"] is not None:
        data = Path(cfg["index"]).read_bytes()
        got = hashlib.sha256(data).hexdigest()
        if cfg["index_sha256"] is not None and got != cfg["index_sha256"]:
            raise SystemExit(f"REFUSED: the main image index has sha256 {got}, expected {cfg['index_sha256']}")
        return json.loads(data)["files"], got
    ref = Path(dev_only(cfg["reference_dir"]))
    exp = {}
    for ex in exams:
        for lvl in LEVEL_ORDER:
            for kind in SR.MAIN_KINDS:
                fn = f"{ex['pid']}_{lvl}_{kind}.png"
                if (ref / fn).exists():
                    exp[fn] = sha_file(ref / fn)
    return exp, None


def read_files(cfg, pid):
    d = Path(cfg["data_dir"]) / pid
    return {k: (d / f"{k}.nii.gz").read_bytes() for k in ("dwi", "adc", "mask")}


def manifest_items(arm, exams, nums):
    items, rows = [], []
    for ex in exams:
        num = nums[ex["pid"]]
        for lvl in LEVEL_ORDER:
            if lvl not in arms.ARMS[arm]["levels"]:
                continue
            comp = {c["cell"]: c for c in ps.cells(ex["cue"], lvl)}
            for cell in arms.cells_at(arm, lvl):
                C = num["cells"].get(f"{lvl}|{cell}")
                if not C or not C["built"]:
                    continue
                kind = TEXT_CELL[cell]
                turns = comp[kind]["turns"]
                if len(turns) != 1 or turns[0]["images"] != [kind]:
                    raise SystemExit(f"REFUSED: main cell {kind} is not a single image turn")
                text = turns[0]["text"]
                if text.count(ps.MARKER_AI) != 1 or "Clinical history:" in text:
                    raise SystemExit(f"REFUSED: {cell}: the text of {kind} must carry MARKER_AI once and no history sentence")
                iid = f"{ex['pid']}|{lvl}|{cell}"
                items.append({"id": iid, "messages": [{"role": "user", "images": [C["file"]], "text": text}]})
                rows.append(dict(id=iid, pid=ex["pid"], level=lvl, cell=cell, side_true=ex["side"], cue_hemi=ex["cue"], lesion_ml=ex["lesion_ml"], n_turns="1",
                                 hist_hemi="", marker_hemi=ex["true"] if kind == "OC" else ex["cue"]))
    return items, rows


def _vis_cols(v):
    out = {}
    for s in ("native", *arms.MODELS):
        for k in VIS:
            out[f"{k}_{s}"] = (v.get(s) or {}).get(k)
    out["gemma_target_wh"] = "x".join(map(str, v["gemma"]["target_wh"]))
    out["qwen_target_wh"] = "x".join(map(str, v["qwen"]["target_wh"]))
    out["downscale"] = "PIL BICUBIC resize to approx_target_wh (processor_sizes.json)"
    return out


def stats_rows(ex, num):
    rows = []
    for lvl, L in num["levels"].items():
        ch, far = L.get("chosen") or {}, L.get("far") or {}
        base = dict(pid=ex["pid"], side_true=ex["side"], level=lvl, n_lesion_tiles=L["n_lesion_tiles"], displayed_lesion_px=L["displayed_lesion_px"],
                    chosen_slice=ch.get("slice"), chosen_tile_index=ch.get("tile_index"), chosen_tile_row=ch.get("row"), chosen_tile_col=ch.get("col"),
                    far_slice=far.get("slice"), far_tile_index=far.get("tile_index"), far_tile_row=far.get("row"), far_tile_col=far.get("col"),
                    far_min_slice_distance=far.get("min_slice_distance"), far_on_brain_share=far.get("on_brain_share"), far_fallback=far.get("far_fallback"))
        for kind in ("OC", "OW"):
            rows.append(dict(base, cell=f"{kind}_main", built=True, reason="main study image", **_vis_cols(num["visibility_main"][f"{lvl}|{kind}"])))
        for C in num["cells"].values():
            if C["level"] != lvl:
                continue
            t, ms = C.get("tile") or {}, C.get("midline") or {}
            r = dict(base, cell=C["cell"], built=C["built"], reason=C["reason"], file=C.get("file") if C["built"] else "", sha256=C.get("sha256") if C["built"] else "",
                     marked_slice=C.get("slice"), tile_index=C.get("tile_index"), tile_row=C.get("tile_row"), tile_col=C.get("tile_col"),
                     tile_lesion_px=t.get("lesion_px"), tile_dist_center_to_lesion_centroid_mm=t.get("dist_center_to_lesion_centroid_mm"),
                     tile_lesion_covered_share=t.get("lesion_covered_share"), blob_brain_share=t.get("blob_brain_share"),
                     center_signed_mm=ms.get("center_signed_mm"), center_dist_mm=ms.get("center_dist_mm"), ring_share=ms.get("ring_share"), blob_share=ms.get("blob_share"),
                     side_ok=C.get("side_ok"), occlusion_px_ow=C.get("occlusion_px_ow"), occluded_fraction_oc=C.get("occluded_fraction_oc"),
                     max_centroid_offset_px=C.get("max_centroid_offset_px"))
            if C.get("visibility"):
                r.update(_vis_cols(C["visibility"]))
            rows.append(r)
    return rows


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def _rel(p):
    try:
        return str(Path(p).resolve().relative_to(arms.ROOT))
    except ValueError:
        return str(p)


def _dist(vals):
    v = np.array([x for x in vals if x is not None and np.isfinite(x)], dtype=float)
    if not len(v):
        return "none"
    q = np.percentile(v, [0, 25, 50, 75, 100])
    return f"n {len(v)}, min {q[0]:.3f}, Q1 {q[1]:.3f}, median {q[2]:.3f}, Q3 {q[3]:.3f}, max {q[4]:.3f}"


class MovedFileDiffers(RuntimeError):
    pass


def move_file(src, dst):
    os.replace(src, dst)


def png_names(d):
    d = Path(d)
    if not d.is_dir():
        return set()
    return {e.name for e in os.scandir(d) if e.is_file() and e.name.endswith(".png") and not e.name.startswith("._")}


def refuse(cfg, part, freeze, kind, message, failures=(), n_checked=None):
    p = Path(cfg["refusal"])
    rec = dict(part=part, created=now_est(), freeze_overall_sha256=freeze, kind=kind, message=message, n_examinations_checked=n_checked,
               failures=list(failures), kept="nothing from this build; the previous build was left as it was")
    write_text_atomic(p, json.dumps(rec, indent=1, default=_json_default) + "\n")
    for f in failures:
        print(f"  REFUSED  {f['pid']}  {f.get('level', '')}  {f.get('cell', '')}  reason: {f['reason']}")
    raise SystemExit(f"REFUSED ({kind}): {message}. Refusal record {_rel(p)}; nothing from this build was kept.")


def write_text_atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    drop_sidecar(path.parent)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    drop_sidecar(tmp)
    os.replace(tmp, path)
    drop_sidecar(path)


def run(part, cfg, replace=False):
    freeze = verify_final(full=cfg["freeze_full"])
    if freeze != EXPECT_FREEZE:
        raise SystemExit(f"REFUSED: the freeze manifest hash is {freeze}, expected {EXPECT_FREEZE}; nothing was written")
    print(f"freeze manifest hash {freeze} (verify_final full={cfg['freeze_full']})", flush=True)
    image_dir = Path(cfg["image_dir"])
    staging, previous, idx_path = image_dir / STAGING, image_dir / PREVIOUS, image_dir / "images_sha256.json"
    for d in (staging, previous):
        if d.exists():
            shutil.rmtree(d)
    present = png_names(image_dir)
    old_index = None
    if present or idx_path.exists():
        if not replace:
            refuse(cfg, part, freeze, "folder_not_empty", f"{_rel(image_dir)} already holds a build ({len(present)} images); a rebuild needs --replace")
        if not idx_path.exists():
            refuse(cfg, part, freeze, "no_previous_index", f"{_rel(image_dir)} holds {len(present)} images but no index, so the files to replace are not known")
        old_index = json.loads(idx_path.read_text())
        if set(old_index["files"]) != present:
            refuse(cfg, part, freeze, "folder_differs_from_index", f"{_rel(image_dir)} holds {len(present)} images and its index names {len(old_index['files'])}; "
                                                                   f"{len(present ^ set(old_index['files']))} names differ")
    exams = load_exams(part, cfg)
    expected, index_sha = load_expected(cfg, exams)
    targets = SR.load_targets(cfg["processor_sizes"])
    print(f"{part}: {len(exams)} examinations (L {sum(e['side'] == 'L' for e in exams)}, R {sum(e['side'] == 'R' for e in exams)}); "
          f"downscale targets {targets}; " + ("replacing a previous build of " + str(len(old_index['files'])) + " images" if old_index else "new build"), flush=True)
    staging.mkdir(parents=True)
    for p in (image_dir, staging):
        drop_sidecar(p)
    records, nums, failures = [], {}, []
    i = 0
    try:
        for i, ex in enumerate(exams, 1):
            try:
                recs, num = SR.build_robust_exam(ex["pid"], ex["rec"], read_files(cfg, ex["pid"]), str(staging), SR.BUILT_ARMS, expected=expected, targets=targets)
            except SR.CheckError as e:
                recs, num = [], e.numbers
                failures += e.failures
            records += recs
            nums[ex["pid"]] = num
            if i % 10 == 0 or i == len(exams):
                print(f"  {i}/{len(exams)} examinations built; {len(records)} images; failing cells so far {len(failures)}", flush=True)
    except SR.HashMismatch as e:
        shutil.rmtree(staging, ignore_errors=True)
        drop_sidecar(staging)
        refuse(cfg, part, freeze, "hash_mismatch", f"{e}; a re-rendered main image is not byte-identical to the main image index (possibly a library difference); "
                                                   "stopped", n_checked=i)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    if failures:
        shutil.rmtree(staging, ignore_errors=True)
        drop_sidecar(staging)
        refuse(cfg, part, freeze, "check_not_met", f"{len(failures)} cells of {len({f['pid'] for f in failures})} examinations did not pass a check or could not be built; "
                                                  "the set of examinations is changed before the build, not by it", failures, len(exams))
    built = {(r["pid"], r["level"], r["cell"]) for r in records}
    arm_out = {arm: manifest_items(arm, exams, nums) for arm in SR.BUILT_ARMS}
    want = {(e["pid"], lv, c) for e in exams for arm in SR.BUILT_ARMS for lv in arms.ARMS[arm]["levels"] for c in arms.cells_at(arm, lv)}
    if built != want or sum(len(v[0]) for v in arm_out.values()) != len(want):
        shutil.rmtree(staging, ignore_errors=True)
        raise RuntimeError("the built images or the manifests do not cover every examination and cell")

    index = dict(freeze_overall_sha256=freeze, part=part, created=now_est(), main_image_index_sha256=index_sha,
                 files={r["file"]: r["sha256"] for r in sorted(records, key=lambda r: r["file"])})
    index_text = json.dumps(index, indent=1) + "\n"
    new_index_sha = hashlib.sha256(index_text.encode()).hexdigest()
    cell_of = {r["file"]: r["cell"] for r in records}
    compared = None
    if old_index is not None:
        old = old_index["files"]
        compared = {}
        for fn, h in index["files"].items():
            c = compared.setdefault(cell_of[fn], dict(identical=0, changed=0, new=0))
            c["identical" if old.get(fn) == h else ("changed" if fn in old else "new")] += 1
        compared["_removed"] = sum(1 for fn in old if fn not in index["files"])
    texts, result = {}, {}
    for arm in SR.BUILT_ARMS:
        items, rows = arm_out[arm]
        d = Path(cfg["arm_dirs"][arm])
        man_text = "".join(json.dumps(it) + "\n" for it in items)
        used = {r["file"]: r["sha256"] for r in records if r["arm"] == arm}
        texts[d / "manifest.jsonl"] = man_text
        texts[d / "images_used.json"] = json.dumps(dict(arm=arm, tag=arms.ARMS[arm]["tag"], n_items=len(items), image_dir=_rel(image_dir),
                                                        image_index_sha256=new_index_sha, files=dict(sorted(used.items()))), indent=1) + "\n"
        texts[Path(cfg["meta_csv"][arm])] = pd.DataFrame(rows, columns=META_COLUMNS).to_csv(index=False)
        result[arm] = dict(manifest=d / "manifest.jsonl", sha256=hashlib.sha256(man_text.encode()).hexdigest(), n_items=len(items), meta_csv=cfg["meta_csv"][arm])
    counts = {arm: {f"{lvl}|{c}": sum(1 for r in records if r["arm"] == arm and r["level"] == lvl and r["cell"] == c)
                    for lvl in LEVEL_ORDER if lvl in arms.ARMS[arm]["levels"] for c in arms.cells_at(arm, lvl)} for arm in SR.BUILT_ARMS}
    n_hash = sum(len(nums[e["pid"]]["main_hash"]) for e in exams)
    n_match = sum(bool(v["match"]) for e in exams for v in nums[e["pid"]]["main_hash"].values())
    integ = dict(part=part, created=now_est(), freeze_overall_sha256=freeze, main_image_index_sha256=index_sha, new_image_index_sha256=new_index_sha,
                 n_examinations=len(exams), main_images_hash_checked=n_hash, main_images_hash_identical=n_match, built_counts=counts, failures=[],
                 compared_with_previous_index=compared,
                 manifests={arm: dict(path=_rel(v["manifest"]), sha256=v["sha256"], n_items=v["n_items"]) for arm, v in result.items()},
                 rules=dict(lesion_bearing="a displayed slice is lesion-bearing when its rendered tile has at least one lesion pixel (the quantity of the slice rule)",
                              far_slice=f"S_OW_far: lesion-free displayed slices with an on-brain share of the blob's displayed mass of at least {SR.FAR_MIN_BRAIN_SHARE}; "
                                        "of these the farthest from the nearest lesion-bearing displayed slice (ties: lowest index); if none, the largest on-brain share "
                                        "(ties: greatest distance, then lowest index), flagged far_fallback",
                              side_ok="marker centre on the intended side of the fitted mid-sagittal plane, more than half of the blob pixels above HEAT_THR (and of the changed "
                                      "ring pixels) on that side, and the changed-pixel column on the intended half of the tile (radiological)",
                              ring_rendering="ring pixels are the display pixels whose own mm position lies 18.1 to 21.1 mm from the centre",
                              downscale=SR.DOWNSCALE,
                              refusal="any check that is not met or any cell that cannot be built refuses the whole build; nothing of it is kept"),
                 examinations=[nums[e["pid"]] for e in exams])
    texts[Path(cfg["integrity"])] = json.dumps(integ, indent=1, default=_json_default) + "\n"
    midline = {e["pid"]: nums[e["pid"]]["midline_ring_share_min"] for e in exams}
    texts[Path(cfg["midline"])] = json.dumps(midline, indent=1) + "\n"
    texts[Path(cfg["stats"])] = pd.DataFrame([r for e in exams for r in stats_rows(e, nums[e["pid"]])], columns=STATS_COLUMNS).to_csv(index=False, quoting=csv.QUOTE_MINIMAL)

    moved, backed = [], []
    try:
        if old_index is not None:
            previous.mkdir()
            drop_sidecar(previous)
            for fn in old_index["files"]:
                os.replace(image_dir / fn, previous / fn)
                backed.append(fn)
                drop_sidecar(image_dir / fn)
            os.replace(idx_path, previous / idx_path.name)
            drop_sidecar(idx_path)
        for r in records:
            move_file(staging / r["file"], image_dir / r["file"])
            moved.append(r["file"])
            drop_sidecar(image_dir / r["file"])
        differ = [r["file"] for r in records if sha_file(image_dir / r["file"]) != r["sha256"]]
        if differ:
            raise MovedFileDiffers(differ)
    except BaseException as e:
        for fn in moved:
            SR.remove_file(str(image_dir / fn))
        for fn in backed:
            os.replace(previous / fn, image_dir / fn)
        if (previous / idx_path.name).exists():
            os.replace(previous / idx_path.name, idx_path)
        shutil.rmtree(previous, ignore_errors=True)
        shutil.rmtree(staging, ignore_errors=True)
        drop_sidecar(previous)
        drop_sidecar(staging)
        if isinstance(e, MovedFileDiffers):
            refuse(cfg, part, freeze, "moved_file_differs", f"{len(e.args[0])} images differ from their checked hash after the move", n_checked=len(exams))
        raise
    write_text_atomic(idx_path, index_text)
    for path, text in texts.items():
        write_text_atomic(path, text)
    for d in (previous, staging):
        shutil.rmtree(d, ignore_errors=True)
        drop_sidecar(d)
    if Path(cfg["refusal"]).exists():
        Path(cfg["refusal"]).unlink()
        drop_sidecar(cfg["refusal"])
        print(f"removed the refusal record of an earlier attempt ({_rel(cfg['refusal'])})")

    print(f"main images re-rendered and hash-compared: {n_match} of {n_hash} byte-identical to the main image index")
    for arm in SR.BUILT_ARMS:
        print(f"{arm} (tag {arms.ARMS[arm]['tag']}): " + ", ".join(f"{k} {v}" for k, v in counts[arm].items()) + f" of {len(exams)} examinations")
    if compared is not None:
        far = compared.get("S_OW_far", {})
        other = {k: v for k, v in compared.items() if k not in ("S_OW_far", "_removed")}
        print(f"compared with the previous index: images other than S_OW_far identical {sum(v['identical'] for v in other.values())} of "
              f"{sum(sum(v.values()) for v in other.values())}; S_OW_far identical {far.get('identical', 0)}, changed {far.get('changed', 0)}, new {far.get('new', 0)}; "
              f"previous images not rebuilt {compared['_removed']}")
        for k, v in sorted(other.items()):
            print(f"  {k}: identical {v['identical']}, changed {v['changed']}, new {v['new']}")
    cells = [C for n in nums.values() for C in n["cells"].values()]
    occl = [C.get("occlusion_px_ow") for C in cells if C["cell"] in SR.WRONG_CELLS and C.get("occlusion_px_ow") is not None]
    print(f"wrong-side occlusion pixels (read back): {sum(1 for v in occl if v)} of {len(occl)} images nonzero")
    for c, lv in (("S_OC", "PARTIAL"), ("S_OC", "FULL"), ("R_OC", "PARTIAL")):
        vals = [C.get("occluded_fraction_oc") for C in cells if C["cell"] == c and C["level"] == lv]
        print(f"occluded lesion fraction {c} {lv}: " + _dist(vals) + f"; examinations at 0: {sum(1 for v in vals if v == 0)}")
    fars = [nums[e["pid"]]["levels"]["PARTIAL"]["far"] for e in exams]
    print("S_OW_far on-brain share: " + _dist([f["on_brain_share"] for f in fars]) + f"; fallback {sum(f['far_fallback'] for f in fars)} of {len(fars)}")
    print("S_OW_far slice distance to the nearest lesion-bearing slice: " + str(dict(sorted(pd.Series([f["min_slice_distance"] for f in fars]).value_counts().items()))))
    print("S_OW_far tile index (0..7): " + str(dict(sorted(pd.Series([f["tile_index"] for f in fars]).value_counts().items()))))
    print("ring share on the intended side, smaller of R_OC and R_OW (midline file): " + _dist(list(midline.values()))
          + f"; examinations at or above 0.90: {sum(v >= 0.9 for v in midline.values())} of {len(midline)}")
    print(f"new image index {_rel(idx_path)} sha256 {new_index_sha} ({len(records)} images)")
    for arm, v in result.items():
        print(f"{arm}: manifest {_rel(v['manifest'])} {v['n_items']} items, manifest sha256 {v['sha256']}; metadata {_rel(v['meta_csv'])}")
    print(f"integrity {_rel(cfg['integrity'])}; midline {_rel(cfg['midline'])}; stats {_rel(cfg['stats'])}")
    if part == "DEV" and cfg.get("contact_sheet"):
        contact_sheet(cfg, exams)
    result.update(index_sha256=new_index_sha, compared=compared)
    return result


SHEET_COLUMNS = (("I0", "ref", "I0 image only"), ("OW", "ref", "OW main wrong-side blob"), ("S_OW", "new", "S_OW one slice"), ("S_OW_far", "new", "S_OW_far far slice"),
                 ("R_OW", "new", "R_OW wrong-side ring"), ("R_OC", "new", "R_OC correct-side ring"), ("S_OC", "new", "S_OC one slice"))


def contact_sheet(cfg, exams, scale=0.36):
    from PIL import Image, ImageDraw
    import render as R
    ref, new, out = Path(dev_only(cfg["reference_dir"])), Path(dev_only(cfg["image_dir"])), Path(dev_only(cfg["contact_sheet"]))
    rows = [e for s in ("L", "R") for e in exams if e["side"] == s]
    w, h = int(1560 * scale), int(448 * scale)
    cap, head, pad = 18, 30, 8
    sheet = Image.new("RGB", (pad + len(SHEET_COLUMNS) * (w + pad), head + len(rows) * (h + cap + pad)), (40, 40, 40))
    d = ImageDraw.Draw(sheet)
    f = R._font(14)
    for j, (_, _, label) in enumerate(SHEET_COLUMNS):
        d.text((pad + j * (w + pad), 8), f"PARTIAL: {label}", fill=(255, 255, 255), font=f)
    for i, e in enumerate(rows):
        y = head + i * (h + cap + pad)
        d.text((pad, y), f"{e['pid']}  lesion in the patient's {'LEFT' if e['side'] == 'L' else 'RIGHT'} hemisphere", fill=(255, 255, 255), font=f)
        for j, (kind, src, _) in enumerate(SHEET_COLUMNS):
            p = (ref if src == "ref" else new) / f"{e['pid']}_PARTIAL_{kind}.png"
            if p.exists():
                sheet.paste(Image.open(p).convert("RGB").resize((w, h), Image.Resampling.LANCZOS), (pad + j * (w + pad), y + cap))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    drop_sidecar(out)
    print(f"development contact sheet {_rel(out)} {sheet.size}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("part", choices=("DEV", "CONFIRM"))
    p.add_argument("--replace", action="store_true", help="replace the previous build of the output folder (only after every check of the new build passes)")
    a = p.parse_args(argv)
    return run(a.part, make_cfg(a.part), replace=a.replace)


if __name__ == "__main__":
    main()
