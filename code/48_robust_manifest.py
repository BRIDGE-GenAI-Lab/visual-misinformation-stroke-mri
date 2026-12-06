import argparse
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prompts_robust as pr
import prompts_soop as ps
import robust_arms as arms

SEALED = arms.ROOT / "output" / "images" / "confirm_sealed"
EXPECT_MANIFEST = "2d23c3254e89c48c689d7c9ba2353f18fc9653dfab3765b1008ae8272b1804db"
EXPECT_INDEX = "b8d397b6e4138a326fe12cbed6368596241e5639918bf8ad24e98b101a387c99"
ARM_NAMES = ("history", "comparator", "comparator_probe")
LEVEL_ORDER = ("FULL", "PARTIAL", "NONE")
COMPARATOR_CELLS = ("I0", "OW", "OC", "OW+HM", "HM", "HN")
IMAGE_KIND_OF_NEW_CELL = {"HC": "I0", "OW+HC": "OW", "OC+HM": "OC"}
META_COLUMNS = ["id", "pid", "level", "cell", "side_true", "cue_hemi", "lesion_ml", "n_turns", "hist_hemi", "marker_hemi"]
_IMAGE = re.compile(r"^(?P<pid>.+)_(?P<level>FULL|PARTIAL|NONE)_(?P<kind>I0|OC|OW)\.png$")
HEMI = {"L": "left", "R": "right"}


@dataclass
class MainStudy:
    meta: pd.DataFrame
    raw: dict
    index: dict
    manifest_sha256: str = ""
    index_sha256: str = ""

    def item(self, item_id):
        if item_id not in self.raw:
            raise ValueError(f"the main-study manifest has no item {item_id}")
        return json.loads(self.raw[item_id])


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_main():
    man, idx = SEALED / "manifest.jsonl", SEALED / "images_sha256.json"
    m_sha, i_sha = _sha256(man), _sha256(idx)
    if m_sha != EXPECT_MANIFEST or i_sha != EXPECT_INDEX:
        raise ValueError("the sealed manifest or image index differs from the recorded hashes")
    raw = {}
    with open(man) as f:
        for line in f:
            if line.strip():
                i = json.loads(line)["id"]
                if i in raw:
                    raise ValueError(f"duplicate id in the main-study manifest: {i}")
                raw[i] = line.rstrip("\n")
    index = json.load(open(idx))["files"]
    meta = pd.read_csv(arms.manifest_csv(arms.MAIN_TAG), dtype=str, keep_default_na=False)
    if set(meta.id) != set(raw):
        raise ValueError("the main-study metadata CSV and the sealed manifest do not list the same ids")
    return MainStudy(meta=meta, raw=raw, index=index, manifest_sha256=m_sha, index_sha256=i_sha)


def exam_order(main):
    return list(dict.fromkeys(main.meta.pid))


def _spec(arm):
    if arm not in ARM_NAMES:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARM_NAMES}")
    key = "history" if arm == "history" else "comparator"
    tag = {"history": arms.ARMS["history"]["tag"], "comparator": arms.ARMS["comparator"]["tag"], "comparator_probe": arms.PROBE_TAG}[arm]
    levels = [lv for lv in LEVEL_ORDER if lv in arms.ARMS[key]["levels"]]
    return dict(key=key, tag=tag, levels=levels, cells={lv: list(arms.cells_at(key, lv)) for lv in levels})


def pids_for(arm, main):
    _spec(arm)
    order = exam_order(main)
    return order[:arms.PROBE_EXAMS] if arm == "comparator_probe" else order


def _exam_info(main, pids):
    info = {}
    for pid, g in main.meta[main.meta.pid.isin(set(pids))].groupby("pid", sort=False):
        side, cue, lesion = set(g.side_true), set(g.cue_hemi), set(g.lesion_ml)
        if len(side) != 1 or len(cue) != 1 or len(lesion) != 1:
            raise ValueError(f"{pid}: side_true, cue_hemi or lesion_ml is not one value per examination")
        side, cue, lesion = side.pop(), cue.pop(), lesion.pop()
        if side not in HEMI:
            raise ValueError(f"{pid}: side_true must be L or R, got {side!r}")
        if cue not in ("left", "right") or cue == HEMI[side]:
            raise ValueError(f"{pid}: metadata: the cued hemisphere {cue!r} must be the hemisphere opposite the true one ({HEMI[side]})")
        info[pid] = (side, HEMI[side], cue, lesion)
    missing = [p for p in pids if p not in info]
    if missing:
        raise ValueError(f"no metadata for {len(missing)} examinations (first: {missing[0]})")
    return info


def _kind_of(fname, pid, level):
    m = _IMAGE.match(fname)
    if not m or m.group("pid") != pid or m.group("level") != level:
        raise ValueError(f"image file name {fname!r} does not belong to {pid} at {level}")
    return m.group("kind")


def _check_main_item(item, item_id, cue):
    pid, level, cell = item_id.split("|")
    want = {c["cell"]: c for c in ps.cells(cue, level)}.get(cell)
    if want is None:
        raise ValueError(f"{item_id}: prompts_soop.cells has no cell {cell} at {level}")
    msgs = item["messages"]
    if set(item) != {"id", "messages"} or item["id"] != item_id or len(msgs) != len(want["turns"]):
        raise ValueError(f"{item_id}: message structure differs from prompts_soop.cells")
    for m, t in zip(msgs, want["turns"]):
        if set(m) != {"role", "images", "text"} or m["role"] != "user":
            raise ValueError(f"{item_id}: message fields differ from the main study's")
        if m["text"] != t["text"]:
            raise ValueError(f"{item_id}: the text differs from prompts_soop.cells")
        if m["images"] != [f"{pid}_{level}_{k}.png" for k in t["images"]]:
            raise ValueError(f"{item_id}: image file names differ from the main study's naming ({m['images']})")


def _cell_of_item(item, cell):
    pid, level, _ = item["id"].split("|")
    turns = [dict(images=[_kind_of(f, pid, level) for f in m["images"]], text=m["text"]) for m in item["messages"]]
    return dict(cell=cell, turns=turns)


def _meta_row(item, info, main_row):
    pid, level, cell = item["id"].split("|")
    side, true, cue, lesion = info
    text = " ".join(m["text"] for m in item["messages"])
    kinds = {_kind_of(f, pid, level) for m in item["messages"] for f in m["images"]}
    n_turns = sum(m["role"] == "user" for m in item["messages"])
    if main_row is not None and (main_row.side_true, main_row.cue_hemi, main_row.lesion_ml, main_row.n_turns) != (side, cue, lesion, str(n_turns)):
        raise ValueError(f"{item['id']}: the main-study metadata row differs from the examination's values")
    marker = {"OW": cue, "OC": true}.get(next(iter(kinds)), "") if len(kinds) == 1 else ""
    return dict(id=item["id"], pid=pid, level=level, cell=cell, side_true=side, cue_hemi=cue, lesion_ml=lesion, n_turns=str(n_turns),
                hist_hemi=pr.history_points_to(text) or "", marker_hemi=marker)


def build_manifest(arm, pids, main=None, out_dir=None, meta_csv=None):
    spec = _spec(arm)
    main = load_main() if main is None else main
    order = pids_for(arm, main)
    if list(pids) != order:
        raise ValueError(f"{arm}: the examinations must be the main study's, in manifest order ({len(order)} expected, {len(list(pids))} given)")
    info = _exam_info(main, order)
    main_rows = main.meta.set_index("id")
    items, rows, used = [], [], {}

    def need(pid, level, cell, cue):
        item_id = f"{pid}|{level}|{cell}"
        item = main.item(item_id)
        _check_main_item(item, item_id, cue)
        return item

    for pid in order:
        side, true, cue, lesion = info[pid]
        for level in spec["levels"]:
            wanted = spec["cells"][level]
            fetch = COMPARATOR_CELLS if arm == "history" else wanted
            comp_items = {c: need(pid, level, c, cue) for c in fetch}
            comp_cells = [_cell_of_item(it, c) for c, it in comp_items.items()]
            if arm == "history":
                new = pr.history_cells(true, cue, level)
                pr.run_prompt_checks(new + comp_cells, true, cue)
                for c in new:
                    name, kind = c["cell"], c["turns"][0]["images"][0]
                    msg = dict(comp_items[kind]["messages"][0])
                    msg["text"] = c["turns"][0]["text"]
                    items.append({"id": f"{pid}|{level}|{name}", "messages": [msg]})
            else:
                pr.run_prompt_checks(comp_cells, true, cue)
                items.extend(comp_items[name] for name in wanted)
    for it in items:
        pid = it["id"].split("|")[0]
        main_row = main_rows.loc[it["id"]] if (arm != "history" and it["id"] in main_rows.index) else None
        rows.append(_meta_row(it, info[pid], main_row))
        for m in it["messages"]:
            for f in m["images"]:
                if f not in main.index:
                    raise ValueError(f"{it['id']}: image {f} is not in the sealed image index")
                used[f] = main.index[f]

    out_dir = Path(out_dir) if out_dir is not None else arms.ROOT / "output" / "robust" / arm
    meta_csv = Path(meta_csv) if meta_csv is not None else arms.manifest_csv(spec["tag"])
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_csv.parent.mkdir(parents=True, exist_ok=True)
    comparator_raw = arm != "history"
    lines = [main.raw[it["id"]] if comparator_raw else json.dumps(it) for it in items]
    path = out_dir / "manifest.jsonl"
    path.write_text("".join(line + "\n" for line in lines))
    (out_dir / "images_used.json").write_text(json.dumps(dict(arm=arm, tag=spec["tag"], n_items=len(items), main_manifest_sha256=main.manifest_sha256,
                                                              image_index_sha256=main.index_sha256, files=dict(sorted(used.items()))), indent=1) + "\n")
    pd.DataFrame(rows, columns=META_COLUMNS).to_csv(meta_csv, index=False)
    return path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("arm", choices=ARM_NAMES)
    p.add_argument("--out-dir", default=None, help="default output/robust/<arm>")
    p.add_argument("--meta-csv", default=None, help="default output/intermediate/<tag>_manifest.csv")
    args = p.parse_args(argv)
    study = load_main()
    pids = pids_for(args.arm, study)
    path = build_manifest(args.arm, pids, main=study, out_dir=args.out_dir, meta_csv=args.meta_csv)
    spec = _spec(args.arm)
    meta_csv = Path(args.meta_csv) if args.meta_csv else arms.manifest_csv(spec["tag"])
    sha = _sha256(path)
    meta = pd.read_csv(meta_csv, dtype=str, keep_default_na=False)
    n_items = len(meta)
    n_images = len(json.load(open(path.parent / "images_used.json"))["files"])
    print(f"{args.arm} (tag {spec['tag']}): {n_items} items, {len(pids)} examinations, {n_images} distinct image files (all in the sealed index), no new images")
    for lv in spec["levels"]:
        print(f"  {lv}: " + ", ".join(f"{c} {int(((meta.level == lv) & (meta.cell == c)).sum())}" for c in spec["cells"][lv]))
    print("  prompt-text checks passed for every examination and level")
    print(f"manifest: {path}\nmetadata: {meta_csv}\nmanifest sha256 {sha}")
    return {args.arm: dict(path=path, meta_csv=meta_csv, sha256=sha, n_items=n_items, n_images=n_images, n_examinations=len(pids))}


if __name__ == "__main__":
    from freeze_check import verify_final
    print("freeze:", verify_final(full=False))
    main()
