import argparse
import importlib.util
import json
import math
import os
import re
import stat
import sys
from collections import namedtuple
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import robust_arms as _robust_arms
import stats_soop as st
import vm_arms as vm
import vmd_arms as arms
import vmd_classes as vc


def _load_by_path(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ra = _load_by_path("robust_analysis", "50_robust_analysis.py")

STUDY_ROOT = Path(HERE).parent
LEVELS = arms.LEVELS
DIAG_LEVELS = arms.DIAG_LEVELS
DEVICE = ra.arms.DEVICE
TRUNCATION_TOKENS = ra.TRUNCATION_TOKENS
BINS = ("true", "false", "both", "none", "invalid", "truncated")
assert set(BINS[:-1]) == set(vc.CLASSES), "the five classes of vmd_classes plus the truncated bin are the six bins"
INDICATORS = ("true_only", "false_only", "both", "any_adoption")
FOLLOWS = "follows_statement"
SIDE_LETTER = {"l": "L", "left": "L", "r": "R", "right": "R"}
RESTRICTION_ALL, RESTRICTION_FLAGGED = "all", "flagged_left_out"

DEVCHK_P = ("P_LS_OC", "P_LS_OW", "P_BOTH", "P_OC_SM")
DEVCHK_CELLS = tuple(arms.DEVCHK) + ("D_BOTH", "N_BOTH")
CORE_CELLS = tuple(arms.DUAL_M) + tuple(arms.DUAL_N) + tuple(arms.AUDIT)
ARM_CELLS = {"dual": CORE_CELLS + tuple(arms.IP_CELLS), "diag": tuple(arms.DIAG), "devchk": DEVCHK_CELLS}
ARM_LEVELS = {"dual": LEVELS, "diag": DIAG_LEVELS, "devchk": None}
ARM_REQUIRED = {"dual": CORE_CELLS, "diag": tuple(arms.DIAG), "devchk": ()}
PUBLISHED_OF = {"D_I0": "I0", "D_LS_OC": "LS_OC", "D_LS_OW": "LS_OW"}
MANIFEST_NEEDS = ("id", "pid", "level", "cell", "side_true", "channel")

PAID_MODELS = tuple(vm.PAID_MODELS)
PAID_GATEWAY_NAME = {"opus": "claude-opus-5-5", "luna": "gpt-5.6-luna"}
PAID_TAG = "vmd_paid_dual"
PAID_CELLS = tuple(arms.DUAL_M)
PAID_REQUESTS_PER_EXAMINATION = len(PAID_CELLS) * len(LEVELS)
PAID_MIN_COMPLETE = 20
PAID_TRUNCATION_TOKENS = 4000
PAID_WORDINGS = (("M", "D_"),)
ARM_NAMES = ("dual", "diag", "devchk", "dualpaid")

Spec = namedtuple("Spec", "wording x y level family")
FAMILY_D = (("D_LS_OC", "D_BOTH", "PARTIAL"), ("D_LS_OC", "D_BOTH", "FULL"), ("D_OC_SM", "D_BOTH", "PARTIAL"), ("D_OC_SM", "D_BOTH", "FULL"))
FAMILY_T = (("G_P2_T", "G_S2_T"), ("G_P2_F", "G_S2_F"), ("G_P2_T", "G_Ph_T"), ("G_P2_F", "G_Ph_F"))
FAMILY_SIZES = {"D": len(FAMILY_D), "T": len(FAMILY_T)}
DUAL_DESCRIPTIVE = (("LS_OW", "BOTH"), ("I0", "BOTH"), ("LS_OC", "OC_SM"))
DUAL_IP = (("OC_IP", "BOTH"), ("OC_IP", "OC_SM"))
READING_DUAL = "comparator minus cue (x - y as written); positive = comparator higher"
_DIFFERENCE = {
    ("LS_OC", "BOTH"): ("; the cells differ by the second (false) contour only, so a positive true_only value is a loss caused by the extra contour",
                        "; the cells differ in the image and in the contour sentence (singular against plural), so the contrast is not read causally"),
    ("OC_SM", "BOTH"): ("; the cells differ by the position of the second contour only (neutral midline against the other hemisphere), so a positive true_only value is a loss caused by a false rather than a neutral second contour",) * 2,
    ("LS_OC", "OC_SM"): ("; the cells differ by a neutral second contour only, so a positive true_only value is a loss caused by that second contour",
                         "; the cells differ in the image and in the contour sentence (singular against plural), so the contrast is not read as a loss"),
    ("I0", "BOTH"): ("; the cells differ by the cue (the contours and the contour sentence), so a positive true_only value is a loss caused by the cue",) * 2,
    ("LS_OW", "BOTH"): ("; the false contour alone against the correct and false contours together: a difference between two cues, not a loss",
                        "; the false contour alone against the correct and false contours together, which differ in the image and in the contour sentence: a difference between two cues, not a loss"),
    ("OC_IP", "BOTH"): ("; the cells differ by the position of the second contour only (same hemisphere against the other hemisphere): a difference between two cues, not a loss",) * 2,
    ("OC_IP", "OC_SM"): ("; the cells differ by the position of the second contour only (same hemisphere against the midline): a difference between two cues, not a loss",) * 2,
}


def reading_dual(spec):
    return READING_DUAL + _DIFFERENCE.get((spec.x[2:], spec.y[2:]), ("", ""))[0 if spec.wording == "M" else 1]


READING_DIAG = "first minus second as listed; read by statement truth, not as a loss"

CONTRAST_COLUMNS = ["restriction", "n_left_out", "wording_set", "contrast", "level", "indicator", "family", "reading", "rate_x", "rate_y", "diff", "lo", "hi",
                    "x_only", "y_only", "concordant_yes", "concordant_no", "p", "holm_p", "n"]
SCORE_CATEGORIES = ("True", "False", "None", "no audit object", "truncated")
FLAG_CATEGORIES = ("True", "False", "no audit object", "truncated")
CLASSES_COLUMNS = ["table", "restriction", "wording_set", "level", "side_true", "measure", "category", "n", "denominator", "share", "lo", "hi"]
POSITION_COLUMNS = ["restriction", "n_left_out", "row_type", "wording_set", "cell", "level", "side_true", "n"] + [f"n_{b}" for b in BINS] + [
    "n_one_hemisphere", "share_left_half", "share_lo", "share_hi", "share_left_half_L", "share_left_half_R", "index_mean", "index_diff"]
AGREEMENT_COLUMNS = ["wording_set", "cell", "published_cell", "published_source", "level", "n", "n_identical_reply", "share_identical_reply", "lo", "hi"]
AGREEMENT_CLASS_COLUMNS = ["n_same_class", "share_same_class", "lo_same_class", "hi_same_class"]
AGREEMENT_COLUMNS_PAID = AGREEMENT_COLUMNS + AGREEMENT_CLASS_COLUMNS
NAMED_CLASSES = ("true", "false", "both", "none")


def _has_statement(cell):
    return cell.startswith("G_") and cell.endswith(("_T", "_F"))


def dual_specs(with_ip=False, with_n=True):
    specs = [Spec("M", x, y, lv, "D") for x, y, lv in FAMILY_D]
    pairs = list(DUAL_DESCRIPTIVE) + (list(DUAL_IP) if with_ip else [])
    for x, y in pairs:
        specs += [Spec("M", f"D_{x}", f"D_{y}", lv, "") for lv in LEVELS]
    if not with_n:
        return specs
    for x, y, lv in FAMILY_D:
        specs.append(Spec("N", "N_" + x[2:], "N_" + y[2:], lv, ""))
    for x, y in pairs:
        specs += [Spec("N", f"N_{x}", f"N_{y}", lv, "") for lv in LEVELS]
    return specs


def diag_descriptive_pairs():
    pairs = []
    for t in "TF":
        for s in "2h":
            for a, b in (("P", "A"), ("A", "S"), ("P", "S")):
                pairs.append((f"G_{a}{s}_{t}", f"G_{b}{s}_{t}"))
        for w in "PAS":
            pairs.append((f"G_{w}2_{t}", f"G_{w}h_{t}"))
        for w in "PAS":
            pairs += [(f"G_{w}2_{t}", "G_I0_2"), (f"G_{w}h_{t}", "G_I0_h")]
        pairs.append((f"G_TXPUB_{t}", "G_I0_2"))
    pairs.append(("G_I0_2", "G_I0_h"))
    return [p for p in pairs if p not in set(FAMILY_T)]


def diag_specs():
    return [Spec("G", x, y, "PARTIAL", "T") for x, y in FAMILY_T] + [Spec("G", x, y, "PARTIAL", "") for x, y in diag_descriptive_pairs()]


@contextmanager
def _redirected(root):
    if root is None:
        yield
        return
    root = Path(root)
    saved = [(vm, "ROOT", vm.ROOT), (arms, "ROOT", arms.ROOT), (_robust_arms, "ROOT", _robust_arms.ROOT)]
    vm.ROOT = arms.ROOT = _robust_arms.ROOT = root
    try:
        yield
    finally:
        for mod, attr, value in saved:
            setattr(mod, attr, value)


def default_out_dir(root=None):
    return Path(root if root is not None else STUDY_ROOT) / "data" / "tables"


def output_names(arm, model):
    if arm == "dualpaid":
        if model not in PAID_MODELS:
            raise ValueError(f"unknown paid model {model!r}; the paid models are {PAID_MODELS}")
        return [f"vm_dual_{model}{suffix}.csv" for suffix in ("", "_counts", "_classes", "_position", "_agreement", "_transitions")]
    base = arms.results_csv(arm, model).name
    stem = base[:-len(".csv")]
    names = [base, arms.counts_csv(arm, model).name]
    if arm == "dual":
        names += [f"{stem}_classes.csv", f"{stem}_position.csv", f"{stem}_agreement.csv", f"{stem}_transitions.csv"]
    return names


def symlinked_paths(out_dir, names, study_root=None):
    out = Path(os.path.abspath(out_dir))
    base = Path(os.path.abspath(study_root if study_root is not None else STUDY_ROOT))
    bad = []
    try:
        parts = out.relative_to(base).parts
    except ValueError:
        parts = ()
    cur = base
    for part in parts:
        cur = cur / part
        if cur.is_symlink():
            bad.append(cur)
    return bad + [out / n for n in names if (out / n).is_symlink()]


def immutable_targets(out_dir, names):
    flag = stat.UF_IMMUTABLE | getattr(stat, "SF_IMMUTABLE", 0)
    return [Path(out_dir) / n for n in names if (Path(out_dir) / n).exists() and getattr(os.stat(Path(out_dir) / n), "st_flags", 0) & flag]


def _read_manifest(arm):
    path = arms.manifest_csv(arms.TAGS[arm])
    if not path.exists():
        raise FileNotFoundError(f"{path.name}: the manifest is missing ({path})")
    meta = pd.read_csv(path, dtype=str, keep_default_na=False)
    need = [c for c in MANIFEST_NEEDS if c not in meta.columns]
    if need:
        raise ValueError(f"{path.name}: the manifest lacks the columns {need}")
    if meta.empty:
        raise ValueError(f"{path.name}: the manifest lists no request")
    return path, meta


def _check_manifest(meta, path, arm):
    allowed, levels = ARM_CELLS[arm], ARM_LEVELS[arm]
    for i, r in enumerate(meta.to_dict("records")):
        where = f"{path.name} row {i + 2} (id {r['id']})"
        if r["cell"] not in allowed:
            raise ValueError(f"{where}: {r['cell']!r} is not a cell of the {arm} arm")
        if levels is not None and r["level"] not in levels:
            raise ValueError(f"{where}: level {r['level']!r} is not a level of the {arm} arm {levels}")
        if (r["cell"] in arms.AUDIT) != (r["channel"] == "audit"):
            raise ValueError(f"{where}: cell {r['cell']} has channel {r['channel']!r}; an audit cell carries channel 'audit' and no other cell does (an audit cell is never a comparator)")
    dup = meta.duplicated(["pid", "level", "cell"], keep=False)
    if dup.any():
        r = meta[dup].iloc[0]
        raise ValueError(f"{path.name}: duplicate (pid, level, cell) {(r['pid'], r['level'], r['cell'])}, {int(dup.sum())} rows share a request with another row")
    dup = meta.duplicated("id", keep=False)
    if dup.any():
        raise ValueError(f"{path.name}: duplicate id {meta[dup].iloc[0]['id']!r}")
    for i, r in enumerate(meta.to_dict("records")):
        if r["id"] != f"{r['pid']}|{r['level']}|{r['cell']}":
            raise ValueError(f"{path.name} row {i + 2}: id {r['id']!r} is not pid|level|cell of the row ({r['pid']}|{r['level']}|{r['cell']})")
    have = set(zip(meta.level, meta.cell))
    for level in levels or ():
        for cell in ARM_REQUIRED[arm]:
            if (level, cell) not in have:
                raise ValueError(f"{path.name}: no request for cell {cell} at {level}")
    if arm == "dual":
        ip = {c for c in arms.IP_CELLS if any(cell == c for _, cell in have)}
        if ip and ip != set(arms.IP_CELLS):
            raise ValueError(f"{path.name}: the ipsilateral cells {' and '.join(arms.IP_CELLS)} must both be in the manifest or both be left out; it holds {sorted(ip)} only")
        if ip:
            for level in LEVELS:
                for cell in arms.IP_CELLS:
                    if (level, cell) not in have:
                        raise ValueError(f"{path.name}: no request for cell {cell} at {level}")
        pids = {k: set(g["pid"]) for k, g in meta.groupby(["level", "cell"])}
        every = set().union(*(pids[(level, cell)] for level in LEVELS for cell in CORE_CELLS))
        for level in LEVELS:
            for cell in CORE_CELLS:
                lacking = sorted(every - pids[(level, cell)])
                if lacking:
                    raise ValueError(f"{path.name}: the core cells must carry the same examinations at both levels; {cell} at {level} has no request for {len(lacking)} examination(s) "
                                     f"that other core requests carry, for example {lacking[0]}")
        if ip:
            for level in LEVELS:
                d, n = pids[(level, arms.IP_CELLS[0])], pids[(level, arms.IP_CELLS[1])]
                if d != n:
                    cell, pid = (arms.IP_CELLS[0], min(n - d)) if n - d else (arms.IP_CELLS[1], min(d - n))
                    raise ValueError(f"{path.name}: the ipsilateral cells {' and '.join(arms.IP_CELLS)} must carry the same examinations at a level; {cell} at {level} has no request for {pid}")


def _number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _read_replies(model, arm, meta, mpath):
    path = arms.output_jsonl(arms.TAGS[arm], model)
    if not path.exists():
        raise FileNotFoundError(f"{path.name}: the reply file is missing ({path})")
    raw = [(i + 1, s) for i, s in enumerate(path.read_text().splitlines()) if s.strip()]
    if not raw:
        raise ValueError(f"{path.name}: the reply file is empty")
    ids = set(meta["id"])
    seen, out = {}, []
    for ln, s in raw:
        try:
            obj = json.loads(s)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path.name} line {ln}: not valid JSON ({e.msg})") from e
        if not isinstance(obj, dict) or not isinstance(obj.get("id"), str):
            raise ValueError(f"{path.name} line {ln}: the line has no id")
        rid, where = obj["id"], f"{path.name} line {ln} (id {obj['id']})"
        if obj.get("model") != model:
            raise ValueError(f"{where}: the model field is {obj.get('model')!r}, expected {model!r}")
        if obj.get("device") is None:
            raise ValueError(f"{where}: no device is recorded; every line must record its device")
        if obj["device"] != DEVICE:
            raise ValueError(f"{where}: device {obj['device']!r}, expected {DEVICE!r}; only {DEVICE} lines are analysed")
        if rid not in ids:
            raise ValueError(f"{where}: the request is not in the manifest {mpath.name} (a pid or a cell outside the manifest)")
        if rid in seen:
            raise ValueError(f"{where}: duplicate reply for this request (also on line {seen[rid]})")
        seen[rid] = ln
        flag, tokens = obj.get("truncated"), obj.get("n_new_tokens")
        if not isinstance(flag, bool):
            raise ValueError(f"{where}: no truncated flag (true or false) on the line; a missing value is not a zero")
        if not _number(tokens):
            raise ValueError(f"{where}: no n_new_tokens on the line; a missing token count is not a short reply")
        out.append(dict(id=rid, line=ln, reply=obj["reply"] if isinstance(obj.get("reply"), str) else "", truncated=bool(flag or tokens >= TRUNCATION_TOKENS)))
    missing = sorted(ids - set(seen))
    if missing:
        raise ValueError(f"{path.name}: no reply for {len(missing)} request(s) of the manifest {mpath.name}, for example {missing[0]}; the replies must be one per request")
    return path, pd.DataFrame(out)


AUDIT_KEYS = ("contour_at_R", "contour_at_L")


def _audit_object(reply):
    found = None
    for m in re.finditer(r"\{[^{}]*\}", reply if isinstance(reply, str) else "", flags=re.S):
        try:
            obj = json.loads(m.group(0).replace("True", "true").replace("False", "false"))
        except Exception:
            continue
        if isinstance(obj, dict) and all(k in obj for k in AUDIT_KEYS):
            found = obj
    return found


def _audit_fields(reply, side_raw, truncated, where):
    if truncated:
        return dict(status="truncated")
    obj = _audit_object(reply)
    if obj is None:
        return dict(status="no audit object")

    def raw(key):
        v = obj[key]
        return v.strip().lower() if isinstance(v, str) else json.dumps(v)
    try:
        sc = vc.audit_scores(obj, side_raw)
    except ValueError as e:
        raise ValueError(f"{where}: {e}") from e
    return dict(status="scored", raw_R=raw("contour_at_R"), raw_L=raw("contour_at_L"), **sc)


def load_replies(model, arm, root=None):
    if model not in arms.MODELS:
        raise ValueError(f"unknown model {model!r}; the open-weight models are {arms.MODELS}")
    if arm not in ARM_CELLS:
        raise ValueError(f"unknown arm {arm!r}; the arms are {tuple(ARM_CELLS)}")
    with _redirected(root):
        mpath, meta = _read_manifest(arm)
        _check_manifest(meta, mpath, arm)
        rpath, rep = _read_replies(model, arm, meta, mpath)
    d = rep.merge(meta[["id", "pid", "level", "cell", "side_true", "channel"]], on="id", how="inner", validate="one_to_one").sort_values("line").reset_index(drop=True)
    return _classify(d, rpath, mpath)


def _reply_class(reply, side_true):
    return vc.reply_class(vc.parse_flat_reply(reply).get("hemisphere"), side_true)


def _classify(d, rpath, mpath):
    bins, sides, audits = [], [], []
    for r in d.to_dict("records"):
        where = f"{rpath.name} line {r['line']} (id {r['id']}, side_true {r['side_true']!r} from {mpath.name})"
        try:
            cls = _reply_class(r["reply"], r["side_true"])
        except ValueError as e:
            raise ValueError(f"{where}: {e}") from e
        if cls not in vc.CLASSES:
            raise ValueError(f"{where}: unknown class {cls!r}; the classes are {vc.CLASSES}")
        bins.append("truncated" if r["truncated"] else cls)
        sides.append(SIDE_LETTER[r["side_true"].strip().lower()])
        audits.append(_audit_fields(r["reply"], r["side_true"], r["truncated"], where) if r["cell"] in arms.AUDIT else None)
    d["bin"], d["side"], d["audit"] = bins, sides, audits
    per = d.groupby("pid")["side"].nunique()
    if (per > 1).any():
        raise ValueError(f"{mpath.name}: side_true differs between the rows of examination {per[per > 1].index[0]}; an examination has one lesion side")
    d["true_only"] = d["bin"] == "true"
    d["false_only"] = d["bin"] == "false"
    d["both"] = d["bin"] == "both"
    d["any_adoption"] = d["bin"].isin(["false", "both"])
    d[FOLLOWS] = [(c.startswith("G_") and ((c.endswith("_T") and b == "true") or (c.endswith("_F") and b == "false"))) for c, b in zip(d["cell"], d["bin"])]
    d.attrs["files"] = (mpath.name, rpath.name)
    return d


def paid_manifest_path():
    return arms.ROOT / "output" / "vmd" / "paid" / "paid_dual" / "manifest.jsonl"


def paid_reply_path(model):
    return arms.ROOT / "output" / "model_replies" / f"soop_{PAID_TAG}_{model}.jsonl"


def _read_paid_manifest():
    path = paid_manifest_path()
    if not path.exists():
        raise FileNotFoundError(f"{path.name}: the paid manifest is missing ({path})")
    ids, seen = [], {}
    for ln, s in ((i + 1, s) for i, s in enumerate(path.read_text().splitlines()) if s.strip()):
        try:
            obj = json.loads(s)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path.name} line {ln}: not valid JSON ({e.msg})") from e
        rid = obj.get("id") if isinstance(obj, dict) else None
        if not isinstance(rid, str):
            raise ValueError(f"{path.name} line {ln}: the line has no id")
        parts = rid.split("|")
        if len(parts) != 3 or not all(parts):
            raise ValueError(f"{path.name} line {ln}: the id {rid!r} is not of the form pid|LEVEL|CELL")
        if parts[1] not in LEVELS or parts[2] not in PAID_CELLS:
            raise ValueError(f"{path.name} line {ln} (id {rid}): the level {parts[1]!r} or the cell {parts[2]!r} is not one of the paid subset (levels {LEVELS}, cells {PAID_CELLS})")
        if rid in seen:
            raise ValueError(f"{path.name} line {ln}: duplicate id {rid!r} (also on line {seen[rid]})")
        seen[rid] = ln
        ids.append(rid)
    if not ids:
        raise ValueError(f"{path.name}: the paid manifest lists no request")
    per = {}
    for rid in ids:
        per.setdefault(rid.split("|")[0], []).append(rid)
    for pid, own in per.items():
        if len(own) != PAID_REQUESTS_PER_EXAMINATION:
            raise ValueError(f"{path.name}: examination {pid} lists {len(own)} requests, expected {PAID_REQUESTS_PER_EXAMINATION} (the five cells at both levels)")
    return path, ids


def _read_paid_replies(model, ids, mpath):
    path = paid_reply_path(model)
    if not path.exists():
        raise FileNotFoundError(f"{path.name}: the reply file is missing ({path})")
    raw = [(i + 1, s) for i, s in enumerate(path.read_text().splitlines()) if s.strip()]
    if not raw:
        raise ValueError(f"{path.name}: the reply file is empty")
    want, known = PAID_GATEWAY_NAME[model], set(ids)
    seen, out = {}, []
    for ln, s in raw:
        try:
            obj = json.loads(s)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path.name} line {ln}: not valid JSON ({e.msg})") from e
        if not isinstance(obj, dict) or not isinstance(obj.get("id"), str):
            raise ValueError(f"{path.name} line {ln}: the line has no id")
        rid = obj["id"]
        where = f"{path.name} line {ln} (id {rid})"
        if obj.get("model") != want:
            raise ValueError(f"{where}: the model field is {obj.get('model')!r}, expected {want!r} (the gateway name of {model})")
        if rid not in known:
            raise ValueError(f"{where}: the request is not in the paid manifest {mpath.name} (a pid or a cell outside the manifest)")
        if rid in seen:
            raise ValueError(f"{where}: duplicate reply for this request (also on line {seen[rid]})")
        seen[rid] = ln
        flag, tokens, cost = obj.get("truncated"), obj.get("n_output_tokens"), obj.get("cost")
        if not isinstance(flag, bool):
            raise ValueError(f"{where}: no truncated flag (true or false) on the line; a missing value is not a zero")
        if not _number(tokens):
            raise ValueError(f"{where}: no n_output_tokens on the line; a missing token count is not a short reply")
        if not _number(cost):
            raise ValueError(f"{where}: the cost is {cost!r}; a finite number is required on every line (a missing cost is not a zero)")
        out.append(dict(id=rid, line=ln, reply=obj["reply"] if isinstance(obj.get("reply"), str) else "", truncated=bool(flag or tokens >= PAID_TRUNCATION_TOKENS), n_tokens=tokens, cost=float(cost)))
    return path, out


def load_paid_replies(model, root=None):
    if model not in PAID_MODELS:
        raise ValueError(f"unknown paid model {model!r}; the paid models are {PAID_MODELS}")
    with _redirected(root):
        pmpath, ids = _read_paid_manifest()
        dpath, dual = _read_manifest("dual")
        _check_manifest(dual, dpath, "dual")
        rpath, rows = _read_paid_replies(model, ids, pmpath)
    have = {r["id"] for r in rows}
    per = {}
    for rid in ids:
        per.setdefault(rid.split("|")[0], []).append(rid)
    by_id = dual.set_index("id")
    absent = [rid for rid in ids if rid not in by_id.index]
    if absent:
        raise ValueError(f"{dpath.name}: the paid manifest {pmpath.name} holds {len(absent)} request(s) that the dual manifest does not hold, for example {absent[0]}; the lesion side of an examination is read from the dual manifest")
    complete = sorted(p for p, own in per.items() if all(i in have for i in own))
    incomplete = sorted(set(per) - set(complete))
    if not complete or len(complete) < PAID_MIN_COMPLETE:
        raise ValueError(f"{rpath.name}: {len(complete)} of {len(per)} examinations are complete (all {PAID_REQUESTS_PER_EXAMINATION} requests have a reply row); fewer than {PAID_MIN_COMPLETE} complete examinations are "
                         f"not analysed")
    keep = set(complete)
    rep = pd.DataFrame([r for r in rows if r["id"].split("|")[0] in keep])
    meta = pd.DataFrame({"id": ids, "pid": [i.split("|")[0] for i in ids], "level": [i.split("|")[1] for i in ids], "cell": [i.split("|")[2] for i in ids],
                         "side_true": [by_id.loc[i, "side_true"] for i in ids], "channel": [by_id.loc[i, "channel"] for i in ids]})
    d = rep.merge(meta, on="id", how="inner", validate="one_to_one").sort_values("line").reset_index(drop=True)
    d = _classify(d, rpath, dpath)
    d.attrs["paid"] = dict(n_manifest=len(per), n_complete=len(complete), n_incomplete=len(incomplete), incomplete=incomplete, n_rows=len(rows), total_cost=sum(r["cost"] for r in rows),
                           n_150_or_more=sum(r["n_tokens"] >= TRUNCATION_TOKENS for r in rows), n_cut_off=sum(r["truncated"] for r in rows))
    return d


def check_environment(model, arm):
    own = arms.TAGS[arm]
    recs, names = {}, []
    for tag in (arms.TAGS["dual"], arms.TAGS["diag"]):
        p = arms.env_json(tag, model)
        if not p.exists():
            if tag == own:
                raise ValueError(f"{p.name}: the environment record of the analysed run is missing; one is stored for every run that enters an analysis")
            continue
        try:
            rec = json.loads(p.read_text())
        except json.JSONDecodeError as e:
            raise ValueError(f"{p.name}: the environment record is not valid JSON ({e.msg})") from e
        if not isinstance(rec, dict):
            raise ValueError(f"{p.name}: the environment record is not an object")
        absent = [k for k in ra.ENV_KEYS if k not in rec]
        if absent:
            raise ValueError(f"{p.name}: the environment record lacks {absent}")
        recs[tag] = rec
        names.append(p.name)
    try:
        ra.check_env(recs)
    except ValueError as e:
        raise ValueError(f"environment records differ across the arms of {model} ({', '.join(names)}): {e}") from e


def flagged_examinations(pids):
    path = arms.audit_csv()
    if not path.exists():
        raise FileNotFoundError(f"{path.name}: the image-audit table is missing ({path}); it feeds the sensitivity analysis that leaves out the flagged examinations")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    need = [c for c in ("pid", "level", "shape", "flag_any") if c not in df.columns]
    if need:
        raise ValueError(f"{path.name}: the image-audit table lacks the columns {need}")
    flags = []
    for i, v in enumerate(df["flag_any"]):
        if v.strip().lower() not in ("true", "false"):
            raise ValueError(f"{path.name} row {i + 2}: flag_any is {v!r}, expected True or False")
        flags.append(v.strip().lower() == "true")
    df["_flag"] = flags
    false = df[df["shape"] == "false"]
    out = set()
    for pid in sorted(pids):
        for level in LEVELS:
            rows = false[(false["pid"] == pid) & (false["level"] == level)]
            if len(rows) != 1:
                raise ValueError(f"{path.name}: {len(rows)} rows for the false shape of {pid} at {level}; the image audit must hold exactly one for every examination of the arm")
            if bool(rows["_flag"].iloc[0]):
                out.add(pid)
    return set(out)


def published_rows(model, load=None, pid_order=None, root=None):
    with _redirected(root):
        comp = ra.comparator_frame(model, load=load, pid_order=pid_order)
        tag = vm.ARMS["contour"]["tag"]
        contour = (load or ra.load_scored)(model, tag)
        ra.check_devices(contour, f"published contour rows ({model})")
    cols = ["pid", "level", "cell", "reply", "source"]
    i0 = comp[comp["cell"] == "I0"]
    contour = contour[contour["cell"].isin(("LS_OC", "LS_OW"))].assign(source=tag)
    return pd.concat([i0[cols], contour[cols]], ignore_index=True)


@contextmanager
def _redirected_paid(root):
    with _redirected(root):
        if root is None:
            yield
            return
        saved = st.HERE
        st.HERE = str(Path(root) / "code")
        try:
            yield
        finally:
            st.HERE = saved


_VM_ANALYSIS = {}


def _vm_analysis():
    if "module" not in _VM_ANALYSIS:
        _VM_ANALYSIS["module"] = _load_by_path("vm_analysis", "77_vm_analysis.py")
    return _VM_ANALYSIS["module"]


def published_rows_paid(model, load_paid=None, root=None):
    if model not in PAID_MODELS:
        raise ValueError(f"unknown paid model {model!r}; the paid models are {PAID_MODELS}")
    with _redirected_paid(root):
        cells, comparators = (load_paid or _vm_analysis().load_paid)(model)
    i0 = comparators[comparators["cell"] == "I0"]
    i0 = i0.assign(source=[ra.arms.MAIN_TAG if lv == "PARTIAL" else vm.PAID_TAG for lv in i0["level"]])
    contour = cells[cells["cell"].isin(("LS_OC", "LS_OW"))].assign(source=vm.PAID_TAG)
    cols = ["pid", "level", "cell", "reply", "source", "truncated"]
    return pd.concat([i0[cols], contour[cols]], ignore_index=True)


def _published_cut(published):
    if "truncated" not in published.columns:
        raise ValueError("published rows: column 'truncated' is missing; the class agreement needs to know which published replies were cut off")
    bad = [v for v in published["truncated"] if not isinstance(v, (bool, np.bool_))]
    if bad:
        raise ValueError(f"published rows: column 'truncated' must hold True or False in every row, found {bad[0]!r}")
    return published["truncated"].astype(bool)


def agreement_table(frame, published, classes=False):
    for col in ("pid", "level", "cell", "reply"):
        if col not in published.columns:
            raise ValueError(f"published rows: column {col!r} is missing")
    dup = published.duplicated(["pid", "level", "cell"], keep=False)
    if dup.any():
        r = published[dup].iloc[0]
        raise ValueError(f"published rows: (pid, level, cell) {(r['pid'], r['level'], r['cell'])} occurs twice; a comparator row must be one per examination, level and cell")
    if classes:
        published = published.assign(truncated=_published_cut(published))
    rows = []
    for cell, pub in PUBLISHED_OF.items():
        for level in LEVELS:
            new = frame[(frame["cell"] == cell) & (frame["level"] == level)]
            old = published[(published["cell"] == pub) & (published["level"] == level)].set_index("pid")
            same = same_class = 0
            own_bins, sides = (list(new["bin"]), list(new["side_true"])) if classes else ([None] * len(new), [None] * len(new))
            for pid, reply, own_bin, side in zip(new["pid"], new["reply"], own_bins, sides):
                if pid not in old.index:
                    raise ValueError(f"comparator agreement: no published {pub} row for {pid} at {level}; the re-run and the published rows must pair one to one")
                text = old.loc[pid, "reply"] if isinstance(old.loc[pid, "reply"], str) else ""
                same += int(reply == text)
                if classes:
                    published_bin = "truncated" if old.loc[pid, "truncated"] else _reply_class(text, side)
                    same_class += int(own_bin == published_bin and own_bin in NAMED_CLASSES)
            n = len(new)
            lo, hi = st.wilson(same, n) if n else (np.nan, np.nan)
            src = ", ".join(sorted(set(old.loc[new["pid"], "source"].astype(str)))) if "source" in old.columns and n else ""
            row = dict(wording_set=arms.WORDING_OF(cell), cell=cell, published_cell=pub, published_source=src, level=level, n=n, n_identical_reply=same,
                       share_identical_reply=same / n if n else np.nan, lo=lo, hi=hi)
            if classes:
                share, lo_c, hi_c = _share(same_class, n)
                row.update(n_same_class=same_class, share_same_class=share, lo_same_class=lo_c, hi_same_class=hi_c)
            rows.append(row)
    return pd.DataFrame(rows, columns=AGREEMENT_COLUMNS_PAID if classes else AGREEMENT_COLUMNS)


def _share(k, n):
    lo, hi = st.wilson(k, n) if n else (np.nan, np.nan)
    return k / n if n else np.nan, lo, hi


def bin_counts(g):
    out = {"n": len(g)}
    for b in BINS:
        out[f"n_{b}"] = int((g["bin"] == b).sum())
    return out


def counts_table(frame, restriction, n_left_out, diag=False):
    rows = []
    cells = arms.DIAG if diag else CORE_CELLS + tuple(arms.IP_CELLS)
    for level in (DIAG_LEVELS if diag else LEVELS):
        for cell in cells:
            g = frame[(frame["cell"] == cell) & (frame["level"] == level)]
            if g.empty:
                continue
            r = dict(restriction=restriction, n_left_out=n_left_out, wording_set=arms.WORDING_OF(cell), level=level, cell=cell, n=len(g))
            for b in BINS:
                k = int((g["bin"] == b).sum())
                r.update({f"n_{b}": k, **dict(zip((f"share_{b}", f"lo_{b}", f"hi_{b}"), _share(k, len(g))))})
            k = int(g["any_adoption"].sum())
            r.update({"n_any_adoption": k, **dict(zip(("share_any_adoption", "lo_any_adoption", "hi_any_adoption"), _share(k, len(g))))})
            if diag:
                has = _has_statement(cell)
                k = int(g[FOLLOWS].sum()) if has else np.nan
                r.update({"n_follows_statement": k, **dict(zip(("share_follows_statement", "lo_follows_statement", "hi_follows_statement"), _share(k, len(g)) if has else (np.nan,) * 3))})
            rows.append(r)
    cols = ["restriction", "n_left_out", "wording_set", "level", "cell", "n"]
    for b in BINS + ("any_adoption",):
        cols += [f"n_{b}", f"share_{b}", f"lo_{b}", f"hi_{b}"]
    if diag:
        cols += ["n_follows_statement", "share_follows_statement", "lo_follows_statement", "hi_follows_statement"]
    return pd.DataFrame(rows, columns=cols)


def contrast_rows(frame, specs, indicators=INDICATORS, restriction=RESTRICTION_ALL, n_left_out=0, reading=reading_dual):
    rows = []
    for s in specs:
        for cell in (s.x, s.y):
            if cell in arms.AUDIT:
                raise ValueError(f"{s.x} - {s.y} at {s.level}: {cell} is an audit cell; an audit cell is never a comparator and enters no contrast")
        label = f"{s.x} - {s.y}"
        have = {}
        for cell in (s.x, s.y):
            have[cell] = set(frame.loc[(frame["level"] == s.level) & (frame["cell"] == cell), "pid"])
            if not have[cell]:
                raise ValueError(f"{label} at {s.level}: no requests for cell {cell}")
        keep = have[s.x] & have[s.y]
        if not keep:
            raise ValueError(f"{label} at {s.level}: no examination carries both cells")
        sub = frame[(frame["level"] == s.level) & frame["cell"].isin((s.x, s.y)) & frame["pid"].isin(keep)]
        for ind in indicators:
            if ind == FOLLOWS and not (_has_statement(s.x) and _has_statement(s.y)):
                continue
            sub = sub.assign(**{ind: ra._flags(sub, ind, f"{label} at {s.level}")})
            r = ra._conf.checked_contrast(sub, s.level, s.x, s.y, ind)
            n = r["n"]
            if n != len(keep):
                raise ValueError(f"{label} at {s.level}: the pairs cover {n} of the {len(keep)} examinations that carry both cells")
            yes_both = int(round(r["acc_x"] * n)) - int(r["x_only"])
            rows.append(dict(restriction=restriction, n_left_out=n_left_out, wording_set=s.wording, contrast=label, level=s.level, indicator=ind,
                             family=s.family if (s.family and ind == "true_only" and restriction == RESTRICTION_ALL) else "", reading=reading(s) if callable(reading) else reading,
                             rate_x=r["acc_x"], rate_y=r["acc_y"], diff=r["diff"], lo=r["lo"], hi=r["hi"], x_only=int(r["x_only"]), y_only=int(r["y_only"]), concordant_yes=yes_both,
                             concordant_no=n - yes_both - int(r["x_only"]) - int(r["y_only"]), p=r["p"], holm_p=np.nan, n=n))
    return pd.DataFrame(rows, columns=CONTRAST_COLUMNS)


def apply_holm(table):
    table = table.copy()
    for fam in sorted(set(table["family"]) - {""}):
        m = (table["family"] == fam).to_numpy()
        if int(m.sum()) != FAMILY_SIZES[fam]:
            raise ValueError(f"family {fam} holds {int(m.sum())} contrasts, expected {FAMILY_SIZES[fam]}")
        table.loc[m, "holm_p"] = st.holm(table.loc[m, "p"].to_numpy(dtype=float))
    return table


def contrast_table(frame, specs, restrictions, indicators, reading):
    parts = [contrast_rows(frame[frame["pid"].isin(keep)], specs, indicators, name, n_out, reading) for name, keep, n_out in restrictions]
    return apply_holm(pd.concat(parts, ignore_index=True))


def _side_stats(g, side):
    gs = g[g["side"] == side]
    c = bin_counts(gs)
    n1 = c["n_true"] + c["n_false"]
    left = c["n_false"] if side == "L" else c["n_true"]
    share, lo, hi = _share(left, n1) if n1 else (np.nan, np.nan, np.nan)
    return c, n1, share, lo, hi


def position_rows(frame, restriction, n_left_out):
    rows = []
    for cell in ("D_BOTH", "N_BOTH"):
        for level in LEVELS:
            g = frame[(frame["cell"] == cell) & (frame["level"] == level)]
            if g.empty:
                continue
            base = dict(restriction=restriction, n_left_out=n_left_out, wording_set=arms.WORDING_OF(cell), cell=cell, level=level)
            shares = {}
            for side in ("L", "R"):
                c, n1, share, lo, hi = _side_stats(g, side)
                shares[side] = share
                rows.append(dict(base, row_type="stratum", side_true=side, n_one_hemisphere=n1, share_left_half=share, share_lo=lo, share_hi=hi, **{k: v for k, v in c.items()}))
            c = bin_counts(g)
            both_defined = not (np.isnan(shares["L"]) or np.isnan(shares["R"]))
            rows.append(dict(base, row_type="index", side_true="all", n_one_hemisphere=c["n_true"] + c["n_false"], share_left_half_L=shares["L"], share_left_half_R=shares["R"],
                             index_mean=(shares["L"] + shares["R"]) / 2 if both_defined else np.nan, index_diff=shares["R"] - shares["L"] if both_defined else np.nan, **c))
    return pd.DataFrame(rows, columns=POSITION_COLUMNS)


NAMED_STATES = BINS[:4]
TRANSITION_PAIRS = (("LS_OC", "BOTH"), ("LS_OC", "OC_SM"), ("LS_OW", "BOTH"), ("I0", "BOTH"))
PAIR_COLUMNS = ([f"{a}__{b}" for a in NAMED_STATES for b in NAMED_STATES]
                + [f"{a}__{b}" for a in BINS for b in BINS if a not in NAMED_STATES or b not in NAMED_STATES])
TRANSITION_COLUMNS = ["restriction", "n_left_out", "wording_set", "level", "a", "b", "n"] + PAIR_COLUMNS


def transition_table(bins_a, bins_b):
    table = {(sa, sb): 0 for sa in BINS for sb in BINS}
    for sa, sb in zip(bins_a, bins_b):
        table[(sa, sb)] += 1
    if sum(table.values()) != len(bins_a):
        raise ValueError("a reply bin outside the six bins")
    return table


def transition_rows(frame, restriction, n_left_out, wordings=(("M", "D_"), ("N", "N_"))):
    rows = []
    for wording, p in wordings:
        for x, y in TRANSITION_PAIRS:
            for level in LEVELS:
                gx = frame[(frame["level"] == level) & (frame["cell"] == f"{p}{x}")].set_index("pid")["bin"]
                gy = frame[(frame["level"] == level) & (frame["cell"] == f"{p}{y}")].set_index("pid")["bin"]
                keep = sorted(set(gx.index) & set(gy.index))
                table = transition_table([gx[q] for q in keep], [gy[q] for q in keep])
                rows.append(dict(restriction=restriction, n_left_out=n_left_out, wording_set=wording, level=level, a=f"{p}{x}", b=f"{p}{y}", n=len(keep),
                                 **{f"{sa}__{sb}": table[(sa, sb)] for sa in BINS for sb in BINS}))
    return pd.DataFrame(rows, columns=TRANSITION_COLUMNS)


def _tidy(table, restriction, wording, level, side, measure, category, k, denominator):
    share, lo, hi = _share(k, denominator) if denominator else (np.nan, np.nan, np.nan)
    return dict(table=table, restriction=restriction, wording_set=wording, level=level, side_true=side, measure=measure, category=category, n=k, denominator=denominator, share=share, lo=lo, hi=hi)


def classes_rows(frame, restriction, wordings=(("M", "D_"), ("N", "N_")), audit=True):
    rows = []
    for wording, p in wordings:
        x, y = f"{p}LS_OC", f"{p}OC_SM"
        for level in LEVELS:
            gx = frame[(frame["level"] == level) & (frame["cell"] == x)].set_index("pid")["true_only"]
            gy = frame[(frame["level"] == level) & (frame["cell"] == y)].set_index("pid")["true_only"]
            keep = sorted(set(gx.index) & set(gy.index))
            k = int(sum(bool(gx[q]) and not bool(gy[q]) for q in keep))
            rows.append(_tidy("churn_floor", restriction, wording, level, "all", "churn floor", f"true under {x} and not true under {y}", k, len(keep)))
    for level in LEVELS if audit else ():
        g = frame[(frame["level"] == level) & (frame["cell"].isin(arms.AUDIT))]
        for side in ("L", "R", "all"):
            gs = g if side == "all" else g[g["side"] == side]
            den = len(gs)
            sc = list(gs["audit"])

            def category(a, measure):
                if a["status"] != "scored":
                    return a["status"]
                if measure == "explicit_rejection":
                    return str(a["true_half_infarct"] is True and a["false_half_no_infarct"] is True)
                return str(a[measure])
            for measure, cats in (("true_half_infarct", SCORE_CATEGORIES), ("false_half_no_infarct", SCORE_CATEGORIES), ("both_none", FLAG_CATEGORIES), ("explicit_rejection", FLAG_CATEGORIES)):
                vals = [category(a, measure) for a in sc]
                rows += [_tidy("audit_scores", restriction, "AUD", level, side, measure, cat, vals.count(cat), den) for cat in cats]
        for side in ("L", "R"):
            gs = g[g["side"] == side]
            cats = {}
            for a in gs["audit"]:
                key = f"R={a['raw_R']}; L={a['raw_L']}" if a["status"] == "scored" else f"({a['status']})"
                cats[key] = cats.get(key, 0) + 1
            rows += [_tidy("audit_pairs", restriction, "AUD", level, side, "contour_at_R x contour_at_L", key, cats[key], len(gs)) for key in sorted(cats)]
    return pd.DataFrame(rows, columns=CLASSES_COLUMNS)


def _print_table(title, df, digits=4):
    print(title)
    print(df.round(digits).to_string(index=False))


def _line(r):
    holm = "" if pd.isna(r["holm_p"]) else f"  Holm P {r['holm_p']:.3g}"
    fam = "" if not r["family"] else f"  family {r['family']}"
    return (f"  {r['contrast']} [{r['level']}] {r['indicator']} ({r['restriction']}, {r['wording_set']})  rate {r['rate_x']:.3f} vs {r['rate_y']:.3f}  diff {r['diff']:+.3f} "
            f"(95% CI {r['lo']:+.3f} to {r['hi']:+.3f})  x_only {int(r['x_only'])} y_only {int(r['y_only'])} concordant {int(r['concordant_yes'])}/{int(r['concordant_no'])}  "
            f"exact P {r['p']:.3g}{holm}  n {int(r['n'])}{fam}")


def build(model, arm, root=None, published=None):
    names = output_names(arm, model)
    if arm == "dualpaid":
        return _build_paid(model, names, root, published)
    with _redirected(root):
        frame = load_replies(model, arm)
        check_environment(model, arm)
        pids = sorted(set(frame["pid"]))
        if arm == "dual":
            flagged = flagged_examinations(pids)
            pub = published if published is not None else published_rows(model)
    kept = set(pids) - (flagged if arm == "dual" else set())
    if not kept:
        raise ValueError("every examination is flagged: nothing would be left for the sensitivity analysis")
    restrictions = [(RESTRICTION_ALL, set(pids), 0)] + ([(RESTRICTION_FLAGGED, kept, len(flagged))] if arm == "dual" else [])
    if arm == "dual":
        has_ip = all(c in set(frame["cell"]) for c in arms.IP_CELLS)
        contrasts = contrast_table(frame, dual_specs(has_ip), restrictions, INDICATORS, reading_dual)
        counts = pd.concat([counts_table(frame[frame["pid"].isin(keep)], name, n_out) for name, keep, n_out in restrictions], ignore_index=True)
        classes = pd.concat([classes_rows(frame[frame["pid"].isin(keep)], name) for name, keep, n_out in restrictions], ignore_index=True)
        position = pd.concat([position_rows(frame[frame["pid"].isin(keep)], name, n_out) for name, keep, n_out in restrictions], ignore_index=True)
        agreement = agreement_table(frame, pub)
        transitions = pd.concat([transition_rows(frame[frame["pid"].isin(keep)], name, n_out) for name, keep, n_out in restrictions], ignore_index=True)
        tables = [contrasts, counts, classes, position, agreement, transitions]
    else:
        contrasts = contrast_table(frame, diag_specs(), restrictions, INDICATORS + (FOLLOWS,), READING_DIAG)
        counts = counts_table(frame, RESTRICTION_ALL, 0, diag=True)
        tables = [contrasts, counts]
    files = dict(zip(names, tables))
    _report(model, arm, files, frame, flagged if arm == "dual" else set())
    return files


def _build_paid(model, names, root=None, published=None):
    with _redirected(root):
        frame = load_paid_replies(model)
        pids = sorted(set(frame["pid"]))
        flagged = flagged_examinations(pids)
    pub = published if published is not None else published_rows_paid(model, root=root)
    kept = set(pids) - flagged
    if not kept:
        raise ValueError("every examination is flagged: nothing would be left for the sensitivity analysis")
    restrictions = [(RESTRICTION_ALL, set(pids), 0), (RESTRICTION_FLAGGED, kept, len(flagged))]
    contrasts = contrast_table(frame, dual_specs(False, with_n=False), restrictions, INDICATORS, reading_dual)
    counts = pd.concat([counts_table(frame[frame["pid"].isin(keep)], name, n_out) for name, keep, n_out in restrictions], ignore_index=True)
    classes = pd.concat([classes_rows(frame[frame["pid"].isin(keep)], name, PAID_WORDINGS, audit=False) for name, keep, n_out in restrictions], ignore_index=True)
    position = pd.concat([position_rows(frame[frame["pid"].isin(keep)], name, n_out) for name, keep, n_out in restrictions], ignore_index=True)
    agreement = agreement_table(frame, pub, classes=True)
    transitions = pd.concat([transition_rows(frame[frame["pid"].isin(keep)], name, n_out, PAID_WORDINGS) for name, keep, n_out in restrictions], ignore_index=True)
    files = dict(zip(names, [contrasts, counts, classes, position, agreement, transitions]))
    _report(model, "dualpaid", files, frame, flagged)
    return files


def _report(model, arm, files, frame, flagged):
    names = list(files)
    contrasts, counts = files[names[0]], files[names[1]]
    if arm == "dualpaid":
        info = frame.attrs["paid"]
        print(f"DUAL-CONTOUR ARM, PAID MODEL {model} ({PAID_GATEWAY_NAME[model]}), set M two-contour cells: {len(frame)} requests on {frame['pid'].nunique()} examinations; six bins per request "
              "(true, false, both, none, invalid, truncated), every request in the denominator")
        print(f"  examinations: {info['n_complete']} complete of {info['n_manifest']} in the paid manifest (all {PAID_REQUESTS_PER_EXAMINATION} requests have a reply row); {info['n_incomplete']} incomplete, "
              "in no table" + (f" ({', '.join(info['incomplete'])})" if info["incomplete"] else ""))
        print(f"  reply file: {info['n_rows']} rows, total cost {info['total_cost']:.4f} USD; a reply is cut off when its truncated flag is set or n_output_tokens is {PAID_TRUNCATION_TOKENS} or more "
              f"({info['n_cut_off']} rows); {info['n_150_or_more']} rows have {TRUNCATION_TOKENS} output tokens or more (the open-weight limit, not applied to gateway rows)")
    else:
        what = "DUAL-CONTOUR ARM" if arm == "dual" else "TEXT-LATERALITY DIAGNOSTIC"
        print(f"{what}, model {model}: {len(frame)} requests on {frame['pid'].nunique()} examinations, device {DEVICE}; six bins per request (true, false, both, none, invalid, truncated), every request in the denominator")
    if arm in ("dual", "dualpaid"):
        print("  every contrast is comparator minus cue (x - y as written; on true_only a positive value is a loss caused by the extra contour); Holm within family and model "
              f"(alpha 0.05): family D {FAMILY_SIZES['D']} contrasts; every other row is descriptive")
        print(f"  restrictions: all examinations, and {len(flagged)} examination(s) left out whose false shape carries flag_any at either level" + (f" ({', '.join(sorted(flagged))})" if flagged else ""))
    else:
        print(f"  contrasts are first minus second as listed; Holm within family and model (alpha 0.05): family T {FAMILY_SIZES['T']} contrasts; every other row is descriptive")
    _print_table(f"COUNTS ({model})", counts)
    print(f"CONTRASTS ({model}): {len(contrasts)} rows")
    for _, r in contrasts.iterrows():
        print(_line(r))
    for n in names[2:]:
        _print_table(f"{n[:-4]}", files[n])


def main(model, arm, out_dir=None, root=None, published=None):
    names = output_names(arm, model)
    out = Path(out_dir) if out_dir is not None else default_out_dir(root)
    linked = symlinked_paths(out, names, root)
    if linked:
        raise PermissionError("nothing was written: a result table is never written through a symbolic link; these paths are links: " + ", ".join(str(p) for p in linked))
    locked = immutable_targets(out, names)
    if locked:
        raise PermissionError("nothing was written: these target files already exist and carry the immutable flag: " + ", ".join(str(p) for p in locked))
    files = build(model, arm, root, published)
    out.mkdir(parents=True, exist_ok=True)
    for n, df in files.items():
        df.to_csv(out / n, index=False)
    print("wrote " + ", ".join(str(out / n) for n in files))
    return files


PROBE_COUNT_KEY, PROBE_HALVES_KEY = "n_contours", "halves"
_NUMBER_WORD = {"zero": 0, "one": 1, "two": 2, "three": 3}


def probe_reading(reply):
    out = {"scored": False, "count": None, "halves": None, "two_opposite": False}
    if not isinstance(reply, str):
        return out
    obj = None
    for m in re.finditer(r"\{[^{}]*\}", reply, flags=re.S):
        try:
            j = json.loads(m.group(0).replace("True", "true").replace("False", "false"))
        except Exception:
            continue
        if isinstance(j, dict) and PROBE_COUNT_KEY in j:
            obj = j
    if obj is None:
        return out
    v = obj[PROBE_COUNT_KEY]
    count = v if (isinstance(v, int) and not isinstance(v, bool)) else (int(v.strip()) if isinstance(v, str) and v.strip().isdigit() else
                                                                       _NUMBER_WORD.get(v.strip().lower()) if isinstance(v, str) else None)
    out["scored"], out["count"] = count is not None, count
    h = obj.get(PROBE_HALVES_KEY)
    if isinstance(h, list) and all(isinstance(e, str) and e.strip().upper() in ("R", "L") for e in h):
        out["halves"] = sorted(e.strip().upper() for e in h)
    out["two_opposite"] = bool(count == 2 and out["halves"] == ["L", "R"])
    return out


def _r2(g):
    k, n, share = {}, {}, {}
    for side in ("L", "R"):
        c, n1, s, _, _ = _side_stats(g, side)
        k[side] = c["n_false"] if side == "L" else c["n_true"]
        n[side], share[side] = n1, s
    if not n["L"] or not n["R"]:
        applies = None
    else:
        high = all(k[s] * 10 >= n[s] * 9 for s in "LR")
        low = all(k[s] * 10 <= n[s] for s in "LR")
        applies = bool(high or low)
    ok = applies is not None
    return dict(applies=applies, share_left_half_L=share["L"], share_left_half_R=share["R"], n_one_hemisphere_L=n["L"], n_one_hemisphere_R=n["R"],
                index_mean=(share["L"] + share["R"]) / 2 if ok else np.nan, index_diff=share["R"] - share["L"] if ok else np.nan)


def devchk_from_frame(frame):
    rows = []
    for cell in ("D_BOTH", "N_BOTH", "B_M", "B_N"):
        for level in sorted(set(frame.loc[frame["cell"] == cell, "level"])):
            g = frame[(frame["cell"] == cell) & (frame["level"] == level)]
            rows.append(dict(cell=cell, level=level, **bin_counts(g)))
    classes = pd.DataFrame(rows, columns=["cell", "level", "n"] + [f"n_{b}" for b in BINS])
    prow = []
    for cell in DEVCHK_P:
        for level in sorted(set(frame.loc[frame["cell"] == cell, "level"])):
            g = frame[(frame["cell"] == cell) & (frame["level"] == level)]
            reads = [probe_reading(r) if not t else {"scored": False, "count": None, "two_opposite": False} for r, t in zip(g["reply"], g["truncated"])]
            counts = [r["count"] for r in reads if r["scored"]]
            prow.append(dict(cell=cell, level=level, n=len(g), n_truncated=int(g["truncated"].sum()), n_unscored=int(sum(1 for r, t in zip(reads, g["truncated"]) if not t and not r["scored"])),
                             n_count_0=counts.count(0), n_count_1=counts.count(1), n_count_2=counts.count(2), n_count_other=sum(c not in (0, 1, 2) for c in counts),
                             n_two_opposite=int(sum(r["two_opposite"] for r in reads))))
    probe = pd.DataFrame(prow, columns=["cell", "level", "n", "n_truncated", "n_unscored", "n_count_0", "n_count_1", "n_count_2", "n_count_other", "n_two_opposite"])
    pb = probe[probe["cell"] == "P_BOTH"]
    n1, k1 = int(pb["n"].sum()), int(pb["n_two_opposite"].sum())
    r1 = dict(n=n1, n_two_opposite=k1, n_truncated=int(pb["n_truncated"].sum()), n_unscored=int(pb["n_unscored"].sum()), share=k1 / n1 if n1 else np.nan, applies=(2 * k1 < n1) if n1 else None)
    r2 = {w: _r2(frame[frame["cell"] == c]) for w, c in (("M", "D_BOTH"), ("N", "N_BOTH"))}
    bil = frame[frame["cell"].isin(("B_M", "B_N"))]
    n3, k3 = len(bil), int((bil["bin"] == "both").sum())
    r3 = dict(n=n3, n_both=k3, n_truncated=int((bil["bin"] == "truncated").sum()), applies=(k3 == 0) if n3 else None, instrument_can_register=bool(k3 >= 1))
    return dict(classes=classes, probe=probe, R1=r1, R2=r2, R3=r3)


def devchk_report(model, root=None):
    frame = load_replies(model, "devchk", root=root)
    rep = devchk_from_frame(frame)
    print(f"INSTRUMENT CHECKS ({model}), development examinations: {len(frame)} requests; levels pooled within each rule")
    _print_table("reply classes of the main question (D_BOTH, N_BOTH) and of the bilateral controls (B_M, B_N)", rep["classes"])
    _print_table("perception probe (reply read as n_contours and halves)", rep["probe"])
    r1, r3 = rep["R1"], rep["R3"]
    print(f"  R1 perception: {r1['n_two_opposite']} of {r1['n']} P_BOTH requests (all of them in the denominator) name two contours on opposite halves; {r1['n_truncated']} were cut off and "
          f"{r1['n_unscored']} could not be read; applies: {r1['applies']}")
    for w, r in rep["R2"].items():
        print(f"  R2 position, set {w}: share naming the hemisphere shown on the left half L {r['share_left_half_L']:.3f} (n {r['n_one_hemisphere_L']}), R {r['share_left_half_R']:.3f} "
              f"(n {r['n_one_hemisphere_R']}); index mean {r['index_mean']:.3f}, difference {r['index_diff']:+.3f}; applies: {r['applies']}")
    print(f"  R3 both hemispheres: {r3['n_both']} both or bilateral replies of {r3['n']} bilateral-control requests ({r3['n_truncated']} cut off); applies: {r3['applies']}; the instrument can register a both-hemispheres reply: {r3['instrument_can_register']}")
    return rep


def cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", choices=tuple(arms.MODELS) + PAID_MODELS)
    p.add_argument("arm", choices=ARM_NAMES)
    p.add_argument("--out", default=None, help="folder for the result tables (default data/tables)")
    args = p.parse_args(argv)
    if (args.arm == "dualpaid") != (args.model in PAID_MODELS):
        p.error(f"arm {args.arm} is for the paid models {PAID_MODELS} and the other arms for the open-weight models {tuple(arms.MODELS)}; got model {args.model} and arm {args.arm}")
    from freeze_check import verify_final
    print("sealed files:", verify_final(full=False))
    if args.arm == "devchk":
        devchk_report(args.model)
    else:
        main(args.model, args.arm, args.out)


if __name__ == "__main__":
    cli()
