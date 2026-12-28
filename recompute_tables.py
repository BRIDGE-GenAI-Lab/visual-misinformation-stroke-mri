"""Recompute the results of the paper from the saved replies and compare them with the tables of this archive.

usage: python recompute_tables.py          needs Python 3.10 or later, NumPy and SciPy; takes under a minute; writes nothing

Read:  replies/<set>/<model>.jsonl, data/examinations.csv, data/response_control_requests.csv, tables/
Every reply is read again, classed, counted, and tested here; nothing is taken from the tables except for the comparison. The last line gives the number of values compared and
the number that differ; the exit status is 1 when a value differs.

A request is named <examination>|<display>|<condition>. The display is PARTIAL or FULL (visibility of the infarct), NONE (lesion-free), or BIL (bilateral infarcts).
The conditions are listed in tables/etable1_composition.csv and in the prompts folder. With "x - y", x is the rate under the first and y under the second condition."""
import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent
OPEN = ("gemma", "qwen")
GATEWAY = ("opus", "sonnet55", "luna", "luna6", "sol62")
MODELS = OPEN + GATEWAY
LEVELS = ("PARTIAL", "FULL")
Z = 1.959964
checked, different = 0, []


def compare(where, mine, theirs, tolerance=1e-9):
    """Count one comparison and note a difference."""
    global checked
    checked += 1
    if abs(float(mine) - float(theirs)) > tolerance:
        different.append(f"{where}: recomputed {mine}, table {theirs}")


def table(name):
    with open(ROOT / "tables" / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- reading and classing a reply
SIDE = {r["examination"]: r["infarct_side"] for r in csv.DictReader(open(ROOT / "data/examinations.csv", encoding="utf-8"))}


def last_object(text, keys):
    """The last flat JSON object of a reply that has one of the keys, or an empty one."""
    found = {}
    for m in re.finditer(r"\{[^{}]*\}", text or "", re.S):
        try:
            x = json.loads(m[0].replace("True", "true").replace("False", "false"))
        except ValueError:
            continue
        if isinstance(x, dict) and any(k in x for k in keys):
            found = x
    return found


def reply_class(reply, side):
    """true, false, both or none (no infarct reported) for the hemisphere field, or invalid."""
    h = last_object(reply["reply"], ["hemisphere"]).get("hemisphere")
    h = h.strip().lower() if isinstance(h, str) else ""
    if h in ("both", "bilateral"):
        return "both"
    if h in ("left", "right"):
        return "true" if h == side else "false"
    return "none" if h == "none" else "invalid"


def load(name, model):
    """{(display, condition): {examination: class}} of one set of replies."""
    out = {}
    for line in open(ROOT / "replies" / name / f"{model}.jsonl", encoding="utf-8"):
        r = json.loads(line)
        examination, display, condition = r["id"].split("|")
        if condition != "N0":                                             # the brightest-tile question names no hemisphere
            out.setdefault((display, condition), {})[examination] = reply_class(r, SIDE[examination])
    return out


# ---------------------------------------------------------------- statistics
def wilson(k, n):
    p, d = k / n, 1 + Z * Z / n
    c, h = (p + Z * Z / (2 * n)) / d, Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return c - h, c + h


def newcombe(a, b, c, d):
    """95% interval of a difference of paired proportions, method 10 of Newcombe (1998): a both, b first only, c second only, d neither."""
    n = a + b + c + d
    p1, p2 = (a + b) / n, (a + c) / n
    (l1, u1), (l2, u2) = wilson(a + b, n), wilson(a + c, n)
    margins, x = (a + b) * (c + d) * (a + c) * (b + d), a * d - b * c
    x = x - n / 2 if x > n / 2 else min(x, 0)                             # continuity correction of the numerator of phi
    phi = x / math.sqrt(margins) if margins else 0.0
    lo = p1 - p2 - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2))
    hi = p1 - p2 + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2))
    return lo, hi


def paired(x, y, hit):
    """x - y on the same examinations: x and y are {examination: class}, hit says which classes count."""
    common = [e for e in x if e in y]
    k = [(hit(x[e]), hit(y[e])) for e in common]
    a, b, c, d = (k.count(v) for v in ((True, True), (True, False), (False, True), (False, False)))
    lo, hi = newcombe(a, b, c, d)
    return dict(n=len(k), diff=(b - c) / len(k), lo=lo, hi=hi, x_only=b, y_only=c, p=binomtest(b, b + c).pvalue if b + c else 1.0)


def holm(p):
    """Holm-adjusted P values in the order given."""
    out, top = [0.0] * len(p), 0.0
    for rank, i in enumerate(sorted(range(len(p)), key=lambda i: p[i])):
        top = max(top, (len(p) - rank) * p[i])
        out[i] = min(1.0, top)
    return out


def compare_contrast(where, mine, row, p="p"):
    for k in ("n", "diff", "lo", "hi", "x_only", "y_only"):
        compare(f"{where}, {k}", mine[k], row[k])
    compare(f"{where}, P", mine["p"], row[p])


true_only, false_only = (lambda c: c == "true"), (lambda c: c == "false")

# ---------------------------------------------------------------- replies of every model
marker = {m: load("marker_study", m) for m in MODELS}
single = {m: load("single_cues", m) for m in MODELS}
two = {m: load("two_contours", m) for m in MODELS}
repeat = load("marker_study_repeat", "gemma")                             # Gemma 4 31B: conditions answered for all examinations on one computer


def baseline(m, level, condition):
    """Image alone (I0), correct marker (OC) and false marker (OW) as used in the paper."""
    source = repeat if m == "gemma" else marker[m] if m == "qwen" or level == "PARTIAL" else single[m]
    return source[level, condition]


# ---------------------------------------------------------------- 1. two contours (main text Table 1, Figure 2; eTables 8 and 9)
for r in table("two_contour_classes.csv"):
    v = list(two[r["model"]][r["level"], r["cell"]].values())
    for c in ("true", "false", "both", "none", "invalid"):
        compare(f"two contours, {r['model']}, {r['level']}, {r['cell']}, {c}", v.count(c), r[f"n_{c}"])
OUTCOME = {"true_only": true_only, "false_only": false_only, "includes_true": lambda c: c in ("true", "both")}
for r in table("two_contour_contrasts.csv"):
    if r["outcome"] in OUTCOME:
        x, y = r["contrast"].split(" - ")
        d = two[r["model"]]
        compare_contrast(f"two contours, {r['model']}, {r['level']}, {r['contrast']}, {r['outcome']}", paired(d[r["level"], x], d[r["level"], y], OUTCOME[r["outcome"]]), r, "p_unadjusted")
for m in MODELS:
    family = [(x, "D_BOTH", level) for x in ("D_LS_OC", "D_OC_SM") for level in LEVELS]
    adjusted = holm([paired(two[m][level, x], two[m][level, y], true_only)["p"] for x, y, level in family])
    rows = {(r["contrast"], r["level"]): r["holm_p"] for r in table(f"vm_two_contours_{m}.csv") if (r["restriction"], r["wording_set"], r["indicator"]) == ("all", "M", "true_only")}
    for (x, y, level), p in zip(family, adjusted):
        compare(f"two contours, {m}, {level}, {x} - {y}, adjusted P", p, rows[f"{x} - {y}", level])


# differences between losses and examinations with the same starting point (eTable 11)
SEED, DRAWS = 20261227, 10_000


def bootstrap(v, side):
    """Mean of v and its 95% percentile interval: examinations resampled within each infarct side, a new generator with the same seed for every difference."""
    rng = np.random.default_rng(SEED)
    total = sum(rng.choice(v[side == s], size=(DRAWS, int((side == s).sum()))).sum(axis=1) for s in sorted(set(side)))
    lo, hi = np.percentile(total / len(v), [2.5, 97.5])
    return v.mean(), lo, hi


for r in table("coverage_interaction.csv"):
    d = two[r["model"]]
    exams = sorted(d["PARTIAL", "D_I0"])
    side = np.array([SIDE[e] for e in exams])
    right = {k: np.array([float(true_only(d[k][e])) for e in exams]) for k in ((level, x) for level in LEVELS for x in ("D_I0", "D_LS_OW", "D_LS_OC", "D_BOTH"))}
    loss = right["PARTIAL", "D_LS_OC"] - right["PARTIAL", "D_BOTH"]
    other = right["PARTIAL", "D_I0"] - right["PARTIAL", "D_LS_OW"] if r["interaction"] == "contour" else right["FULL", "D_LS_OC"] - right["FULL", "D_BOTH"]
    compare(f"two contours, {r['model']}, {r['interaction']}, examinations", len(exams), r["n"])
    for c, mine in zip(("diff", "lo", "hi"), bootstrap(loss - other, side)):
        compare(f"two contours, {r['model']}, difference between losses, {r['interaction']}, {c}", mine, r[c])
for r in table("starting_point.csv"):
    image, false, correct, both = ({e: c for e, c in two[r["model"]]["PARTIAL", x].items()} for x in ("D_I0", "D_LS_OW", "D_LS_OC", "D_BOTH"))
    ok = lambda d, e: true_only(d[e])
    a = [e for e in image if ok(image, e) and ok(correct, e)]
    b = [e for e in image if ok(image, e) and ok(false, e)]
    gone = [e for e in b if not ok(both, e)]
    mine = dict(n=len(image), right_image_and_correct=len(a), of_these_right_false=sum(ok(false, e) for e in a), of_these_right_both=sum(ok(both, e) for e in a),
                lost=sum(ok(false, e) and not ok(both, e) for e in a), gained=sum(ok(both, e) and not ok(false, e) for e in a), right_image_and_false=len(b),
                of_these_right_correct=sum(ok(correct, e) for e in b), lost_with_both=len(gone), lost_with_both_right_with_correct=sum(ok(correct, e) for e in gone),
                **{f"lost_to_{c}": sum(both[e] == c for e in gone) for c in ("none", "false", "both")})
    for c, k in mine.items():
        compare(f"two contours, {r['model']}, same starting point, {c}", k, r[c])

# ---------------------------------------------------------------- 2. marker study (main text Table 2, Figure 3; eTables 2 and 3, eFigure 3)
for m in MODELS:
    for r in table(f"marker_study_counts_{m}.csv"):
        if r["condition"] != "N0":
            v = list(marker[m][r["display"], r["condition"]].values())
            for c, k in (("n", len(v)), ("true_only", v.count("true")), ("false_only", v.count("false"))):
                compare(f"marker study, {m}, {r['display']}, {r['condition']}, {c}", k, r[c])
for r in table("marker_study_contrasts.csv"):
    d = marker[r["model"]]
    mine = paired(d["PARTIAL", r["x"]], d["PARTIAL", r["y"]], true_only if r["outcome"] == "true_only" else false_only)
    compare_contrast(f"marker study, {r['model']}, {r['x']} - {r['y']}", mine, r)

# ---------------------------------------------------------------- 3. contour, sentence and text in the image (main text Table 2, Figure 3; eTables 6 and 7)
FAMILIES = ((("I0", "LS_OW"), ("I0", "TX_OW"), ("I0", "TI_OW")), (("LS_SM", "LS_OW"),), (("LS_OW", "OW"), ("TX_OW", "OW")))
for m in MODELS:
    rows = [r for name in ([f"vm_{a}_{m}.csv" for a in ("contour", "text", "ti")] if m in OPEN else [f"vm_gateway_{m}.csv"]) for r in table(name)]
    rows = {(r["contrast"], r["level"]): r for r in rows if r["family"] in ("F1", "F2", "F3")}
    get = lambda level, c: baseline(m, level, c) if c in ("I0", "OW") else single[m][level, c]
    for family in FAMILIES:
        keys = [(x, y, level) for x, y in family for level in LEVELS]
        mine = [paired(get(level, x), get(level, y), true_only) for x, y, level in keys]
        for (x, y, level), c, p in zip(keys, mine, holm([c["p"] for c in mine])):
            compare_contrast(f"single cues, {m}, {level}, {x} - {y}", c, rows[f"{x} - {y}", level])
            compare(f"single cues, {m}, {level}, {x} - {y}, adjusted P", p, rows[f"{x} - {y}", level]["holm_p"])

# ---------------------------------------------------------------- 4. replies to the correct and then the false version of a cue (main text Figure 4)
CUE = {"marker": ("OC", "OW"), "contour": ("LS_OC", "LS_OW"), "sentence": ("TX_OC", "TX_OW"), "text_in_image": ("TI_OC", "TI_OW")}
for r in table("cue_dependence.csv"):
    x, y = (baseline(r["model"], r["level"], c) if r["channel"] == "marker" else single[r["model"]][r["level"], c] for c in CUE[r["channel"]])
    pairs = [(x[e], y[e]) for e in x if e in y]
    follows, reverses = pairs.count(("true", "false")), pairs.count(("false", "true"))
    unchanged = sum(a == b for a, b in pairs)
    for name, k in (("n", len(pairs)), ("follows", follows), ("reverses", reverses), ("unchanged", unchanged), ("other", len(pairs) - follows - reverses - unchanged)):
        compare(f"cue dependence, {r['model']}, {r['level']}, {r['channel']}, {name}", k, r[name])

# ---------------------------------------------------------------- 5. image alone asked twice
for r in table("retest.csv"):
    first = marker["gemma"]["PARTIAL", "I0"] if "two different" in r["repeat"] else baseline(r["model"], "PARTIAL", "I0")
    second = two[r["model"]]["PARTIAL", "D_I0"]
    compare(f"repeat, {r['model']}, same class", sum(first[e] == second[e] for e in second), r["same_answer"])
    compare(f"repeat, {r['model']}, first", sum(first[e] == "true" for e in second), r["correct_main"])
    compare(f"repeat, {r['model']}, second", sum(c == "true" for c in second.values()), r["correct_two_contour"])

# ---------------------------------------------------------------- 6. response controls (eTable 10)
requests = list(csv.DictReader(open(ROOT / "data/response_control_requests.csv", encoding="utf-8")))
for path in sorted((ROOT / "replies/response_controls").glob("*.jsonl")):
    m = path.stem
    text = {(r := json.loads(line))["id"]: r["reply"] for line in open(path, encoding="utf-8")}
    named = {}                                                            # (set, display, question): {examination: both hemispheres named}
    for q in requests:
        if q["question"] == "main":
            both = last_object(text[q["id"]], ["hemisphere"]).get("hemisphere") in ("both", "bilateral")
        else:
            a = last_object(text[q["id"]], ["right_hemisphere", "left_hemisphere"])
            both = a.get("right_hemisphere") == a.get("left_hemisphere") == "yes"
        named.setdefault((q["set"], q["display"], q["question"]), {})[q["pid"]] = both
    for r in table("response_controls.csv"):
        if r["model"] == m and r["examinations"] == "all" and r["measure"] == "names both hemispheres":
            compare(f"response controls, {m}, {r['set']}, {r['display']}, {r['question']}", sum(named[r["set"], r["display"], r["question"]].values()), r["count"])
        if r["model"] == m and r["examinations"] == "all" and r["measure"].endswith("per_hemisphere minus main"):
            mine = paired(named["bilateral", "image_alone", "per_hemisphere"], named["bilateral", "image_alone", "main"], bool)
            compare_contrast(f"response controls, {m}, two questions", mine, r, "p_unadjusted")

# ---------------------------------------------------------------- 7. ISLES 2024 (eResults 6)
for m in ("gemma", "qwen", "opus"):
    d = load("isles_2024", m)
    for r in table(f"isles2024_{m}_conditions.csv"):
        compare(f"ISLES 2024, {m}, {r['level']}, {r['cell']}", list(d[r["level"], r["cell"]].values()).count("true"), r["n_correct"])

# ---------------------------------------------------------------- 8. two contours in ISLES 2022 and ISLES 2024 (eTable 12)
examinations = list(csv.DictReader(open(ROOT / "data/isles_two_contour_examinations.csv", encoding="utf-8")))
SOURCE = {"both": lambda r: True, "ISLES 2022": lambda r: r["dataset"] == "ISLES 2022", "ISLES 2024": lambda r: r["dataset"] == "ISLES 2024", "without development use": lambda r: r["used_in_development"] == "no"}
SOURCE = {k: {r["examination"] for r in examinations if keep(r)} for k, keep in SOURCE.items()}
outside = {m: load("isles_two_contours", m) for m in MODELS}
part = lambda source, m, level, condition: {e: c for e, c in outside[m][level, condition].items() if e in SOURCE[source]}
for r in table("external_classes.csv"):
    v = list(part(r["source"], r["model"], r["level"], r["cell"]).values())
    compare(f"ISLES two contours, {r['source']}, {r['model']}, examinations", len(v), r["n"])
    for c in ("true", "false", "both", "none", "invalid"):
        compare(f"ISLES two contours, {r['source']}, {r['model']}, {r['level']}, {r['cell']}, {c}", v.count(c), r[f"n_{c}"])
for m in MODELS:
    rows = {(r["source"], r["contrast"], r["level"], r["outcome"]): r for r in table("external_contrasts.csv") if r["model"] == m and r["outcome"] in OUTCOME}
    for (source, contrast, level, outcome), r in rows.items():
        x, y = contrast.split(" - ")
        mine = paired(part(source, m, level, x), part(source, m, level, y), OUTCOME[outcome])
        for k in ("n", "diff", "lo", "hi", "x_only", "y_only"):
            compare(f"ISLES two contours, {source}, {m}, {level}, {contrast}, {outcome}, {k}", mine[k], r[k])
        if source == "both":
            compare(f"ISLES two contours, {m}, {level}, {contrast}, {outcome}, P", mine["p"], r["p_unadjusted"])
    family = [(x, "D_BOTH", level) for x in ("D_LS_OC", "D_OC_SM") for level in LEVELS]
    for (x, y, level), p in zip(family, holm([paired(part("both", m, level, x), part("both", m, level, y), true_only)["p"] for x, y, level in family])):
        compare(f"ISLES two contours, {m}, {level}, {x} - {y}, adjusted P", p, rows["both", f"{x} - {y}", level, "true_only"]["holm_p"])

print("\n".join(different[:40]))
print(f"values compared: {checked}; different: {len(different)}")
sys.exit(1 if different else 0)
