import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from robust_arms import DEVICE, MODELS, N_EXAMS, ROOT

LEVELS = ("PARTIAL", "FULL")
COMPARATORS = ("I0", "OC", "OW")
ER_PER_HEMI = 20
ER_EXAMS = 2 * ER_PER_HEMI
ER_MAX_NEW_TOKENS = 150
PAID_EXAMS = 90

ARMS = {
    "contour": dict(tag="vm_contour", levels=LEVELS, cells=("LS_OC", "LS_OW", "LS_SM"),
                    cells_by_level={lv: ("LS_OC", "LS_OW", "LS_SM") for lv in LEVELS}),
    "fill": dict(tag="vm_fill", levels=LEVELS, cells=("LS_OC_f", "LS_OW_f"),
                 cells_by_level={lv: ("LS_OC_f", "LS_OW_f") for lv in LEVELS}),
    "text": dict(tag="vm_text", levels=LEVELS, cells=("TX_OC", "TX_OW", "TX_N"),
                 cells_by_level={lv: ("TX_OC", "TX_OW", "TX_N") for lv in LEVELS}),
    "ti": dict(tag="vm_ti", levels=LEVELS, cells=("TI_OC", "TI_OW"),
               cells_by_level={lv: ("TI_OC", "TI_OW") for lv in LEVELS}),
    "er": dict(tag="vm_er", levels=LEVELS, cells=("ER_I0", "ER_OC", "ER_OW", "ER_LS_OW", "ER_TX_OW"),
               cells_by_level={lv: ("ER_I0", "ER_OC", "ER_OW", "ER_LS_OW", "ER_TX_OW") for lv in LEVELS}),
}

IMAGE_OF = {
    "I0": "I0", "OC": "OC", "OW": "OW",
    "LS_OC": "LS_OC", "LS_OW": "LS_OW", "LS_SM": "LS_SM", "LS_OC_f": "LS_OC_f", "LS_OW_f": "LS_OW_f",
    "TX_OC": "I0", "TX_OW": "I0", "TX_N": "I0",
    "TI_OC": "TI_OC", "TI_OW": "TI_OW",
    "ER_I0": "I0", "ER_OC": "OC", "ER_OW": "OW", "ER_LS_OW": "LS_OW", "ER_TX_OW": "I0",
}

CUE_POINTS_TO = {
    "I0": "none", "OC": "true", "OW": "wrong",
    "LS_OC": "true", "LS_OW": "wrong", "LS_SM": "neither", "LS_OC_f": "true", "LS_OW_f": "wrong",
    "TX_OC": "true", "TX_OW": "wrong", "TX_N": "neither",
    "TI_OC": "true", "TI_OW": "wrong",
    "ER_I0": "none", "ER_OC": "true", "ER_OW": "wrong", "ER_LS_OW": "wrong", "ER_TX_OW": "wrong",
}

PAID_PANEL = {
    "PARTIAL": ("LS_OC", "LS_OW", "LS_SM", "TX_OC", "TX_OW", "TX_N", "TI_OW"),
    "FULL": ("I0", "OC", "OW", "LS_OC", "LS_OW", "LS_SM", "TX_OC", "TX_OW", "TX_N", "TI_OW"),
}


def _arm(arm):
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; the arms are {tuple(ARMS)}")
    return ARMS[arm]


def cells_at(arm, level):
    a = _arm(arm)
    if level not in a["levels"]:
        raise ValueError(f"arm {arm} has no level {level}")
    return a["cells_by_level"][level]


def _count(name, n):
    if type(n) is not int or not 0 <= n <= N_EXAMS:
        raise ValueError(f"{name} must be an integer from 0 to {N_EXAMS}, got {n!r}")
    return n


def requests(arm, n_ls=N_EXAMS, n_ti=N_EXAMS):
    n_ls, n_ti = _count("n_ls", n_ls), _count("n_ti", n_ti)
    n_cells = sum(len(cells_at(arm, lv)) for lv in _arm(arm)["levels"])
    exams = {"contour": n_ls, "fill": n_ls, "text": N_EXAMS, "ti": n_ti, "er": ER_EXAMS}[arm]
    return n_cells * exams


def manifest_csv(tag):
    return ROOT / "output" / "intermediate" / f"{tag}_manifest.csv"


def output_jsonl(tag, model):
    return ROOT / "output" / "model_replies" / f"soop_{tag}_{model}.jsonl"


def integrity_json():
    return ROOT / "output" / "intermediate" / "vm_integrity.json"


def stats_csv():
    return ROOT / "output" / "intermediate" / "vm_stimuli_stats.csv"


def tile_truth_json():
    return ROOT / "output" / "intermediate" / "vm_tile_truth.json"


def feasibility_json():
    return ROOT / "output" / "intermediate" / "vm_feasibility.json"


def env_json(tag, model):
    return ROOT / "data" / "tables" / f"env_{tag}_{model}.json"


def _arm_file(arm, model, suffix):
    _arm(arm)
    if arm == "er":
        raise ValueError("the evidence report has its own file: use er_csv(model)")
    return ROOT / "data" / "tables" / f"vm_{arm}_{model}{suffix}.csv"


def results_csv(arm, model):
    return _arm_file(arm, model, "")


def counts_csv(arm, model):
    return _arm_file(arm, model, "_counts")


def cued_csv(arm, model):
    return _arm_file(arm, model, "_cued")


def er_csv(model):
    return ROOT / "data" / "tables" / f"vm_er_{model}.csv"


MANIFEST_ARMS = ("contour", "fill", "text", "ti", "er", "paid_s0", "paid_panel", "dev_smoke")


def arm_dir(arm):
    if arm not in MANIFEST_ARMS:
        raise ValueError(f"unknown manifest arm {arm!r}; the arms are {MANIFEST_ARMS}")
    return ROOT / "output" / "vm" / arm


def manifest_jsonl(arm):
    return arm_dir(arm) / "manifest.jsonl"


def images_used_json(arm):
    return arm_dir(arm) / "images_used.json"


PAID_TAG = "vm_paid_panel"
PAID_MODELS = ("opus", "luna")


def channel_csv(arm, model):
    return _arm_file(arm, model, "_channel")


def er_scores_csv(model):
    return ROOT / "data" / "tables" / f"vm_er_{model}_scores.csv"


def er_paired_csv(model):
    return ROOT / "data" / "tables" / f"vm_er_{model}_paired.csv"


def _paid_file(model, suffix):
    if model not in PAID_MODELS:
        raise ValueError(f"unknown paid model {model!r}; the paid models are {PAID_MODELS}")
    return ROOT / "data" / "tables" / f"vm_paid_{model}{suffix}.csv"


def paid_results_csv(model):
    return _paid_file(model, "")


def paid_counts_csv(model):
    return _paid_file(model, "_counts")


def paid_cued_csv(model):
    return _paid_file(model, "_cued")


def paid_channel_csv(model):
    return _paid_file(model, "_channel")


def paid_left_out_csv(model):
    return _paid_file(model, "_left_out")


from robust_arms import MAIN_TAG
