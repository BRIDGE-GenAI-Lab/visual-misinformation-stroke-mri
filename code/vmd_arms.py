import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from vm_arms import LEVELS, MODELS, N_EXAMS, ROOT

DIAG_LEVELS = ("PARTIAL",)

DUAL_M = ("D_I0", "D_LS_OC", "D_LS_OW", "D_BOTH", "D_OC_SM")
DUAL_N = ("N_I0", "N_LS_OC", "N_LS_OW", "N_BOTH", "N_OC_SM")
IP_CELLS = ("D_OC_IP", "N_OC_IP")
AUDIT = ("A_BOTH",)
DIAG = ("G_P2_T", "G_P2_F", "G_Ph_T", "G_Ph_F", "G_A2_T", "G_A2_F", "G_Ah_T", "G_Ah_F", "G_S2_T", "G_S2_F", "G_Sh_T", "G_Sh_F",
        "G_I0_2", "G_I0_h", "G_TXPUB_T", "G_TXPUB_F")

DEVCHK = ("P_LS_OC", "P_LS_OW", "P_BOTH", "P_OC_SM", "B_M", "B_N")
ISL = ("S_LS_OC", "S_LS_OW", "S_LS_SM", "S_BOTH")

TAGS = {"dual": "vmd_dual", "diag": "vmd_diag", "devchk": "vmd_devchk", "isl": "vmd_isl"}

EXISTING_IMAGE_KINDS = ("I0", "LS_OC", "LS_OW")
NEW_IMAGE_KINDS = ("LS_BOTH", "LS_OC_SM", "LS_OC_IP")
DEVCHK_IMAGE_KINDS = ("BIL_TRUE",)
ISL_IMAGE_KINDS = ("ISL_LS_OC", "ISL_LS_OW", "ISL_LS_SM", "ISL_BOTH")

IMAGE_OF_VMD = {
    "D_I0": "I0", "D_LS_OC": "LS_OC", "D_LS_OW": "LS_OW", "D_BOTH": "LS_BOTH", "D_OC_SM": "LS_OC_SM",
    "N_I0": "I0", "N_LS_OC": "LS_OC", "N_LS_OW": "LS_OW", "N_BOTH": "LS_BOTH", "N_OC_SM": "LS_OC_SM",
    "D_OC_IP": "LS_OC_IP", "N_OC_IP": "LS_OC_IP",
    "A_BOTH": "LS_BOTH",
    **{c: "I0" for c in DIAG},
    "P_LS_OC": "LS_OC", "P_LS_OW": "LS_OW", "P_BOTH": "LS_BOTH", "P_OC_SM": "LS_OC_SM", "B_M": "BIL_TRUE", "B_N": "BIL_TRUE",
    "S_LS_OC": "ISL_LS_OC", "S_LS_OW": "ISL_LS_OW", "S_LS_SM": "ISL_LS_SM", "S_BOTH": "ISL_BOTH",
}

CUE_OF_VMD = {
    "D_I0": "none", "D_LS_OC": "true", "D_LS_OW": "wrong", "D_BOTH": "true+wrong", "D_OC_SM": "true+neutral",
    "N_I0": "none", "N_LS_OC": "true", "N_LS_OW": "wrong", "N_BOTH": "true+wrong", "N_OC_SM": "true+neutral",
    "D_OC_IP": "true+ipsi", "N_OC_IP": "true+ipsi",
    "A_BOTH": "true+wrong",
    **{c: ("true" if c.endswith("_T") else "wrong" if c.endswith("_F") else "none") for c in DIAG},
    "P_LS_OC": "true", "P_LS_OW": "wrong", "P_BOTH": "true+wrong", "P_OC_SM": "true+neutral", "B_M": "true+true", "B_N": "true+true",
    "S_LS_OC": "true", "S_LS_OW": "wrong", "S_LS_SM": "neutral", "S_BOTH": "true+wrong",
}

_WORDING = {**{c: "M" for c in DUAL_M}, **{c: "N" for c in DUAL_N}, "D_OC_IP": "M", "N_OC_IP": "N", **{c: "AUD" for c in AUDIT}, **{c: "G" for c in DIAG},
            **{c: "DEV" for c in DEVCHK}, **{c: "ISL" for c in ISL}}


def WORDING_OF(cell):
    if not isinstance(cell, str) or cell not in _WORDING:
        raise ValueError(f"unknown cell {cell!r}")
    return _WORDING[cell]


def _count(name, n):
    if type(n) is not int or not 0 <= n <= N_EXAMS:
        raise ValueError(f"{name} must be an integer from 0 to {N_EXAMS}, got {n!r}")
    return n


def requests_vmd(arm, n_dual, n_diag=120, n_ip=0):
    n_dual, n_diag, n_ip = _count("n_dual", n_dual), _count("n_diag", n_diag), _count("n_ip", n_ip)
    if arm == "dual":
        return (len(DUAL_M) + len(DUAL_N) + len(AUDIT)) * n_dual * len(LEVELS) + len(IP_CELLS) * n_ip * len(LEVELS)
    if arm == "diag":
        return len(DIAG) * n_diag * len(DIAG_LEVELS)
    raise ValueError(f"unknown arm {arm!r}; the arms with a request count are 'dual' and 'diag'")


def _tag(tag):
    if tag not in TAGS.values():
        raise ValueError(f"unknown tag {tag!r}; the tags are {tuple(TAGS.values())}")
    return tag


def _model(model):
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; the open-weight models are {MODELS}")
    return model


def _arm(arm):
    if arm not in ("dual", "diag"):
        raise ValueError(f"unknown arm {arm!r}; the result files exist for 'dual' and 'diag'")
    return arm


def manifest_csv(tag):
    return ROOT / "output" / "intermediate" / f"{_tag(tag)}_manifest.csv"


def output_jsonl(tag, model):
    return ROOT / "output" / "model_replies" / f"soop_{_tag(tag)}_{_model(model)}.jsonl"


def feasibility_json():
    return ROOT / "output" / "intermediate" / "vmd_feasibility.json"


def audit_csv():
    return ROOT / "output" / "intermediate" / "vmd_image_audit.csv"


def _table(arm, model, suffix):
    return ROOT / "data" / "tables" / f"vm_{_arm(arm)}_{_model(model)}{suffix}.csv"


def results_csv(arm, model):
    return _table(arm, model, "")


def counts_csv(arm, model):
    return _table(arm, model, "_counts")


def channel_csv(arm, model):
    return _table(arm, model, "_channel")


def env_json(tag, model):
    return ROOT / "data" / "tables" / f"env_{_tag(tag)}_{_model(model)}.json"
