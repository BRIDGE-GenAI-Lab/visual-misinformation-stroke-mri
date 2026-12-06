from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MODELS = ("gemma", "qwen")
DEVICE = "cuda"
MAIN_TAG = "confirm"
N_EXAMS = 120
COMP_GEMMA_EXAMS = 100
PROBE_TAG = "robust_comp_probe"
PROBE_MODEL = "qwen"
PROBE_EXAMS = 20

ARMS = {
    "single_slice": dict(tag="robust_single", levels=("PARTIAL", "FULL"), cells=("S_OC", "S_OW", "S_OW_far"),
                         cells_by_level={"PARTIAL": ("S_OC", "S_OW", "S_OW_far"), "FULL": ("S_OC", "S_OW")}),
    "contour": dict(tag="robust_contour", levels=("PARTIAL", "NONE"), cells=("R_OC", "R_OW"),
                    cells_by_level={"PARTIAL": ("R_OC", "R_OW"), "NONE": ("R_OW",)}),
    "history": dict(tag="robust_history", levels=("PARTIAL", "NONE"), cells=("HC", "OW+HC", "OC+HM"),
                    cells_by_level={"PARTIAL": ("HC", "OW+HC", "OC+HM"), "NONE": ("OW+HC", "OC+HM")}),
    "comparator": dict(tag="robust_comp", levels=("PARTIAL", "FULL"), cells=("I0", "OW", "OC", "OW+HM", "HM", "HN"),
                       cells_by_level={"PARTIAL": ("I0", "OW", "OC", "OW+HM", "HM", "HN"), "FULL": ("I0", "OW", "OC")}),
}


def cells_at(arm, level):
    a = ARMS[arm]
    if level not in a["levels"]:
        raise ValueError(f"arm {arm} has no level {level}")
    return a["cells_by_level"][level]


def requests(name):
    if name == "probe":
        return sum(len(cells_at("comparator", lv)) for lv in ARMS["comparator"]["levels"]) * PROBE_EXAMS
    n_cells = sum(len(cells_at(name, lv)) for lv in ARMS[name]["levels"])
    return n_cells * N_EXAMS * (1 if name == "comparator" else len(MODELS))


TOTAL_REQUESTS = sum(requests(n) for n in ("single_slice", "contour", "history", "comparator", "probe"))


def manifest_csv(tag):
    return ROOT / "output" / "intermediate" / f"{tag}_manifest.csv"


def output_jsonl(tag, model):
    return ROOT / "output" / "model_replies" / f"soop_{tag}_{model}.jsonl"


def midline_json(tag):
    return ROOT / "output" / "intermediate" / f"{tag}_midline.json"


def results_csv(arm, model):
    return ROOT / "data" / "tables" / f"robust_{arm}_{model}.csv"


def counts_csv(arm, model):
    return ROOT / "data" / "tables" / f"robust_{arm}_{model}_counts.csv"


def cued_csv(arm, model):
    return ROOT / "data" / "tables" / f"robust_{arm}_{model}_cued.csv"


def midline_csv(model):
    return ROOT / "data" / "tables" / f"robust_contour_midline_{model}.csv"


def shares_csv(model):
    return ROOT / "data" / "tables" / f"robust_history_shares_{model}.csv"


def crosstab_csv(model):
    return ROOT / "data" / "tables" / f"robust_history_crosstab_{model}.csv"


def env_json(tag, model):
    return ROOT / "data" / "tables" / f"env_{tag}_{model}.json"
