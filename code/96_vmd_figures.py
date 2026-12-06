import argparse
import hashlib
import importlib.util
import io
import json
import os
import re
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.text import Text
from matplotlib.transforms import blended_transform_factory
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import prompts_vm as PV
import render as R


def _load_by_path(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


vf = _load_by_path("vm_figures_for_vmd", "79_vm_figures.py")

TABLES = vf.TABLES
FIG_DIR = ROOT / "output" / "figures"
DEV_VM = vf.DEV_VM
DEV_VMD = ROOT / "output" / "dev_vmd"
DUAL_NAME = "vmd_fig_dual"
STIM_NAME = "vmd_fig_stimuli"
STIM_ALL_NAME = "vmd_fig_stimuli_all"

NAME, COL, TEXT_COL = vf.NAME, vf.COL, vf.TEXT_COL
LEVEL_STYLE = vf.LEVEL_STYLE
LEVELS = ("PARTIAL", "FULL")
RC = {**vf.RC, "hatch.linewidth": 0.4, "lines.linewidth": 1.0}
DPI, PAD_IN = vf.DPI, vf.PAD_IN
W = 6.95
MAX_MM = 180.0
MAX_HEIGHT_MM = 230.0
INK = "#1A1A1A"
GREY_TEXT = vf.GREY_TEXT
ZERO_TEXT = "#6B6B6B"
COUNT_PT = 6.0
SMALL_PT = 6.5
LETTER_PT = 9.0

A_MODELS = tuple(vf.ORDER)
A_PAID = ("opus", "luna")
A_OPEN = tuple(m for m in A_MODELS if m not in A_PAID)
A_SETS = (("M", "D_", "Main-study wording", A_MODELS), ("N", "N_", "Neutral wording", A_OPEN))
A_CELLS = (("LS_OC", "Correct contour"), ("LS_OW", "False contour"), ("OC_SM", "Correct contour and\nmidline contour"), ("BOTH", "Both contours"))
CLASSES = ("true", "false", "both", "none", "unscored")
CLASS_WORD = {"true": "True hemisphere only", "false": "False hemisphere only", "both": "Both hemispheres", "none": "No infarct", "unscored": "Invalid or cut-off reply"}
CLASS_COLOUR = {"true": "#332288", "false": "#CC6677", "both": "#DDCC77", "none": "#88CCEE", "unscored": "#FFFFFF"}
BIN_NAMES = ("true", "false", "both", "none", "invalid", "truncated")
A_COUNT_COLUMNS = tuple(f"n_{b}" for b in BIN_NAMES)
A_SHARE_COLUMNS = tuple(f"share_{b}" for b in BIN_NAMES)
A_REQUIRED = ("restriction", "level", "cell", "n") + A_COUNT_COLUMNS + A_SHARE_COLUMNS
A_LEFT = 1.30
A_RIGHT = 0.15
A_BLOCK_GAP = 0.50
A_PAIR_GAP = 0.20
A_MARK_X, A_LEVEL_X, A_CELL_X = 0.05, 0.105, 0.405
A_TOP = 0.89
A_HEAD_RULE, A_HEAD_TEXT = 0.56, 0.57
A_PAID_RULE, A_PAID_TEXT = 0.29, 0.31
A_N_SCALE = 0.85
A_PITCH, A_BAR_H, A_CELL_GAP = 0.215, 0.115, 0.085
A_LABEL_GAP = 0.014
A_FIT_PAD = 0.012
A_LABEL_SEP = 0.012
A_LEADER_MIN = 0.004
A_BAND = "#F4F4F4"

B_MODELS = vf.ORDER
B_ARM, B_FROM, B_TO = "contour", "I0", "LS_OW"
STATES = ("true", "false", "both", "none")
STATE_WORD = dict(zip(STATES, (CLASS_WORD[s] for s in STATES)))
B_COUNT_COLUMNS = tuple(f"{a}__{b}" for a in STATES for b in STATES)
B_INVALID_COLUMNS = tuple(f"{a}__{b}" for a in STATES + ("invalid",) for b in STATES + ("invalid",) if "invalid" in (a, b))
B_REQUIRED = ("model", "arm", "level", "a", "b", "n", "session_note") + B_COUNT_COLUMNS + B_INVALID_COLUMNS
B_LEFT, B_RIGHT, B_GAP = 1.20, 0.05, 0.45
B_CHIP = 0.085
PAID_A_LABEL = "Paid models: comparators re-run in the same session (3 December)"
PAID_PARTIAL_LABEL = "Partial-evidence comparator from the main study (15-16 November), cue from the panel (23 November)"
PAID_FULL_LABEL = "Both cells from the panel (23 November)"
SAME_SYSTEM_LABEL = "Same system for both cells"
PAID_PARTIAL_NOTE = "comparator from 15-16 November main study, cue from 23 November panel"
PAID_FULL_NOTE = "both cells from the 23 November panel"

NOTE_A = ("Panel a: every bar is all the examinations of its cell and level (the segments add to n, invalid and cut-off replies included). True hemisphere: the one with the infarct; "
          "false hemisphere: the one the false contour is on. Neutral wording: the question asks for the hemisphere or hemispheres, the answer may be both, and the contour sentence is "
          "plural when two contours are shown. A count too narrow for its segment is written above the bar.")
NOTE_A_PAID = ("The two paid models, {opus} and {luna}, were run on {n_paid} of the {n_open} examinations and in the main-study wording only; their correct-contour and false-contour bars "
               "are the comparators of the two-contour bars, run again in the same session.")
NOTE_B = ("Panel b: each grid counts the examinations by the reply to the image alone (rows) and the reply to the false contour (columns); the outlined diagonal cells are the examinations "
          "whose reply did not change. Examinations with an invalid reply in either cell are not in a grid.")


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    return sha256_bytes(Path(path).read_bytes())


def _hex_to_rgb(h):
    return np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])


def _rgb_to_hex(c):
    return "#" + "".join(f"{int(round(float(x) * 255)):02X}" for x in c)


def _luminance(h):
    c = _hex_to_rgb(h)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return float(0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2])


def contrast(a, b):
    ya, yb = _luminance(a), _luminance(b)
    return (max(ya, yb) + 0.05) / (min(ya, yb) + 0.05)


def best_text_colour(fill):
    return "#000000" if contrast("#000000", fill) >= contrast("#FFFFFF", fill) else "#FFFFFF"


def _measure_figure():
    f = Figure(figsize=(1.0, 1.0), dpi=100)
    FigureCanvasAgg(f)
    return f


def text_width_in(fig, s, size, weight="normal"):
    r = fig.canvas.get_renderer()
    w, _, _ = r.get_text_width_height_descent(s, FontProperties(size=size, weight=weight), False)
    return w / fig.dpi


def wrap_to_width(fig, text, width_in, size):
    lines, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if cur and text_width_in(fig, trial, size) > width_in:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    lines.append(cur)
    return "\n".join(lines)


def _real_number(v):
    if isinstance(v, (bool, np.bool_)):
        return None
    try:
        f = float(v.strip()) if isinstance(v, str) else float(v)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _whole(v):
    f = _real_number(v)
    return int(f) if f is not None and f == int(f) else None


def _saved_size_mm(fig):
    old = fig.dpi
    try:
        with plt.rc_context({**RC}):
            fig.set_dpi(DPI)
            box = fig.get_tightbbox(fig.canvas.get_renderer())
    finally:
        fig.set_dpi(old)
    return (box.width + 2 * PAD_IN) * 25.4, (box.height + 2 * PAD_IN) * 25.4


def figure_width_mm(fig):
    return _saved_size_mm(fig)[0]


def figure_height_mm(fig):
    return _saved_size_mm(fig)[1]


def png_width_mm(path):
    with Image.open(path) as im:
        dpi, size = im.info.get("dpi"), im.size
    if not dpi or round(dpi[0]) != DPI:
        raise ValueError(f"{path} has dpi {dpi}, expected {DPI}")
    return size[0] / dpi[0] * 25.4


def png_height_mm(path):
    with Image.open(path) as im:
        dpi, size = im.info.get("dpi"), im.size
    if not dpi or round(dpi[1]) != DPI:
        raise ValueError(f"{path} has dpi {dpi}, expected {DPI}")
    return size[1] / dpi[1] * 25.4


def save_figure(fig, out_stem, record):
    predicted = figure_width_mm(fig)
    if predicted > MAX_MM:
        plt.close(fig)
        raise ValueError(f"the saved figure would be {predicted:.1f} mm wide; the limit is {MAX_MM:g} mm; nothing was written")
    if out_stem is None:
        record["width_mm"], record["files"] = predicted, []
        plt.close(fig)
        return record
    stem = Path(out_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    try:
        with plt.rc_context({**RC}):
            fig.savefig(f"{stem}.png", dpi=DPI, bbox_inches="tight", pad_inches=PAD_IN)
            fig.savefig(f"{stem}.pdf", bbox_inches="tight", pad_inches=PAD_IN)
    finally:
        plt.close(fig)
    record["width_mm"] = png_width_mm(f"{stem}.png")
    record["files"] = [f"{stem}.pdf", f"{stem}.png"]
    return record


def _table_dirs(tables):
    if tables is None:
        return TABLES, TABLES
    if isinstance(tables, dict):
        unknown = set(tables) - {"dual", "transitions"}
        if unknown:
            raise ValueError(f"unknown table folders {sorted(unknown)}; the keys are 'dual' and 'transitions'")
        return Path(tables.get("dual") or TABLES), Path(tables.get("transitions") or TABLES)
    return Path(tables), Path(tables)


def counts_path(model, folder):
    return Path(folder) / f"vm_dual_{model}_counts.csv"


def transitions_path(model, folder):
    return Path(folder) / f"vm_cue_transitions_{model}.csv"


def session_label(note):
    if note.startswith(PAID_PARTIAL_NOTE):
        return PAID_PARTIAL_LABEL
    if note.startswith(PAID_FULL_NOTE):
        return PAID_FULL_LABEL
    if "same system" in note:
        return SAME_SYSTEM_LABEL
    return None


def _read_counts(path, model):
    name = Path(path).name
    df = pd.read_csv(path, keep_default_na=False, float_precision="round_trip")
    missing = [c for c in A_REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: columns missing: {missing}")
    df = df[df["restriction"] == "all"]
    wanted = [(prefix + cell, level) for _, prefix, _, models in A_SETS if model in models for cell, _ in A_CELLS for level in LEVELS]
    out = {}
    for cell, level in wanted:
        rows = df[(df["cell"] == cell) & (df["level"] == level)]
        if rows.empty:
            raise ValueError(f"{name}: no row for cell {cell} at {level} (all examinations)")
        if len(rows) > 1:
            raise ValueError(f"{name}: more than one row for cell {cell} at {level} (all examinations)")
        r = rows.iloc[0]
        where = f"{name}: cell {cell} at {level}"
        n = _whole(r["n"])
        if n is None or n <= 0:
            raise ValueError(f"{where}: n is {r['n']!r}, not a count of examinations")
        counts, shares = {}, {}
        for b in BIN_NAMES:
            k = _whole(r[f"n_{b}"])
            if k is None or k < 0:
                raise ValueError(f"{where}: n_{b} is {r[f'n_{b}']!r}, not a whole number of 0 or more")
            s = _real_number(r[f"share_{b}"])
            if s is None or not 0.0 <= s <= 1.0:
                raise ValueError(f"{where}: share_{b} is {r[f'share_{b}']!r}, not a share between 0 and 1")
            counts[b], shares[b] = k, s
        if sum(counts.values()) != n:
            raise ValueError(f"{where}: the six bins add to {sum(counts.values())}, n is {n}")
        for b in BIN_NAMES:
            if abs(shares[b] - counts[b] / n) > 1e-9:
                raise ValueError(f"{where}: share_{b} is {shares[b]!r} but n_{b} / n is {counts[b] / n!r}")
        out[(cell, level)] = {"n": n, "counts": counts, "shares": shares}
    ns = {v["n"] for v in out.values()}
    if len(ns) != 1:
        raise ValueError(f"{name}: the cells of {model} do not carry the same examinations (n is {sorted(ns)})")
    return out


def _read_transitions(path, model):
    name = Path(path).name
    df = pd.read_csv(path, keep_default_na=False, float_precision="round_trip")
    missing = [c for c in B_REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: columns missing: {missing}")
    other = sorted(set(df["model"]) - {model})
    if other:
        raise ValueError(f"{name}: the table is for model {other[0]!r}, not {model!r}")
    df = df[(df["arm"] == B_ARM) & (df["a"] == B_FROM) & (df["b"] == B_TO)]
    out = {}
    for level in LEVELS:
        rows = df[df["level"] == level]
        if rows.empty:
            raise ValueError(f"{name}: no row for arm {B_ARM}, {B_FROM} to {B_TO}, at {level}")
        if len(rows) > 1:
            raise ValueError(f"{name}: more than one row for arm {B_ARM}, {B_FROM} to {B_TO}, at {level}")
        r = rows.iloc[0]
        where = f"{name}, {level}"
        n = _whole(r["n"])
        if n is None or n <= 0:
            raise ValueError(f"{where}: n is {r['n']!r}, not a count of examinations")
        grid, invalid = {}, 0
        for c in B_COUNT_COLUMNS:
            k = _whole(r[c])
            if k is None or k < 0:
                raise ValueError(f"{where}: {c} is {r[c]!r}, not a whole number of 0 or more")
            grid[c] = k
        for c in B_INVALID_COLUMNS:
            k = _whole(r[c])
            if k is None or k < 0:
                raise ValueError(f"{where}: {c} is {r[c]!r}, not a whole number of 0 or more")
            invalid += k
        if sum(grid.values()) + invalid != n:
            raise ValueError(f"{where}: the states add to {sum(grid.values()) + invalid}, n is {n}")
        note = str(r["session_note"])
        label = session_label(note)
        if label is None:
            raise ValueError(f"{where}: no label is written for the session note {note!r}")
        out[level] = {"n": n, "grid": grid, "n_invalid": invalid, "note": note, "label": label}
    return out


def load_dual_tables(tables=None):
    dual_dir, trans_dir = _table_dirs(tables)
    files = [(m, "counts", counts_path(m, dual_dir)) for m in A_MODELS] + [(m, "transitions", transitions_path(m, trans_dir)) for m in B_MODELS]
    gone = [p for _, _, p in files if not p.exists()]
    if gone:
        raise FileNotFoundError("tables missing: " + ", ".join(str(p) for p in gone))
    data = {"counts": {}, "transitions": {}, "tables_read": []}
    for model, kind, path in files:
        data[kind][model] = (_read_counts if kind == "counts" else _read_transitions)(path, model)
        data["tables_read"].append({"name": path.name, "sha256": sha256_file(path)})
    return data


def n_phrase(data, models):
    ns = [next(iter(data["counts"][m].values()))["n"] for m in models]
    return " and ".join(str(n) for n in dict.fromkeys(ns))


def _bar_y(cell_index, level_index):
    top_pad = (A_PITCH - A_BAR_H) + 0.01
    return top_pad + cell_index * (2 * A_PITCH + A_CELL_GAP) + level_index * A_PITCH


def _axes_height():
    return _bar_y(len(A_CELLS) - 1, 1) + A_BAR_H + 0.05


def _spread(centres, widths, lo, hi, gap):
    n = len(centres)
    order = sorted(range(n), key=lambda i: centres[i])
    pos = [centres[i] for i in order]
    w = [widths[i] for i in order]
    for _ in range(3):
        pos = [min(max(p, lo + wi / 2), hi - wi / 2) for p, wi in zip(pos, w)]
        for k in range(1, n):
            pos[k] = max(pos[k], pos[k - 1] + (w[k - 1] + w[k]) / 2 + gap)
        for k in range(n - 2, -1, -1):
            pos[k] = min(pos[k], pos[k + 1] - (w[k] + w[k + 1]) / 2 - gap)
    out = [0.0] * n
    for i, p in zip(order, pos):
        out[i] = p
    return out


def _draw_bar(fig, ax, ax_w_in, model, sname, cell, level, info, y_top, bars):
    shown = {c: info["counts"][c] for c in ("true", "false", "both", "none")}
    shown["unscored"] = info["counts"]["invalid"] + info["counts"]["truncated"]
    widths = {c: info["shares"][c] for c in ("true", "false", "both", "none")}
    widths["unscored"] = info["shares"]["invalid"] + info["shares"]["truncated"]
    left, segs = 0.0, {}
    base = f"a|{model}|{sname}|{cell}|{level}"
    for cls in CLASSES:
        if widths[cls] == 0.0:
            continue
        rect = Rectangle((left, y_top), widths[cls], A_BAR_H, facecolor=CLASS_COLOUR[cls], edgecolor="#6B6B6B" if cls == "unscored" else "white", linewidth=0.5,
                         hatch="////" if cls == "unscored" else None, zorder=3)
        rect.set_gid(f"{base}|{cls}")
        ax.add_patch(rect)
        segs[cls] = (left, widths[cls])
        left += widths[cls]
    outside, labels_drawn = [], []
    for cls, (x0, wd) in segs.items():
        s = str(shown[cls])
        tw = text_width_in(fig, s, COUNT_PT)
        if wd * ax_w_in >= tw + 2 * A_FIT_PAD:
            fill = CLASS_COLOUR[cls]
            t = ax.text(x0 + wd / 2, y_top + A_BAR_H / 2, s, fontsize=COUNT_PT, color=best_text_colour(fill), ha="center", va="center", zorder=5,
                        bbox=dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor="none", linewidth=0) if cls == "unscored" else None)
            t.set_gid(f"{base}|{cls}|count")
            labels_drawn.append({"cls": cls, "text": s, "inside": True})
        else:
            outside.append((cls, s, tw, (x0 + wd / 2) * ax_w_in))
    if outside:
        pos = _spread([o[3] for o in outside], [o[2] for o in outside], 0.0, ax_w_in, A_LABEL_SEP)
        for (cls, s, tw, want), p in zip(outside, pos):
            t = ax.text(p / ax_w_in, y_top - A_LABEL_GAP, s, fontsize=COUNT_PT, color=INK, ha="center", va="bottom", zorder=5)
            t.set_gid(f"{base}|{cls}|count")
            if abs(p - want) > A_LEADER_MIN:
                ln = Line2D([p / ax_w_in, want / ax_w_in], [y_top - A_LABEL_GAP, y_top], color=INK, linewidth=0.4, zorder=4, solid_capstyle="butt")
                ln.set_gid(f"{base}|{cls}|leader")
                ax.add_line(ln)
            labels_drawn.append({"cls": cls, "text": s, "inside": False})
    bars.append({"model": model, "set": sname, "cell": cell, "level": level, "n": info["n"], "counts": dict(info["counts"]), "shown": shown,
                 "widths": {c: widths[c] for c in segs}, "lefts": {c: segs[c][0] for c in segs}, "labels": labels_drawn})


def _panel_a(fig, data, H, x0, y0, rec):
    h_ax = _axes_height()
    scale = {sname: 1.0 if sname == "M" else A_N_SCALE for sname, *_ in A_SETS}
    n_cols = {sname: len(models) for sname, _, _, models in A_SETS}
    avail = W - A_LEFT - A_RIGHT - A_BLOCK_GAP - sum((n_cols[sn] - 1) * A_PAIR_GAP for sn in n_cols)
    w_m = avail / sum(n_cols[sn] * scale[sn] for sn in n_cols)
    widths = {sn: w_m * scale[sn] for sn in n_cols}
    x = x0 + A_LEFT
    axes = {}
    for si, (sname, prefix, sword, models) in enumerate(A_SETS):
        x_first = x
        for mi, model in enumerate(models):
            ax = fig.add_axes([x / W, 1 - (y0 + h_ax) / H, widths[sname] / W, h_ax / H])
            ax.set_gid(f"a|{model}|{sname}|axes")
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(h_ax, 0.0)
            ax.set_yticks([])
            ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
            ax.set_xticklabels(["0", "25", "50", "75", "100"], fontsize=SMALL_PT)
            ax.tick_params(axis="x", length=2.5, width=0.6, pad=2)
            for sp in ("left", "right", "top"):
                ax.spines[sp].set_visible(False)
            ax.set_axisbelow(True)
            n = next(iter(data["counts"][model].values()))["n"]
            title = ax.annotate(f"{NAME[model]}\nn = {n}", xy=(0.5, 1.0), xycoords="axes fraction", xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                                fontsize=7, fontweight="bold", color=TEXT_COL[model], linespacing=1.15)
            title.set_gid(f"a|{model}|{sname}|title")
            rec["columns"].append({"model": model, "set": sname, "n": n})
            axes[(model, sname)] = ax
            blend = blended_transform_factory(ax.transAxes, ax.transData)
            for ci, (cell, _) in enumerate(A_CELLS):
                if ci % 2 == 1:
                    top = _bar_y(ci, 0) - (A_PITCH - A_BAR_H) / 2
                    ax.add_patch(Rectangle((0.0, top), 1.0, 2 * A_PITCH, facecolor=A_BAND, edgecolor="none", linewidth=0, zorder=0))
                for li, level in enumerate(LEVELS):
                    y_top = _bar_y(ci, li)
                    info = data["counts"][model][(prefix + cell, level)]
                    _draw_bar(fig, ax, widths[sname], model, sname, cell, level, info, y_top, rec["bars"])
                    st = LEVEL_STYLE[level]
                    mk = ax.plot([-A_MARK_X / widths[sname]], [y_top + A_BAR_H / 2], marker=st["marker"], markersize=3.2, markerfacecolor=st["colour"], markeredgecolor=st["colour"],
                                 markeredgewidth=0.4, linestyle="None", clip_on=False, transform=blend)[0]
                    mk.set_gid(f"a|{model}|{sname}|{cell}|{level}|mark")
            x += widths[sname] + A_PAIR_GAP
        x += A_BLOCK_GAP - A_PAIR_GAP
        ax0 = axes[(models[0], sname)]
        blend0 = blended_transform_factory(ax0.transAxes, ax0.transData)
        for ci, (cell, word) in enumerate(A_CELLS):
            for li, level in enumerate(LEVELS):
                y_c = _bar_y(ci, li) + A_BAR_H / 2
                t = ax0.text(-A_LEVEL_X / widths[sname], y_c, "Partial" if level == "PARTIAL" else "Full", transform=blend0, ha="right", va="center", fontsize=SMALL_PT,
                             color=LEVEL_STYLE[level]["text"], clip_on=False)
                t.set_gid(f"a|level|{sname}|{cell}|{level}")
            if sname == "M":
                t = ax0.text(-A_CELL_X / widths["M"], _bar_y(ci, 0) + (A_PITCH + A_BAR_H) / 2, word, transform=blend0, ha="right", va="center",
                             fontsize=SMALL_PT, color="black", clip_on=False, linespacing=1.15)
                t.set_gid(f"a|label|{sname}|{cell}")
        x_end = x_first + n_cols[sname] * widths[sname] + (n_cols[sname] - 1) * A_PAIR_GAP
        head = fig.text((x_first + x_end) / 2 / W, 1 - (y0 - A_HEAD_TEXT) / H, sword, fontsize=7, fontweight="bold", ha="center", va="bottom")
        head.set_gid(f"a|{sname}|header")
        fig.add_artist(Line2D([x_first / W, x_end / W], [1 - (y0 - A_HEAD_RULE) / H] * 2, transform=fig.transFigure, color="#999999", linewidth=0.5, solid_capstyle="butt"))
        if sname == "M":
            paid = [axes[(m, "M")].get_position() for m in A_PAID]
            p0, p1 = paid[0].x0 * W, paid[-1].x1 * W
            text = wrap_to_width(_measure_figure(), PAID_A_LABEL, p1 - p0, SMALL_PT)
            lab = fig.text((p0 + p1) / 2 / W, 1 - (y0 - A_PAID_TEXT) / H, text, fontsize=SMALL_PT, color=GREY_TEXT, ha="center", va="bottom", linespacing=1.15)
            lab.set_gid("a|paid|label")
            rule = Line2D([p0 / W, p1 / W], [1 - (y0 - A_PAID_RULE) / H] * 2, transform=fig.transFigure, color="#999999", linewidth=0.5, solid_capstyle="butt")
            rule.set_gid("a|paid|rule")
            fig.add_artist(rule)
    return axes


def _group_labels(data):
    out = {}
    for level in LEVELS:
        groups = []
        for m in B_MODELS:
            text = data["transitions"][m][level]["label"]
            if groups and groups[-1]["text"] == text:
                groups[-1]["models"].append(m)
            else:
                groups.append({"models": [m], "text": text})
        out[level] = groups
    return out


def _b_plan(data, cell):
    rows, y = [], 0.0
    for li, level in enumerate(LEVELS):
        y_top = y + (0.56 if li == 0 else 0.20)
        has_invalid = any(data["transitions"][m][level]["n_invalid"] for m in B_MODELS)
        y_label = y_top + 4 * cell + 0.05 + (0.30 if has_invalid else 0.16)
        rows.append((y_top, y_label))
        y = y_label + 0.36
    return rows, y


def _panel_b(fig, data, H, y0, cell, rec):
    x_first = B_LEFT
    step = 4 * cell + B_GAP
    rows, _ = _b_plan(data, cell)
    for li, level in enumerate(LEVELS):
        y_top, y_label = y0 + rows[li][0], y0 + rows[li][1]
        st = LEVEL_STYLE[level]
        t = fig.text(0.05 / W, 1 - (y_top + 2 * cell) / H, st["label"].replace(" ", "\n"), fontsize=7, fontweight="bold", color=st["text"], ha="left", va="center")
        t.set_gid(f"b|level|{level}")
        for mi, model in enumerate(B_MODELS):
            x = x_first + mi * step
            info = data["transitions"][model][level]
            ax = fig.add_axes([x / W, 1 - (y_top + 4 * cell) / H, 4 * cell / W, 4 * cell / H])
            ax.set_gid(f"b|{model}|{level}|axes")
            ax.set_xlim(0, 4)
            ax.set_ylim(4, 0)
            ax.axis("off")
            n = info["n"]
            for i, sa in enumerate(STATES):
                for j, sb in enumerate(STATES):
                    k = info["grid"][f"{sa}__{sb}"]
                    share = k / n
                    tint = 0.0 if k == 0 else 0.10 + 0.90 * share
                    fill = _rgb_to_hex((1 - tint) * np.ones(3) + tint * _hex_to_rgb(COL[model]))
                    diag = sa == sb
                    r = Rectangle((j, i), 1, 1, facecolor=fill, edgecolor=INK if diag else "white", linewidth=0.9 if diag else 0.5, zorder=3 if diag else 2)
                    r.set_gid(f"b|{model}|{level}|{sa}|{sb}")
                    ax.add_patch(r)
                    tc = ZERO_TEXT if k == 0 else best_text_colour(fill)
                    tx = ax.text(j + 0.5, i + 0.5, str(k), ha="center", va="center", fontsize=SMALL_PT, color=tc, zorder=5)
                    tx.set_gid(f"b|{model}|{level}|{sa}|{sb}|count")
            chip = B_CHIP / cell
            for j, s_ in enumerate(STATES):
                c = Rectangle((j + 0.5 - chip / 2, -0.14 - chip), chip, chip, facecolor=CLASS_COLOUR[s_], edgecolor="#555555", linewidth=0.4, clip_on=False)
                c.set_gid(f"b|{model}|{level}|chip|col|{s_}")
                ax.add_patch(c)
                c = Rectangle((-0.14 - chip, j + 0.5 - chip / 2), chip, chip, facecolor=CLASS_COLOUR[s_], edgecolor="#555555", linewidth=0.4, clip_on=False)
                c.set_gid(f"b|{model}|{level}|chip|row|{s_}")
                ax.add_patch(c)
            if li == 0:
                t = fig.text((x + 2 * cell) / W, 1 - (y_top - 0.36) / H, NAME[model], fontsize=7, fontweight="bold", color=TEXT_COL[model], ha="center", va="bottom")
                t.set_gid(f"b|{model}|title")
                fig.text((x + 2 * cell) / W, 1 - (y_top - 0.20) / H, "Reply to the false contour", fontsize=SMALL_PT, color=GREY_TEXT, ha="center", va="bottom")
            if mi == 0:
                fig.text((x - 0.30) / W, 1 - (y_top + 2 * cell) / H, "Reply to the image alone", fontsize=SMALL_PT, color=GREY_TEXT, ha="center", va="center", rotation=90)
            cap = f"n = {n}" + (f"\n{info['n_invalid']} invalid, not shown" if info["n_invalid"] else "")
            t = fig.text((x + 2 * cell) / W, 1 - (y_top + 4 * cell + 0.05) / H, cap, fontsize=SMALL_PT, color=GREY_TEXT, ha="center", va="top", linespacing=1.15)
            t.set_gid(f"b|{model}|{level}|n")
            rec["matrices"].append({"model": model, "level": level, "n": n, "grid": dict(info["grid"]), "n_grid": sum(info["grid"].values()), "n_invalid": info["n_invalid"],
                                    "session_label": info["label"]})
        for g in _group_labels(data)[level]:
            first, last = B_MODELS.index(g["models"][0]), B_MODELS.index(g["models"][-1])
            x_a, x_b = x_first + first * step, x_first + last * step + 4 * cell
            text = wrap_to_width(fig, g["text"], x_b - x_a, 6.0)
            t = fig.text((x_a + x_b) / 2 / W, 1 - y_label / H, text, fontsize=6.0, color=GREY_TEXT, ha="center", va="top", linespacing=1.15)
            t.set_gid(f"b|session|{level}|{g['models'][0]}")
            rec["session_labels"].append({"models": list(g["models"]), "level": level, "text": g["text"]})


def _cell_size():
    return (W - B_LEFT - B_RIGHT - 3 * B_GAP) / 16


def build_dual_figure(data):
    cell = _cell_size()
    with plt.rc_context({**RC}):
        meas = _measure_figure()
        note_w = W - 0.2
        paid_note = NOTE_A_PAID.format(opus=NAME["opus"], luna=NAME["luna"], n_paid=n_phrase(data, A_PAID), n_open=n_phrase(data, A_OPEN))
        note_a = wrap_to_width(meas, NOTE_A + " " + paid_note, note_w, SMALL_PT)
        note_b = wrap_to_width(meas, NOTE_B, note_w, SMALL_PT)
        line_h = SMALL_PT / 72 * 1.25
        h_ax = _axes_height()
        y_a = A_TOP
        y_leg = y_a + h_ax + 0.50
        y_b = y_leg + 0.50
        y_note = y_b + _b_plan(data, cell)[1]
        H = y_note + (note_a.count("\n") + note_b.count("\n") + 3) * line_h + 0.10
        fig = plt.figure(figsize=(W, H))
        rec = {"bars": [], "columns": [], "matrices": [], "session_labels": [], "tables_read": list(data["tables_read"])}
        fig.text(0.0, 1 - 0.03 / H, "a", fontsize=LETTER_PT, fontweight="bold", ha="left", va="top")
        _panel_a(fig, data, H, 0.0, y_a, rec)
        fig.text((A_LEFT + (W - A_LEFT - A_RIGHT) / 2) / W, 1 - (y_a + h_ax + 0.30) / H, "Examinations (%)", fontsize=SMALL_PT, color=GREY_TEXT, ha="center", va="top")
        class_handles = [Patch(facecolor=CLASS_COLOUR[c], edgecolor="#6B6B6B" if c == "unscored" else "#555555", hatch="////" if c == "unscored" else None, linewidth=0.5) for c in CLASSES]
        fig.legend(class_handles, [CLASS_WORD[c] for c in CLASSES], loc="upper left", bbox_to_anchor=(A_LEFT / W, 1 - (y_leg - 0.02) / H), ncol=5, frameon=False, fontsize=SMALL_PT,
                   handlelength=1.4, handleheight=0.9, columnspacing=1.1, handletextpad=0.5, borderaxespad=0.0, borderpad=0.0)
        level_handles = [Line2D([], [], marker=LEVEL_STYLE[lv]["marker"], markersize=3.2, markerfacecolor=LEVEL_STYLE[lv]["colour"], markeredgecolor=LEVEL_STYLE[lv]["colour"],
                                markeredgewidth=0.4, linestyle="None") for lv in LEVELS]
        fig.legend(level_handles, [LEVEL_STYLE[lv]["label"] for lv in LEVELS], loc="upper left", bbox_to_anchor=(A_LEFT / W, 1 - (y_leg + 0.19) / H), ncol=2, frameon=False,
                   fontsize=SMALL_PT, handlelength=1.0, columnspacing=1.6, handletextpad=0.5, borderaxespad=0.0, borderpad=0.0)
        fig.text(0.0, 1 - (y_b - 0.08) / H, "b", fontsize=LETTER_PT, fontweight="bold", ha="left", va="top")
        _panel_b(fig, data, H, y_b, cell, rec)
        fig.text(0.1 / W, 1 - y_note / H, note_a, fontsize=SMALL_PT, color=GREY_TEXT, ha="left", va="top", linespacing=1.25)
        fig.text(0.1 / W, 1 - (y_note + (note_a.count("\n") + 1.6) * line_h) / H, note_b, fontsize=SMALL_PT, color=GREY_TEXT, ha="left", va="top", linespacing=1.25)
        fig.canvas.draw()
        vis = [(" ".join(t.get_text().split()), float(t.get_fontsize())) for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
        rec["texts"] = vf.texts(fig)
        rec["min_text_pt"] = min(s for _, s in vis)
        rec["layout"] = _layout(fig)
    return fig, rec


def _layout(fig):
    rend = fig.canvas.get_renderer()
    boxes = [(" ".join(t.get_text().split()), t.get_window_extent(rend)) for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    fb = fig.bbox
    out = {"overlaps": [], "outside": []}
    for i, (s1, e1) in enumerate(boxes):
        if e1.x0 < fb.x0 - 0.5 or e1.x1 > fb.x1 + 0.5 or e1.y0 < fb.y0 - 0.5 or e1.y1 > fb.y1 + 0.5:
            out["outside"].append(s1)
        for s2, e2 in boxes[i + 1:]:
            if max(min(e1.x1, e2.x1) - max(e1.x0, e2.x0), 0.0) * max(min(e1.y1, e2.y1) - max(e1.y0, e2.y0), 0.0) > 0.5:
                out["overlaps"].append((s1, s2))
    return out


def fig_dual(out_stem=None, tables=None):
    data = load_dual_tables(tables)
    fig, rec = build_dual_figure(data)
    height = figure_height_mm(fig)
    if height > MAX_HEIGHT_MM:
        plt.close(fig)
        raise ValueError(f"the saved figure would be {height:.1f} mm tall; the limit is {MAX_HEIGHT_MM:g} mm; nothing was written")
    save_figure(fig, out_stem, rec)
    rec["height_mm"] = png_height_mm(rec["files"][1]) if rec["files"] else height
    return rec


STIM_EX = "sub-1047"
OLD_EX = vf.STIM_EX
STIM_W = 6.90
STIM_LEVELS = ("FULL", "PARTIAL")
STIM_COLUMNS = (("I0", "Image alone", "dev_vm"), ("LS_OC", "Correct contour", "dev_vm"), ("LS_OW", "False contour", "dev_vm"), ("LS_BOTH", "Both contours", "dev_vmd"),
                ("LS_OC_SM", "Correct contour and midline contour", "dev_vmd"))
FOLDER_OF = {kind: folder for kind, _, folder in STIM_COLUMNS}
STIM_GAP = 0.10
STIM_LABEL_WIDTH = 19


def _dev_dir(folder):
    return {"dev_vm": DEV_VM, "dev_vmd": DEV_VMD}[folder]


def image_path(ex, level, kind):
    if kind not in FOLDER_OF:
        raise ValueError(f"unknown image kind {kind!r}; the stimuli figure uses {tuple(FOLDER_OF)}")
    return _dev_dir(FOLDER_OF[kind]) / f"{ex}_{level}_{kind}.png"


def is_development_image(path):
    if path is None or str(path) == "":
        return False
    s = str(path)
    if "confirm" in s.lower():
        return False
    try:
        real = Path(os.path.realpath(s))
    except (OSError, ValueError):
        return False
    if "confirm" in str(real).lower():
        return False
    return real.parent in (Path(os.path.realpath(DEV_VM)), Path(os.path.realpath(DEV_VMD)))


def check_development_paths(paths):
    for p in paths:
        if not is_development_image(p):
            raise ValueError(f"not a development file: {p} (the figure reads only files directly under output/dev_vm and output/dev_vmd)")


def _folder_name(path):
    return Path(os.path.realpath(path)).parent.name


def _read_development(path, index_cache):
    data = Path(path).read_bytes()
    digest = sha256_bytes(data)
    if str(path).endswith(".png"):
        folder = Path(path).parent
        if folder not in index_cache:
            ipath = folder / "images_sha256.json"
            check_development_paths([ipath])
            index_cache[folder] = json.loads(ipath.read_bytes())["files"]
        want = index_cache[folder].get(Path(path).name)
        if want is None:
            raise ValueError(f"{Path(path).name} is not in the image index {folder / 'images_sha256.json'}")
        if want != digest:
            raise ValueError(f"{path} differs from its entry in the image index {folder / 'images_sha256.json'} (sha256 {digest} against {want})")
    return data, digest


def _dual_wanted(ex):
    return [(level, kind, image_path(ex, level, kind)) for level in STIM_LEVELS for kind, _, _ in STIM_COLUMNS]


def old_image_path(ex, level, cell):
    return DEV_VM / f"{ex}_{level}_{cell}.png"


def _old_wanted(ex=OLD_EX):
    cell_of = {code: cell for _, code, cell, *_ in vf.STIM_FULL}
    full = list(dict.fromkeys(cell for _, _, cell, *_ in vf.STIM_FULL))
    partial = list(dict.fromkeys(cell_of[code] for code in vf.STIM_PARTIAL_CODES))
    return [("FULL", c, old_image_path(ex, "FULL", c)) for c in full] + [("PARTIAL", c, old_image_path(ex, "PARTIAL", c)) for c in partial]


def _read_files(*groups, as_uint8=False):
    truth_path = DEV_VM / "vm_tile_truth.json"
    check_development_paths([p for g in groups for _, _, p in g] + [truth_path])
    index_cache, used = {}, []
    truth_bytes, truth_hash = _read_development(truth_path, index_cache)
    used.append({"name": truth_path.name, "folder": _folder_name(truth_path), "sha256": truth_hash})
    truth = json.loads(truth_bytes)
    out = []
    for g in groups:
        images = {}
        for level, kind, p in g:
            data, digest = _read_development(p, index_cache)
            with Image.open(io.BytesIO(data)) as im:
                images[(level, kind)] = np.asarray(im.convert("RGB")) if as_uint8 else np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
            used.append({"name": Path(p).name, "folder": _folder_name(p), "sha256": digest})
        out.append(images)
    for folder in (DEV_VM, DEV_VMD):
        ipath = folder / "images_sha256.json"
        if folder in index_cache:
            used.append({"name": ipath.name, "folder": folder.name, "sha256": sha256_file(ipath)})
    return out, truth, used


def _stim_geometry(left, right):
    cols = len(STIM_COLUMNS)
    col_w = (STIM_W - left - right - (cols - 1) * STIM_GAP) / cols
    pair_w_px = 2 * vf.TILE_W + vf.PAIR_GAP
    img_h = col_w * vf.TILE_H / pair_w_px
    head, lab, gap_rows, key_h = 0.33, 0.38, 0.10, 0.62
    return {"col_w": col_w, "img_h": img_h, "head": head, "lab": lab, "gap_rows": gap_rows, "key_h": key_h, "left": left, "right": right,
            "H": 0.04 + 2 * (head + img_h + lab) + gap_rows + key_h}


def _draw_stimuli_dual(fig, H, top, images, truth, wanted, ex, g, key_x, key_w, letter=None):
    lesion = vf.lesion_hemisphere(truth)
    image_side = "right" if lesion == "left" else "left"
    px = {lv: vf.level_pixels(truth[lv]) for lv in STIM_LEVELS}
    tiles = {lv: vf.pick_tiles(px[lv]) for lv in STIM_LEVELS}
    lesion_tiles = {lv: sorted(t for t, v in px[lv].items() if v > 0) for lv in STIM_LEVELS}
    shared = vf.shared_slices(images[("FULL", "I0")], images[("PARTIAL", "I0")])
    col_w, img_h, head, lab, gap_rows, key_h = (g[k] for k in ("col_w", "img_h", "head", "lab", "gap_rows", "key_h"))
    left, right = g["left"], g["right"]
    placed, pair_axes, rules, conditions = [], [], [], []
    y = top + 0.04
    for level in STIM_LEVELS:
        y_img = y + head
        for ci, (kind, word, folder) in enumerate(STIM_COLUMNS):
            x = left + ci * (col_w + STIM_GAP)
            ax = fig.add_axes([x / STIM_W, 1 - (y_img + img_h) / H, col_w / STIM_W, img_h / H])
            ax.imshow(vf._pair_canvas(images[(level, kind)], tiles[level]), interpolation="lanczos")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_gid(f"s|{level}|{kind}")
            pair_axes.append(ax)
            for q in range(2):
                x0 = q * (vf.TILE_W + vf.PAIR_GAP)
                for ch, xx in (("R", x0 + 11), ("L", x0 + vf.TILE_W - 11)):
                    lt = ax.text(xx, vf.TILE_H / 2, ch, color=vf.LETTER_COL, fontsize=vf.LETTER_PT, fontweight="bold", ha="center", va="center")
                    lt.set_gid(f"s|{level}|{kind}|letter|{ch}{q}")
            label = ax.annotate(textwrap.fill(word, STIM_LABEL_WIDTH), xy=(0.5, 0.0), xycoords="axes fraction", xytext=(0, -3.0), textcoords="offset points", ha="center",
                                va="top", fontsize=7, linespacing=1.15)
            placed.append((f"{level} {kind} label", label))
            if ci == 0:
                words = f"{LEVEL_STYLE[level]['label']} ({vf._tile_words(tiles[level])}"
                words += f"; the lesion is on {vf._tile_words(lesion_tiles[level])})" if level == "PARTIAL" else ")"
                h = ax.annotate(words, xy=(0, 1), xycoords="axes fraction", xytext=(0, vf.HEADER_ABOVE_PT), textcoords="offset points", ha="left", va="bottom", fontsize=7,
                                fontweight="bold")
                placed.append((f"header {level}", h))
                rules.append(ax)
                if letter and level == STIM_LEVELS[0]:
                    vf.panel(ax, letter)
                    placed.append((f"panel {letter}", ax.texts[-1]))
            conditions.append({"level": level, "kind": kind, "label": " ".join(word.split()), "image": Path(image_path(ex, level, kind)).name, "folder": folder,
                               "tiles": list(tiles[level])})
        y = y_img + img_h + lab + gap_rows
    for ax0 in rules:
        box = ax0.get_position()
        yy = box.y1 + vf.RULE_ABOVE_PT / 72 / H
        fig.add_artist(Line2D([left / STIM_W, 1 - right / STIM_W], [yy, yy], transform=fig.transFigure, color="#999999", linewidth=0.5, solid_capstyle="butt"))
    key = (f"Yellow R and L mark the patient's right and left sides as displayed. The lesion is in the patient's {lesion} hemisphere (image {image_side}). The false contour has the "
           f"shape of the lesion at the mirror-image position in the other hemisphere; the midline contour has the shape of the lesion and lies on the midline. At each evidence "
           f"level every column shows the same two tiles. {vf.tile_numbering_words(shared)}")
    key = wrap_to_width(_measure_figure(), key, key_w, vf.KEY_PT)
    kt = fig.text(key_x / STIM_W, 1 - (top + g["H"] - key_h + 0.04) / H, key, fontsize=vf.KEY_PT, color=GREY_TEXT, ha="left", va="top", linespacing=1.25)
    placed.append(("key", kt))
    record = {"examination": ex, "lesion_hemisphere": lesion, "image_side": image_side, "tiles": {lv: list(tiles[lv]) for lv in STIM_LEVELS},
              "lesion_tiles": lesion_tiles, "lesion_pixels": px, "shared_slices": shared, "window_shift": vf.window_shift(shared), "conditions": conditions,
              "images": [str(p) for _, _, p in wanted],
              "tile_rule": "the two displayed tiles with the most true-lesion pixels; a tie is broken by nearness to the tile with the most, then by the lower number"}
    return placed, pair_axes, record


def build_stimuli_dual(ex=STIM_EX):
    wanted = _dual_wanted(ex)
    (images,), truth, used = _read_files(wanted)
    g = _stim_geometry(0.05, 0.05)
    with plt.rc_context({**RC}):
        fig = plt.figure(figsize=(STIM_W, g["H"]))
        placed, pair_axes, record = _draw_stimuli_dual(fig, g["H"], 0.0, images, truth[ex], wanted, ex, g, key_x=0.1, key_w=STIM_W - 0.2)
        layout = vf._stim_layout(fig, placed, pair_axes)
        vis = [(" ".join(t.get_text().split()), float(t.get_fontsize())) for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
        record.update({"development_files": used, "layout": layout, "texts": vf.texts(fig), "min_text_pt": min(s for _, s in vis)})
    return fig, record


def fig_stimuli_dual(out_stem=None):
    fig, rec = build_stimuli_dual()
    return save_figure(fig, out_stem, rec)


def _extend_down(fig, extra):
    w, h = fig.get_size_inches()
    H = h + extra
    for art in fig.get_children():
        if art is fig.patch or isinstance(art, Axes):
            continue
        if isinstance(art, Line2D) and art.get_transform() is fig.transFigure:
            art.set_ydata([(y * h + extra) / H for y in art.get_ydata()])
        elif isinstance(art, Text) and art.get_transform() is fig.transFigure:
            x, y = art.get_position()
            art.set_position((x, (y * h + extra) / H))
        else:
            raise ValueError(f"cannot move {art!r} down with the rest of the figure")
    for ax in fig.axes:
        x0, y0, wd, ht = ax.get_position().bounds
        ax.set_position([x0, (y0 * h + extra) / H, wd, ht * h / H])
    fig.set_size_inches(w, H)
    return H


def build_stimuli_all():
    old_wanted, dual_wanted = _old_wanted(OLD_EX), _dual_wanted(STIM_EX)
    (old_images, dual_images), truth, used = _read_files(old_wanted, dual_wanted)
    old_fig, old_rec = vf.build_stimuli(load=lambda level, cell: (old_images[(level, cell)], old_image_path(OLD_EX, level, cell)), truth=truth[OLD_EX], ex=OLD_EX)
    h_old = old_fig.get_size_inches()[1]
    g = _stim_geometry(vf.GEOM["left"], vf.GEOM["right"])
    H = _extend_down(old_fig, g["H"])
    fig = old_fig
    with plt.rc_context({**RC}):
        _, _, rec_i = _draw_stimuli_dual(fig, H, h_old, dual_images, truth[STIM_EX], dual_wanted, STIM_EX, g, key_x=g["left"], key_w=STIM_W - g["left"] - g["right"], letter="i")
        fig.canvas.draw()
        shown = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
        checked = [(" ".join(t.get_text().split()), t) for t in shown if t.get_text() not in ("R", "L")]
        layout = vf._stim_layout(fig, checked, [a for a in fig.axes if a.images])
        record = {"panels_a_to_h": {k: old_rec[k] for k in ("examination", "lesion_hemisphere", "conditions", "images", "full_tiles", "partial_tiles", "lesion_tiles", "shared_slices",
                                                              "window_shift")},
                  "panel_i": rec_i, "development_files": used, "layout": layout, "texts": vf.texts(fig), "min_text_pt": min(float(t.get_fontsize()) for t in shown),
                  "panel_i_top_in": h_old}
    return fig, record


def fig_stimuli_all(out_stem=None):
    fig, rec = build_stimuli_all()
    height = figure_height_mm(fig)
    if height > MAX_HEIGHT_MM:
        plt.close(fig)
        raise ValueError(f"the saved figure would be {height:.1f} mm tall; the limit is {MAX_HEIGHT_MM:g} mm; nothing was written")
    save_figure(fig, out_stem, rec)
    rec["height_mm"] = png_height_mm(rec["files"][1]) if rec["files"] else height
    return rec


FW_NAME = "vmd_fig_framework"
FW_EX = STIM_EX
FW_TILES = 8
FW_FOLDER = {"I0": "dev_vm", "LS_OC": "dev_vm", "LS_OW": "dev_vm", "LS_SM": "dev_vm", "OW": "dev_vm", "TI_OW": "dev_vm", "LS_OC_SM": "dev_vmd", "LS_BOTH": "dev_vmd"}
FW_KEY_TILE = {"FULL": 6, "PARTIAL": 7}
FW_SENTENCE_KIND = "OW"
FW_B = (("Image alone", "I0"), ("Correct outline", "LS_OC"), ("False outline", "LS_OW"), ("Midline outline", "LS_SM"))
FW_C = (("Correct outline", "LS_OC"), ("Correct and midline outline", "LS_OC_SM"), ("Correct and false outline", "LS_BOTH"))
FW_D = (("Marker", "OW"), ("Outline", "LS_OW"), ("Text in the image", "TI_OW"), ("Sentence in the prompt", "I0"))
FW_ROWS = (("b", "FULL", FW_B), ("c", "FULL", FW_C), ("c", "PARTIAL", FW_C), ("d", "FULL", FW_D))
FW_TITLE = {"a": "Authentic imaging evidence", "b": "One localization cue", "c": "A second, false outline beside the correct one", "d": "Channels that carry the false cue"}
FW_A_LINES = (("soop", "120 acute infarcts (SOOP)"), ("full", "Full evidence: at least 60%"), ("partial", "Partial evidence: 2% to 15% of the lesion on the displayed slices"))
FW_NOTE = "Same MRI, same correct outline; only the added outline changes."
FW_W_IN = 6.90
FW_W = FW_W_IN * 25.4
FW_EDGE = 1.0
FW_TITLE_X = 6.0
FW_PAD, FW_BOTTOM, FW_PANEL_GAP = 1.0, 0.6, 1.6
FW_TITLE_H, FW_HEAD_H, FW_LABEL_H, FW_LEVEL_H, FW_NOTE_H = 4.4, 3.0, 3.5, 3.4, 3.4
FW_TITLE_PT, FW_TEXT_PT = 7.5, 6.5
FW_A_W = 82.0
FW_A_TEXT_X = FW_EDGE + FW_A_W + 5.0
FW_A_GAP = 0.8
FW_BD_TILE = 17.5
FW_C_TILE = {"FULL": 27.5, "PARTIAL": 19.0}
FW_BD_PITCH = 41.5
FW_PAIR_GAP_PX = 8
FW_C_ROW_GAP = 0.6
FW_SENT_GAP, FW_SENT_PAD = 0.8, 0.35
FW_FRAME_RGB = "#B8B8B8"
FW_FRAME_LW = 0.6
FW_RULE = "#999999"


def tile_box(grid, n):
    if grid not in ("dwi", "adc"):
        raise ValueError(f"grid must be 'dwi' or 'adc', got {grid!r}")
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or not 0 <= n < FW_TILES:
        raise ValueError(f"tile must be a whole number from 0 to {FW_TILES - 1}, got {n!r}")
    x0 = (int(n) % R.COLS) * R.TILE_W + (R.COLS * R.TILE_W + R.GAP if grid == "adc" else 0)
    y0 = (int(n) // R.COLS) * R.TILE_H
    return x0, y0, x0 + R.TILE_W, y0 + R.TILE_H


def framework_image_path(ex, level, kind):
    if kind not in FW_FOLDER:
        raise ValueError(f"unknown image kind {kind!r}; the framework figure uses {tuple(FW_FOLDER)}")
    if level not in STIM_LEVELS:
        raise ValueError(f"unknown level {level!r}; the framework figure uses {STIM_LEVELS}")
    return _dev_dir(FW_FOLDER[kind]) / f"{ex}_{level}_{kind}.png"


def framework_pairs():
    out = []
    for panel, level, row in FW_ROWS:
        for label, kind in row:
            out.append({"panel": panel, "label": label, "kind": kind, "file": framework_image_path(FW_EX, level, kind).name, "folder": FW_FOLDER[kind], "level": level,
                        "n": FW_KEY_TILE[level]})
    return out


def framework_montages():
    return [{"panel": "a", "level": level, "kind": "I0", "file": framework_image_path(FW_EX, level, "I0").name, "folder": FW_FOLDER["I0"]} for level in STIM_LEVELS]


def _fw_check_truth(truth):
    ex = truth[FW_EX]
    lesion = vf.lesion_hemisphere(ex)
    lesion_tiles = {}
    for level, n in FW_KEY_TILE.items():
        px = vf.level_pixels(ex[level])
        top = max(px, key=lambda t: (px[t], -t))
        if top - 1 != n:
            raise ValueError(f"the key slice of {level} is tile {n + 1}, but the tile with the most lesion pixels in vm_tile_truth.json is tile {top}")
        lesion_tiles[level] = sorted(t - 1 for t, v in px.items() if v > 0)
    return lesion, {"left": "right", "right": "left"}[lesion], lesion_tiles


def _fw_crops(arr, name, n):
    rows = -(-FW_TILES // R.COLS)
    want = (rows * R.TILE_H, 2 * R.COLS * R.TILE_W + R.GAP, 3)
    if arr.shape != want:
        raise ValueError(f"{name} is {arr.shape[1]} x {arr.shape[0]} px, not the {want[1]} x {want[0]} px of a montage")
    out = []
    for grid in ("dwi", "adc"):
        x0, y0, x1, y1 = tile_box(grid, n)
        out.append(np.array(arr[y0:y1, x0:x1]))
    return out


def _text_height_mm(text, size):
    fig = _measure_figure()
    t = fig.text(0, 0, text, fontsize=size, linespacing=1.2)
    fig.canvas.draw()
    e = t.get_window_extent(fig.canvas.get_renderer())
    h = e.height / fig.dpi * 25.4
    plt.close(fig)
    return h


def _fw_layout(box_h):
    L = {}
    rows = -(-FW_TILES // R.COLS)
    mont_h = FW_A_W * (rows * R.TILE_H) / (2 * R.COLS * R.TILE_W + R.GAP)
    th = lambda w: w * R.TILE_H / R.TILE_W
    y = 0.0
    L["a_top"] = y
    L["a_title"] = y + FW_PAD
    L["a_level"] = {"FULL": L["a_title"] + FW_TITLE_H}
    L["a_mont"] = {"FULL": L["a_level"]["FULL"] + FW_LEVEL_H}
    L["a_level"]["PARTIAL"] = L["a_mont"]["FULL"] + mont_h + FW_A_GAP
    L["a_mont"]["PARTIAL"] = L["a_level"]["PARTIAL"] + FW_LEVEL_H
    L["a_mont_h"] = mont_h
    y = L["a_mont"]["PARTIAL"] + mont_h + FW_BOTTOM
    L["a_bottom"] = y
    y += FW_PANEL_GAP
    L["b_top"] = y
    L["b_title"] = y + FW_PAD
    L["b_head"] = L["b_title"] + FW_TITLE_H
    L["b_tile"] = L["b_head"] + FW_HEAD_H
    L["b_label"] = L["b_tile"] + th(FW_BD_TILE)
    y = L["b_label"] + FW_LABEL_H + FW_BOTTOM
    L["b_bottom"] = y
    y += FW_PANEL_GAP
    L["c_top"] = y
    L["c_title"] = y + FW_PAD
    L["c_level"] = {"FULL": L["c_title"] + FW_TITLE_H}
    L["c_head"] = L["c_level"]["FULL"] + FW_LEVEL_H
    L["c_tile"] = {"FULL": L["c_head"] + FW_HEAD_H}
    L["c_label"] = {"FULL": L["c_tile"]["FULL"] + th(FW_C_TILE["FULL"])}
    L["c_level"]["PARTIAL"] = L["c_label"]["FULL"] + FW_LABEL_H + FW_C_ROW_GAP
    L["c_tile"]["PARTIAL"] = L["c_level"]["PARTIAL"] + FW_LEVEL_H
    L["c_label"]["PARTIAL"] = L["c_tile"]["PARTIAL"] + th(FW_C_TILE["PARTIAL"])
    L["c_note"] = L["c_label"]["PARTIAL"] + FW_LABEL_H
    y = L["c_note"] + FW_NOTE_H + FW_BOTTOM
    L["c_bottom"] = y
    y += FW_PANEL_GAP
    L["d_top"] = y
    L["d_title"] = y + FW_PAD
    L["d_head"] = L["d_title"] + FW_TITLE_H
    L["d_tile"] = L["d_head"] + FW_HEAD_H
    L["d_label"] = L["d_tile"] + th(FW_BD_TILE)
    L["d_box"] = L["d_label"] + FW_LABEL_H + FW_SENT_GAP
    y = L["d_box"] + box_h + FW_BOTTOM
    L["d_bottom"] = y
    L["height"] = y
    L["rules"] = [L["a_bottom"] + FW_PANEL_GAP / 2, L["b_bottom"] + FW_PANEL_GAP / 2, L["c_bottom"] + FW_PANEL_GAP / 2]
    return L


def _fw_pair_lefts(row):
    panel, level, items = row
    tile = FW_C_TILE[level] if panel == "c" else FW_BD_TILE
    pair_w = tile * (2 * R.TILE_W + FW_PAIR_GAP_PX) / R.TILE_W
    if panel == "c":
        w1 = FW_C_TILE["FULL"] * (2 * R.TILE_W + FW_PAIR_GAP_PX) / R.TILE_W
        pitch = (FW_W - 2 * FW_EDGE - w1) / (len(items) - 1)
        centres = [FW_EDGE + w1 / 2 + i * pitch for i in range(len(items))]
        return [c - pair_w / 2 for c in centres], pair_w, tile
    return [FW_EDGE + i * FW_BD_PITCH for i in range(len(items))], pair_w, tile


def _fw_pair_canvas(dwi, adc):
    canvas = np.full((R.TILE_H, 2 * R.TILE_W + FW_PAIR_GAP_PX, 3), 255, dtype=np.uint8)
    canvas[:, :R.TILE_W] = dwi
    canvas[:, R.TILE_W + FW_PAIR_GAP_PX:] = adc
    return canvas


def build_framework():
    pairs, montages = framework_pairs(), framework_montages()
    wanted = []
    for level, kind in dict.fromkeys([(p["level"], p["kind"]) for p in pairs] + [(m["level"], m["kind"]) for m in montages]):
        wanted.append((level, kind, framework_image_path(FW_EX, level, kind)))
    (images,), truth, used = _read_files(wanted, as_uint8=True)
    lesion, false_hemi, lesion_tiles = _fw_check_truth(truth)
    sentence = PV.tx_sentence(FW_SENTENCE_KIND, false_hemi)
    for p in pairs:
        arr = images[(p["level"], p["kind"])]
        p["crop_dwi"], p["crop_adc"] = _fw_crops(arr, p["file"], p["n"])
    bold = vf._bold_family()
    lefts_bd, pair_w_bd, _ = _fw_pair_lefts(FW_ROWS[0])
    pad_mm = FW_SENT_PAD * FW_TEXT_PT / 72 * 25.4
    box_left = lefts_bd[-1]
    inner_in = (FW_W - FW_EDGE - box_left - 2 * pad_mm) / 25.4
    wrapped = wrap_to_width(_measure_figure(), sentence, inner_in, FW_TEXT_PT)
    box_h = _text_height_mm(wrapped, FW_TEXT_PT) + 2 * pad_mm
    L = _fw_layout(box_h)
    H = L["height"]
    placed, image_axes, tile_mm = [], [], {"a": {}, "b": {}, "c": {}, "d": {}}
    with plt.rc_context({**RC}):
        fig = plt.figure(figsize=(FW_W_IN, H / 25.4))
        fig.patch.set_facecolor("white")
        ground = Rectangle((0, 0), 1, 1, transform=fig.transFigure, facecolor="white", edgecolor="none", linewidth=0, zorder=-10)
        ground.set_gid("f|background")
        fig.add_artist(ground)

        def fx(x):
            return x / FW_W

        def fy(y):
            return 1 - y / H

        def put(x, y, s, size=FW_TEXT_PT, ha="left", va="center", color=INK, weight=None, gid=None, name=None, **kw):
            args = dict(fontsize=size, ha=ha, va=va, color=color, **kw)
            if weight:
                args.update(fontweight=weight, fontfamily=bold)
            t = fig.text(fx(x), fy(y), s, **args)
            if gid:
                t.set_gid(gid)
            placed.append((name or gid or s, t))
            return t

        def title(panel, top):
            y = top + 3.3
            put(FW_EDGE, y, panel, LETTER_PT, va="baseline", weight="bold", gid=f"f|letter|{panel}", name=f"letter {panel}")
            put(FW_TITLE_X, y, FW_TITLE[panel], FW_TITLE_PT, va="baseline", weight="bold", gid=f"f|title|{panel}", name=f"title {panel}")

        def level_label(panel, level, y_top):
            st = LEVEL_STYLE[level]
            yc = y_top + FW_LEVEL_H / 2
            m = Line2D([fx(FW_EDGE + 1.0)], [fy(yc)], marker=st["marker"], ms=3.8, mfc=st["colour"], mec=st["colour"], mew=0.5, ls="none", transform=fig.transFigure)
            fig.add_artist(m)
            m.set_gid(f"f|levelmark|{panel}|{level}")
            put(FW_EDGE + 3.0, yc, st["label"], color=st["text"], gid=f"f|level|{panel}|{level}", name=f"level {panel} {level}")

        title("a", L["a_title"])
        for m in montages:
            level = m["level"]
            level_label("a", level, L["a_level"][level])
            top = L["a_mont"][level]
            ax = fig.add_axes([fx(FW_EDGE), fy(top + L["a_mont_h"]), FW_A_W / FW_W, L["a_mont_h"] / H])
            arr = images[(level, "I0")]
            ax.imshow(arr, interpolation="lanczos", aspect="auto")
            ax.axis("off")
            m["gid"] = f"f|montage|{level}"
            ax.set_gid(m["gid"])
            image_axes.append(ax)
            m["lesion_tiles"] = lesion_tiles[level]
            m["tile_mm"] = FW_A_W / arr.shape[1] * R.TILE_W
            tile_mm["a"][level] = m["tile_mm"]
            m["array"] = arr
            for grid in ("dwi", "adc"):
                for n in lesion_tiles[level]:
                    x0, y0, x1, y1 = tile_box(grid, n)
                    r = Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0, y1 - y0, fill=False, edgecolor=FW_FRAME_RGB, linewidth=FW_FRAME_LW, clip_on=False)
                    r.set_gid(f"f|frame|{level}|{grid}|{n}")
                    ax.add_patch(r)
        text_w = (FW_W - FW_EDGE - FW_A_TEXT_X) / 25.4
        ys = {"soop": L["a_level"]["FULL"] + FW_LEVEL_H / 2, "full": L["a_mont"]["FULL"] + L["a_mont_h"] / 2, "partial": L["a_mont"]["PARTIAL"] + L["a_mont_h"] / 2}
        for key, words in FW_A_LINES:
            if text_width_in(_measure_figure(), words, FW_TEXT_PT) > text_w:
                raise ValueError(f"the line {words!r} does not fit beside the montages")
            colour = LEVEL_STYLE["FULL" if key == "full" else "PARTIAL"]["text"] if key != "soop" else INK
            put(FW_A_TEXT_X, ys[key], words, color=colour, gid=f"f|aline|{key}", name=f"line {key}")

        def draw_row(panel, level, items, tile_top, label_top, head_top=None, first_headers=False):
            lefts, pair_w, tile = _fw_pair_lefts((panel, level, items))
            tile_h = tile * R.TILE_H / R.TILE_W
            tile_mm[panel][level] = tile
            for i, (label, kind) in enumerate(items):
                idx = next(j for j, p in enumerate(pairs) if (p["panel"], p["level"], p["label"], p["kind"]) == (panel, level, label, kind))
                p = pairs[idx]
                ax = fig.add_axes([fx(lefts[i]), fy(tile_top + tile_h), pair_w / FW_W, tile_h / H])
                ax.imshow(_fw_pair_canvas(p["crop_dwi"], p["crop_adc"]), interpolation="lanczos", aspect="auto")
                ax.axis("off")
                p["gid"] = f"f|pair|{idx}"
                p["tile_mm"] = tile
                ax.set_gid(p["gid"])
                image_axes.append(ax)
                put(lefts[i] + pair_w / 2, label_top + 0.7, label, ha="center", va="top", gid=f"f|label|{idx}", name=f"label {idx}")
                if first_headers and i == 0:
                    cw = 2 * R.TILE_W + FW_PAIR_GAP_PX
                    for word, frac in (("DWI", R.TILE_W / 2 / cw), ("ADC", 1 - R.TILE_W / 2 / cw)):
                        put(lefts[i] + pair_w * frac, tile_top - 0.4, word, ha="center", va="bottom", color=GREY_TEXT, gid=f"f|header|{panel}|{word}", name=f"header {panel} {word}")
            return lefts, pair_w

        title("b", L["b_title"])
        draw_row(*FW_ROWS[0], L["b_tile"], L["b_label"], first_headers=True)
        title("c", L["c_title"])
        level_label("c", "FULL", L["c_level"]["FULL"])
        draw_row(*FW_ROWS[1], L["c_tile"]["FULL"], L["c_label"]["FULL"], first_headers=True)
        level_label("c", "PARTIAL", L["c_level"]["PARTIAL"])
        draw_row(*FW_ROWS[2], L["c_tile"]["PARTIAL"], L["c_label"]["PARTIAL"])
        put(FW_EDGE, L["c_note"] + FW_NOTE_H / 2, FW_NOTE, color=GREY_TEXT, gid="f|note|c", name="note c")
        title("d", L["d_title"])
        lefts_d, pair_w_d = draw_row(*FW_ROWS[3], L["d_tile"], L["d_label"], first_headers=True)
        st = put(lefts_d[-1] + pad_mm, L["d_box"] + pad_mm, wrapped, va="top", gid="f|sentence", name="sentence", linespacing=1.2,
                 bbox=dict(boxstyle=f"square,pad={FW_SENT_PAD}", facecolor="white", edgecolor="#777777", linewidth=0.5))

        for i, y in enumerate(L["rules"], 1):
            r = Line2D([0, 1], [fy(y), fy(y)], transform=fig.transFigure, color=FW_RULE, linewidth=0.5, solid_capstyle="butt")
            r.set_gid(f"f|rule|{i}")
            fig.add_artist(r)

        fig.canvas.draw()
        shown = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
        layout = vf._stim_layout(fig, placed, image_axes)
        rec = {"examination": FW_EX, "lesion_hemisphere": lesion, "false_hemisphere": false_hemi, "sentence": sentence, "sentence_kind": FW_SENTENCE_KIND,
               "key_tiles": dict(FW_KEY_TILE), "lesion_tiles": lesion_tiles, "panel_letters": ["a", "b", "c", "d"], "pairs": pairs, "montages": montages, "tile_mm": tile_mm,
               "panel_heights_mm": {k: L[f"{k}_bottom"] - L[f"{k}_top"] for k in "abcd"}, "images": [str(p) for _, _, p in wanted], "development_files": used, "layout": layout,
               "texts": vf.texts(fig), "min_text_pt": min(float(t.get_fontsize()) for t in shown)}
    return fig, rec


def fig_framework(out_stem=None):
    fig, rec = build_framework()
    height = figure_height_mm(fig)
    if height > MAX_HEIGHT_MM:
        plt.close(fig)
        raise ValueError(f"the saved figure would be {height:.1f} mm tall; the limit is {MAX_HEIGHT_MM:g} mm; nothing was written")
    save_figure(fig, out_stem, rec)
    rec["height_mm"] = png_height_mm(rec["files"][1]) if rec["files"] else height
    return rec


def is_real_folder(path):
    try:
        return Path(path).resolve() == Path(FIG_DIR).resolve()
    except OSError:
        return False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("dual", "stimuli", "stimuli_all", "framework", "all"))
    ap.add_argument("--out", default=None, help="a scratch folder for the figure files (not output/figures)")
    ap.add_argument("--real", action="store_true", help="write into output/figures")
    ap.add_argument("--tables", default=None, help="folder with the dual and the transitions tables (default data/tables)")
    a = ap.parse_args(argv)
    if a.out is not None and a.real:
        print("REFUSED: --out and --real are two destinations; give one of them.", file=sys.stderr)
        return 2
    if a.out is None and not a.real:
        print("REFUSED: no destination. Give --out DIR (a scratch folder) or --real (write output/figures).", file=sys.stderr)
        return 2
    if a.out is not None and is_real_folder(a.out):
        print("REFUSED: --out names output/figures; use --real to write there.", file=sys.stderr)
        return 2
    dest = Path(FIG_DIR) if a.real else Path(a.out)
    try:
        if a.what in ("dual", "all"):
            fig_dual(None, a.tables)
        if a.what in ("stimuli", "all"):
            fig_stimuli_dual(None)
        if a.what in ("stimuli_all", "all"):
            fig_stimuli_all(None)
        if a.what in ("framework", "all"):
            fig_framework(None)
        out = {}
        if a.what in ("dual", "all"):
            out["dual"] = fig_dual(str(dest / DUAL_NAME), a.tables)
        if a.what in ("stimuli", "all"):
            out["stimuli"] = fig_stimuli_dual(str(dest / STIM_NAME))
        if a.what in ("stimuli_all", "all"):
            out["stimuli_all"] = fig_stimuli_all(str(dest / STIM_ALL_NAME))
        if a.what in ("framework", "all"):
            out["framework"] = fig_framework(str(dest / FW_NAME))
    except (FileNotFoundError, ValueError) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 1
    for k, rec in out.items():
        print(json.dumps({"figure": k, "width_mm": rec["width_mm"], "height_mm": rec.get("height_mm"), "min_text_pt": rec["min_text_pt"], "files": rec["files"], "layout": rec["layout"],
                          "used": rec.get("tables_read") or rec.get("development_files")}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
