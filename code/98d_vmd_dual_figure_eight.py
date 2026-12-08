import argparse
import importlib.util
import json
import struct
import sys
from contextlib import contextmanager
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.text import Text
from matplotlib.transforms import ScaledTranslation, blended_transform_factory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def _load_by_path(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sd = _load_by_path("vmd_dual_simple_for_eight", "98b_vmd_dual_figure_simple.py")
reg = _load_by_path("models_registry_for_fig4", "fig_models_eight.py")
vd = sd.vd

OUT_NAME = sd.SIMPLE_NAME
FIG_DIR = vd.FIG_DIR
COL, TEXT_COL, NAME, MARKER = ({m: f(m) for m in reg.ORDER} for f in (reg.colour, reg.text_colour, reg.name, reg.marker))
LEVEL_STYLE, LEVELS = vd.LEVEL_STYLE, vd.LEVELS
RC, DPI, PAD_IN, W = vd.RC, vd.DPI, vd.PAD_IN, vd.W
MAX_MM, MAX_HEIGHT_MM, MAX_WORDS = vd.MAX_MM, vd.MAX_HEIGHT_MM, sd.MAX_WORDS
INK, GREY_TEXT, ZERO_TEXT = vd.INK, vd.GREY_TEXT, vd.ZERO_TEXT
SMALL_PT, LETTER_PT = vd.SMALL_PT, vd.LETTER_PT
TITLE_PT = 7.0
CLASSES, CLASS_WORD, CLASS_COLOUR, STATES = vd.CLASSES, vd.CLASS_WORD, vd.CLASS_COLOUR, vd.STATES
A_CELLS = vd.A_CELLS
SET_NAME = "M"

A_LEFT, A_RIGHT = vd.A_LEFT, 0.125
A_GAP = 0.18
A_HEAD_ROOM = 0.14
A_TICKS = (0.0, 0.5, 1.0)
A_TITLE_LINES = 1.15
A_TITLE_OFFSET_PT = 3.0
A_MARK_PT = 4.4
A_MARK_GAP = 0.07
A_PAID_RULE, A_PAID_TEXT = 0.56, 0.58
A_LABEL_LINE = 0.105
A_HEAD_GAP = 0.07
PAID_A_LABEL = "Paid models: comparators run in the same session"
A_HEADING = "Two contours: correct, false, midline and both"
KEY_DROP, LEGEND_GAP, LEGEND_TO_B = sd.KEY_DROP, sd.LEGEND_GAP, sd.LEGEND_TO_B

B_LEVEL = sd.B_LEVEL
B_HEADING = "False contour alone, not beside the correct contour (partial evidence)"
A_TO_B_EXTRA = 0.14
RULE_ABOVE_B = 0.24
B_PER_ROW = 4
B_LEFT, B_RIGHT, B_GAP = sd.B_LEFT, sd.B_RIGHT, sd.B_GAP
B_TITLE_DROP = 0.52
B_LABEL_LINE = 0.10
B_ROW_BOTTOM = 0.12
B_LABEL_PT = 6.0
B_MARK_PT = 4.4

SAME_SYSTEM_LABEL = vd.SAME_SYSTEM_LABEL
COMPARATOR_LABEL = "Comparator from its main-study run; cue from its panel run"
PANEL_LABEL = "Both cells from its panel run"
COMPARATOR_NOTES = (vd.PAID_PARTIAL_NOTE, "comparator cell from the same model's main-study session")
PANEL_NOTES = (vd.PAID_FULL_NOTE, "both cells from the same model's panel session")


def n_words(text):
    return len(str(text).split())


def label_or_none(note):
    if note.startswith(COMPARATOR_NOTES):
        return COMPARATOR_LABEL
    if note.startswith(PANEL_NOTES):
        return PANEL_LABEL
    if "same system" in note:
        return SAME_SYSTEM_LABEL
    return None


def session_label(note):
    text = label_or_none(note)
    if text is None:
        raise ValueError(f"no label is written for the session note {note!r}")
    if n_words(text) > MAX_WORDS:
        raise ValueError(f"the label {text!r} has {n_words(text)} words; the limit is {MAX_WORDS}")
    return text


def table_names(model):
    return f"vm_dual_{model}_counts.csv", f"vm_cue_transitions_{model}.csv"


def _folders(tables):
    return vd._table_dirs(tables)


def models_with_tables(tables=None):
    dual_dir, trans_dir = _folders(tables)
    found = []
    for m in reg.ORDER:
        c, t = vd.counts_path(m, dual_dir), vd.transitions_path(m, trans_dir)
        if c.exists() and t.exists():
            found.append(m)
        elif c.exists() or t.exists():
            raise FileNotFoundError("tables missing: " + str(t if c.exists() else c))
    if not found:
        raise FileNotFoundError(f"tables missing: no model of {reg.ORDER} has its two tables in {dual_dir} and {trans_dir}")
    return found


def resolve_models(models, tables=None):
    if models is None:
        return models_with_tables(tables)
    if isinstance(models, str) or not hasattr(models, "__iter__"):
        raise ValueError(f"models must be a list of short names, not {models!r}; the models are {reg.ORDER}")
    asked = list(models)
    if not asked:
        raise ValueError("no model asked for")
    return reg.ordered(asked)


@contextmanager
def _reader_knows(models):
    saved_sets, saved_label = vd.A_SETS, vd.session_label
    vd.A_SETS = ((SET_NAME, "D_", "Main-study wording", tuple(models)),)
    vd.session_label = label_or_none
    try:
        yield
    finally:
        vd.A_SETS, vd.session_label = saved_sets, saved_label


def load_tables(models=None, tables=None):
    models = resolve_models(models, tables)
    dual_dir, trans_dir = _folders(tables)
    files = [(m, "counts", vd.counts_path(m, dual_dir)) for m in models] + [(m, "transitions", vd.transitions_path(m, trans_dir)) for m in models]
    gone = [p for _, _, p in files if not p.exists()]
    if gone:
        raise FileNotFoundError("tables missing: " + ", ".join(str(p) for p in gone))
    data = {"models": list(models), "counts": {}, "transitions": {}, "tables_read": []}
    with _reader_knows(models):
        for model, kind, path in files:
            data[kind][model] = (vd._read_counts if kind == "counts" else vd._read_transitions)(path, model)
            data["tables_read"].append({"name": path.name, "sha256": vd.sha256_file(path)})
    return data


def name_lines(name):
    if "-" in name:
        i = name.index("-") + 1
        return name[:i] + "\n" + name[i:]
    if " " in name:
        head, tail = name.rsplit(" ", 1)
        return head + "\n" + tail
    return name


def title_height_in(models):
    n_lines = max(name_lines(NAME[m]).count("\n") + 1 for m in models) + 1
    return (n_lines * TITLE_PT * A_TITLE_LINES + A_TITLE_OFFSET_PT) / 72.0


def axes_width_in(n_models):
    return (W - A_LEFT - A_RIGHT - (n_models - 1) * A_GAP) / n_models


def paid_label(models, w):
    paid = _paid(models)
    if not paid:
        return ""
    return sd.wrap_even(vd._measure_figure(), PAID_A_LABEL, len(paid) * w + (len(paid) - 1) * A_GAP, SMALL_PT)


def head_rule_in(models):
    w = axes_width_in(len(models))
    text = paid_label(models, w)
    if not text:
        return A_PAID_RULE
    return A_PAID_TEXT + (text.count("\n") + 1) * A_LABEL_LINE + A_HEAD_GAP


def a_top_in(models):
    return head_rule_in(models) + A_HEAD_ROOM


def n_of(data, model):
    return next(iter(data["counts"][model].values()))["n"]


def _paid(models):
    return [m for m in models if m not in reg.OPEN_WEIGHT]


def _panel_a(fig, data, models, H, y0, rec):
    h_ax = vd._axes_height()
    w = axes_width_in(len(models))
    head_rule = head_rule_in(models)
    t_h = title_height_in(models)
    x = A_LEFT
    axes = {}
    for model in models:
        ax = fig.add_axes([x / W, 1 - (y0 + h_ax) / H, w / W, h_ax / H])
        ax.set_gid(f"a|{model}|{SET_NAME}|axes")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(h_ax, 0.0)
        ax.set_yticks([])
        ax.set_xticks(list(A_TICKS))
        ax.set_xticklabels([f"{int(round(v * 100))}" for v in A_TICKS], fontsize=SMALL_PT)
        ax.tick_params(axis="x", length=2.5, width=0.6, pad=2)
        for sp in ("left", "right", "top"):
            ax.spines[sp].set_visible(False)
        ax.set_axisbelow(True)
        n = n_of(data, model)
        title = ax.annotate(f"{name_lines(NAME[model])}\nn = {n}", xy=(0.5, 1.0), xycoords="axes fraction", xytext=(0, A_TITLE_OFFSET_PT), textcoords="offset points", ha="center",
                            va="bottom", fontsize=TITLE_PT, fontweight="bold", color=TEXT_COL[model], linespacing=A_TITLE_LINES)
        title.set_gid(f"a|{model}|{SET_NAME}|title")
        up = ScaledTranslation(0.0, t_h + A_MARK_GAP, fig.dpi_scale_trans)
        mk = ax.plot([0.5], [1.0], marker=MARKER[model], markersize=A_MARK_PT, markerfacecolor=COL[model], markeredgecolor=COL[model], markeredgewidth=0.4, linestyle="None",
                     clip_on=False, transform=ax.transAxes + up)[0]
        mk.set_gid(f"a|{model}|{SET_NAME}|marker")
        rec["columns"].append({"model": model, "set": SET_NAME, "n": n})
        axes[model] = ax
        blend = blended_transform_factory(ax.transAxes, ax.transData)
        for ci, (cell, _) in enumerate(A_CELLS):
            if ci % 2 == 1:
                top = vd._bar_y(ci, 0) - (vd.A_PITCH - vd.A_BAR_H) / 2
                ax.add_patch(Rectangle((0.0, top), 1.0, 2 * vd.A_PITCH, facecolor=vd.A_BAND, edgecolor="none", linewidth=0, zorder=0))
            for li, level in enumerate(LEVELS):
                y_top = vd._bar_y(ci, li)
                info = data["counts"][model][("D_" + cell, level)]
                vd._draw_bar(fig, ax, w, model, SET_NAME, cell, level, info, y_top, rec["bars"])
                st = LEVEL_STYLE[level]
                lm = ax.plot([-vd.A_MARK_X / w], [y_top + vd.A_BAR_H / 2], marker=st["marker"], markersize=3.2, markerfacecolor=st["colour"], markeredgecolor=st["colour"],
                             markeredgewidth=0.4, linestyle="None", clip_on=False, transform=blend)[0]
                lm.set_gid(f"a|{model}|{SET_NAME}|{cell}|{level}|mark")
        x += w + A_GAP
    ax0 = axes[models[0]]
    blend0 = blended_transform_factory(ax0.transAxes, ax0.transData)
    for ci, (cell, word) in enumerate(A_CELLS):
        for li, level in enumerate(LEVELS):
            y_c = vd._bar_y(ci, li) + vd.A_BAR_H / 2
            t = ax0.text(-vd.A_LEVEL_X / w, y_c, "Partial" if level == "PARTIAL" else "Full", transform=blend0, ha="right", va="center", fontsize=SMALL_PT,
                         color=LEVEL_STYLE[level]["text"], clip_on=False)
            t.set_gid(f"a|level|{SET_NAME}|{cell}|{level}")
        t = ax0.text(-vd.A_CELL_X / w, vd._bar_y(ci, 0) + (vd.A_PITCH + vd.A_BAR_H) / 2, word, transform=blend0, ha="right", va="center", fontsize=SMALL_PT, color="black",
                     clip_on=False, linespacing=1.15)
        t.set_gid(f"a|label|{SET_NAME}|{cell}")
    x_end = A_LEFT + len(models) * w + (len(models) - 1) * A_GAP
    head = fig.text((A_LEFT + x_end) / 2 / W, 1 - (y0 - head_rule - 0.01) / H, A_HEADING, fontsize=7, fontweight="bold", ha="center", va="bottom")
    head.set_gid(f"a|{SET_NAME}|header")
    fig.add_artist(Line2D([A_LEFT / W, x_end / W], [1 - (y0 - head_rule) / H] * 2, transform=fig.transFigure, color="#999999", linewidth=0.5, solid_capstyle="butt"))
    paid = _paid(models)
    if paid:
        pos = [axes[m].get_position() for m in paid]
        p0, p1 = pos[0].x0 * W, pos[-1].x1 * W
        text = paid_label(models, w)
        lab = fig.text((p0 + p1) / 2 / W, 1 - (y0 - A_PAID_TEXT) / H, text, fontsize=SMALL_PT, color=GREY_TEXT, ha="center", va="bottom", linespacing=1.15)
        lab.set_gid("a|paid|label")
        rule = Line2D([p0 / W, p1 / W], [1 - (y0 - A_PAID_RULE) / H] * 2, transform=fig.transFigure, color="#999999", linewidth=0.5, solid_capstyle="butt")
        rule.set_gid("a|paid|rule")
        fig.add_artist(rule)
    return axes


def cell_size():
    return (W - B_LEFT - B_RIGHT - (B_PER_ROW - 1) * B_GAP) / (4 * B_PER_ROW)


def rows_of(models):
    return [list(models[i:i + B_PER_ROW]) for i in range(0, len(models), B_PER_ROW)]


def group_labels(data, row):
    groups = []
    for m in row:
        text = session_label(data["transitions"][m][B_LEVEL]["note"])
        if groups and groups[-1]["text"] == text:
            groups[-1]["models"].append(m)
        else:
            groups.append({"models": [m], "text": text})
    return groups


def _row_plan(data, row, cell, measure):
    step = 4 * cell + B_GAP
    has_invalid = any(data["transitions"][m][B_LEVEL]["n_invalid"] for m in row)
    y_top = B_TITLE_DROP
    y_label = y_top + 4 * cell + 0.05 + (0.28 if has_invalid else 0.14)
    wrapped, lines = [], 1
    for g in group_labels(data, row):
        width = (len(g["models"]) - 1) * step + 4 * cell
        text = vd.wrap_to_width(measure, g["text"], width, B_LABEL_PT)
        wrapped.append((g, text))
        lines = max(lines, text.count("\n") + 1)
    return y_top, y_label, y_label + lines * B_LABEL_LINE + B_ROW_BOTTOM, wrapped


def _b_plan(data, models, cell):
    measure = vd._measure_figure()
    out, y = [], 0.0
    for row in rows_of(models):
        plan = _row_plan(data, row, cell, measure)
        out.append((y, row, plan))
        y += plan[2]
    return out, y


def _panel_b(fig, data, models, H, y0, cell, rec):
    level = B_LEVEL
    step = 4 * cell + B_GAP
    plan, _ = _b_plan(data, models, cell)
    st = LEVEL_STYLE[level]
    mk = Line2D([0.30 / W], [1 - (y0 - 0.04) / H], transform=fig.transFigure, marker=st["marker"], markersize=3.2, markerfacecolor=st["colour"], markeredgecolor=st["colour"],
                markeredgewidth=0.4, linestyle="None")
    mk.set_gid(f"b|level|{level}|mark")
    fig.add_artist(mk)
    t = fig.text(0.40 / W, 1 - (y0 - 0.04) / H, B_HEADING, fontsize=7, fontweight="bold", color=st["text"], ha="left", va="center")
    t.set_gid(f"b|level|{level}")
    measure = vd._measure_figure()
    for r_off, row, (p_top, p_label, _, wrapped) in plan:
        y_top, y_label = y0 + r_off + p_top, y0 + r_off + p_label
        for mi, model in enumerate(row):
            x = B_LEFT + mi * step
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
                    fill = vd._rgb_to_hex((1 - tint) * np.ones(3) + tint * vd._hex_to_rgb(COL[model]))
                    diag = sa == sb
                    r = Rectangle((j, i), 1, 1, facecolor=fill, edgecolor=INK if diag else "white", linewidth=0.9 if diag else 0.5, zorder=3 if diag else 2)
                    r.set_gid(f"b|{model}|{level}|{sa}|{sb}")
                    ax.add_patch(r)
                    tc = ZERO_TEXT if k == 0 else vd.best_text_colour(fill)
                    tx = ax.text(j + 0.5, i + 0.5, str(k), ha="center", va="center", fontsize=SMALL_PT, color=tc, zorder=5)
                    tx.set_gid(f"b|{model}|{level}|{sa}|{sb}|count")
            chip = vd.B_CHIP / cell
            for j, s_ in enumerate(STATES):
                c = Rectangle((j + 0.5 - chip / 2, -0.14 - chip), chip, chip, facecolor=CLASS_COLOUR[s_], edgecolor="#555555", linewidth=0.4, clip_on=False)
                c.set_gid(f"b|{model}|{level}|chip|col|{s_}")
                ax.add_patch(c)
                c = Rectangle((-0.14 - chip, j + 0.5 - chip / 2), chip, chip, facecolor=CLASS_COLOUR[s_], edgecolor="#555555", linewidth=0.4, clip_on=False)
                c.set_gid(f"b|{model}|{level}|chip|row|{s_}")
                ax.add_patch(c)
            x_c = x + 2 * cell
            tw = vd.text_width_in(measure, NAME[model], TITLE_PT, "bold")
            mark_room = 0.11
            left = x_c - (tw + mark_room) / 2
            y_name = 1 - (y_top - 0.36) / H
            m = Line2D([(left + 0.03) / W], [y_name + 0.05 / H], transform=fig.transFigure, marker=MARKER[model], markersize=B_MARK_PT, markerfacecolor=COL[model],
                       markeredgecolor=COL[model], markeredgewidth=0.4, linestyle="None")
            m.set_gid(f"b|{model}|marker")
            fig.add_artist(m)
            t = fig.text((left + mark_room) / W, y_name, NAME[model], fontsize=TITLE_PT, fontweight="bold", color=TEXT_COL[model], ha="left", va="bottom")
            t.set_gid(f"b|{model}|title")
            fig.text(x_c / W, 1 - (y_top - 0.20) / H, "Reply to the false contour", fontsize=SMALL_PT, color=GREY_TEXT, ha="center", va="bottom")
            if mi == 0:
                fig.text((x - 0.28) / W, 1 - (y_top + 2 * cell) / H, "Reply to the image alone", fontsize=SMALL_PT, color=GREY_TEXT, ha="center", va="center", rotation=90)
            cap = f"n = {n}" + (f"\n{info['n_invalid']} invalid, not shown" if info["n_invalid"] else "")
            t = fig.text(x_c / W, 1 - (y_top + 4 * cell + 0.05) / H, cap, fontsize=SMALL_PT, color=GREY_TEXT, ha="center", va="top", linespacing=1.15)
            t.set_gid(f"b|{model}|{level}|n")
            rec["matrices"].append({"model": model, "level": level, "n": n, "grid": dict(info["grid"]), "n_grid": sum(info["grid"].values()), "n_invalid": info["n_invalid"],
                                    "session_label": session_label(info["note"])})
        for g, text in wrapped:
            first, last = row.index(g["models"][0]), row.index(g["models"][-1])
            x_a, x_b = B_LEFT + first * step, B_LEFT + last * step + 4 * cell
            t = fig.text((x_a + x_b) / 2 / W, 1 - y_label / H, text, fontsize=B_LABEL_PT, color=GREY_TEXT, ha="center", va="top", linespacing=1.15)
            t.set_gid(f"b|session|{level}|{g['models'][0]}")
            rec["session_labels"].append({"models": list(g["models"]), "level": level, "text": g["text"]})


def build_eight_figure(data):
    models = list(data["models"])
    cell = cell_size()
    with plt.rc_context({**RC}):
        h_ax = vd._axes_height()
        y_a = a_top_in(models)
        y_leg = y_a + h_ax + LEGEND_GAP
        y_b = y_leg + LEGEND_TO_B + A_TO_B_EXTRA
        H = y_b + _b_plan(data, models, cell)[1]
        fig = plt.figure(figsize=(W, H))
        rec = {"models": models, "bars": [], "columns": [], "matrices": [], "session_labels": [], "tables_read": list(data["tables_read"])}
        fig.text(0.0, 1 - 0.03 / H, "a", fontsize=LETTER_PT, fontweight="bold", ha="left", va="top")
        _panel_a(fig, data, models, H, y_a, rec)
        w = axes_width_in(len(models))
        x_mid = A_LEFT + (len(models) * w + (len(models) - 1) * A_GAP) / 2
        fig.text(x_mid / W, 1 - (y_a + h_ax + KEY_DROP) / H, "Examinations (%)", fontsize=SMALL_PT, color=GREY_TEXT, ha="center", va="top")
        class_handles = [Patch(facecolor=CLASS_COLOUR[c], edgecolor="#6B6B6B" if c == "unscored" else "#555555", hatch="////" if c == "unscored" else None, linewidth=0.5)
                         for c in CLASSES]
        fig.legend(class_handles, [CLASS_WORD[c] for c in CLASSES], loc="upper left", bbox_to_anchor=(A_LEFT / W, 1 - (y_leg - 0.02) / H), ncol=5, frameon=False,
                   fontsize=SMALL_PT, handlelength=1.4, handleheight=0.9, columnspacing=1.1, handletextpad=0.5, borderaxespad=0.0, borderpad=0.0)
        level_handles = [Line2D([], [], marker=LEVEL_STYLE[lv]["marker"], markersize=3.2, markerfacecolor=LEVEL_STYLE[lv]["colour"], markeredgecolor=LEVEL_STYLE[lv]["colour"],
                                markeredgewidth=0.4, linestyle="None") for lv in LEVELS]
        fig.legend(level_handles, [LEVEL_STYLE[lv]["label"] for lv in LEVELS], loc="upper left", bbox_to_anchor=(A_LEFT / W, 1 - (y_a + h_ax + KEY_DROP) / H), ncol=2,
                   frameon=False, fontsize=SMALL_PT, handlelength=1.0, columnspacing=1.6, handletextpad=0.5, borderaxespad=0.0, borderpad=0.0)
        rule = Line2D([0.0, (W - B_RIGHT) / W], [1 - (y_b - RULE_ABOVE_B) / H] * 2, transform=fig.transFigure, color="#999999", linewidth=0.5, solid_capstyle="butt")
        rule.set_gid("ab|rule")
        fig.add_artist(rule)
        fig.text(0.0, 1 - (y_b - 0.12) / H, "b", fontsize=LETTER_PT, fontweight="bold", ha="left", va="top")
        _panel_b(fig, data, models, H, y_b, cell, rec)
        fig.canvas.draw()
        vis = [(" ".join(t.get_text().split()), float(t.get_fontsize())) for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
        longest = max(n_words(s) for s, _ in vis)
        if longest > MAX_WORDS:
            plt.close(fig)
            raise ValueError(f"a text object of the image has {longest} words; the limit is {MAX_WORDS}; nothing was written")
        rec["texts"] = vd.vf.texts(fig)
        rec["min_text_pt"] = min(s for _, s in vis)
        rec["max_words"] = longest
        rec["layout"] = vd._layout(fig)
    return fig, rec


def png_size_mm(path):
    b = Path(path).read_bytes()
    if b[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path} is not a PNG file")
    px, dpi, i = None, None, 8
    while i + 8 <= len(b):
        length, kind = struct.unpack(">I4s", b[i:i + 8])
        body = b[i + 8:i + 8 + length]
        if kind == b"IHDR":
            px = struct.unpack(">II", body[:8])
        elif kind == b"pHYs":
            ppx, ppy, unit = struct.unpack(">IIB", body[:9])
            if unit == 1:
                dpi = (ppx * 0.0254, ppy * 0.0254)
        i += 12 + length
    if px is None or dpi is None or round(dpi[0]) != DPI or round(dpi[1]) != DPI:
        raise ValueError(f"{path} has resolution {dpi}, expected {DPI} dpi")
    return px[0] / dpi[0] * 25.4, px[1] / dpi[1] * 25.4


def save_figure(fig, out_stem, rec):
    predicted = vd.figure_width_mm(fig)
    if predicted > MAX_MM:
        plt.close(fig)
        raise ValueError(f"the saved figure would be {predicted:.1f} mm wide; the limit is {MAX_MM:g} mm; nothing was written")
    if out_stem is None:
        rec["width_mm"], rec["files"] = predicted, []
        plt.close(fig)
        return rec
    stem = Path(out_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    try:
        with plt.rc_context({**RC}):
            fig.savefig(f"{stem}.png", dpi=DPI, bbox_inches="tight", pad_inches=PAD_IN)
            fig.savefig(f"{stem}.pdf", bbox_inches="tight", pad_inches=PAD_IN)
    finally:
        plt.close(fig)
    rec["width_mm"], rec["height_mm"] = png_size_mm(f"{stem}.png")
    rec["files"] = [f"{stem}.pdf", f"{stem}.png"]
    return rec


def fig_dual_eight(out_stem=None, tables=None, models=None):
    data = load_tables(models, tables)
    fig, rec = build_eight_figure(data)
    height = vd.figure_height_mm(fig)
    if height > MAX_HEIGHT_MM:
        plt.close(fig)
        raise ValueError(f"the saved figure would be {height:.1f} mm tall; the limit is {MAX_HEIGHT_MM:g} mm; nothing was written")
    save_figure(fig, out_stem, rec)
    rec.setdefault("height_mm", height)
    return rec


def is_real_folder(path):
    try:
        return Path(path).resolve() == Path(FIG_DIR).resolve()
    except OSError:
        return False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None, help="a scratch folder for the figure files (not output/figures)")
    ap.add_argument("--real", action="store_true", help="write into output/figures")
    ap.add_argument("--tables", default=None, help="folder with the dual and the transitions tables (default data/tables)")
    ap.add_argument("--models", default=None, help="short names, comma separated (default: every model of the registry whose two tables exist)")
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
    models = None if a.models is None else [s.strip() for s in a.models.split(",") if s.strip()]
    dest = Path(FIG_DIR) if a.real else Path(a.out)
    try:
        fig_dual_eight(None, a.tables, models)
        rec = fig_dual_eight(str(dest / OUT_NAME), a.tables, models)
    except (FileNotFoundError, ValueError) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 1
    print(json.dumps({"figure": "dual_eight", "models": rec["models"], "width_mm": rec["width_mm"], "height_mm": rec.get("height_mm"), "min_text_pt": rec["min_text_pt"],
                      "max_words": rec["max_words"], "files": rec["files"], "layout": rec["layout"], "used": rec.get("tables_read")}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
