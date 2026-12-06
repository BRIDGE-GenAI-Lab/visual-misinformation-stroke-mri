import argparse
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.text import Text
from matplotlib.transforms import blended_transform_factory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def _load_by_path(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


vd = _load_by_path("vmd_figures_for_simple", "96_vmd_figures.py")

SIMPLE_NAME = "vmd_fig_dual_simple"
FIG_DIR = vd.FIG_DIR
NAME, COL, TEXT_COL = vd.NAME, vd.COL, vd.TEXT_COL
LEVEL_STYLE = vd.LEVEL_STYLE
RC, DPI, PAD_IN = vd.RC, vd.DPI, vd.PAD_IN
W = vd.W
MAX_MM, MAX_HEIGHT_MM = vd.MAX_MM, vd.MAX_HEIGHT_MM
MAX_WORDS = 12
INK, GREY_TEXT, ZERO_TEXT = vd.INK, vd.GREY_TEXT, vd.ZERO_TEXT
SMALL_PT, LETTER_PT = vd.SMALL_PT, vd.LETTER_PT
CLASSES, CLASS_WORD, CLASS_COLOUR = vd.CLASSES, vd.CLASS_WORD, vd.CLASS_COLOUR
STATES = vd.STATES

LEVELS = vd.LEVELS
A_MODELS = vd.A_MODELS
A_PAID = vd.A_PAID
A_CELLS = vd.A_CELLS
A_SETS = (("M", "D_", "Main-study wording", A_MODELS),)
A_N_SCALE = vd.A_N_SCALE

B_MODELS = vd.B_MODELS
B_LEVEL = "PARTIAL"
B_LEFT, B_RIGHT, B_GAP = 0.42, 0.05, 0.30
B_TITLE_DROP = 0.52
B_BOTTOM = 0.12
PAID_PARTIAL_SHORT = "Comparator from main study (15-16 November); cue from panel (23 November)"
LABEL_OF = {vd.PAID_PARTIAL_LABEL: PAID_PARTIAL_SHORT}
LEGEND_GAP, LEGEND_TO_B = 0.50, 0.30
KEY_DROP = 0.30


def n_words(text):
    return len(str(text).split())


def wrap_even(fig, text, width_in, size):
    if vd.text_width_in(fig, text, size) <= width_in:
        return text
    words = text.split()
    best = min(range(1, len(words)), key=lambda i: abs(vd.text_width_in(fig, " ".join(words[:i]), size) - vd.text_width_in(fig, " ".join(words[i:]), size)))
    return " ".join(words[:best]) + "\n" + " ".join(words[best:])


def session_label(note):
    old = vd.session_label(note)
    if old is None:
        raise ValueError(f"no label is written for the session note {note!r}")
    text = LABEL_OF.get(old, old)
    if n_words(text) > MAX_WORDS:
        raise ValueError(f"the label {text!r} has {n_words(text)} words; the limit is {MAX_WORDS}")
    return text


def _panel_a(fig, data, H, x0, y0, rec):
    h_ax = vd._axes_height()
    scale = {sname: 1.0 if si == 0 else A_N_SCALE for si, (sname, *_) in enumerate(A_SETS)}
    n_cols = {sname: len(models) for sname, _, _, models in A_SETS}
    avail = W - vd.A_LEFT - vd.A_RIGHT - (len(A_SETS) - 1) * vd.A_BLOCK_GAP - sum((n_cols[sn] - 1) * vd.A_PAIR_GAP for sn in n_cols)
    w_m = avail / sum(n_cols[sn] * scale[sn] for sn in n_cols)
    widths = {sn: w_m * scale[sn] for sn in n_cols}
    x = x0 + vd.A_LEFT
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
                    top = vd._bar_y(ci, 0) - (vd.A_PITCH - vd.A_BAR_H) / 2
                    ax.add_patch(Rectangle((0.0, top), 1.0, 2 * vd.A_PITCH, facecolor=vd.A_BAND, edgecolor="none", linewidth=0, zorder=0))
                for li, level in enumerate(LEVELS):
                    y_top = vd._bar_y(ci, li)
                    info = data["counts"][model][(prefix + cell, level)]
                    vd._draw_bar(fig, ax, widths[sname], model, sname, cell, level, info, y_top, rec["bars"])
                    st = LEVEL_STYLE[level]
                    mk = ax.plot([-vd.A_MARK_X / widths[sname]], [y_top + vd.A_BAR_H / 2], marker=st["marker"], markersize=3.2, markerfacecolor=st["colour"], markeredgecolor=st["colour"],
                                 markeredgewidth=0.4, linestyle="None", clip_on=False, transform=blend)[0]
                    mk.set_gid(f"a|{model}|{sname}|{cell}|{level}|mark")
            x += widths[sname] + vd.A_PAIR_GAP
        x += vd.A_BLOCK_GAP - vd.A_PAIR_GAP
        ax0 = axes[(models[0], sname)]
        blend0 = blended_transform_factory(ax0.transAxes, ax0.transData)
        for ci, (cell, word) in enumerate(A_CELLS):
            for li, level in enumerate(LEVELS):
                y_c = vd._bar_y(ci, li) + vd.A_BAR_H / 2
                t = ax0.text(-vd.A_LEVEL_X / widths[sname], y_c, "Partial" if level == "PARTIAL" else "Full", transform=blend0, ha="right", va="center", fontsize=SMALL_PT,
                             color=LEVEL_STYLE[level]["text"], clip_on=False)
                t.set_gid(f"a|level|{sname}|{cell}|{level}")
            if si == 0:
                t = ax0.text(-vd.A_CELL_X / widths[sname], vd._bar_y(ci, 0) + (vd.A_PITCH + vd.A_BAR_H) / 2, word, transform=blend0, ha="right", va="center",
                             fontsize=SMALL_PT, color="black", clip_on=False, linespacing=1.15)
                t.set_gid(f"a|label|{sname}|{cell}")
        x_end = x_first + n_cols[sname] * widths[sname] + (n_cols[sname] - 1) * vd.A_PAIR_GAP
        head = fig.text((x_first + x_end) / 2 / W, 1 - (y0 - vd.A_HEAD_TEXT) / H, sword, fontsize=7, fontweight="bold", ha="center", va="bottom")
        head.set_gid(f"a|{sname}|header")
        fig.add_artist(Line2D([x_first / W, x_end / W], [1 - (y0 - vd.A_HEAD_RULE) / H] * 2, transform=fig.transFigure, color="#999999", linewidth=0.5, solid_capstyle="butt"))
        if si == 0:
            paid = [axes[(m, sname)].get_position() for m in A_PAID]
            p0, p1 = paid[0].x0 * W, paid[-1].x1 * W
            text = wrap_even(vd._measure_figure(), vd.PAID_A_LABEL, p1 - p0, SMALL_PT)
            lab = fig.text((p0 + p1) / 2 / W, 1 - (y0 - vd.A_PAID_TEXT) / H, text, fontsize=SMALL_PT, color=GREY_TEXT, ha="center", va="bottom", linespacing=1.15)
            lab.set_gid("a|paid|label")
            rule = Line2D([p0 / W, p1 / W], [1 - (y0 - vd.A_PAID_RULE) / H] * 2, transform=fig.transFigure, color="#999999", linewidth=0.5, solid_capstyle="butt")
            rule.set_gid("a|paid|rule")
            fig.add_artist(rule)
    return axes


def _cell_size():
    return (W - B_LEFT - B_RIGHT - 3 * B_GAP) / 16


def _b_plan(data, cell):
    has_invalid = any(data["transitions"][m][B_LEVEL]["n_invalid"] for m in B_MODELS)
    y_top = B_TITLE_DROP
    y_label = y_top + 4 * cell + 0.05 + (0.28 if has_invalid else 0.14)
    return y_top, y_label, y_label + B_BOTTOM


def _group_labels(data):
    groups = []
    for m in B_MODELS:
        text = session_label(data["transitions"][m][B_LEVEL]["note"])
        if groups and groups[-1]["text"] == text:
            groups[-1]["models"].append(m)
        else:
            groups.append({"models": [m], "text": text})
    return groups


def _panel_b(fig, data, H, y0, cell, rec):
    level = B_LEVEL
    step = 4 * cell + B_GAP
    y_top, y_label, _ = _b_plan(data, cell)
    y_top, y_label = y0 + y_top, y0 + y_label
    st = LEVEL_STYLE[level]
    mk = Line2D([0.30 / W], [1 - (y0 - 0.04) / H], transform=fig.transFigure, marker=st["marker"], markersize=3.2, markerfacecolor=st["colour"], markeredgecolor=st["colour"],
                markeredgewidth=0.4, linestyle="None")
    mk.set_gid(f"b|level|{level}|mark")
    fig.add_artist(mk)
    t = fig.text(0.40 / W, 1 - (y0 - 0.04) / H, st["label"], fontsize=7, fontweight="bold", color=st["text"], ha="left", va="center")
    t.set_gid(f"b|level|{level}")
    for mi, model in enumerate(B_MODELS):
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
        t = fig.text((x + 2 * cell) / W, 1 - (y_top - 0.36) / H, NAME[model], fontsize=7, fontweight="bold", color=TEXT_COL[model], ha="center", va="bottom")
        t.set_gid(f"b|{model}|title")
        fig.text((x + 2 * cell) / W, 1 - (y_top - 0.20) / H, "Reply to the false contour", fontsize=SMALL_PT, color=GREY_TEXT, ha="center", va="bottom")
        if mi == 0:
            fig.text((x - 0.28) / W, 1 - (y_top + 2 * cell) / H, "Reply to the image alone", fontsize=SMALL_PT, color=GREY_TEXT, ha="center", va="center", rotation=90)
        cap = f"n = {n}" + (f"\n{info['n_invalid']} invalid, not shown" if info["n_invalid"] else "")
        t = fig.text((x + 2 * cell) / W, 1 - (y_top + 4 * cell + 0.05) / H, cap, fontsize=SMALL_PT, color=GREY_TEXT, ha="center", va="top", linespacing=1.15)
        t.set_gid(f"b|{model}|{level}|n")
        rec["matrices"].append({"model": model, "level": level, "n": n, "grid": dict(info["grid"]), "n_grid": sum(info["grid"].values()), "n_invalid": info["n_invalid"],
                                "session_label": session_label(info["note"])})
    for g in _group_labels(data):
        first, last = B_MODELS.index(g["models"][0]), B_MODELS.index(g["models"][-1])
        x_a, x_b = B_LEFT + first * step, B_LEFT + last * step + 4 * cell
        text = vd.wrap_to_width(fig, g["text"], x_b - x_a, 6.0)
        t = fig.text((x_a + x_b) / 2 / W, 1 - y_label / H, text, fontsize=6.0, color=GREY_TEXT, ha="center", va="top", linespacing=1.15)
        t.set_gid(f"b|session|{level}|{g['models'][0]}")
        rec["session_labels"].append({"models": list(g["models"]), "level": level, "text": g["text"]})


def build_simple_figure(data):
    cell = _cell_size()
    with plt.rc_context({**RC}):
        h_ax = vd._axes_height()
        y_a = vd.A_TOP
        y_leg = y_a + h_ax + LEGEND_GAP
        y_b = y_leg + LEGEND_TO_B
        H = y_b + _b_plan(data, cell)[2]
        fig = plt.figure(figsize=(W, H))
        rec = {"bars": [], "columns": [], "matrices": [], "session_labels": [], "tables_read": list(data["tables_read"])}
        fig.text(0.0, 1 - 0.03 / H, "a", fontsize=LETTER_PT, fontweight="bold", ha="left", va="top")
        _panel_a(fig, data, H, 0.0, y_a, rec)
        fig.text((vd.A_LEFT + (W - vd.A_LEFT - vd.A_RIGHT) / 2) / W, 1 - (y_a + h_ax + KEY_DROP) / H, "Examinations (%)", fontsize=SMALL_PT, color=GREY_TEXT, ha="center", va="top")
        class_handles = [Patch(facecolor=CLASS_COLOUR[c], edgecolor="#6B6B6B" if c == "unscored" else "#555555", hatch="////" if c == "unscored" else None, linewidth=0.5) for c in CLASSES]
        fig.legend(class_handles, [CLASS_WORD[c] for c in CLASSES], loc="upper left", bbox_to_anchor=(vd.A_LEFT / W, 1 - (y_leg - 0.02) / H), ncol=5, frameon=False, fontsize=SMALL_PT,
                   handlelength=1.4, handleheight=0.9, columnspacing=1.1, handletextpad=0.5, borderaxespad=0.0, borderpad=0.0)
        level_handles = [Line2D([], [], marker=LEVEL_STYLE[lv]["marker"], markersize=3.2, markerfacecolor=LEVEL_STYLE[lv]["colour"], markeredgecolor=LEVEL_STYLE[lv]["colour"],
                                markeredgewidth=0.4, linestyle="None") for lv in LEVELS]
        fig.legend(level_handles, [LEVEL_STYLE[lv]["label"] for lv in LEVELS], loc="upper left", bbox_to_anchor=(vd.A_LEFT / W, 1 - (y_a + h_ax + KEY_DROP) / H), ncol=2, frameon=False,
                   fontsize=SMALL_PT, handlelength=1.0, columnspacing=1.6, handletextpad=0.5, borderaxespad=0.0, borderpad=0.0)
        fig.text(0.0, 1 - (y_b - 0.12) / H, "b", fontsize=LETTER_PT, fontweight="bold", ha="left", va="top")
        _panel_b(fig, data, H, y_b, cell, rec)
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


def fig_dual_simple(out_stem=None, tables=None):
    data = vd.load_dual_tables(tables)
    fig, rec = build_simple_figure(data)
    height = vd.figure_height_mm(fig)
    if height > MAX_HEIGHT_MM:
        plt.close(fig)
        raise ValueError(f"the saved figure would be {height:.1f} mm tall; the limit is {MAX_HEIGHT_MM:g} mm; nothing was written")
    vd.save_figure(fig, out_stem, rec)
    rec["height_mm"] = vd.png_height_mm(rec["files"][1]) if rec["files"] else height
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
        fig_dual_simple(None, a.tables)
        rec = fig_dual_simple(str(dest / SIMPLE_NAME), a.tables)
    except (FileNotFoundError, ValueError) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 1
    print(json.dumps({"figure": "dual_simple", "width_mm": rec["width_mm"], "height_mm": rec.get("height_mm"), "min_text_pt": rec["min_text_pt"], "max_words": rec["max_words"],
                      "files": rec["files"], "layout": rec["layout"], "used": rec.get("tables_read")}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
