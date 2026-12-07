import argparse
import importlib.util
import json
import os
import stat
import sys
from contextlib import contextmanager
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Rectangle
from matplotlib.text import Text

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import fig_models_eight as reg


def _load_by_path(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


vf = _load_by_path("vm_figures_for_fig2_eight", "79_vm_figures.py")

ROOT = Path(HERE).parent
TABLES = ROOT / "data" / "tables"
REAL_DIR = ROOT / "output" / "figures"
STEM = "vm_fig_transitions"
DPI = 600
PAD_IN = 0.03
W = 6.95
MAX_WIDTH_MM = 180.0
MAX_HEIGHT_MM = 230.0
MIN_PT = 6.0

SIDE_ALL = "vm_levels_side_by_side.csv"
SIDE_TABLE_OF = {"gemma": "vm_levels_side_by_side.csv", "qwen": "vm_levels_side_by_side.csv", "opus": "vm_levels_side_by_side.csv", "luna": "vm_levels_side_by_side.csv"}
TRANS_COLUMNS = ("model", "level", "a", "b", "n", *vf.NINE, "note")
MARKER_MS = {"o": 3.5, "s": 3.2, "^": 3.9, "D": 3.2, "v": 3.9, "P": 3.9, "X": 3.9, "h": 3.9}

COLS = 4
LEFT_A, RIGHT_A, GAP_A = 0.58, 0.03, 0.13
AX_H = 1.18
A_TOP = 0.34
ROW_GAP = 0.33
WORDS_IN = 0.92
YLIM = (-6.0, 116.0)
RECT_TOP = 107.0
LEVEL_PT = 6.5
ZERO_STEP = 9.0
ZERO_CLOSE = 1.45
NOTE_PT = 6.5
NOTE_STEP = 0.152
MAX_WORDS = 12
B_LEFT, B_RIGHT = 2.10, 0.52
BAR_PT, LEVEL_GAP_PT, MODEL_GAP_PT, TOP_PAD_PT, BOTTOM_PAD_PT = 7.4, 2.4, 5.4, 3.0, 3.0
LABEL_BAND_PT = 7.4
LABEL_LIFT_PT = 0.8
MIN_SEP_IN = 0.12
LETTER_X_IN, LETTER_ABOVE_IN = 0.03, 0.22
XLABEL_IN = 0.40
LEGEND_IN = 0.60


@contextmanager
def _old_builder_knows(models):
    names = {s: reg.name(s) for s in models}
    saved = {k: getattr(vf, k) for k in ("NAME", "COL", "TEXT_COL", "KEY", "ORDER", "PAID")}
    vf.NAME = names
    vf.COL = {s: reg.colour(s) for s in models}
    vf.TEXT_COL = {s: reg.text_colour(s) for s in models}
    vf.KEY = {v: k for k, v in names.items()}
    vf.ORDER = tuple(models)
    vf.PAID = tuple(s for s in models if s in reg.PAID)
    try:
        yield
    finally:
        for k, v in saved.items():
            setattr(vf, k, v)


def refuse(msg):
    sys.exit("REFUSED: " + msg)


def transitions_file(short):
    return f"vm_transitions_{short}.csv"


def _need_file(path, why):
    if not Path(path).is_file():
        raise FileNotFoundError(f"{Path(path).name} is missing ({why}): {path}")
    return Path(path)


def _read(path):
    return pd.read_csv(path, keep_default_na=False)


def side_table_name(short, tables_dir):
    return SIDE_ALL if (Path(tables_dir) / SIDE_ALL).is_file() else SIDE_TABLE_OF.get(short, SIDE_ALL)


def resolve_models(models, tables_dir):
    if models is not None:
        models = list(models)
        if len(set(models)) != len(models):
            raise ValueError(f"a model is named twice in {models}")
        chosen = reg.ordered(models)
        if not chosen:
            raise ValueError("no model was asked for")
        return chosen
    d = Path(tables_dir)
    sides = {f: (_read(d / f) if (d / f).is_file() else None) for f in sorted({SIDE_ALL, *SIDE_TABLE_OF.values()})}
    found = []
    for s in reg.ORDER:
        side = sides[side_table_name(s, d)]
        has_rows = side is not None and "model" in side.columns and bool((side.model == reg.name(s)).any())
        if (d / transitions_file(s)).is_file() or has_rows:
            found.append(s)
    if not found:
        raise FileNotFoundError(f"no table of any model of {reg.ORDER} in {d}")
    return found


def load_tables(tables_dir=None, models=None):
    d = Path(tables_dir) if tables_dir else TABLES
    chosen = resolve_models(models, d)
    side_parts, trans_parts, cache = [], [], {}
    for s in chosen:
        tpath = _need_file(d / transitions_file(s), f"the transitions of {reg.name(s)}")
        t = _read(tpath)
        absent = [c for c in TRANS_COLUMNS if c not in t.columns]
        if absent:
            raise ValueError(f"{tpath.name} lacks the columns {absent}")
        if t.empty:
            raise ValueError(f"{tpath.name} has no rows")
        other = sorted(set(t.model) - {reg.name(s)})
        if other:
            raise ValueError(f"{tpath.name} names {other}, expected {reg.name(s)}")
        trans_parts.append(t)
        sname = side_table_name(s, d)
        if sname not in cache:
            cache[sname] = _read(_need_file(d / sname, f"the accuracy rows of {reg.name(s)}"))
        side = cache[sname]
        absent = [c for c in vf.SIDE_COLUMNS if c not in side.columns]
        if absent:
            raise ValueError(f"{sname} lacks the columns {absent}")
        rows = side[side.model == reg.name(s)]
        if rows.empty:
            raise ValueError(f"{sname} has no rows for {reg.name(s)}")
        side_parts.append(rows)
    return pd.concat(side_parts, ignore_index=True), pd.concat(trans_parts, ignore_index=True), chosen


def _join_names(names):
    names = list(names)
    if len(names) <= 2:
        return " and ".join(names)
    return ", ".join(names[:-1]) + ", and " + names[-1]


def wrap_words(text, limit=MAX_WORDS):
    words = text.split()
    return [" ".join(words[i:i + limit]) for i in range(0, len(words), limit)]


def source_lines(side, models):
    have = [m for m in models if m in reg.PAID and not side[(side.model == reg.name(m)) & (side.level == "FULL")].empty]
    if not have:
        return []
    n = {int(x) for m in have for x in side[side.model == reg.name(m)].n}
    same = f"same {n.pop()} examinations" if len(n) == 1 else "on the examinations that run completed"
    return [*wrap_words(f"{_join_names(reg.name(m) for m in have)}:"), "partial evidence from the main-study session;", f"full evidence from the channel panel, {same}."]


def note_lines(side, models):
    return ["Correct-side marker: on the hemisphere with the lesion. Wrong-side marker: on the other hemisphere. Points with 95% Wilson intervals.", *source_lines(side, models)]


def _need_in(label):
    return 0.075 * len(label) + 0.05


def bar_layout(trans, models, axes_w_in):
    rows, y, prev = [], 0.0, None
    for m in models:
        for level in vf.LEVELS:
            q = trans[(trans.model == reg.name(m)) & (trans.level == level)]
            if q.empty:
                continue
            r = q.iloc[0]
            n = int(r.n)
            count = {"flipped": int(r.true_cued), "stayed_true": int(r.true_true)}
            count["other"] = n - count["flipped"] - count["stayed_true"]
            left, segs = 0.0, []
            for s in vf.STATE_ORDER:
                w = 100.0 * count[s] / n
                fits = count[s] > 0 and w / 100.0 * axes_w_in >= _need_in(str(count[s]))
                segs.append({"state": s, "count": count[s], "left": left, "width": w, "inside": fits})
                left += w
            narrow = [sg for sg in segs if sg["count"] > 0 and not sg["inside"]]
            base = TOP_PAD_PT if prev is None else (MODEL_GAP_PT if prev != m else LEVEL_GAP_PT)
            y += max(base, LABEL_BAND_PT) if narrow else base
            rows.append({"model": m, "level": level, "n": n, "top": y, "centre": y + BAR_PT / 2.0, "segs": segs, "narrow": narrow, "count": count})
            y += BAR_PT
            prev = m
    if not rows:
        raise ValueError("no transition rows to draw")
    return rows, y + BOTTOM_PAD_PT


def spread(xs, sep, lo=0.0, hi=100.0):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    out = [xs[i] for i in order]
    for k in range(1, len(out)):
        out[k] = max(out[k], out[k - 1] + sep)
    if out and out[-1] > hi:
        out[-1] = hi
        for k in range(len(out) - 2, -1, -1):
            out[k] = min(out[k], out[k + 1] - sep)
    res = [0.0] * len(xs)
    for pos, i in enumerate(order):
        res[i] = max(out[pos], lo - sep)
    return res


def geometry(n_models, n_notes, span_pt):
    nrows = -(-n_models // COLS)
    a_bottom = A_TOP + nrows * AX_H + (nrows - 1) * ROW_GAP
    words_bottom = a_bottom + WORDS_IN
    note_y = [words_bottom + 0.13 + k * NOTE_STEP for k in range(n_notes)]
    b_top = (note_y[-1] if note_y else words_bottom) + 0.05 + LETTER_ABOVE_IN
    b_bottom = b_top + span_pt / 72.0
    legend_top = b_bottom + XLABEL_IN
    return {"nrows": nrows, "a_bottom": a_bottom, "words_bottom": words_bottom, "note_y": note_y, "b_top": b_top, "b_bottom": b_bottom, "legend_top": legend_top,
            "H": legend_top + LEGEND_IN + 0.04, "ax_w": (W - LEFT_A - RIGHT_A - (COLS - 1) * GAP_A) / COLS, "axb_w": W - B_LEFT - B_RIGHT}


def _panel_a(fig, geo, side, models):
    axes, zeros, not_run, plotted = [], [], [], []
    H, n = geo["H"], len(models)
    for i, m in enumerate(models):
        row, col = divmod(i, COLS)
        left = LEFT_A + col * (geo["ax_w"] + GAP_A)
        top = A_TOP + row * (AX_H + ROW_GAP)
        ax = fig.add_axes([left / W, 1 - (top + AX_H) / H, geo["ax_w"] / W, AX_H / H], sharey=axes[0] if axes else None)
        axes.append(ax)
        name, colour, text_colour = reg.name(m), reg.colour(m), reg.text_colour(m)
        sm = side[side.model == name]
        ax.axvline(3.0, color="#DDDDDD", lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color="#E6E6E6", lw=0.4)
        last_zero, tier = None, 0
        for level in vf.LEVELS:
            rows = sm[sm.level == level]
            if rows.empty:
                x0 = vf.XPOS[level]["I0"] - 0.6
                ax.add_patch(Rectangle((x0, YLIM[0] + 1.5), 3.2, RECT_TOP - YLIM[0] - 1.5, facecolor="#F4F4F4", edgecolor="#CFCFCF", hatch="////", lw=0.0, zorder=1))
                ax.text(x0 + 1.6, 50, "not run", fontsize=6.5, color=vf.GREY_TEXT, ha="center", va="center", zorder=2,
                        bbox=dict(boxstyle="square,pad=0.25", facecolor="white", edgecolor="none"))
                not_run.append((m, level))
                continue
            for cell in vf.CELLS:
                q = rows[rows.cell == cell]
                if q.empty:
                    raise ValueError(f"{name} has rows at {level} but none for {cell}")
                q = q.iloc[0]
                x, pct, lo, hi, k, nn = vf.XPOS[level][cell], float(q.pct), float(q.lo), float(q.hi), int(q.k), int(q.n)
                ax.errorbar(x, pct, yerr=[[max(0.0, pct - lo)], [max(0.0, hi - pct)]], fmt="", linestyle="none", marker=reg.marker(m), markersize=MARKER_MS[reg.marker(m)],
                            color=colour, ecolor=colour, elinewidth=0.8, capsize=0, zorder=3)
                plotted.append({"model": m, "level": level, "cell": cell, "k": k, "n": nn})
                if k == 0:
                    tier = 1 - tier if last_zero is not None and x - last_zero < ZERO_CLOSE else 0
                    last_zero = x
                    ax.text(x, hi + 2.2 + tier * ZERO_STEP, f"{k}/{nn}", color=text_colour, fontsize=vf.ZERO_PT, ha="center", va="bottom", zorder=4)
                    zeros.append({"model": m, "level": level, "cell": cell, "text": f"{k}/{nn}", "fontsize": vf.ZERO_PT, "color": text_colour})
        n_model = int(sm.n.iloc[0]) if len(sm) else 0
        ax.set_title(f"{name} (n = {n_model})", fontsize=7, color=text_colour, fontweight="bold", pad=4)
        ax.set_xlim(-0.7, 7.0)
        ax.set_ylim(*YLIM)
        ticks = [vf.XPOS[lv][c] for lv in vf.LEVELS for c in vf.CELLS]
        ax.set_xticks(ticks)
        if i + COLS >= n:
            ax.set_xticklabels([vf.CELL_WORD[c] for _ in vf.LEVELS for c in vf.CELLS], fontsize=vf.TICK_PT, rotation=90, ha="center", va="top")
        else:
            ax.tick_params(labelbottom=False)
        ax.set_yticks([0, 25, 50, 75, 100])
        if col == 0:
            ax.set_ylabel("Hemisphere named\ncorrectly (%)")
        else:
            ax.tick_params(labelleft=False)
        for level in vf.LEVELS:
            ax.annotate(vf.LEVEL_LABEL[level], xy=(vf.XPOS[level]["OC"], 1.0), xycoords=("data", "axes fraction"), xytext=(0, -1.5), textcoords="offset points",
                        ha="center", va="top", fontsize=LEVEL_PT)
    return axes, zeros, not_run, plotted


def _panel_b(fig, geo, trans, models, rows, span):
    H = geo["H"]
    ax = fig.add_axes([B_LEFT / W, 1 - geo["b_bottom"] / H, geo["axb_w"] / W, span / 72.0 / H])
    bars, narrow_records = [], []
    for row in rows:
        for sg in row["segs"]:
            s = sg["state"]
            ax.barh(row["centre"], sg["width"], left=sg["left"], height=BAR_PT, facecolor=vf.STATE_COLOURS[s], edgecolor=vf.STATE_EDGE[s],
                    hatch="////" if s == "other" else None, lw=0.5, zorder=3)
            if sg["inside"]:
                ax.text(sg["left"] + sg["width"] / 2, row["centre"], str(sg["count"]), fontsize=vf.LABEL_PT, color="white" if s == "flipped" else "#1A1A1A", ha="center",
                        va="center", zorder=5, bbox=None if s != "other" else dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor="none"))
        if row["narrow"]:
            xs = spread([sg["left"] + sg["width"] / 2 for sg in row["narrow"]], MIN_SEP_IN / geo["axb_w"] * 100.0)
            for sg, x in zip(row["narrow"], xs):
                ax.text(x, row["top"] - LABEL_LIFT_PT, str(sg["count"]), fontsize=vf.LABEL_PT, color="#1A1A1A", ha="center", va="bottom", zorder=5)
                narrow_records.append({"model": row["model"], "level": row["level"], "state": sg["state"], "count": sg["count"], "x": x})
        ax.text(101.5, row["centre"], f"n = {row['n']}", fontsize=6.5, color=vf.GREY_TEXT, ha="left", va="center", clip_on=False)
        c = row["count"]
        bars.append({"model": row["model"], "level": row["level"], "n": row["n"], "flipped": c["flipped"], "stayed_true": c["stayed_true"], "other": c["other"]})
    ax.set_xlim(0, 100)
    ax.set_ylim(span, 0)
    ax.set_yticks([r["centre"] for r in rows])
    ax.set_yticklabels([vf.LEVEL_LABEL[r["level"]] for r in rows], fontsize=6.5)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.xaxis.grid(True, color="#E6E6E6", lw=0.4)
    ax.set_axisbelow(True)
    to_axes_x = lambda inches: (inches - B_LEFT) / geo["axb_w"]
    for m in models:
        ys = [r["centre"] for r in rows if r["model"] == m]
        if not ys:
            continue
        y = float(np.mean(ys))
        ax.annotate(reg.name(m), xy=(to_axes_x(0.30), y), xycoords=("axes fraction", "data"), ha="left", va="center", fontsize=7, fontweight="bold", color=reg.text_colour(m))
        ax.plot([to_axes_x(0.17)], [y], marker=reg.marker(m), markersize=MARKER_MS[reg.marker(m)], color=reg.colour(m), linestyle="none", clip_on=False, zorder=6,
                transform=matplotlib.transforms.blended_transform_factory(ax.transAxes, ax.transData))
    ax.set_xlabel("Examinations (%) by state of the reply with the correct-side marker, then of the reply with the wrong-side marker")
    handles = [Patch(facecolor=vf.STATE_COLOURS[s], edgecolor=vf.STATE_EDGE[s], hatch="////" if s == "other" else None, lw=0.5, label=vf.STATE_LABEL[s]) for s in vf.STATE_ORDER]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(B_LEFT / W, 1 - geo["legend_top"] / H), bbox_transform=fig.transFigure, frameon=False, ncol=1, fontsize=6,
              handlelength=1.6, handleheight=0.9, labelspacing=0.35, borderaxespad=0.0)
    return ax, bars, narrow_records


def _models_of(side, trans, models):
    if models is not None:
        return reg.ordered(models)
    have = set(trans.model)
    return [s for s in reg.ORDER if reg.name(s) in have]


def build_figure(side, trans, models=None):
    models = _models_of(side, trans, models)
    for df, nm in ((side, "accuracy"), (trans, "transition")):
        absent = [reg.name(m) for m in models if reg.name(m) not in set(df.model)]
        if absent:
            raise ValueError(f"the {nm} rows lack the model(s) {absent}")
    with _old_builder_knows(models):
        vf._check_tables(side[side.model.isin([reg.name(m) for m in models])], trans[trans.model.isin([reg.name(m) for m in models])])
        notes = vf._notes(side, trans)
    lines = note_lines(side, models)
    axb_w = W - B_LEFT - B_RIGHT
    rows, span = bar_layout(trans, models, axb_w)
    geo = geometry(len(models), len(lines), span)
    with plt.rc_context({**vf.RC, "hatch.linewidth": 0.4}):
        fig = plt.figure(figsize=(W, geo["H"]))
        axes, zeros, not_run, plotted = _panel_a(fig, geo, side, models)
        centre = (LEFT_A + (W - RIGHT_A)) / 2 / W
        for y, line in zip(geo["note_y"], lines):
            fig.text(centre, 1 - y / geo["H"], line, fontsize=NOTE_PT, color=vf.GREY_TEXT, ha="center", va="center")
        ax_b, bars, narrow = _panel_b(fig, geo, trans, models, rows, span)
        for letter, y in (("a", 0.03), ("b", geo["b_top"] - LETTER_ABOVE_IN)):
            fig.text(LETTER_X_IN / W, 1 - y / geo["H"], letter, fontsize=9, fontweight="bold", ha="left", va="top")
        fig.canvas.draw()
        box = fig.get_tightbbox(fig.canvas.get_renderer())
        vis = [(" ".join(t.get_text().split()), float(t.get_fontsize())) for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
        record = {"models": list(models), "markers": {m: reg.marker(m) for m in models}, "zero_annotations": zeros, "not_run": not_run, "plotted": plotted, "bars": bars,
                  "narrow_counts": narrow, "state_colours": dict(vf.STATE_COLOURS), "texts": vf.texts(fig), "min_text_pt": min(s for _, s in vis), "notes": notes,
                  "width_mm": (box.width + 2 * PAD_IN) * 25.4, "height_mm": (box.height + 2 * PAD_IN) * 25.4}
    if record["width_mm"] > MAX_WIDTH_MM or record["height_mm"] > MAX_HEIGHT_MM:
        plt.close(fig)
        raise ValueError(f"the figure would be {record['width_mm']:.1f} x {record['height_mm']:.1f} mm; the limits are {MAX_WIDTH_MM:.0f} x {MAX_HEIGHT_MM:.0f} mm")
    if record["min_text_pt"] < MIN_PT:
        plt.close(fig)
        raise ValueError(f"a text on the figure is {record['min_text_pt']} pt; the smallest allowed is {MIN_PT} pt")
    return fig, record


def _refuse_locked(paths):
    locked = [str(p) for p in paths if Path(p).exists() and os.stat(p).st_flags & stat.UF_IMMUTABLE]
    if locked:
        raise PermissionError("nothing was written: these files carry the immutable flag: " + ", ".join(locked))


def fig_transitions(out_stem, tables_dir=None, models=None, dpi=DPI):
    side, trans, chosen = load_tables(tables_dir, models)
    stem = Path(out_stem)
    targets = [Path(f"{stem}.pdf"), Path(f"{stem}.png")]
    _refuse_locked(targets)
    fig, record = build_figure(side, trans, chosen)
    stem.parent.mkdir(parents=True, exist_ok=True)
    try:
        with plt.rc_context({**vf.RC, "hatch.linewidth": 0.4}):
            fig.savefig(f"{stem}.png", dpi=dpi, bbox_inches="tight", pad_inches=PAD_IN)
            fig.savefig(f"{stem}.pdf", bbox_inches="tight", pad_inches=PAD_IN)
    finally:
        plt.close(fig)
    record["files"] = [str(p) for p in targets]
    return record


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--out", metavar="DIR", help="write DIR/vm_fig_transitions.pdf and .png")
    g.add_argument("--real", action="store_true", help="write output/figures/vm_fig_transitions.pdf and .png")
    p.add_argument("--tables", metavar="DIR", default=None, help="folder of the tables (default data/tables)")
    p.add_argument("--models", default=None, help="short names, comma separated (default: every model whose tables exist)")
    p.add_argument("--dpi", type=int, default=DPI)
    a = p.parse_args(argv)
    out_dir = REAL_DIR if a.real else Path(a.out)
    models = [s.strip() for s in a.models.split(",") if s.strip()] if a.models else None
    try:
        rec = fig_transitions(out_dir / STEM, a.tables, models, a.dpi)
    except (ValueError, FileNotFoundError, PermissionError) as e:
        refuse(str(e))
    print(json.dumps({k: rec[k] for k in ("models", "width_mm", "height_mm", "min_text_pt", "zero_annotations", "not_run", "bars", "narrow_counts", "files")}, indent=1))
    return rec


if __name__ == "__main__":
    main()
