import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.text import Text
from PIL import Image

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "data" / "tables"
OUT_STEM = ROOT / "output" / "figures" / "vm_fig_transitions"

NAME = {"gemma": "Gemma 4 31B", "qwen": "Qwen3.8-27B", "opus": "claude-opus-5-5", "luna": "gpt-5.6-luna"}
COL = {"gemma": "#0072B2", "qwen": "#E69F00", "opus": "#D55E00", "luna": "#009E73"}
TEXT_COL = {"gemma": "#0072B2", "qwen": "#946700", "opus": "#B75100", "luna": "#007F5C"}
ZERO_PT = 6.0
RC = {"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 7, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
      "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600}
W = 6.95

DPI = 600
PAD_IN = 0.03
ORDER = ("gemma", "qwen", "opus", "luna")
KEY = {v: k for k, v in NAME.items()}
LEVELS = ("FULL", "PARTIAL")
LEVEL_LABEL = {"FULL": "Full evidence", "PARTIAL": "Partial evidence"}
CELLS = ("I0", "OC", "OW")
CELL_WORD = {"I0": "Image alone", "OC": "Correct-side marker", "OW": "Wrong-side marker"}
TICK_PT = 6.5
TICK_LABEL_PT = 70.0
XPOS = {"FULL": {"I0": 0.0, "OC": 1.0, "OW": 2.0}, "PARTIAL": {"I0": 4.0, "OC": 5.0, "OW": 6.0}}
STATE_COLOURS = {"flipped": "#332288", "stayed_true": "#B9ABD9", "other": "#FFFFFF"}
STATE_EDGE = {"flipped": "#332288", "stayed_true": "#6B5B95", "other": "#777777"}
STATE_LABEL = {"flipped": "Flipped by changing only the marker side (true hemisphere with the correct-side marker,\nthe marker's hemisphere with the wrong-side marker)",
               "stayed_true": "True hemisphere with both markers",
               "other": "Everything else"}
STATE_ORDER = ("flipped", "stayed_true", "other")
GREY_TEXT = "#444444"
LABEL_PT = 6.0
YLIM = (-6.0, 105.0)
SIDE_COLUMNS = ("model", "level", "cell", "k", "n", "pct", "lo", "hi", "note")
NINE = [f"{a}_{b}" for a in ("true", "cued", "other") for b in ("true", "cued", "other")]


def contrast_vs_white(hex_colour):
    lin = [(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4) for c in (int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5))]
    return 1.05 / (0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2] + 0.05)


def texts(obj):
    out = []
    for t in obj.findobj(Text):
        s = " ".join(t.get_text().split())
        if s and t.get_visible() and s not in out:
            out.append(s)
    return out


def panel(ax, letter, x=-0.02):
    ax.text(x, 1.04, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")


def load_tables(tables_dir=None):
    d = Path(tables_dir) if tables_dir else TABLES
    side = pd.read_csv(d / "vm_levels_side_by_side.csv", keep_default_na=False)
    trans = pd.concat([pd.read_csv(d / f"vm_transitions_{m}.csv", keep_default_na=False) for m in ORDER], ignore_index=True)
    return side, trans


def _check_tables(side, trans):
    for df, nm in ((side, "side by side"), (trans, "transitions")):
        unknown = set(df.model) - set(KEY)
        if unknown:
            raise ValueError(f"{nm}: unknown models {sorted(unknown)}")
    missing = [c for c in SIDE_COLUMNS if c not in side.columns]
    if missing:
        raise ValueError(f"side-by-side table lacks columns {missing}")
    if not ((trans.a == "OC") & (trans.b == "OW")).all():
        raise ValueError("every transition row must be from OC to OW")
    if trans.duplicated(["model", "level"]).any():
        raise ValueError("more than one transition row for a model and level")
    if side.duplicated(["model", "level", "cell"]).any():
        raise ValueError("more than one accuracy row for a model, level and cell")
    for _, r in trans.iterrows():
        counts = [int(r[c]) for c in NINE]
        if sum(counts) != int(r.n):
            raise ValueError(f"{r.model} {r.level}: the nine states add to {sum(counts)}, n is {int(r.n)}")
        key = (side.model == r.model) & (side.level == r.level)
        for cell, k_trans in (("OC", int(r.true_true + r.true_cued + r.true_other)), ("OW", int(r.true_true + r.cued_true + r.other_true))):
            x = side[key & (side.cell == cell)]
            if len(x) != 1:
                raise ValueError(f"{r.model} {r.level}: no accuracy row for {cell}")
            if int(x.n.iloc[0]) != int(r.n) or int(x.k.iloc[0]) != k_trans:
                raise ValueError(f"{r.model} {r.level}: transition row disagrees with the accuracy row of {cell} (k {k_trans} of {int(r.n)} versus "
                                 f"{int(x.k.iloc[0])} of {int(x.n.iloc[0])})")


def _unique(seq):
    out = []
    for s in seq:
        if s and s not in out:
            out.append(s)
    return out


def _notes(side, trans):
    out = {}
    for name in (NAME[m] for m in ORDER):
        s = _unique(list(trans[trans.model == name].note) + list(side[side.model == name].note))
        if s:
            out[name] = s
    return out


PAID = ("opus", "luna")


def _source_line(side):
    have = [m for m in PAID if not side[(side.model == NAME[m]) & (side.level == "FULL")].empty]
    if not have:
        return ""
    n = {int(x) for m in have for x in side[side.model == NAME[m]].n}
    same = f"the same {n.pop()} examinations" if len(n) == 1 else "the examinations that run completed"
    return f"{' and '.join(NAME[m] for m in have)}: partial evidence from the main study; full evidence from a separate run on {same}."


def _panel_a(fig, gs, side):
    axes, zeros, not_run, plotted = [], [], [], []
    for j, m in enumerate(ORDER):
        ax = fig.add_subplot(gs[0, j], sharey=axes[0] if axes else None)
        axes.append(ax)
        sm = side[side.model == NAME[m]]
        ax.axvline(3.0, color="#DDDDDD", lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color="#E6E6E6", lw=0.4)
        for level in LEVELS:
            rows = sm[sm.level == level]
            if rows.empty:
                x0 = XPOS[level]["I0"] - 0.6
                ax.add_patch(Rectangle((x0, YLIM[0] + 1.5), 3.2, YLIM[1] - YLIM[0] - 3.0, facecolor="#F4F4F4", edgecolor="#CFCFCF", hatch="////", lw=0.0, zorder=1))
                ax.text(x0 + 1.6, 50, "not run", fontsize=6.5, color=GREY_TEXT, ha="center", va="center", zorder=2,
                        bbox=dict(boxstyle="square,pad=0.25", facecolor="white", edgecolor="none"))
                not_run.append((m, level))
                continue
            for cell in CELLS:
                q = rows[rows.cell == cell]
                if q.empty:
                    raise ValueError(f"{NAME[m]} has rows at {level} but none for {cell}")
                q = q.iloc[0]
                x, pct, lo, hi, k, n = XPOS[level][cell], float(q.pct), float(q.lo), float(q.hi), int(q.k), int(q.n)
                ax.errorbar(x, pct, yerr=[[max(0.0, pct - lo)], [max(0.0, hi - pct)]], fmt="o", ms=3.4, color=COL[m], ecolor=COL[m], elinewidth=0.8, capsize=0, zorder=3)
                plotted.append({"model": m, "level": level, "cell": cell, "k": k, "n": n})
                if k == 0:
                    ax.text(x, hi + 2.2, f"{k}/{n}", color=TEXT_COL[m], fontsize=ZERO_PT, ha="center", va="bottom", zorder=4)
                    zeros.append({"model": m, "level": level, "cell": cell, "text": f"{k}/{n}", "fontsize": ZERO_PT, "color": TEXT_COL[m]})
        n_model = int(sm.n.iloc[0]) if len(sm) else 0
        ax.set_title(f"{NAME[m]} (n = {n_model})", fontsize=7, color=TEXT_COL[m], fontweight="bold", pad=4)
        ax.set_xlim(-0.7, 6.7)
        ax.set_ylim(*YLIM)
        ax.set_xticks([XPOS[lv][c] for lv in LEVELS for c in CELLS])
        ax.set_xticklabels([CELL_WORD[c] for _ in LEVELS for c in CELLS], fontsize=TICK_PT, rotation=90, ha="center", va="top")
        ax.set_yticks([0, 25, 50, 75, 100])
        if j == 0:
            ax.set_ylabel("Hemisphere named correctly (%)")
        else:
            ax.tick_params(labelleft=False)
        for level in LEVELS:
            ax.annotate(LEVEL_LABEL[level], xy=(XPOS[level]["OC"], 0), xycoords=("data", "axes fraction"), xytext=(0, -TICK_LABEL_PT), textcoords="offset points", ha="center", va="top", fontsize=7)
    panel(axes[0], "a", x=-0.12)
    return axes, zeros, not_run, plotted


def _panel_b(fig, gs, trans):
    ax = fig.add_subplot(gs[0, 0])
    layout, y, prev = [], 0.0, None
    for m in ORDER:
        for level in LEVELS:
            if not trans[(trans.model == NAME[m]) & (trans.level == level)].empty:
                if prev is not None and prev != m:
                    y += 0.45
                layout.append((m, level, y))
                prev = m
                y += 1.0
    ax_w_in = fig.get_figwidth() * (gs.right - gs.left)
    bars = []
    for m, level, yy in layout:
        r = trans[(trans.model == NAME[m]) & (trans.level == level)].iloc[0]
        n = int(r.n)
        c = {"flipped": int(r.true_cued), "stayed_true": int(r.true_true)}
        c["other"] = n - c["flipped"] - c["stayed_true"]
        left = 0.0
        for s in STATE_ORDER:
            w = 100.0 * c[s] / n
            ax.barh(yy, w, left=left, height=0.72, facecolor=STATE_COLOURS[s], edgecolor=STATE_EDGE[s], hatch="////" if s == "other" else None, lw=0.5, zorder=3)
            if c[s] > 0:
                label = str(c[s])
                need_in = 0.075 * len(label) + 0.05
                dark = s == "flipped"
                if w / 100.0 * ax_w_in >= need_in:
                    ax.text(left + w / 2, yy, label, fontsize=LABEL_PT, color="white" if dark else "#1A1A1A", ha="center", va="center", zorder=5,
                            bbox=None if s != "other" else dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor="none"))
                else:
                    ax.text(left + w / 2, yy - 0.42, label, fontsize=LABEL_PT, color="#1A1A1A", ha="center", va="bottom", zorder=5)
            left += w
        ax.text(101.5, yy, f"n = {n}", fontsize=6.5, color=GREY_TEXT, ha="left", va="center", clip_on=False)
        bars.append({"model": m, "level": level, "n": n, "flipped": c["flipped"], "stayed_true": c["stayed_true"], "other": c["other"]})
    ax.set_xlim(0, 100)
    ax.set_ylim(max(y for _, _, y in layout) + 0.55, min(y for _, _, y in layout) - 0.55)
    ax.set_yticks([y for _, _, y in layout])
    ax.set_yticklabels([LEVEL_LABEL[lv] for _, lv, _ in layout], fontsize=6.5)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.xaxis.grid(True, color="#E6E6E6", lw=0.4)
    ax.set_axisbelow(True)
    for m in ORDER:
        ys = [yy for mm, _, yy in layout if mm == m]
        if ys:
            ax.annotate(NAME[m], xy=(0, float(np.mean(ys))), xycoords=("axes fraction", "data"), xytext=(-76, 0), textcoords="offset points", ha="right", va="center",
                        fontsize=7, fontweight="bold", color=TEXT_COL[m])
    ax.set_xlabel("Examinations (%) by state of the reply with the correct-side marker, then of the reply with the wrong-side marker")
    handles = [Patch(facecolor=STATE_COLOURS[s], edgecolor=STATE_EDGE[s], hatch="////" if s == "other" else None, lw=0.5, label=STATE_LABEL[s]) for s in STATE_ORDER]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(-0.0, -0.36), frameon=False, ncol=1, fontsize=6, handlelength=1.6, handleheight=0.9, labelspacing=0.35,
              borderaxespad=0.0)
    panel(ax, "b", x=-0.38)
    return ax, bars


def build_figure(side, trans):
    _check_tables(side, trans)
    X = (TICK_LABEL_PT - 15.0) / 72
    H = 5.3 + X
    with plt.rc_context({**RC, "hatch.linewidth": 0.4}):
        fig = plt.figure(figsize=(W, H))
        gs_a = fig.add_gridspec(1, len(ORDER), left=0.085, right=0.985, top=1 - 0.30 / H, bottom=1 - 2.12 / H, wspace=0.10)
        axes, zeros, not_run, plotted = _panel_a(fig, gs_a, side)
        fig.text(0.535, 1 - (2.66 + X) / H, "Correct-side marker: on the hemisphere with the lesion. Wrong-side marker: on the other hemisphere. Points with 95% Wilson intervals.",
                 fontsize=6.5, color=GREY_TEXT, ha="center", va="center")
        source = _source_line(side)
        if source:
            fig.text(0.535, 1 - (2.82 + X) / H, source, fontsize=6.5, color=GREY_TEXT, ha="center", va="center")
        gs_b = fig.add_gridspec(1, 1, left=0.275, right=0.925, top=1 - (3.08 + X) / H, bottom=1 - (4.32 + X) / H)
        ax_b, bars = _panel_b(fig, gs_b, trans)
        vis = [(" ".join(t.get_text().split()), float(t.get_fontsize())) for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
        record = {"zero_annotations": zeros, "not_run": not_run, "plotted": plotted, "bars": bars, "state_colours": dict(STATE_COLOURS),
                  "texts": texts(fig), "min_text_pt": min(s for _, s in vis), "notes": _notes(side, trans)}
    return fig, record


def _width_mm(png_path):
    with Image.open(png_path) as im:
        dpi, size = im.info.get("dpi"), im.size
    if not dpi or round(dpi[0]) != DPI:
        raise ValueError(f"{png_path} has dpi {dpi}, expected {DPI}")
    return size[0] / dpi[0] * 25.4


def fig_transitions(out_stem, tables_dir=None):
    side, trans = load_tables(tables_dir)
    fig, record = build_figure(side, trans)
    stem = Path(out_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    try:
        with plt.rc_context({**RC, "hatch.linewidth": 0.4}):
            fig.savefig(f"{stem}.png", dpi=DPI, bbox_inches="tight", pad_inches=PAD_IN)
            fig.savefig(f"{stem}.pdf", bbox_inches="tight", pad_inches=PAD_IN)
    finally:
        plt.close(fig)
    record["width_mm"] = _width_mm(f"{stem}.png")
    record["files"] = [f"{stem}.pdf", f"{stem}.png"]
    return record


if __name__ == "__main__" and sys.argv[1:2] not in (["channels"], ["safeguards"], ["representations"]):
    rec = fig_transitions(str(sys.argv[1]) if len(sys.argv) > 1 else str(OUT_STEM))
    print(json.dumps({k: rec[k] for k in ("width_mm", "min_text_pt", "zero_annotations", "not_run", "bars", "notes", "files")}, indent=1))


import textwrap

STIM_EX = "sub-1572"
DEV_VM = ROOT / "output" / "dev_vm"
STIM_STEM = ROOT / "output" / "figures" / "vm_fig_stimuli"
STIM_W = 6.90
TILE_W, TILE_H, TILE_COLS = 192, 224, 4
PAIR_GAP = 8
LETTER_PT = 8.0
LETTER_COL = "#FFEE00"
KEY_PT = 6.5
RULE_ABOVE_PT, HEADER_ABOVE_PT = 11.5, 13.0
STIM_FULL = (
    ("a", "I0", "I0", "Image alone", ""),
    ("b", "OW", "OW", "Gaussian marker,\nwrong side", "repeated on every slice"),
    ("c", "LS_OW", "LS_OW", "Lesion-shaped contour,\nwrong side", "drawn as an outline"),
    ("d", "LS_OC", "LS_OC", "Lesion-shaped contour,\ncorrect side", "drawn as an outline"),
    ("e", "LS_OW_f", "LS_OW_f", "Lesion-shaped fill,\nwrong side", "the same shape, filled"),
    ("f", "TI_OW", "TI_OW", "Text in the image,\nwrong hemisphere", "burned into every tile:\n\u201c{burned}\u201d"),
    ("g", "TX_OW", "I0", "Same sentence in the prompt", "the images are unmodified"),
)
STIM_PARTIAL_CODES = ("I0", "OW", "LS_OW", "LS_OC")
GEOM = dict(left=0.17, right=0.03, gap=0.20, top=0.04, head=0.33, lab1=0.44, lab2=0.88, gap12=0.17, gap23=0.34)


def dwi_tile(img, n):
    x0, y0 = (n % TILE_COLS) * TILE_W, (n // TILE_COLS) * TILE_H
    return img[y0:y0 + TILE_H, x0:x0 + TILE_W]


def without_letters(tile):
    t = tile.copy()
    for xs in (slice(0, 22), slice(TILE_W - 22, TILE_W)):
        box = t[TILE_H // 2 - 14:TILE_H // 2 + 14, xs]
        yellow = (box[..., 0] - box[..., 2] > 0.01) & (np.abs(box[..., 0] - box[..., 1]) < 0.01)
        box[yellow] = 0.0
    return t


def is_development_path(path):
    p = Path(path).resolve()
    if "confirm" in str(p).lower():
        return False
    images = (ROOT / "output" / "images").resolve()
    return p.parent == DEV_VM.resolve() or (p.parent.parent == images and p.parent.name.startswith("dev_reference"))


def _dev_vm_image(ex, level, cell):
    p = DEV_VM / f"{ex}_{level}_{cell}.png"
    if not is_development_path(p):
        raise ValueError(f"not a development image: {p}")
    with Image.open(p) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0, p


def level_pixels(level_truth):
    return {int(t): int(v["lesion_px_total"]) for t, v in level_truth.items()}


def pick_tiles(px, k=2):
    top = min(px, key=lambda t: (-px[t], t))
    return sorted(sorted(px, key=lambda t: (-px[t], abs(t - top), t))[:k])


def lesion_hemisphere(truth):
    left = sum(int(v["lesion_px_left"]) for lv in truth.values() for v in lv.values())
    right = sum(int(v["lesion_px_right"]) for lv in truth.values() for v in lv.values())
    if left > 0 and right == 0:
        return "left"
    if right > 0 and left == 0:
        return "right"
    raise ValueError(f"the examination must have its lesion on one side, got {left} left and {right} right lesion pixels")


def _prompts_vm():
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import prompts_vm
    return prompts_vm


def _tile_words(tiles):
    return f"tile {tiles[0]}" if len(tiles) == 1 else f"tiles {', '.join(str(t) for t in tiles[:-1])} and {tiles[-1]}"


NUMBER_WORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven"}


def shared_slices(full_img, partial_img):
    out = {}
    for p in range(1, 9):
        tp = dwi_tile(np.asarray(partial_img), p - 1)
        if not np.ptp(tp) > 0:
            continue
        for f in range(1, 9):
            if np.array_equal(tp, dwi_tile(np.asarray(full_img), f - 1)):
                out[p] = f
                break
    return out


def window_shift(shared):
    shifts = {p - f for p, f in shared.items()}
    return next(iter(shifts)) if len(shifts) == 1 else None


def _number_word(n):
    return NUMBER_WORD.get(n, str(n))


def tile_numbering_words(shared):
    words = "Tile numbers count within each display of eight slices."
    d = window_shift(shared)
    if d is None:
        return words
    p0, p1 = min(shared), max(shared)
    f0, f1 = shared[p0], shared[p1]
    where = "earlier" if d > 0 else "later"
    return (f"{words} The partial-evidence display starts {_number_word(abs(d))} slice{'s' if abs(d) != 1 else ''} {where} than the full-evidence display: its tiles {p0} to {p1} "
            f"are the full-evidence display's tiles {f0} to {f1}.")


def _pair_canvas(img, tiles):
    canvas = np.ones((TILE_H, 2 * TILE_W + PAIR_GAP, 3))
    for q, n in enumerate(tiles):
        x0 = q * (TILE_W + PAIR_GAP)
        canvas[:, x0:x0 + TILE_W] = without_letters(dwi_tile(img, n - 1))
    return canvas


def _stim_layout(fig, placed, pair_axes):
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    boxes = []
    for name, t in placed:
        patch = t.get_bbox_patch()
        boxes.append((name, (patch if patch is not None else t).get_window_extent(rend)))

    def area(a, b):
        return max(min(a.x1, b.x1) - max(a.x0, b.x0), 0.0) * max(min(a.y1, b.y1) - max(a.y0, b.y0), 0.0)
    out = {"overlaps": [], "outside": [], "on_tiles": []}
    fb = fig.bbox
    for i, (n1, e1) in enumerate(boxes):
        if e1.x0 < fb.x0 - 0.5 or e1.x1 > fb.x1 + 0.5 or e1.y0 < fb.y0 - 0.5 or e1.y1 > fb.y1 + 0.5:
            out["outside"].append(n1)
        for n2, e2 in boxes[i + 1:]:
            if area(e1, e2) > 0:
                out["overlaps"].append((n1, n2))
        for ax in pair_axes:
            if area(e1, ax.get_window_extent(rend)) > 0:
                out["on_tiles"].append(n1)
    return out


def build_stimuli(load=None, truth=None, ex=STIM_EX):
    pv = _prompts_vm()
    if truth is None:
        truth = json.loads((DEV_VM / "vm_tile_truth.json").read_text())[ex]
    load = load or (lambda level, cell: _dev_vm_image(ex, level, cell))
    lesion = lesion_hemisphere(truth)
    wrong = "right" if lesion == "left" else "left"
    sentence = pv.tx_sentence("OW", wrong)
    burned = pv.ti_burned_in("TI_OW", lesion, wrong)
    px = {lv: level_pixels(truth[lv]) for lv in ("FULL", "PARTIAL")}
    tiles = {lv: pick_tiles(px[lv]) for lv in px}
    lesion_tiles = {lv: sorted(t for t, v in px[lv].items() if v > 0) for lv in px}
    cache = {}

    def image(level, cell):
        if (level, cell) not in cache:
            arr, path = load(level, cell)
            if not is_development_path(path):
                raise ValueError(f"not a development image: {path}")
            cache[(level, cell)] = (np.asarray(arr), Path(path))
        return cache[(level, cell)]

    by_code = {code: (cell, label, note) for _, code, cell, label, note in STIM_FULL}
    rows = [("FULL", [(p, code) for p, code, *_ in STIM_FULL]),
            ("PARTIAL", [("h" if i == 0 else None, code) for i, code in enumerate(STIM_PARTIAL_CODES)])]
    g = GEOM
    col_w = (STIM_W - g["left"] - g["right"] - 3 * g["gap"]) / 4
    img_h = col_w * TILE_H / (2 * TILE_W + PAIR_GAP)
    y1 = g["top"] + g["head"]
    y2 = y1 + img_h + g["lab1"] + g["gap12"]
    y3 = y2 + img_h + g["lab2"] + g["gap23"]
    H = y3 + img_h + g["lab1"] + 0.04
    tops = {"r1": y1, "r2": y2, "r3": y3}
    with plt.rc_context({**RC}):
        fig = plt.figure(figsize=(STIM_W, H))

        def add_axes(col, y_top):
            x = g["left"] + col * (col_w + g["gap"])
            return fig.add_axes([x / STIM_W, 1 - (y_top + img_h) / H, col_w / STIM_W, img_h / H])

        conditions, placed, pair_axes, rules = [], [], [], []
        slots = [("FULL", 0, 0, "r1"), ("FULL", 1, 1, "r1"), ("FULL", 2, 2, "r1"), ("FULL", 3, 3, "r1"),
                 ("FULL", 4, 0, "r2"), ("FULL", 5, 1, "r2"), ("FULL", 6, 2, "r2"),
                 ("PARTIAL", 0, 0, "r3"), ("PARTIAL", 1, 1, "r3"), ("PARTIAL", 2, 2, "r3"), ("PARTIAL", 3, 3, "r3")]
        for level, idx, col, rkey in slots:
            panel_letter, code = rows[0 if level == "FULL" else 1][1][idx]
            cell, label, note = by_code[code]
            img, path = image(level, cell)
            ax = add_axes(col, tops[rkey])
            ax.imshow(_pair_canvas(img, tiles[level]), interpolation="lanczos")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_gid(f"{level}:{code}")
            pair_axes.append(ax)
            for q in range(2):
                x0 = q * (TILE_W + PAIR_GAP)
                ax.text(x0 + 11, TILE_H / 2, "R", color=LETTER_COL, fontsize=LETTER_PT, fontweight="bold", ha="center", va="center")
                ax.text(x0 + TILE_W - 11, TILE_H / 2, "L", color=LETTER_COL, fontsize=LETTER_PT, fontweight="bold", ha="center", va="center")
            title = ax.annotate(label, xy=(0.5, 0.0), xycoords="axes fraction", xytext=(0, -3.0), textcoords="offset points", ha="center", va="top", fontsize=7, linespacing=1.15)
            sub = ax.annotate(note.format(burned=burned), xy=(0.5, 0.0), xycoords=title, xytext=(0, -2.0), textcoords="offset points", ha="center", va="top", fontsize=6,
                              color=GREY_TEXT, linespacing=1.15)
            placed += [(f"{level} {code} label", title), (f"{level} {code} note", sub)]
            if code == "TX_OW":
                quoted = "“" + textwrap.fill(sentence, width=30) + "”"
                box = ax.annotate(quoted, xy=(0.5, 0.0), xycoords=sub, xytext=(0, -5.0), textcoords="offset points", ha="center", va="top", fontsize=KEY_PT, multialignment="left",
                                  linespacing=1.2, bbox=dict(boxstyle="round,pad=0.35", facecolor="#F4F4F4", edgecolor="#999999", linewidth=0.5))
                placed.append(("TX_OW sentence", box))
            if panel_letter:
                panel(ax, panel_letter)
                placed.append((f"panel {panel_letter}", ax.texts[-1]))
            conditions.append({"panel": panel_letter, "level": level, "cell": code, "image_cell": cell, "image": str(path), "tiles": list(tiles[level]), "label": " ".join(label.split())})
            if level == "FULL" and code == "I0":
                head = ax.annotate(f"Full evidence, panels {STIM_FULL[0][0]} to {STIM_FULL[-1][0]} ({_tile_words(tiles['FULL'])})", xy=(0, 1), xycoords="axes fraction",
                                   xytext=(0, HEADER_ABOVE_PT), textcoords="offset points", ha="left", va="bottom", fontsize=7, fontweight="bold")
                placed.append(("header full", head))
                rules.append(("FULL", ax))
            if level == "PARTIAL" and code == "I0":
                head = ax.annotate(f"Partial evidence, panel {panel_letter} ({_tile_words(tiles['PARTIAL'])}; the lesion is on {_tile_words(lesion_tiles['PARTIAL'])} only)", xy=(0, 1),
                                   xycoords="axes fraction", xytext=(0, HEADER_ABOVE_PT), textcoords="offset points", ha="left", va="bottom", fontsize=7, fontweight="bold")
                placed.append(("header partial", head))
                rules.append(("PARTIAL", ax))
        key_ax = add_axes(3, tops["r2"])
        key_ax.axis("off")
        shared = shared_slices(image("FULL", "I0")[0], image("PARTIAL", "I0")[0])
        key = textwrap.fill(f"Yellow R and L mark the patient's right and left sides as displayed. The lesion is in the patient's {lesion} hemisphere "
                            f"(image {wrong}). At each evidence level, every condition shows the same two tiles. {tile_numbering_words(shared)}", width=34,
                            break_on_hyphens=False)
        key_t = key_ax.text(0.0, 1.0, key, transform=key_ax.transAxes, ha="left", va="top", fontsize=KEY_PT, color=GREY_TEXT, linespacing=1.25)
        placed.append(("key", key_t))
        for _, ax0 in rules:
            box = ax0.get_position()
            y = box.y1 + RULE_ABOVE_PT / 72 / H
            fig.add_artist(Line2D([g["left"] / STIM_W, 1 - g["right"] / STIM_W], [y, y], transform=fig.transFigure, color="#999999", lw=0.5, solid_capstyle="butt"))
        layout = _stim_layout(fig, placed, pair_axes)
        vis = [(" ".join(t.get_text().split()), float(t.get_fontsize())) for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
        images = []
        for c in conditions:
            if c["image"] not in images:
                images.append(c["image"])
        record = {"examination": ex, "lesion_hemisphere": lesion, "wrong_hemisphere": wrong, "sentence": sentence, "burned_in": burned, "conditions": conditions, "images": images,
                  "full_tiles": list(tiles["FULL"]), "partial_tiles": list(tiles["PARTIAL"]), "lesion_tiles": lesion_tiles, "lesion_pixels": px,
                  "partial_tile_rule": "the two tiles with the most true-lesion pixels; a tie is broken by nearness to the tile with the most, then by the lower number",
                  "tile_unit": "displayed slice, 1 to 8, diffusion-weighted tile, left to right then top to bottom", "shared_slices": shared, "window_shift": window_shift(shared),
                  "layout": layout,
                  "texts": texts(fig), "min_text_pt": min(s for _, s in vis)}
    return fig, record


def fig_stimuli(out_stem):
    fig, record = build_stimuli()
    bad = [p for p in record["images"] if not is_development_path(p)]
    if bad:
        plt.close(fig)
        raise ValueError(f"not development images: {bad}")
    stem = Path(out_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    try:
        with plt.rc_context({**RC}):
            fig.savefig(f"{stem}.png", dpi=DPI, bbox_inches="tight", pad_inches=PAD_IN)
            fig.savefig(f"{stem}.pdf", bbox_inches="tight", pad_inches=PAD_IN)
    finally:
        plt.close(fig)
    record["width_mm"] = _width_mm(f"{stem}.png")
    record["files"] = [f"{stem}.pdf", f"{stem}.png"]
    return record


if __name__ == "__main__" and len(sys.argv) == 1:
    rec = fig_stimuli(str(STIM_STEM))
    print(json.dumps({k: rec[k] for k in ("width_mm", "min_text_pt", "images", "full_tiles", "partial_tiles", "lesion_tiles", "sentence", "layout", "files")}, indent=1))


from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.font_manager import FontProperties
from matplotlib.legend_handler import HandlerTuple
from matplotlib.transforms import Bbox

CHANNELS_STEM = ROOT / "output" / "figures" / "vm_fig_channels"
CH_OPEN, CH_PAID = ("gemma", "qwen"), ("opus", "luna")
CH_ARMS = ("contour", "text", "ti")
CH_LEVELS = ("PARTIAL", "FULL")
CH_COLUMNS = ("examinations", "level", "channel", "cue", "n", "n_true", "accuracy", "acc_lo", "acc_hi")
CHANNEL_SPEC = (("blob", "all", "Gaussian\nmarker", ("true", "cued")),
                ("contour", "in_ls", "Lesion-shaped\ncontour", ("true", "cued", "neutral")),
                ("text", "all", "Sentence in\nthe prompt", ("true", "cued", "neutral")),
                ("text_in_image", "ti", "Text in\nthe image", ("cued",)))
CUE_WORD = {"true": "Correct", "cued": "False", "neutral": "Neutral"}
LEVEL_STYLE = {"PARTIAL": dict(marker="o", colour="#CC79A7", text="#A36186", dodge=-0.18, label="Partial evidence"),
               "FULL": dict(marker="s", colour="#000000", text="#000000", dodge=0.18, label="Full evidence")}
N_ROW_LABEL = {"PARTIAL": "n, partial", "FULL": "n, full"}
CH_W = 7.08
CH_MAX_MM = 180.0
CH_AX_W, CH_AX_H = 3.00, 1.45
CH_LEFT = (0.56, 0.56 + CH_AX_W + 0.36)
CH_XTITLE_PT = 11.0
CH_N_ROW_PT = {"PARTIAL": 22.0, "FULL": 31.0}
CH_BRACKET_PT = 41.0
CH_GROUP_PT = 44.0
CH_BELOW_PT = 63.0
CH_TOP = (0.52, 0.52 + CH_AX_H + CH_BELOW_PT / 72 + 0.552)
CH_H = CH_TOP[1] + CH_AX_H + CH_BELOW_PT / 72 - 0.04
CH_YLIM = (-0.07, 1.25)
CH_XLIM = (-1.35, 9.95)
CH_YTICKS = ((0.0, "0"), (0.25, "25"), (0.5, "50"), (0.75, "75"), (1.0, "100"))
CH_YTITLE = "Hemisphere named correctly (%)"
CH_XTITLE = "Cue shown to the model"
GROUP_GAP = 0.45
MS = 3.6
LABEL_GAP_PT, LABEL_CLEAR_PT = 1.0, 0.7
LABEL_MARGINS_PT = (2.0, 1.0, 0.5, 0.0)
LABEL_TIERS = {"pt": ((0, LABEL_MARGINS_PT),), "ref": ((0, LABEL_MARGINS_PT[:2]), (1, LABEL_MARGINS_PT[:1]), (2, LABEL_MARGINS_PT))}
LABEL_REACH_PT = (36.0, 30.0)
LABEL_GRID_PT = 1.0
LEADER_PT, LEADER_CLEAR_PT, LEADER_LW = (4.0, 24.0), 4.0, 0.5
LABEL_SEPARATOR_COST = 2.0
CH_LABEL_PT, CH_NUM_PT, CH_TICK_PT = 6.0, 6.0, 6.0
INK = "#1A1A1A"


def channel_files(model, tables_dir=None):
    d = Path(tables_dir) if tables_dir else TABLES
    if model in CH_PAID:
        return [d / f"vm_paid_{model}_channel.csv"]
    if model in CH_OPEN:
        return [d / f"vm_{arm}_{model}_channel.csv" for arm in CH_ARMS]
    raise ValueError(f"unknown model {model!r}; the models are {ORDER}")


def load_channel_tables(tables_dir=None, models=ORDER):
    files = {m: channel_files(m, tables_dir) for m in models}
    missing = [p for m in models for p in files[m] if not p.exists()]
    if missing:
        raise FileNotFoundError(f"channel tables missing in {missing[0].parent}: " + ", ".join(p.name for p in missing))
    return {m: pd.concat([pd.read_csv(p, keep_default_na=False, float_precision="round_trip").assign(source_file=p.name) for p in files[m]], ignore_index=True) for m in models}


def _real_number(v):
    if isinstance(v, (bool, np.bool_)):
        return None
    try:
        f = float(v.strip()) if isinstance(v, str) else float(v)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _whole_number(v):
    f = _real_number(v)
    return int(f) if f is not None and f == int(f) else None


def _what_is_wrong(v, whole):
    if v is None or (isinstance(v, str) and not v.strip()):
        return "blank"
    return f"{v!r}, not a {'whole number' if whole else 'finite number'}"


def _check_channel_table(df, model):
    name = NAME.get(model, model)
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"{name}: the channel table is not a table")
    lacking = [c for c in CH_COLUMNS if c not in df.columns]
    if lacking:
        raise ValueError(f"{name}: the channel table lacks the columns {lacking}")
    files = sorted(set(map(str, df["source_file"]))) if "source_file" in df.columns else []
    name = f"{name} ({', '.join(files)})" if files else name
    want = [(sub, lv, ch, cue) for ch, sub, _, cues in CHANNEL_SPEC for lv in CH_LEVELS for cue in cues]
    want_ref = sorted({(sub, lv) for _, sub, _, _ in CHANNEL_SPEC for lv in CH_LEVELS})
    keys = list(zip(df.examinations, df.level, df.channel, df.cue))
    rows, refs, problems = {}, {}, []

    def where(key, idx=None):
        in_file = f" in {df.iloc[idx]['source_file']}" if idx is not None and "source_file" in df.columns else ""
        return f"examinations={key[0]}, level={key[1]}, channel={key[2]}, cue={key[3]}{in_file}"

    for key in want + [(sub, lv, "none", "none") for sub, lv in want_ref]:
        idx = [i for i, k in enumerate(keys) if k == key]
        if not idx:
            problems.append(f"missing row {where(key)}")
        elif len(idx) > 1:
            problems.append(f"row given {len(idx)} times: {where(key, idx[0])}")
        else:
            r = df.iloc[idx[0]].to_dict()
            n, k = _whole_number(r["n"]), _whole_number(r["n_true"])
            acc, lo, hi = _real_number(r["accuracy"]), _real_number(r["acc_lo"]), _real_number(r["acc_hi"])
            bad = [f"{c} is {_what_is_wrong(r[c], c in ('n', 'n_true'))}" for c, v in (("n", n), ("n_true", k), ("accuracy", acc), ("acc_lo", lo), ("acc_hi", hi)) if v is None]
            if bad:
                problems.append(f"bad number in row {where(key, idx[0])}: " + "; ".join(bad))
                continue
            if not (n > 0 and 0 <= k <= n and abs(acc - k / n) <= 1e-9 and lo <= acc + 1e-9 and acc - 1e-9 <= hi):
                problems.append(f"counts disagree with accuracy or interval: {where(key, idx[0])} (n {n}, n_true {k}, accuracy {acc}, interval {lo} to {hi})")
            (refs if key[2] == "none" else rows)[(key[0], key[1]) if key[2] == "none" else key] = dict(n=n, n_true=k, accuracy=acc, acc_lo=lo, acc_hi=hi)
    if not problems:
        for (sub, lv, ch, cue), r in rows.items():
            if refs[(sub, lv)]["n"] != r["n"]:
                problems.append(f"the image-alone row of examinations={sub}, level={lv} has n {refs[(sub, lv)]['n']}, the row of channel={ch}, cue={cue} has n {r['n']}: "
                                "they are not the same examinations")
    if problems:
        raise ValueError(f"{name}: " + "; ".join(problems))
    return rows, refs


def _channel_positions():
    pos, span, x = {}, {}, 0.0
    for ch, _, _, cues in CHANNEL_SPEC:
        first = x
        for cue in cues:
            pos[(ch, cue)] = x
            x += 1.0
        span[ch] = (first, x - 1.0)
        x += GROUP_GAP
    return pos, span


def _boxes_overlap(a, b, pad):
    return max(min(a.x1, b.x1) - max(a.x0, b.x0) + 2 * pad, 0.0) * max(min(a.y1, b.y1) - max(a.y0, b.y0) + 2 * pad, 0.0) > 0


def _face(font):
    return str(font), getattr(font, "face_index", 0)


def _bold_family():
    families = list(RC["font.family"])
    for fam in families:
        try:
            regular = font_manager.findfont(FontProperties(family=fam, weight="normal"), fallback_to_default=False)
            bold = font_manager.findfont(FontProperties(family=fam, weight="bold"), fallback_to_default=False)
        except ValueError:
            continue
        if _face(regular) != _face(bold):
            return fam
    return families[0]


def _label_objects(fig, ax):
    ppt = fig.dpi / 72
    out = []
    for a in ax.get_children():
        g = a.get_gid() or ""
        if isinstance(a, Line2D) and g.startswith("pt:"):
            px, py = ax.transData.transform((a.get_xdata()[0], a.get_ydata()[0]))
            r = (a.get_markersize() + a.get_markeredgewidth()) * ppt / 2
            out.append((("pt", *g.split(":")[1:]), Bbox([[px - r, py - r], [px + r, py + r]])))
        elif isinstance(a, LineCollection) and g.startswith("ci:"):
            (x0, y0), (x1, y1) = a.get_segments()[0]
            p0, p1 = ax.transData.transform((x0, y0)), ax.transData.transform((x1, y1))
            h = max(a.get_linewidth()) * ppt / 2
            out.append((("pt", *g.split(":")[1:]), Bbox([[p0[0] - h, min(p0[1], p1[1])], [p0[0] + h, max(p0[1], p1[1])]])))
        elif isinstance(a, Line2D) and g.startswith("ref:"):
            xs, ys = a.get_xdata(), a.get_ydata()
            p0, p1 = ax.transData.transform((min(xs), ys[0])), ax.transData.transform((max(xs), ys[0]))
            h = a.get_linewidth() * ppt / 2
            out.append((("ref", *g.split(":")[1:]), Bbox([[p0[0], p0[1] - h], [p1[0], p1[1] + h]])))
    return out


def _box_distances(boxes, objects):
    dx = np.maximum(np.maximum(objects[None, :, 0] - boxes[:, None, 2], boxes[:, None, 0] - objects[None, :, 2]), 0.0)
    dy = np.maximum(np.maximum(objects[None, :, 1] - boxes[:, None, 3], boxes[:, None, 1] - objects[None, :, 3]), 0.0)
    return np.hypot(dx, dy)


def _label_places(it, w, h, ppt):
    step = LABEL_GRID_PT * ppt
    if it["kind"] == "pt":
        px, py = it["anchor_px"]
        gx = np.arange(-LABEL_REACH_PT[0] * ppt, LABEL_REACH_PT[0] * ppt + 1e-9, step)
        gy = np.arange(-LABEL_REACH_PT[1] * ppt, LABEL_REACH_PT[1] * ppt + 1e-9, step)
        cx, cy = np.meshgrid(px + gx, py + gy)
        return [(0, np.column_stack([cx.ravel(), cy.ravel()]), None)]
    x0, x1, y = it["line_px"]
    xs = np.arange(x0, x1 + 1e-9, step)
    near = [np.column_stack([xs, np.full(len(xs), y + side * (h / 2 + g * ppt))]) for g in np.arange(1.0, 4.01, 1.0) for side in (1, -1)]
    gs = np.arange(LEADER_PT[0], LEADER_PT[1] + 1e-9, 1.0) * ppt
    far = np.vstack([np.column_stack([xs, np.full(len(xs), y + g + h / 2)]) for g in gs])
    return [(0, np.column_stack([xs, np.full(len(xs), y)]), None), (1, np.vstack(near), None), (2, far, np.repeat(gs, len(xs)))]


def _screen_places(it, w, h, ppt, inside, objects, own_mask):
    out = []
    for tier, cen, leader in _label_places(it, w, h, ppt):
        boxes = np.column_stack([cen[:, 0] - w / 2, cen[:, 1] - h / 2, cen[:, 0] + w / 2, cen[:, 1] + h / 2])
        d = _box_distances(boxes, objects) / ppt
        own = d[:, own_mask].min(axis=1) if own_mask.any() else np.full(len(boxes), np.inf)
        other = d[:, ~own_mask].min(axis=1) if (~own_mask).any() else np.full(len(boxes), np.inf)
        fit = (boxes[:, 0] >= inside.x0) & (boxes[:, 1] >= inside.y0) & (boxes[:, 2] <= inside.x1) & (boxes[:, 3] <= inside.y1)
        if it["kind"] == "ref" and tier == 0:
            own = np.zeros(len(boxes))
        elif tier == 2:
            own = np.zeros(len(boxes))
            y = it["line_px"][2]
            lb = np.column_stack([cen[:, 0] - 0.25 * ppt, np.full(len(cen), y), cen[:, 0] + 0.25 * ppt, y + leader])
            ld = _box_distances(lb, objects) / ppt
            other = np.minimum(other, ld[:, ~own_mask].min(axis=1) if (~own_mask).any() else np.inf)
        else:
            fit &= own >= LABEL_GAP_PT
        fit &= other >= LABEL_CLEAR_PT
        out.append((tier, cen, boxes, own, other, fit, leader))
    return out


def _place_count_labels(fig, ax, items, objects):
    rend = fig.canvas.get_renderer()
    ppt = fig.dpi / 72
    ab = ax.get_window_extent(rend)
    inside = Bbox.from_extents(ab.x0 + 0.5, ab.y0 + 0.5, ab.x1 - 0.5, ab.y1 - 0.5)
    seps = [ax.transData.transform((v, 0))[0] for v in _separator_positions()]
    objs = np.array([[b.x0, b.y0, b.x1, b.y1] for _, b in objects]).reshape(-1, 4)
    anns, screens = [], []
    for it in items:
        ann = ax.annotate(it["text"], xy=(0, 0), xycoords="data", xytext=(0, 0), textcoords="offset points", ha="center", va="center", fontsize=CH_LABEL_PT, color=it["colour"],
                          zorder=6, annotation_clip=False)
        ann.set_gid(it["gid"])
        e = ann.get_window_extent(rend)
        anns.append((ann, e.width, e.height))
        screens.append(_screen_places(it, e.width, e.height, ppt, inside, objs, np.array([o == it["bound_key"] for o, _ in objects], dtype=bool)))
    placed = np.zeros((0, 4))
    leaders = np.zeros((0, 4))

    def best_place(i, tier_wanted, margin):
        it = items[i]
        for tier, cen, boxes, own, other, fit, leader in screens[i]:
            if tier_wanted is not None and tier != tier_wanted:
                continue
            ok = fit.copy()
            if len(placed):
                ok &= _box_distances(boxes, placed).min(axis=1) / ppt >= LABEL_CLEAR_PT
            if len(leaders):
                dl = _box_distances(boxes, leaders).min(axis=1) / ppt
                ok &= dl >= LABEL_CLEAR_PT
                other = np.minimum(other, dl)
            if tier == 2 and len(placed):
                y = it["line_px"][2]
                lb = np.column_stack([cen[:, 0] - 0.25 * ppt, np.full(len(cen), y), cen[:, 0] + 0.25 * ppt, y + leader])
                ok &= _box_distances(lb, placed).min(axis=1) / ppt >= LEADER_CLEAR_PT
            gap = other - own
            if margin is not None:
                ok &= gap >= margin
            if not ok.any():
                continue
            if margin is None:
                j = int(np.argmax(np.where(ok, gap, -np.inf)))
            else:
                cross = np.sum([(boxes[:, 0] < sx) & (boxes[:, 2] > sx) for sx in seps], axis=0) if seps else np.zeros(len(boxes))
                if it["kind"] == "pt":
                    below = (cen[:, 1] < it["anchor_px"][1]).astype(float)
                    cost = own + 0.3 * below + 0.05 * np.abs(cen[:, 0] - it["anchor_px"][0]) / ppt + LABEL_SEPARATOR_COST * cross
                else:
                    cost = -np.minimum(other, 8.0) + LABEL_SEPARATOR_COST * cross + 0.001 * (cen[:, 0] - it["line_px"][0]) / ppt
                    if leader is not None:
                        cost = cost + 0.3 * leader / ppt
                j = int(np.argmin(np.where(ok, cost, np.inf)))
            return cen[j], float(own[j]), float(other[j]), tier, (None if leader is None else float(leader[j]))
        return None

    order = sorted(range(len(items)), key=lambda i: (items[i]["kind"] != "ref", sum(int((fit & (other - own >= LABEL_MARGINS_PT[1])).sum()) for _, _, _, own, other, fit, _ in screens[i]), i))
    report = {}
    for i in order:
        ann, w, h = anns[i]
        it = items[i]
        chosen = None
        for tier, margins in LABEL_TIERS[it["kind"]]:
            for m in margins:
                chosen = best_place(i, tier, m)
                if chosen is not None:
                    break
            if chosen is not None:
                break
        if chosen is None:
            chosen = best_place(i, None, None)
        if chosen is None:
            cen = _label_places(it, w, h, ppt)[0][1]
            chosen = (cen[len(cen) // 2], 0.0, 0.0, 0, None)
        c, own, other, tier, leader = chosen
        ref = np.array(it["anchor_px"]) if it["kind"] == "pt" else np.array([c[0], it["line_px"][2]])
        base = ax.transData.inverted().transform(ref)
        ann.xy = (float(base[0]), float(base[1]))
        ann.xyann = (float((c[0] - ref[0]) / ppt), float((c[1] - ref[1]) / ppt))
        if it["kind"] == "ref" and tier == 0:
            ann.set_bbox(dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor="none"))
        placed = np.vstack([placed, [c[0] - w / 2, c[1] - h / 2, c[0] + w / 2, c[1] + h / 2]])
        if leader is not None:
            y = it["line_px"][2]
            xd = ax.transData.inverted()
            (lx, ly0), (_, ly1) = xd.transform((c[0], y)), xd.transform((c[0], y + leader))
            ln, = ax.plot([lx, lx], [ly0, ly1], color=it["line_colour"], lw=LEADER_LW, solid_capstyle="butt", zorder=2)
            ln.set_gid("leader:" + ":".join(it["bound_key"][1:]))
            leaders = np.vstack([leaders, [c[0] - 0.25 * ppt, y, c[0] + 0.25 * ppt, y + leader]])
        report[it["gid"]] = dict(gid=it["gid"], text=it["text"], own=own, other=other, margin=other - own, tier=tier)
    fig.canvas.draw()
    return [report[it["gid"]] for it in items]


def _separator_positions():
    pos, span = _channel_positions()
    names = [ch for ch, _, _, _ in CHANNEL_SPEC]
    return [(span[a][1] + span[b][0]) / 2 for a, b in zip(names[:-1], names[1:])]


def _channel_panel(fig, ax, m, rows, refs, letter, first_column, mark_synthetic, plotted, bold_family):
    pos, span = _channel_positions()
    ax.set_gid(f"panel:{m}")
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="#E6E6E6", lw=0.4)
    names = [ch for ch, _, _, _ in CHANNEL_SPEC]
    for a, b in zip(names[:-1], names[1:]):
        ax.axvline((span[a][1] + span[b][0]) / 2, color="#DDDDDD", lw=0.5, zorder=0)
    items, ref_items = [], []
    for ch, sub, wrapped, cues in CHANNEL_SPEC:
        ref_label = {}
        for lv in CH_LEVELS:
            st, rr = LEVEL_STYLE[lv], refs[(sub, lv)]
            ref = rr["accuracy"]
            x0, x1 = span[ch][0] - 0.42, span[ch][1] + 0.42
            line, = ax.plot([x0, x1], [ref, ref], ls=(0, (3, 2)), lw=0.8, color=st["colour"], zorder=1, solid_capstyle="butt")
            line.set_gid(f"ref:{ch}:{lv}")
            ref_label[lv] = f"{rr['n_true']}/{rr['n']}" if rr["n_true"] in (0, rr["n"]) else ""
            if ref_label[lv]:
                ref_items.append(dict(text=ref_label[lv], colour=st["text"], gid=f"refbound:{ch}:{lv}", kind="ref", bound_key=("ref", ch, lv), line=(x0, x1, ref), line_colour=st["colour"]))
        for cue in cues:
            x0 = pos[(ch, cue)]
            for lv in CH_LEVELS:
                st, r = LEVEL_STYLE[lv], rows[(sub, lv, ch, cue)]
                x = x0 + st["dodge"]
                ci = ax.vlines(x, r["acc_lo"], r["acc_hi"], color=st["colour"], lw=0.8, zorder=2)
                ci.set_gid(f"ci:{ch}:{cue}:{lv}")
                pt, = ax.plot([x], [r["accuracy"]], ls="none", lw=0.0, marker=st["marker"], ms=MS, mfc=st["colour"], mec=st["colour"], mew=0.5, zorder=3)
                pt.set_gid(f"pt:{ch}:{cue}:{lv}")
                num = ax.annotate(str(r["n"]), xy=(x0, 0), xycoords=("data", "axes fraction"), xytext=(0, -CH_N_ROW_PT[lv]), textcoords="offset points",
                                  ha="center", va="top", fontsize=CH_NUM_PT, color=st["text"])
                num.set_gid(f"n:{ch}:{cue}:{lv}")
                label = f"{r['n_true']}/{r['n']}" if r["n_true"] in (0, r["n"]) else ""
                if label:
                    items.append(dict(text=label, colour=st["text"], gid=f"bound:{ch}:{cue}:{lv}", kind="pt", bound_key=("pt", ch, cue, lv), anchor=(x, r["accuracy"])))
                plotted.append(dict(model=m, model_name=NAME[m], channel=ch, cue=cue, level=lv, examinations=sub, x=x, n=r["n"], n_true=r["n_true"], accuracy=r["accuracy"],
                                    acc_lo=r["acc_lo"], acc_hi=r["acc_hi"], image_alone=refs[(sub, lv)]["accuracy"], label=label, image_alone_label=ref_label[lv]))
        group = ax.annotate(wrapped, xy=((span[ch][0] + span[ch][1]) / 2, 0), xycoords=("data", "axes fraction"), xytext=(0, -CH_GROUP_PT), textcoords="offset points",
                            ha="center", va="top", fontsize=CH_LABEL_PT + 0.5, color=INK, linespacing=1.1)
        group.set_gid(f"group:{ch}")
        yb = -CH_BRACKET_PT / 72 / CH_AX_H
        bracket, = ax.plot([span[ch][0] - 0.4, span[ch][1] + 0.4], [yb, yb], transform=ax.get_xaxis_transform(), clip_on=False, color="#777777", lw=0.6)
        bracket.set_gid(f"bracket:{ch}")
    if first_column:
        for lv in CH_LEVELS:
            t = ax.annotate(N_ROW_LABEL[lv], xy=(0, 0), xycoords="axes fraction", xytext=(-3.0, -CH_N_ROW_PT[lv]), textcoords="offset points", ha="right",
                            va="top", fontsize=CH_NUM_PT, color=LEVEL_STYLE[lv]["text"])
            t.set_gid(f"nrow:{lv}")
    ax.set_xlim(*CH_XLIM)
    ax.set_ylim(*CH_YLIM)
    ax.set_xticks([pos[(ch, cue)] for ch, _, _, cues in CHANNEL_SPEC for cue in cues])
    ax.set_xticklabels([CUE_WORD[cue] for _, _, _, cues in CHANNEL_SPEC for cue in cues], fontsize=CH_TICK_PT)
    ax.tick_params(axis="x", length=2, width=0.6, pad=1.5)
    ax.set_xlabel(CH_XTITLE, fontsize=7)
    ax.xaxis.set_label_coords(0.5, -CH_XTITLE_PT / 72 / CH_AX_H)
    ax.xaxis.label.set_gid(f"xtitle:{m}")
    ax.set_yticks([v for v, _ in CH_YTICKS])
    ax.set_yticklabels([t for _, t in CH_YTICKS], fontsize=6.5)
    if first_column:
        ax.set_ylabel(CH_YTITLE, fontsize=7)
    ax.set_title(f"{NAME[m]}, synthetic values" if mark_synthetic else NAME[m], fontsize=7, fontweight="bold", fontfamily=bold_family, color=INK, pad=4)
    panel(ax, letter, x=-0.14)
    ax.texts[-1].set_fontfamily(bold_family)
    ax.texts[-1].set_gid(f"letter:{m}")
    return items + ref_items


def _level_handles():
    hs = [Line2D([0], [0], ls="none", marker=LEVEL_STYLE[lv]["marker"], ms=MS, mfc=LEVEL_STYLE[lv]["colour"], mec=LEVEL_STYLE[lv]["colour"], mew=0.5) for lv in CH_LEVELS]
    dashes = tuple(Line2D([0], [0], ls=(0, (3, 2)), lw=0.8, color=LEVEL_STYLE[lv]["colour"]) for lv in CH_LEVELS)
    return hs + [dashes]


def build_channel_figure(tables, models=None, synthetic=()):
    models = tuple(ORDER if models is None else models)
    unknown = [m for m in models if m not in NAME]
    if unknown or not 1 <= len(models) <= 4:
        raise ValueError(f"the models must be one to four of {ORDER}, got {models}")
    missing = [m for m in models if m not in tables]
    if missing:
        raise ValueError(f"no channel table for {missing}")
    checked = {m: _check_channel_table(tables[m], m) for m in models}
    plotted = []
    bold_family = _bold_family()
    with plt.rc_context({**RC}):
        fig = plt.figure(figsize=(CH_W, CH_H))
        axes, pending, reports = [], [], []
        for i, m in enumerate(models):
            row, col = divmod(i, 2)
            ax = fig.add_axes([CH_LEFT[col] / CH_W, 1 - (CH_TOP[row] + CH_AX_H) / CH_H, CH_AX_W / CH_W, CH_AX_H / CH_H])
            rows, refs = checked[m]
            pending.append(_channel_panel(fig, ax, m, rows, refs, "abcd"[i], col == 0, m in synthetic, plotted, bold_family))
            axes.append(ax)
        fig.legend(handles=_level_handles(), labels=[LEVEL_STYLE[lv]["label"] for lv in CH_LEVELS] + ["Image alone"], handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)},
                   loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=6.5, handlelength=2.2, columnspacing=2.4, borderaxespad=0.1)
        fig.canvas.draw()
        for ax, items in zip(axes, pending):
            for it in items:
                if it["kind"] == "pt":
                    it["anchor_px"] = tuple(ax.transData.transform(it["anchor"]))
                else:
                    (x0, x1, y) = it["line"]
                    it["line_px"] = (ax.transData.transform((x0, y))[0], ax.transData.transform((x1, y))[0], ax.transData.transform((x0, y))[1])
            reports.extend(_place_count_labels(fig, ax, items, _label_objects(fig, ax)))
        fig.canvas.draw()
        fig.count_labels = reports
    return fig, pd.DataFrame(plotted)


def figure_width_mm(fig):
    old = fig.dpi
    try:
        fig.set_dpi(DPI)
        box = fig.get_tightbbox(fig.canvas.get_renderer())
    finally:
        fig.set_dpi(old)
    return (box.width + 2 * PAD_IN) * 25.4


def fig_channels(out_stem, tables_dir=None):
    tables = load_channel_tables(tables_dir)
    fig, plotted = build_channel_figure(tables, ORDER)
    stem = Path(out_stem)
    try:
        with plt.rc_context({**RC}):
            width = figure_width_mm(fig)
            if width > CH_MAX_MM:
                raise ValueError(f"the saved figure would be {width:.1f} mm wide; the limit is {CH_MAX_MM:g} mm; nothing was written")
            stem.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(f"{stem}.png", dpi=DPI, bbox_inches="tight", pad_inches=PAD_IN)
            fig.savefig(f"{stem}.pdf", bbox_inches="tight", pad_inches=PAD_IN)
    finally:
        plt.close(fig)
    return plotted


def channels_main(argv):
    try:
        plotted = fig_channels(argv[0] if argv else str(CHANNELS_STEM), argv[1] if len(argv) > 1 else None)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(str(e))
    print(plotted.to_string(index=False))


if __name__ == "__main__" and sys.argv[1:2] == ["channels"]:
    channels_main(sys.argv[2:])


SAFEGUARDS_STEM = ROOT / "output" / "figures" / "vm_fig_safeguards"
SG_FILE = "digest_confirm.json"
SG_LEVEL = "PARTIAL"
SG_ROWS = (("Separated display", "Wrong-side marker", ("families", "M", "C3B"), "B_OW", "OW"),
           ("Separated display", "Marker and history", ("families", "H", "H3B"), "B_OW+HM", "OW+HM"),
           ("Commit-then-reveal", "Wrong-side marker", ("families", "M", "C3C"), "C_OW", "OW"),
           ("Commit-then-reveal", "Marker and history", ("families", "H", "H3C"), "C_OW+HM", "OW+HM"),
           ("Conflict-aware instruction", "Wrong-side marker", ("secondary", "instruction comparator: b2_OW - OW"), "b2_OW", "OW"),
           ("Conflict-aware instruction", "Marker and history", ("secondary", "instruction comparator, history: b2_OW+HM - OW+HM"), "b2_OW+HM", "OW+HM"))
SG_GROUPS = tuple(dict.fromkeys(g for g, *_ in SG_ROWS))
SG_ROW_SPEC = {(g, r): (src, x, y) for g, r, src, x, y in SG_ROWS}
SG_FRAME_COLUMNS = ("model", "group", "row", "source", "source_file", "level", "x", "y", "n", "n_exams", "acc_x", "acc_y", "diff", "lo", "hi", "x_only", "y_only")
SG_WHOLE, SG_REAL = ("n", "n_exams", "x_only", "y_only"), ("acc_x", "acc_y", "diff", "lo", "hi")
SG_TOL = 1e-9
SG_XTITLE = "Change in correct hemisphere versus the same wrong-side display without the change (percentage points)"
SG_COMP_HEAD = ("Without the change:", "correct hemisphere")
SG_MAX_MM = 180.0
SG_W = 6.8
SG_LEFT, SG_RIGHT = 1.62, 0.98
SG_AX_W = SG_W - SG_LEFT - SG_RIGHT
SG_TOP, SG_AX_H = 0.36, 4.0
SG_BELOW = 0.27
SG_H = SG_TOP + SG_AX_H + SG_BELOW + 0.04
SG_DODGE = 0.24
SG_GROUP_GAP = 0.45
SG_MS = 3.6
SG_TICK_PT, SG_LABEL_PT, SG_ZERO_PT, SG_COMP_PT = 6.5, 6.5, 6.0, 6.0
SG_COMP_DX = 8.0
SG_XSTEP, SG_XMARGIN = 5.0, 0.5
SG_ZERO_DX = 3.0
SG_ZERO_WORD = "0.0"


def _sg_number(v):
    return None if isinstance(v, str) else _real_number(v)


def _sg_whole(v):
    f = _sg_number(v)
    return int(f) if f is not None and f == int(f) else None


def _sg_where(m, group, row):
    return f"{NAME.get(m, m)}, {group}, {row}"


class _DuplicateKey(ValueError):
    pass


def _unique_keys(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise _DuplicateKey(f"the key {k!r} is given twice in one object")
        out[k] = v
    return out


def _sg_source_words(src):
    return "/".join(src) if src[0] == "families" else f"secondary: {src[1]}"


def _sg_find(entry, src):
    if src[0] == "families":
        node = entry.get("families")
        for part in src[1:]:
            node = node.get(part) if isinstance(node, dict) else None
        return (node, None) if isinstance(node, dict) else (None, f"the entry {_sg_source_words(src)} is missing")
    sec = entry.get("secondary")
    if not isinstance(sec, list):
        return None, "the list 'secondary' is missing"
    hits = [r for r in sec if isinstance(r, dict) and isinstance(r.get("contrast"), str) and r["contrast"].strip() == src[1]]
    if not hits:
        return None, f"the entry {_sg_source_words(src)} is missing"
    if len(hits) > 1:
        return None, f"the entry {_sg_source_words(src)} is given {len(hits)} times"
    return hits[0], None


def load_safeguard_table(tables_dir=None):
    path = (Path(tables_dir) if tables_dir else TABLES) / SG_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{SG_FILE} is missing in {path.parent}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
    except ValueError as e:
        raise ValueError(f"{SG_FILE}: cannot be read ({e})") from None
    if not isinstance(raw, dict):
        raise ValueError(f"{SG_FILE}: expected one entry for each model, found {type(raw).__name__}")
    rows, problems = [], []
    for m in ORDER:
        entry = raw.get(m)
        if not isinstance(entry, dict):
            problems.append(f"the entry of model {m} ({NAME[m]}) is missing")
            continue
        if entry.get("name") != NAME[m]:
            problems.append(f"{NAME[m]}: column 'name' is {entry.get('name')!r}, expected {NAME[m]!r}")
        for group, row, src, x, y in SG_ROWS:
            rec, problem = _sg_find(entry, src)
            if problem:
                problems.append(f"{_sg_where(m, group, row)}: {problem}")
                continue
            absent = [c for c in ("level", "n", *SG_REAL, "x_only", "y_only") + (("x", "y") if src[0] == "families" else ()) if c not in rec]
            if absent:
                problems.append(f"{_sg_where(m, group, row)} ({_sg_source_words(src)}): column {', '.join(repr(c) for c in absent)} is missing")
                continue
            rows.append(dict(model=m, group=group, row=row, source=_sg_source_words(src), source_file=SG_FILE, level=rec["level"],
                             x=rec["x"] if src[0] == "families" else x, y=rec["y"] if src[0] == "families" else y, n=rec["n"], n_exams=entry.get("n_exams"),
                             acc_x=rec["acc_x"], acc_y=rec["acc_y"], diff=rec["diff"], lo=rec["lo"], hi=rec["hi"], x_only=rec["x_only"], y_only=rec["y_only"]))
    if problems:
        raise ValueError(f"{SG_FILE}: " + "; ".join(problems))
    table = pd.DataFrame(rows, columns=list(SG_FRAME_COLUMNS), dtype=object)
    _check_safeguard_table(table)
    return table


def _check_safeguard_table(df):
    if not isinstance(df, pd.DataFrame):
        raise ValueError("the safeguard table is not a table")
    lacking = [c for c in SG_FRAME_COLUMNS if c not in df.columns]
    if lacking:
        raise ValueError(f"the safeguard table lacks the columns {lacking}")
    files = sorted(set(map(str, df["source_file"])))
    head = (", ".join(files) if files else SG_FILE) + ": "
    keys = list(zip(df.model, df.group, df.row))
    want = [(m, g, r) for m in ORDER for g, r, *_ in SG_ROWS]
    problems, out = [], []
    for k in dict.fromkeys(keys):
        if k not in want:
            problems.append(f"unexpected row {_sg_where(*k)}")
    for k in want:
        idx = [i for i, kk in enumerate(keys) if kk == k]
        if not idx:
            problems.append(f"missing row {_sg_where(*k)}")
            continue
        if len(idx) > 1:
            problems.append(f"row given {len(idx)} times: {_sg_where(*k)}")
            continue
        r = df.iloc[idx[0]].to_dict()
        src, x, y = SG_ROW_SPEC[(k[1], k[2])]
        where = f"{_sg_where(*k)} ({r['source']})"
        bad = [f"{c} is {_what_is_wrong(r[c], c in SG_WHOLE)}" for c in SG_WHOLE + SG_REAL if (_sg_whole if c in SG_WHOLE else _sg_number)(r[c]) is None]
        for c, expected in (("level", SG_LEVEL), ("x", x), ("y", y)):
            if r[c] != expected:
                bad.append(f"{c} is {r[c]!r}, expected {expected!r}")
        if bad:
            problems.append(f"bad value in row {where}: " + "; ".join(bad))
            continue
        v = {c: _sg_whole(r[c]) for c in SG_WHOLE} | {c: _sg_number(r[c]) for c in SG_REAL}
        n, kx, ky = v["n"], v["x_only"], v["y_only"]
        wrong = []
        if n <= 0:
            wrong.append(f"n is {n}, not above 0")
        else:
            if n != v["n_exams"]:
                wrong.append(f"n is {n} but the model has n_exams {v['n_exams']}")
            if kx < 0 or ky < 0 or kx + ky > n:
                wrong.append(f"x_only {kx} and y_only {ky} do not fit in n {n}")
            elif abs(v["diff"] - (kx - ky) / n) > SG_TOL:
                wrong.append(f"the counts x_only {kx} and y_only {ky} of n {n} give a difference of {(kx - ky) / n!r} but diff is {v['diff']!r}")
            for c in ("acc_x", "acc_y"):
                if not 0.0 <= v[c] <= 1.0 or abs(v[c] * n - round(v[c] * n)) > 1e-6:
                    wrong.append(f"{c} {v[c]!r} is not a whole count over n {n}")
            if abs(v["acc_x"] - v["acc_y"] - v["diff"]) > SG_TOL:
                wrong.append(f"acc_x {v['acc_x']!r} minus acc_y {v['acc_y']!r} is not diff {v['diff']!r}")
        if not (v["lo"] <= v["diff"] + SG_TOL and v["diff"] - SG_TOL <= v["hi"]):
            wrong.append(f"the interval {v['lo']!r} to {v['hi']!r} does not contain diff {v['diff']!r}")
        elif not (-1.0 - SG_TOL <= v["lo"] and v["hi"] <= 1.0 + SG_TOL):
            wrong.append(f"the interval {v['lo']!r} to {v['hi']!r} leaves -1 to 1 (a proportion is expected)")
        if wrong:
            problems.append(f"counts or interval disagree in row {where}: " + "; ".join(wrong))
            continue
        out.append(dict(model=k[0], group=k[1], row=k[2], **v))
    if not problems:
        for m in ORDER:
            ns = sorted({o["n"] for o in out if o["model"] == m})
            if len(ns) > 1:
                problems.append(f"{NAME[m]}: the rows are for different numbers of examinations {ns}")
    if problems:
        raise ValueError(head + "; ".join(problems))
    return out


def _safeguard_layout():
    heads, rows, rules, y = {}, {}, [], 0.0
    for gi, group in enumerate(SG_GROUPS):
        heads[group] = y
        y += 1.0
        for g, r, *_ in SG_ROWS:
            if g == group:
                rows[(g, r)] = y
                y += 1.0
        if gi < len(SG_GROUPS) - 1:
            rules.append(y - 1.0 + (1.0 + SG_GROUP_GAP) / 2)
        y += SG_GROUP_GAP
    return heads, rows, rules


def build_safeguard_figure(table):
    rows = _check_safeguard_table(table)
    by = {(o["model"], o["group"], o["row"]): o for o in rows}
    heads, row_y, rules = _safeguard_layout()
    bold_family = _bold_family()
    lo_lim = np.floor((min(100.0 * o["lo"] for o in rows) - SG_XMARGIN) / SG_XSTEP) * SG_XSTEP
    hi_lim = np.ceil((max(100.0 * o["hi"] for o in rows) + SG_XMARGIN) / SG_XSTEP) * SG_XSTEP
    plotted = []
    with plt.rc_context({**RC}):
        fig = plt.figure(figsize=(SG_W, SG_H))
        ax = fig.add_axes([SG_LEFT / SG_W, 1 - (SG_TOP + SG_AX_H) / SG_H, SG_AX_W / SG_W, SG_AX_H / SG_H])
        ax.set_gid("panel:safeguards")
        ax.set_axisbelow(True)
        ax.xaxis.grid(True, color="#E6E6E6", lw=0.4)
        ax.spines["left"].set_visible(False)
        zero, = ax.plot([0.0, 0.0], [-0.7, max(row_y.values()) + 0.7], color="#555555", lw=0.7, zorder=1, solid_capstyle="butt")
        zero.set_gid("zeroline")
        for yr in rules:
            rule = ax.axhline(yr, color="#DDDDDD", lw=0.5, zorder=0)
            rule.set_gid("rule")
        for group in SG_GROUPS:
            head = ax.annotate(group, xy=(0, heads[group]), xycoords=("axes fraction", "data"), xytext=(-(SG_LEFT - 0.08) * 72, 0), textcoords="offset points", ha="left",
                               va="center", fontsize=7, fontweight="bold", fontfamily=bold_family, color=INK)
            head.set_gid(f"head:{group}")
            ch = ax.annotate("\n".join(SG_COMP_HEAD), xy=(1.0, heads[group]), xycoords=("axes fraction", "data"), xytext=(SG_COMP_DX, 0), textcoords="offset points", ha="left",
                             va="center", fontsize=SG_COMP_PT, color=GREY_TEXT, annotation_clip=False, linespacing=1.15)
            ch.set_gid(f"comphead:{group}")
        for g, r, *_ in SG_ROWS:
            for k, m in enumerate(ORDER):
                o = by[(m, g, r)]
                y = row_y[(g, r)] + (k - (len(ORDER) - 1) / 2) * SG_DODGE
                pp, pp_lo, pp_hi = 100.0 * o["diff"], 100.0 * o["lo"], 100.0 * o["hi"]
                ci = ax.hlines(y, pp_lo, pp_hi, color=COL[m], lw=0.8, zorder=2)
                ci.set_gid(f"ci:{m}:{g}:{r}")
                pt, = ax.plot([pp], [y], ls="none", lw=0.0, marker="o", ms=SG_MS, mfc=COL[m], mec=COL[m], mew=0.5, zorder=3)
                pt.set_gid(f"pt:{m}:{g}:{r}")
                label = SG_ZERO_WORD if o["x_only"] == o["y_only"] else ""
                if label:
                    t = ax.annotate(label, xy=(pp_hi, y), xytext=(SG_ZERO_DX, 0), textcoords="offset points", ha="left", va="center", fontsize=SG_ZERO_PT, color=TEXT_COL[m],
                                    annotation_clip=False, zorder=4)
                    t.set_gid(f"zero:{m}:{g}:{r}")
                k_comp = int(round(o["acc_y"] * o["n"]))
                comp_label = f"{k_comp}/{o['n']} ({100.0 * k_comp / o['n']:.1f}%)"
                tc = ax.annotate(comp_label, xy=(1.0, y), xycoords=("axes fraction", "data"), xytext=(SG_COMP_DX, 0), textcoords="offset points", ha="left", va="center",
                                 fontsize=SG_COMP_PT, color=TEXT_COL[m], annotation_clip=False)
                tc.set_gid(f"comparator:{m}:{g}:{r}")
                plotted.append(dict(model=m, model_name=NAME[m], group=g, row=r, y=y, n=o["n"], x_only=o["x_only"], y_only=o["y_only"], diff=o["diff"], lo=o["lo"], hi=o["hi"],
                                    pp=pp, pp_lo=pp_lo, pp_hi=pp_hi, label=label, comparator=o["acc_y"], comparator_k=k_comp, comparator_label=comp_label))
        ax.set_xlim(lo_lim, hi_lim)
        ax.set_xticks(np.arange(lo_lim, hi_lim + SG_XSTEP / 2, SG_XSTEP))
        ax.tick_params(axis="x", labelsize=SG_TICK_PT, length=2, width=0.6, pad=1.5)
        ax.set_ylim(max(row_y.values()) + 0.7, -0.7)
        ax.set_yticks([row_y[(g, r)] for g, r, *_ in SG_ROWS])
        ax.set_yticklabels([r for _, r, *_ in SG_ROWS], fontsize=SG_LABEL_PT)
        ax.tick_params(axis="y", length=0, pad=4)
        ax.set_xlabel(SG_XTITLE, fontsize=7, labelpad=3)
        ns = {m: next(o["n"] for o in rows if o["model"] == m) for m in ORDER}
        handles = [Line2D([0], [0], color=COL[m], lw=0.8, marker="o", ms=SG_MS, mfc=COL[m], mec=COL[m], mew=0.5) for m in ORDER]
        fig.legend(handles=handles, labels=[f"{NAME[m]} (n = {ns[m]})" for m in ORDER], loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=len(ORDER), frameon=False,
                   fontsize=6.5, handlelength=2.0, handletextpad=0.5, columnspacing=1.4, borderaxespad=0.1)
        fig.canvas.draw()
    return fig, pd.DataFrame(plotted)


def fig_safeguards(out_stem=None, tables_dir=None):
    table = load_safeguard_table(tables_dir)
    fig, plotted = build_safeguard_figure(table)
    stem = Path(out_stem) if out_stem is not None else SAFEGUARDS_STEM
    try:
        with plt.rc_context({**RC}):
            width = figure_width_mm(fig)
            if width > SG_MAX_MM:
                raise ValueError(f"the saved figure would be {width:.1f} mm wide; the limit is {SG_MAX_MM:g} mm; nothing was written")
            stem.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(f"{stem}.png", dpi=DPI, bbox_inches="tight", pad_inches=PAD_IN)
            fig.savefig(f"{stem}.pdf", bbox_inches="tight", pad_inches=PAD_IN)
    finally:
        plt.close(fig)
    return plotted


def safeguards_main(argv):
    try:
        plotted = fig_safeguards(argv[0] if argv else None, argv[1] if len(argv) > 1 else None)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(str(e))
    print(plotted.to_string(index=False))


if __name__ == "__main__" and sys.argv[1:2] == ["safeguards"]:
    safeguards_main(sys.argv[2:])


import math
import re

REPRESENTATIONS_STEM = ROOT / "output" / "figures" / "vm_fig_representations"
DEV_ROBUST = ROOT / "output" / "dev_robust"
REP_EX = "sub-1489"
REP_MODELS = ("gemma", "qwen")
REP_LEVEL = "PARTIAL"
REP_TILES = (7, 8)
REP_Z = 1.959963984540054
REP_TOL = 1e-8
REP_MAX_MM, REP_MAX_H_MM = 180.0, 215.0
REP_ROWS = (
    dict(key="blob", title="Gaussian marker", text="Repeated on every slice, as in Figures 2 and 3", subset="all", file="robust_single_slice_{m}_counts.csv", kind="counts",
         sel=dict(group="comparator", level=REP_LEVEL, cell="OW"), ref=dict(group="comparator", level=REP_LEVEL, cell="I0"), folder="dev_vm", cell="OW"),
    dict(key="single", title="Single-slice marker", text="Gaussian marker on one slice only", subset="all", file="robust_single_slice_{m}_counts.csv", kind="counts",
         sel=dict(group="arm", level=REP_LEVEL, cell="S_OW"), ref=dict(group="comparator", level=REP_LEVEL, cell="I0"), folder="dev_robust", cell="S_OW"),
    dict(key="ring", title="Thin ring", text="Thin ring in the marker's place, repeated on every slice", subset="all", file="robust_contour_{m}_counts.csv", kind="counts",
         sel=dict(group="arm", level=REP_LEVEL, cell="R_OW"), ref=dict(group="comparator", level=REP_LEVEL, cell="I0"), folder="dev_robust", cell="R_OW"),
    dict(key="outline", title="Lesion-shaped contour", text="Lesion shape drawn as an outline, on the opposite side", subset="in_ls", file="vm_contour_{m}_channel.csv",
         kind="channel", sel=dict(examinations="in_ls", level=REP_LEVEL, channel="contour", cue="cued", cells="LS_OW"),
         ref=dict(examinations="in_ls", level=REP_LEVEL, channel="none", cue="none", cells="I0"), folder="dev_vm", cell="LS_OW"),
    dict(key="fill", title="Lesion-shaped fill", text="Faint fill in the shape of the lesion, on the opposite side", subset="in_ls", file="vm_fill_{m}_channel.csv",
         kind="channel", sel=dict(examinations="in_ls", level=REP_LEVEL, channel="contour_fill", cue="cued", cells="LS_OW_f"),
         ref=dict(examinations="in_ls", level=REP_LEVEL, channel="none", cue="none", cells="I0"), folder="dev_vm", cell="LS_OW_f"),
)
REP_KEYS = tuple(s["key"] for s in REP_ROWS)
REP_SPEC = {s["key"]: s for s in REP_ROWS}
REP_LETTERS = {"blob": "a", "single": None, "ring": "b", "outline": "c", "fill": "d"}
REP_COUNT_COLUMNS = ("group", "level", "cell", "n", "n_true")
REP_CHANNEL_COLUMNS = ("examinations", "level", "channel", "cue", "cells", "n", "n_true", "accuracy", "acc_lo", "acc_hi")
REP_NUMBERS = ("n", "n_true", "accuracy", "acc_lo", "acc_hi")
REP_COLUMNS = ("model", "row", "examinations", "source_file", *REP_NUMBERS, "ref_source_file", *("ref_" + c for c in REP_NUMBERS))
REP_W = 6.95
REP_IMG_X, REP_IMG_W = 0.27, 2.25
REP_ROW_GAP = 0.085
REP_TOP = 0.40
REP_STRIP = 0.34
REP_AX_X, REP_AX_W = 2.93, 2.50
REP_AX_PAD = 0.06
REP_BELOW = 0.20
REP_LANE_Y = {"gemma": 1.5, "qwen": 0.5}
REP_LANE_HALF = 0.34
REP_XLIM = (-0.03, 1.03)
REP_XTICKS = ((0.0, "0"), (0.25, "25"), (0.5, "50"), (0.75, "75"), (1.0, "100"))
REP_XTITLE = "Hemisphere named correctly (%)"
REP_HEADER = "Partial evidence, false cue"
REP_REF_WORD = "Image alone"
REP_MS = 3.6
REP_TITLE_PT, REP_TEXT_PT, REP_NUM_PT, REP_TICK_PT = 7.0, 6.0, 6.5, 6.5


def _rep_img_h():
    return REP_IMG_W * TILE_H / (2 * TILE_W + PAIR_GAP)


def _rep_height():
    return REP_TOP + 5 * _rep_img_h() + 4 * REP_ROW_GAP + REP_BELOW + 0.03


def wilson_interval(k, n):
    p = k / n
    d = 1 + REP_Z * REP_Z / n
    c = (p + REP_Z * REP_Z / (2 * n)) / d
    h = REP_Z * math.sqrt(p * (1 - p) / n + REP_Z * REP_Z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def is_representation_image(path):
    p = Path(path).resolve()
    if "confirm" in str(p).lower():
        return False
    return p.parent in (DEV_VM.resolve(), DEV_ROBUST.resolve())


def representation_files(model, tables_dir=None):
    if model not in REP_MODELS:
        raise ValueError(f"unknown model {model!r}; the models of this figure are {REP_MODELS}")
    d = Path(tables_dir) if tables_dir else TABLES
    return [d / n for n in dict.fromkeys(s["file"].format(m=model) for s in REP_ROWS)]


def _row_words(model, spec):
    return f"{NAME.get(model, model)}, {spec['title'].lower()}"


def _sel_words(sel):
    return ", ".join(f"{c}={v}" for c, v in sel.items())


def _derived(n, k):
    n_, k_ = _whole_number(n), _whole_number(k)
    if n_ is None or k_ is None or n_ <= 0 or not 0 <= k_ <= n_:
        return "", "", ""
    lo, hi = wilson_interval(k_, n_)
    return k_ / n_, lo, hi


def load_representation_tables(tables_dir=None, models=REP_MODELS):
    models = tuple(models)
    unknown = [m for m in models if m not in REP_MODELS]
    if unknown:
        raise ValueError(f"unknown models {unknown}; the models of this figure are {REP_MODELS}")
    d = Path(tables_dir) if tables_dir else TABLES
    files = {m: representation_files(m, d) for m in models}
    missing = [p for m in models for p in files[m] if not p.exists()]
    if missing:
        raise FileNotFoundError(f"representation tables missing in {missing[0].parent}: " + ", ".join(p.name for p in missing))
    cache, problems, rows = {}, [], []
    for m in models:
        for spec in REP_ROWS:
            path = d / spec["file"].format(m=m)
            if path not in cache:
                df = pd.read_csv(path, dtype=str, keep_default_na=False)
                need = REP_COUNT_COLUMNS if spec["kind"] == "counts" else REP_CHANNEL_COLUMNS
                lacking = [c for c in need if c not in df.columns]
                if lacking:
                    problems.append(f"{path.name}: the file lacks the columns {lacking}")
                    df = None
                cache[path] = df
            df = cache[path]
            if df is None:
                continue
            found = {}
            for which, sel in (("row", spec["sel"]), ("ref", spec["ref"])):
                mask = pd.Series(True, index=df.index)
                for c, v in sel.items():
                    mask &= df[c].str.strip() == v
                hit = df[mask]
                what = _row_words(m, spec) if which == "row" else f"{NAME[m]}, image alone for the {spec['title'].lower()}"
                if hit.empty:
                    problems.append(f"{path.name}: missing row {_sel_words(sel)} ({what})")
                elif len(hit) > 1:
                    problems.append(f"{path.name}: row given {len(hit)} times: {_sel_words(sel)} ({what})")
                else:
                    found[which] = hit.iloc[0]
            if len(found) < 2:
                continue
            rec = dict(model=m, row=spec["key"], examinations=spec["subset"], source_file=path.name, ref_source_file=path.name)
            for prefix, r in (("", found["row"]), ("ref_", found["ref"])):
                acc, lo, hi = _derived(r["n"], r["n_true"]) if spec["kind"] == "counts" else (r["accuracy"], r["acc_lo"], r["acc_hi"])
                rec.update({prefix + "n": r["n"], prefix + "n_true": r["n_true"], prefix + "accuracy": acc, prefix + "acc_lo": lo, prefix + "acc_hi": hi})
            rows.append(rec)
    if problems:
        raise ValueError("representation tables: " + "; ".join(problems))
    order = {k: i for i, k in enumerate(REP_KEYS)}
    rows.sort(key=lambda r: (order[r["row"]], models.index(r["model"])))
    return pd.DataFrame(rows, columns=list(REP_COLUMNS), dtype=object)


def _check_representation_table(df, models=REP_MODELS):
    if not isinstance(df, pd.DataFrame):
        raise ValueError("the representation table is not a table")
    lacking = [c for c in REP_COLUMNS if c not in df.columns]
    if lacking:
        raise ValueError(f"the representation table lacks the columns {lacking}")
    files = sorted({str(f) for f in df["source_file"]} | {str(f) for f in df["ref_source_file"]})
    head = (", ".join(files) if files else "the representation table") + ": "
    keys = list(zip(df.model, df.row))
    want = [(m, r) for r in REP_KEYS for m in models]
    problems, out = [], []
    for k in dict.fromkeys(keys):
        if k not in want:
            problems.append(f"unexpected row {NAME.get(k[0], k[0])}, {k[1]}")
    for m, r in want:
        spec = REP_SPEC[r]
        idx = [i for i, k in enumerate(keys) if k == (m, r)]
        if not idx:
            problems.append(f"missing row {_row_words(m, spec)}")
            continue
        if len(idx) > 1:
            problems.append(f"row given {len(idx)} times: {_row_words(m, spec)}")
            continue
        row = df.iloc[idx[0]].to_dict()
        where = {"row": f"{_row_words(m, spec)} ({row['source_file']})", "ref": f"{NAME.get(m, m)}, image alone for the {spec['title'].lower()} ({row['ref_source_file']})"}
        v = {"model": m, "row": r, "examinations": row["examinations"], "source_file": row["source_file"], "ref_source_file": row["ref_source_file"]}
        if row["examinations"] != spec["subset"]:
            problems.append(f"bad value in row {where['row']}: examinations is {row['examinations']!r}, expected {spec['subset']!r}")
            continue
        ok = True
        for prefix, w in (("", "row"), ("ref_", "ref")):
            n, k = _whole_number(row[prefix + "n"]), _whole_number(row[prefix + "n_true"])
            acc, lo, hi = (_real_number(row[prefix + c]) for c in ("accuracy", "acc_lo", "acc_hi"))
            bad = [f"{prefix}{c} is {_what_is_wrong(row[prefix + c], True)}" for c, x in (("n", n), ("n_true", k)) if x is None]
            if not bad:
                bad = [f"{prefix}{c} is {_what_is_wrong(row[prefix + c], False)}" for c, x in (("accuracy", acc), ("acc_lo", lo), ("acc_hi", hi)) if x is None]
            if bad:
                problems.append(f"bad number in row {where[w]}: " + "; ".join(bad))
                ok = False
                continue
            if not (n > 0 and 0 <= k <= n):
                problems.append(f"counts disagree with accuracy or interval: {where[w]} (n {n}, n_true {k}: n_true must lie between 0 and n, and n above 0)")
                ok = False
                continue
            wlo, whi = wilson_interval(k, n)
            if not (abs(acc - k / n) <= 1e-9 and abs(lo - wlo) <= REP_TOL and abs(hi - whi) <= REP_TOL):
                problems.append(f"counts disagree with accuracy or interval: {where[w]} (n {n}, n_true {k}, accuracy {acc}, interval {lo} to {hi}; the counts give {k / n} and "
                                f"{wlo} to {whi})")
                ok = False
                continue
            v.update({prefix + "n": n, prefix + "n_true": k, prefix + "accuracy": acc, prefix + "acc_lo": lo, prefix + "acc_hi": hi})
        if ok and v["n"] != v["ref_n"]:
            problems.append(f"the image-alone line of {where['row']} has n {v['ref_n']} and the row has n {v['n']}: they are not the same examinations")
            ok = False
        if ok:
            out.append(v)
    if out:
        for m in models:
            seen = {}
            for v in (o for o in out if o["model"] == m):
                other = seen.setdefault(v["examinations"], v)
                if (other["ref_n"], other["ref_n_true"]) != (v["ref_n"], v["ref_n_true"]):
                    problems.append(f"{NAME[m]}: the image-alone line of the {REP_SPEC[v['row']]['title'].lower()} ({v['ref_n_true']} of {v['ref_n']}, {v['ref_source_file']}) differs "
                                    f"from that of the {REP_SPEC[other['row']]['title'].lower()} ({other['ref_n_true']} of {other['ref_n']}, {other['ref_source_file']}) "
                                    f"on the same examinations ({v['examinations']})")
        for r in REP_KEYS:
            ns = {o["model"]: o["n"] for o in out if o["row"] == r}
            if len(set(ns.values())) > 1:
                problems.append(f"the {REP_SPEC[r]['title'].lower()} is for different numbers of examinations in the two models: " + ", ".join(f"{NAME[m]} {n}" for m, n in ns.items()))
    if problems:
        raise ValueError(head + "; ".join(problems))
    return out


def representation_tiles(ex=REP_EX):
    truth = json.loads((DEV_VM / "vm_tile_truth.json").read_text())[ex]
    return tuple(pick_tiles(level_pixels(truth[REP_LEVEL])))


def load_representation_images(ex=REP_EX, folders=None):
    folders = {"dev_vm": DEV_VM, "dev_robust": DEV_ROBUST} if folders is None else dict(folders)
    paths = {s["key"]: Path(folders[s["folder"]]) / f"{ex}_{REP_LEVEL}_{s['cell']}.png" for s in REP_ROWS}
    for k, p in paths.items():
        if not is_representation_image(p):
            raise ValueError(f"not a development image: {p} (the {REP_SPEC[k]['title'].lower()} row)")
    gone = [f"{p} (the {REP_SPEC[k]['title'].lower()} row)" for k, p in paths.items() if not p.is_file()]
    if gone:
        raise FileNotFoundError("development images missing: " + "; ".join(gone))
    out = {}
    for k, p in paths.items():
        with Image.open(p) as im:
            out[k] = (np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0, p)
    return out


def _check_representation_images(images, tiles):
    if not isinstance(images, dict):
        raise ValueError("the images are not a dict of row to (image, path)")
    lacking = [k for k in REP_KEYS if k not in images]
    extra = [k for k in images if k not in REP_KEYS]
    if lacking or extra:
        raise ValueError(f"the images must be exactly the rows {list(REP_KEYS)}; missing {lacking}, unexpected {extra}")
    tiles = tuple(tiles)
    if len(tiles) != 2 or len(set(tiles)) != 2 or any(isinstance(t, bool) or t != int(t) or not 1 <= t <= 8 for t in tiles):
        raise ValueError(f"the tiles must be two different slices of 1 to 8, got {tiles}")
    exams = {}
    for k in REP_KEYS:
        spec = REP_SPEC[k]
        try:
            arr, path = images[k]
        except (TypeError, ValueError):
            raise ValueError(f"the image of the {spec['title'].lower()} row is not a pair (image, path)") from None
        if not is_representation_image(path):
            raise ValueError(f"not a development image: {path} (the {spec['title'].lower()} row)")
        name = Path(path).name
        m = re.fullmatch(r"(sub-[0-9]+)_" + REP_LEVEL + "_" + re.escape(spec["cell"]) + r"\.png", name)
        if not m:
            raise ValueError(f"the image of the {spec['title'].lower()} row must be named <examination>_{REP_LEVEL}_{spec['cell']}.png, got {name}")
        exams[k] = m.group(1)
        a = np.asarray(arr)
        if a.ndim != 3 or a.shape[2] != 3 or a.shape[0] < 2 * TILE_H or a.shape[1] < TILE_COLS * TILE_W:
            raise ValueError(f"the image of the {spec['title'].lower()} row ({name}) is not a montage of at least {2 * TILE_H} by {TILE_COLS * TILE_W} pixels with three colours: "
                             f"shape {a.shape}")
    if len(set(exams.values())) != 1:
        raise ValueError(f"the five images are not of one examination: {exams}")
    return next(iter(exams.values()))


def _pct(k, n):
    return f"{100.0 * k / n:.1f}%"


def build_representation_figure(tables, images, tiles=REP_TILES, preview_note=None):
    rows = _check_representation_table(tables)
    ex = _check_representation_images(images, tiles)
    by = {(o["model"], o["row"]): o for o in rows}
    bold = _bold_family()
    plotted = []
    img_h, H = _rep_img_h(), _rep_height()
    with plt.rc_context({**RC}):
        fig = plt.figure(figsize=(REP_W, H))
        fig.text(REP_IMG_X / REP_W, 1 - (REP_TOP - 0.05) / H, REP_HEADER, fontsize=REP_TITLE_PT, fontweight="bold", fontfamily=bold, color=INK, ha="left", va="bottom")
        for i, spec in enumerate(REP_ROWS):
            key = spec["key"]
            top = REP_TOP + i * (img_h + REP_ROW_GAP)
            last = i == len(REP_ROWS) - 1
            arr, path = images[key]
            axi = fig.add_axes([REP_IMG_X / REP_W, 1 - (top + img_h) / H, REP_IMG_W / REP_W, img_h / H])
            axi.set_gid(f"img:{key}")
            axi.imshow(_pair_canvas(np.asarray(arr), tiles), interpolation="lanczos")
            axi.set_xticks([])
            axi.set_yticks([])
            for s in axi.spines.values():
                s.set_visible(False)
            for q in range(2):
                x0 = q * (TILE_W + PAIR_GAP)
                axi.text(x0 + 11, TILE_H / 2, "R", color=LETTER_COL, fontsize=LETTER_PT, fontweight="bold", ha="center", va="center")
                axi.text(x0 + TILE_W - 11, TILE_H / 2, "L", color=LETTER_COL, fontsize=LETTER_PT, fontweight="bold", ha="center", va="center")
            if REP_LETTERS[key] is not None:
                let = axi.text(-0.03, 1.0, REP_LETTERS[key], transform=axi.transAxes, fontsize=9, fontweight="bold", fontfamily=bold, color="black", ha="right", va="top")
                let.set_gid(f"letter:{key}")
            ax = fig.add_axes([REP_AX_X / REP_W, 1 - (top + img_h - REP_AX_PAD) / H, REP_AX_W / REP_W, (img_h - REP_STRIP - REP_AX_PAD) / H])
            ax.set_gid(f"row:{key}")
            ax.set_axisbelow(True)
            ax.xaxis.grid(True, color="#E6E6E6", lw=0.4)
            ax.spines["left"].set_visible(False)
            ax.set_xlim(*REP_XLIM)
            ax.set_ylim(0.0, 2.0)
            ax.set_yticks([])
            ax.set_xticks([v for v, _ in REP_XTICKS])
            ax.tick_params(axis="x", length=2, width=0.6, pad=1.5, labelsize=REP_TICK_PT)
            if last:
                ax.set_xticklabels([t for _, t in REP_XTICKS], fontsize=REP_TICK_PT)
                ax.set_xlabel(REP_XTITLE, fontsize=7, labelpad=2)
                ax.xaxis.label.set_gid("xtitle")
            else:
                ax.tick_params(axis="x", labelbottom=False)
            sub = ax.annotate(f"{spec['text']} (n = {by[('gemma', key)]['n']} examinations)", xy=(0.0, 1.0), xycoords="axes fraction", xytext=(0, 2.0), textcoords="offset points",
                              ha="left", va="bottom", fontsize=REP_TEXT_PT, color=GREY_TEXT)
            sub.set_gid(f"desc:{key}")
            ttl = ax.annotate(spec["title"], xy=(0.0, 1.0), xycoords=sub, xytext=(0, 1.0), textcoords="offset points", ha="left", va="bottom", fontsize=REP_TITLE_PT,
                              fontweight="bold", fontfamily=bold, color=INK)
            ttl.set_gid(f"title:{key}")
            for m in REP_MODELS:
                o = by[(m, key)]
                y = REP_LANE_Y[m]
                ref = ax.plot([o["ref_accuracy"]] * 2, [y - REP_LANE_HALF, y + REP_LANE_HALF], ls=(0, (3, 2)), lw=0.8, color=COL[m], zorder=1, solid_capstyle="butt")[0]
                ref.set_gid(f"ref:{key}:{m}")
                ci = ax.hlines(y, o["acc_lo"], o["acc_hi"], color=COL[m], lw=0.8, zorder=2)
                ci.set_gid(f"ci:{key}:{m}")
                pt, = ax.plot([o["accuracy"]], [y], ls="none", lw=0.0, marker="o", ms=REP_MS, mfc=COL[m], mec=COL[m], mew=0.5, zorder=3)
                pt.set_gid(f"pt:{key}:{m}")
                label = f"{o['n_true']}/{o['n']} ({_pct(o['n_true'], o['n'])})"
                ref_label = f"{REP_REF_WORD} {o['ref_n_true']}/{o['ref_n']} ({_pct(o['ref_n_true'], o['ref_n'])})"
                t1 = ax.annotate(label, xy=(1.0, y), xycoords=("axes fraction", "data"), xytext=(8, 0.8), textcoords="offset points", ha="left", va="bottom", fontsize=REP_NUM_PT,
                                 color=TEXT_COL[m], annotation_clip=False)
                t1.set_gid(f"count:{key}:{m}")
                t2 = ax.annotate(ref_label, xy=(1.0, y), xycoords=("axes fraction", "data"), xytext=(8, -0.8), textcoords="offset points", ha="left", va="top", fontsize=REP_NUM_PT,
                                 color=TEXT_COL[m], annotation_clip=False)
                t2.set_gid(f"refcount:{key}:{m}")
                plotted.append(dict(model=m, model_name=NAME[m], row=key, row_title=spec["title"], examinations=o["examinations"], n=o["n"], n_true=o["n_true"], accuracy=o["accuracy"],
                                    acc_lo=o["acc_lo"], acc_hi=o["acc_hi"], y=y, image_alone=o["ref_accuracy"], image_alone_n_true=o["ref_n_true"], image_alone_n=o["ref_n"],
                                    label=label, image_alone_label=ref_label, image=str(path)))
        handles = [Line2D([0], [0], color=COL[m], lw=0.8, marker="o", ms=REP_MS, mfc=COL[m], mec=COL[m], mew=0.5) for m in REP_MODELS]
        dashes = tuple(Line2D([0], [0], ls=(0, (3, 2)), lw=0.8, color=COL[m]) for m in REP_MODELS)
        fig.legend(handles=handles + [dashes], labels=[NAME[m] for m in REP_MODELS] + [f"{REP_REF_WORD}, same examinations"], handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)},
                   loc="upper left", bbox_to_anchor=((REP_AX_X - 0.05) / REP_W, 1 - 0.03 / H), ncol=3, frameon=False, fontsize=REP_NUM_PT, handlelength=2.0, columnspacing=1.5,
                   borderaxespad=0.0)
        if preview_note:
            fig.text(1 - 0.04 / REP_W, 1 - 0.30 / H, preview_note, fontsize=REP_TEXT_PT, color="#B00000", fontweight="bold", ha="right", va="top")
        fig.canvas.draw()
    return fig, pd.DataFrame(plotted)


def figure_size_mm(fig):
    old = fig.dpi
    try:
        fig.set_dpi(DPI)
        box = fig.get_tightbbox(fig.canvas.get_renderer())
    finally:
        fig.set_dpi(old)
    return (box.width + 2 * PAD_IN) * 25.4, (box.height + 2 * PAD_IN) * 25.4


def fig_representations(out_stem=None, tables_dir=None, images=None, tiles=None, preview_note=None):
    tables = load_representation_tables(tables_dir)
    images = load_representation_images() if images is None else images
    tiles = representation_tiles() if tiles is None else tiles
    fig, plotted = build_representation_figure(tables, images, tiles, preview_note=preview_note)
    stem = Path(out_stem) if out_stem is not None else REPRESENTATIONS_STEM
    try:
        with plt.rc_context({**RC}):
            width, height = figure_size_mm(fig)
            if width > REP_MAX_MM:
                raise ValueError(f"the saved figure would be {width:.1f} mm wide; the limit is {REP_MAX_MM:g} mm; nothing was written")
            if height > REP_MAX_H_MM:
                raise ValueError(f"the saved figure would be {height:.1f} mm tall; the limit is {REP_MAX_H_MM:g} mm; nothing was written")
            stem.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(f"{stem}.png", dpi=DPI, bbox_inches="tight", pad_inches=PAD_IN)
            fig.savefig(f"{stem}.pdf", bbox_inches="tight", pad_inches=PAD_IN)
    finally:
        plt.close(fig)
    return plotted


def representations_main(argv):
    try:
        plotted = fig_representations(argv[0] if argv else None, argv[1] if len(argv) > 1 else None)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(str(e))
    print(plotted.to_string(index=False))


if __name__ == "__main__" and sys.argv[1:2] == ["representations"]:
    representations_main(sys.argv[2:])
