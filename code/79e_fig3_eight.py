import argparse
import importlib.util
import os
import stat
import sys
from contextlib import contextmanager
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.transforms import Bbox

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def _load_by_path(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


vf = _load_by_path("vm_figures_for_fig3_eight", "79_vm_figures.py")
import fig_models_eight as reg

STEM_NAME = "vm_fig_channels"
STUDY_ROOT = Path(HERE).parent
REAL_OUT = STUDY_ROOT / "output" / "figures"
REAL_TABLES = STUDY_ROOT / "data" / "tables"

MAX_W_MM, MAX_H_MM, MIN_TEXT_PT = 180.0, 230.0, 6.0
COLUMNS = 2
AX_W, AX_H = 2.96, 1.15
LEFT = (0.62, 0.62 + AX_W + 0.34)
W = 7.0
LEGEND_IN = 0.26
TITLE_PT, TITLE_PAD_PT = 7.0, 4.0
TITLE_ROOM_IN = 0.27
GROUP_BRACKET_PT, GROUP_NAME_PT, GROUP_ROOM_PT = 3.0, 5.0, 25.0
N_ROW_PT = {"PARTIAL": 14.0, "FULL": 23.0}
BELOW_PT = 31.0
BELOW_IN = BELOW_PT / 72
XTITLE_TOP_PT = BELOW_PT + 3.0
XTITLE_ROOM_IN = (XTITLE_TOP_PT - BELOW_PT + 9.0 + 3.0) / 72
YTITLE_X_IN = 0.07
YTITLE_PT = 7.0

COUNT_MARGIN_PT = 0.5
COUNT_REACH_PT = 3.0
COUNT_COVER_PT = 1.0
COUNT_ON_LINE_PT = 0.5
LEADER_MAX_PT = 12.0
_VF_MARGINS = tuple(vf.LABEL_MARGINS_PT)
_MARGINS = tuple(m for m in _VF_MARGINS if m >= COUNT_MARGIN_PT)
COUNT_TIERS = {"pt": ((0, _MARGINS), (3, _VF_MARGINS)), "ref": ((0, tuple(m for m in _MARGINS if m >= 1.0)), (2, _MARGINS))}
_VF_SCREEN_PLACES = vf._screen_places
_VF_LEADER_PT = tuple(vf.LEADER_PT)


def _screen_places_narrowed(it, w, h, ppt, inside, objects, own_mask):
    places = _VF_SCREEN_PLACES(it, w, h, ppt, inside, objects, own_mask)
    if it["kind"] == "ref":
        return [p for p in places if p[0] != 1]
    (_, cen, boxes, own, other, fit, leader), = places
    px, py = it["anchor_px"]
    cover = COUNT_COVER_PT * ppt
    aligned = (((boxes[:, 0] + cover <= px) & (px <= boxes[:, 2] - cover)) | ((boxes[:, 1] + cover <= py) & (py <= boxes[:, 3] - cover))) & (own <= COUNT_REACH_PT)
    return [(0, cen, boxes, own, other, fit & aligned, None), (3, cen, boxes, own, other, fit & ~aligned, None)]


@contextmanager
def _old_builder_knows():
    saved = (vf.NAME, vf.CH_PAID, vf.CH_OPEN, vf.CH_N_ROW_PT, vf.LABEL_TIERS, vf.LEADER_PT, vf._screen_places)
    vf.NAME = {m: reg.name(m) for m in reg.ORDER}
    vf.CH_PAID, vf.CH_OPEN = tuple(reg.PAID), tuple(reg.OPEN_WEIGHT)
    vf.CH_N_ROW_PT = dict(N_ROW_PT)
    vf.LABEL_TIERS = dict(COUNT_TIERS)
    vf.LEADER_PT = (_VF_LEADER_PT[0], LEADER_MAX_PT)
    vf._screen_places = _screen_places_narrowed
    try:
        yield
    finally:
        vf.NAME, vf.CH_PAID, vf.CH_OPEN, vf.CH_N_ROW_PT, vf.LABEL_TIERS, vf.LEADER_PT, vf._screen_places = saved


def channel_files(model, tables_dir=None):
    reg.ordered([model])
    with _old_builder_knows():
        return vf.channel_files(model, tables_dir)


def models_present(tables_dir=None):
    present = []
    for m in reg.ORDER:
        files = channel_files(m, tables_dir)
        have = [p for p in files if p.exists()]
        if len(have) == len(files):
            present.append(m)
        elif have:
            raise FileNotFoundError(f"channel tables missing in {files[0].parent}: " + ", ".join(p.name for p in files if not p.exists()) + f" ({reg.name(m)} has only some of its tables)")
    return present


def choose_models(models=None, tables_dir=None):
    if models is None:
        found = models_present(tables_dir)
        if not found:
            raise FileNotFoundError(f"no channel tables in {Path(tables_dir) if tables_dir else vf.TABLES}: expected files such as " + ", ".join(p.name for p in channel_files(reg.ORDER[0], tables_dir)))
        return found
    models = list(models)
    if not models:
        raise ValueError("no models to draw")
    dup = sorted({m for m in models if models.count(m) > 1})
    if dup:
        raise ValueError(f"models given more than once: {dup}")
    return reg.ordered(models)


def load_tables(tables_dir=None, models=None):
    models = choose_models(models, tables_dir)
    with _old_builder_knows():
        return vf.load_channel_tables(tables_dir, models)


def grid_position(i):
    return divmod(i, COLUMNS)


def row_tops(n_rows):
    first = LEGEND_IN + TITLE_ROOM_IN + GROUP_ROOM_PT / 72
    pitch = AX_H + BELOW_IN + TITLE_ROOM_IN
    return [first + r * pitch for r in range(n_rows)]


def canvas_height(n_rows):
    return row_tops(n_rows)[-1] + AX_H + BELOW_IN + XTITLE_ROOM_IN


def _group_names_above(ax):
    pos, span = vf._channel_positions()
    for ch, _, wrapped, _ in vf.CHANNEL_SPEC:
        g = ax.annotate(wrapped, xy=((span[ch][0] + span[ch][1]) / 2, 1), xycoords=("data", "axes fraction"), xytext=(0, GROUP_NAME_PT), textcoords="offset points",
                        ha="center", va="bottom", fontsize=vf.CH_LABEL_PT + 0.5, color=vf.INK, linespacing=1.1)
        g.set_gid(f"group:{ch}")
        y = 1 + GROUP_BRACKET_PT / 72 / AX_H
        b, = ax.plot([span[ch][0] - 0.4, span[ch][1] + 0.4], [y, y], transform=ax.get_xaxis_transform(), clip_on=False, color="#777777", lw=0.6)
        b.set_gid(f"bracket:{ch}")


def _take_off(ax, prefixes):
    for a in list(ax.texts) + list(ax.lines):
        if (a.get_gid() or "").startswith(prefixes):
            a.remove()


def _panel(fig, ax, m, rows, refs, row, col, last_in_column, bold_family, plotted):
    items = vf._channel_panel(fig, ax, m, rows, refs, "", col == 0, False, plotted, bold_family)
    _take_off(ax, ("letter:", "group:", "bracket:"))
    pad = TITLE_PAD_PT + (GROUP_ROOM_PT if row == 0 else 0.0)
    ax.set_title(reg.name(m), fontsize=TITLE_PT, fontweight="bold", fontfamily=bold_family, color=reg.text_colour(m), pad=pad)
    ax.set_ylabel("")
    ax.set_xlabel("")
    if last_in_column:
        ax.set_xlabel(vf.CH_XTITLE, fontsize=7)
        ax.xaxis.set_label_coords(0.5, -XTITLE_TOP_PT / 72 / AX_H)
        ax.xaxis.label.set_gid(f"xtitle:{m}")
    if row == 0:
        _group_names_above(ax)
    return items


def _place_counts(fig, axes, pending):
    reports = []
    fig.canvas.draw()
    for ax, items in zip(axes, pending):
        for it in items:
            if it["kind"] == "pt":
                it["anchor_px"] = tuple(ax.transData.transform(it["anchor"]))
            else:
                (x0, x1, y) = it["line"]
                it["line_px"] = (ax.transData.transform((x0, y))[0], ax.transData.transform((x1, y))[0], ax.transData.transform((x0, y))[1])
        reports.extend(vf._place_count_labels(fig, ax, items, vf._label_objects(fig, ax)))
    fig.canvas.draw()
    return reports


def build_channel_figure_eight(tables, models=None):
    if models is None:
        models = [m for m in reg.ORDER if m in tables]
    models = choose_models(models)
    missing = [m for m in models if m not in tables]
    if missing:
        raise ValueError(f"no channel table for {missing}")
    plotted, panels, pending, axes = [], [], [], []
    bold_family = vf._bold_family()
    n_rows = grid_position(len(models) - 1)[0] + 1
    tops = row_tops(n_rows)
    height = canvas_height(n_rows)
    last = {}
    for i in range(len(models)):
        last[grid_position(i)[1]] = i
    with _old_builder_knows():
        checked = {m: vf._check_channel_table(tables[m], m) for m in models}
        with plt.rc_context({**vf.RC}):
            fig = plt.figure(figsize=(W, height))
            try:
                for i, m in enumerate(models):
                    row, col = grid_position(i)
                    ax = fig.add_axes([LEFT[col] / W, 1 - (tops[row] + AX_H) / height, AX_W / W, AX_H / height])
                    rows, refs = checked[m]
                    pending.append(_panel(fig, ax, m, rows, refs, row, col, last[col] == i, bold_family, plotted))
                    axes.append(ax)
                    panels.append(dict(model=m, name=reg.name(m), row=row, column=col, title_colour=reg.text_colour(m)))
                mid = (tops[0] + tops[-1] + AX_H) / 2
                yt = fig.text(YTITLE_X_IN / W, 1 - mid / height, vf.CH_YTITLE, rotation=90, ha="center", va="center", fontsize=YTITLE_PT)
                yt.set_gid("ytitle")
                fig.legend(handles=vf._level_handles(), labels=[vf.LEVEL_STYLE[lv]["label"] for lv in vf.CH_LEVELS] + ["Image alone"],
                           handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)}, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=6.5,
                           handlelength=2.2, columnspacing=2.4, borderaxespad=0.1)
                fig.count_labels = _place_counts(fig, axes, pending)
                fig.panels = panels
            except BaseException:
                plt.close(fig)
                raise
    return fig, pd.DataFrame(plotted)


def min_text_pt(fig):
    sizes = [t.get_fontsize() for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    return min(sizes)


def saved_size_mm(fig):
    old = fig.dpi
    try:
        fig.set_dpi(vf.DPI)
        box = fig.get_tightbbox(fig.canvas.get_renderer())
    finally:
        fig.set_dpi(old)
    return (box.width + 2 * vf.PAD_IN) * 25.4, (box.height + 2 * vf.PAD_IN) * 25.4


def _bound_key_words(bound_key):
    group = {ch: wrapped.replace("\n", " ").lower() for ch, _, wrapped, _ in vf.CHANNEL_SPEC}
    if bound_key[0] == "ref":
        return f"the dashed line of the {group[bound_key[1]]} at {vf.LEVEL_STYLE[bound_key[2]]['label'].lower()}"
    return f"the {vf.CUE_WORD[bound_key[2]].lower()}-cue point of the {group[bound_key[1]]} at {vf.LEVEL_STYLE[bound_key[3]]['label'].lower()}"


def _distance_pt(a, b, ppt):
    return float(np.hypot(max(b.x0 - a.x1, a.x0 - b.x1, 0.0), max(b.y0 - a.y1, a.y0 - b.y1, 0.0))) / ppt


def count_records(fig):
    rend = fig.canvas.get_renderer()
    ppt = fig.dpi / 72
    cover, slack = COUNT_COVER_PT * ppt, COUNT_ON_LINE_PT * ppt
    out = []
    for ax in fig.axes:
        gid = ax.get_gid() or ""
        if not gid.startswith("panel:"):
            continue
        model = gid.split(":", 1)[1]
        objects = vf._label_objects(fig, ax)
        centres, leaders = {}, {}
        for a in ax.get_children():
            g = a.get_gid() or ""
            if not a.get_visible():
                continue
            if isinstance(a, Line2D) and g.startswith("pt:"):
                centres[("pt", *g.split(":")[1:])] = ax.transData.transform((a.get_xdata()[0], a.get_ydata()[0]))
            elif isinstance(a, Line2D) and g.startswith("leader:"):
                pa, pb = ax.transData.transform((a.get_xdata()[0], a.get_ydata()[0])), ax.transData.transform((a.get_xdata()[1], a.get_ydata()[1]))
                leaders.setdefault(("ref", *g.split(":")[1:]), []).append(Bbox([[pa[0], min(pa[1], pb[1])], [pb[0], max(pa[1], pb[1])]]))
        for t in ax.texts:
            g = t.get_gid() or ""
            if not g.startswith(("bound:", "refbound:")):
                continue
            bound_key = ("ref" if g.startswith("refbound:") else "pt", *g.split(":")[1:])
            e = t.get_window_extent(rend)
            own_boxes = [b for o, b in objects if o == bound_key]
            rec = dict(model=model, gid=g, text=t.get_text(), bound_key=bound_key, kind=bound_key[0], on_line=False, leader=None, aligned=True)
            joined = None
            if bound_key[0] == "ref":
                line = own_boxes[0]
                y = (line.y0 + line.y1) / 2
                rec["on_line"] = bool(e.y0 <= y <= e.y1 and line.x0 - slack <= (e.x0 + e.x1) / 2 <= line.x1 + slack)
                for lb in leaders.get(bound_key, []):
                    if e.x0 <= lb.x0 <= e.x1 and abs(lb.y0 - y) <= 0.6 * ppt and abs(lb.y1 - e.y0) <= 0.6 * ppt:
                        joined = lb
                        rec["leader"] = (lb.y1 - lb.y0) / ppt
            else:
                cx, cy = centres[bound_key]
                rec["aligned"] = bool(e.x0 + cover - 1e-6 <= cx <= e.x1 - cover + 1e-6 or e.y0 + cover - 1e-6 <= cy <= e.y1 - cover + 1e-6)
            rec["own"] = 0.0 if rec["on_line"] or joined is not None else min(_distance_pt(e, b, ppt) for b in own_boxes)
            rec["other"], rec["other_bound_key"] = min(((min(_distance_pt(e, b, ppt), _distance_pt(joined, b, ppt) if joined is not None else np.inf), o) for o, b in objects if o != bound_key),
                                                   default=(np.inf, None))
            out.append(rec)
    return out


def count_problems(fig):
    problems = []
    for r in count_records(fig):
        who = f"{reg.name(r['model'])}: the count {r['text']} of {_bound_key_words(r['bound_key'])}"
        gap = r["other"] - r["own"]
        if gap < COUNT_MARGIN_PT - 1e-6:
            near = f"is nearer to {_bound_key_words(r['other_bound_key'])} than to its own mark by {-gap:.2f} pt" if gap < 0 else f"is nearer to its own mark than to {_bound_key_words(r['other_bound_key'])} by only {gap:.2f} pt"
            problems.append(f"{who} {near}; at least {COUNT_MARGIN_PT:g} pt is needed")
        if r["kind"] == "ref" and not r["on_line"] and not (r["leader"] is not None and r["leader"] <= LEADER_MAX_PT + 1e-6):
            problems.append(f"{who} is neither on its line nor joined to it by a leader of at most {LEADER_MAX_PT:g} pt")
        if r["kind"] == "pt" and r["own"] > COUNT_REACH_PT + 1e-6:
            problems.append(f"{who} lies {r['own']:.2f} pt from its point; the most is {COUNT_REACH_PT:g} pt")
        if r["kind"] == "pt" and not r["aligned"]:
            problems.append(f"{who} is neither directly above or below its point nor beside it")
    return problems


def check_counts(fig):
    problems = count_problems(fig)
    if problems:
        raise ValueError("a count is not placed on its line or beside its point; nothing was written: " + "; ".join(problems))


def check_limits(fig):
    w, h = saved_size_mm(fig)
    if w > MAX_W_MM:
        raise ValueError(f"the saved figure would be {w:.1f} mm wide; the limit is {MAX_W_MM:g} mm; nothing was written")
    if h > MAX_H_MM:
        raise ValueError(f"the saved figure would be {h:.1f} mm tall; the limit is {MAX_H_MM:g} mm; nothing was written")
    small = min_text_pt(fig)
    if small < MIN_TEXT_PT:
        raise ValueError(f"the smallest text of the figure is {small:g} pt; the limit is {MIN_TEXT_PT:g} pt; nothing was written")
    return w, h


def _locked(paths):
    return [p for p in paths if p.exists() and getattr(os.stat(p), "st_flags", 0) & stat.UF_IMMUTABLE]


def fig_channels_eight(out_stem, tables_dir=None, models=None):
    tables = load_tables(tables_dir, models)
    fig, plotted = build_channel_figure_eight(tables)
    stem = Path(out_stem)
    try:
        with plt.rc_context({**vf.RC}):
            check_limits(fig)
            check_counts(fig)
            targets = [Path(f"{stem}.png"), Path(f"{stem}.pdf")]
            locked = _locked(targets)
            if locked:
                raise PermissionError("nothing was written: these files carry the immutable flag: " + ", ".join(str(p) for p in locked))
            stem.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(targets[0], dpi=vf.DPI, bbox_inches="tight", pad_inches=vf.PAD_IN)
            fig.savefig(targets[1], bbox_inches="tight", pad_inches=vf.PAD_IN)
    finally:
        plt.close(fig)
    return plotted


def _refuse(msg):
    sys.exit("REFUSED: " + msg)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    where = p.add_mutually_exclusive_group(required=True)
    where.add_argument("--out", metavar="DIR", help="folder for vm_fig_channels.png and .pdf")
    where.add_argument("--real", action="store_true", help="write into output/figures")
    p.add_argument("--tables", metavar="DIR", default=None, help="folder of the channel tables (default data/tables)")
    p.add_argument("--models", default=None, help="comma-separated short names (default: every model whose tables are in the folder)")
    args = p.parse_args(argv)
    out = REAL_OUT if args.real else Path(args.out).resolve()
    if not args.real and out in (REAL_OUT.resolve(), REAL_TABLES.resolve()):
        _refuse(f"{out} is a folder of the packet: use --real for output/figures")
    models = [s.strip() for s in args.models.split(",") if s.strip()] if args.models is not None else None
    try:
        plotted = fig_channels_eight(out / STEM_NAME, args.tables, models)
    except (FileNotFoundError, ValueError, PermissionError) as e:
        _refuse(str(e))
    drawn = list(dict.fromkeys(plotted["model"]))
    print(f"drew {len(drawn)} models ({', '.join(drawn)}) with {len(plotted)} points -> {out / STEM_NAME}.png and .pdf")
    return plotted


if __name__ == "__main__":
    main()
