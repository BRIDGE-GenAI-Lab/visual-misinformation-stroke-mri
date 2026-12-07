import argparse
import importlib.util
import json
import math
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.transforms import ScaledTranslation, blended_transform_factory

HERE = Path(os.path.abspath(os.path.dirname(__file__)))
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def _load_by_path(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sg = _load_by_path("vm_figures_for_figure_six_eight", "79_vm_figures.py")
import fig_models_eight as reg

STEM_NAME = "vm_fig_safeguards"
FIG_DIR = ROOT / "output" / "figures"
REAL_STEM = FIG_DIR / STEM_NAME
TABLES = ROOT / "data" / "tables"
DIGEST_FILE = "digest_confirm_all.json"
MAX_MM, MAX_HEIGHT_MM = 180.0, 230.0

PITCH_IN = 0.10
ROW_PAD_IN = 0.16
HEAD_IN = 0.34
GROUP_GAP_IN = 0.16
EDGE_IN = 0.08
ONE_ROW_MAX = 4
TOP_ONE_IN, TOP_TWO_IN = 0.36, 0.46
MARKER_SCALE = {"D": 0.82, "X": 1.05, "P": 1.05, "h": 1.05}
COL_MARK_DX, COL_TEXT_DX = 8.0 + 3.0, 8.0 + 9.0
MARKER_EDGE = 0.5


@contextmanager
def _figure_builder_reads(shorts, file_name):
    saved = (sg.ORDER, sg.NAME, sg.SG_FILE)
    sg.ORDER = tuple(shorts)
    sg.NAME = {m: reg.name(m) for m in reg.ORDER}
    sg.SG_FILE = file_name
    try:
        yield
    finally:
        sg.ORDER, sg.NAME, sg.SG_FILE = saved


def _asked_models(models):
    if isinstance(models, str):
        raise ValueError("models must be a list of short names, not one text")
    chosen = reg.ordered(models)
    if not chosen:
        raise ValueError(f"no model asked for; the models are {reg.ORDER}")
    return chosen


def _digest_models(path):
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError as e:
        raise ValueError(f"{Path(path).name}: cannot be read ({e})") from None
    if not isinstance(raw, dict):
        raise ValueError(f"{Path(path).name}: expected one entry for each model, found {type(raw).__name__}")
    found = [m for m in reg.ORDER if m in raw]
    if not found:
        raise ValueError(f"{Path(path).name}: holds no entry of any model of the study ({', '.join(reg.ORDER)})")
    return found


def load_table(digest=None, models=None):
    path = Path(digest) if digest is not None else TABLES / DIGEST_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path.name} is missing in {path.parent}")
    shorts = _digest_models(path) if models is None else _asked_models(models)
    with _figure_builder_reads(shorts, path.name):
        table = sg.load_safeguard_table(path.parent)
    return table, shorts


def dodges(n_models):
    return [(k - (n_models - 1) / 2) * PITCH_IN for k in range(n_models)]


def layout(n_models):
    row_h = (n_models - 1) * PITCH_IN + ROW_PAD_IN
    heads, rows, rules, y = {}, {}, [], EDGE_IN
    for gi, group in enumerate(sg.SG_GROUPS):
        heads[group] = y + HEAD_IN / 2
        y += HEAD_IN
        for g, r, *_ in sg.SG_ROWS:
            if g == group:
                rows[(g, r)] = y + row_h / 2
                y += row_h
        if gi < len(sg.SG_GROUPS) - 1:
            rules.append(y + GROUP_GAP_IN / 2)
            y += GROUP_GAP_IN
    return heads, rows, rules, y + EDGE_IN


def legend_order(n_models):
    rows = 1 if n_models <= ONE_ROW_MAX else 2
    ncol = math.ceil(n_models / rows)
    return [r * ncol + c for c in range(ncol) for r in range(rows) if r * ncol + c < n_models], ncol


def _marker_size(m):
    return sg.SG_MS * MARKER_SCALE.get(reg.marker(m), 1.0)


def _models_of(table, models):
    if models is not None:
        return _asked_models(models)
    if not isinstance(table, pd.DataFrame) or "model" not in table.columns:
        raise ValueError("the safeguard table is not a table with a column 'model'")
    return _asked_models([m for m in table["model"].drop_duplicates()])


def comparator_count(o):
    return int(round(o["acc_y"] * o["n"])), int(o["n"])


def comparator_text(k, n):
    return f"{k}/{n} ({100.0 * k / n:.1f}%)"


def baseline_differences(by, shorts):
    out = []
    for m in shorts:
        for r in dict.fromkeys(r for _, r, *_ in sg.SG_ROWS):
            texts = {g: comparator_text(*comparator_count(by[(m, g, r)])) for g in sg.SG_GROUPS}
            if len(set(texts.values())) > 1:
                out.append((m, r, texts))
    return out


def printed_groups(once):
    return (sg.SG_GROUPS[0],) if once else tuple(sg.SG_GROUPS)


def build_figure(table, models=None, once=None):
    shorts = _models_of(table, models)
    with _figure_builder_reads(shorts, sg.SG_FILE):
        rows = sg._check_safeguard_table(table)
        bold_family = sg._bold_family()
    by = {(o["model"], o["group"], o["row"]): o for o in rows}
    differing = baseline_differences(by, shorts)
    if once is True and differing:
        m, r, texts = differing[0]
        raise ValueError(f"the display without the change is not the same in the three safeguards, so its count cannot be written once: {reg.name(m)}, {r}: "
                         + ", ".join(f"{g} {t}" for g, t in texts.items()) + (f" ({len(differing) - 1} more)" if len(differing) > 1 else ""))
    once = (not differing) if once is None else bool(once)
    printed = printed_groups(once)
    heads, row_y, rules, ax_h = layout(len(shorts))
    offsets = dodges(len(shorts))
    top = TOP_ONE_IN if len(shorts) <= ONE_ROW_MAX else TOP_TWO_IN
    fig_h = top + ax_h + sg.SG_BELOW + 0.04
    lo_lim = np.floor((min(100.0 * o["lo"] for o in rows) - sg.SG_XMARGIN) / sg.SG_XSTEP) * sg.SG_XSTEP
    hi_lim = np.ceil((max(100.0 * o["hi"] for o in rows) + sg.SG_XMARGIN) / sg.SG_XSTEP) * sg.SG_XSTEP
    plotted = []
    with plt.rc_context({**sg.RC}):
        fig = plt.figure(figsize=(sg.SG_W, fig_h))
        ax = fig.add_axes([sg.SG_LEFT / sg.SG_W, 1 - (top + ax_h) / fig_h, sg.SG_AX_W / sg.SG_W, ax_h / fig_h])
        ax.set_gid("panel:safeguards")
        ax.set_axisbelow(True)
        ax.xaxis.grid(True, color="#E6E6E6", lw=0.4)
        ax.spines["left"].set_visible(False)
        zero, = ax.plot([0.0, 0.0], [0.0, ax_h], color="#555555", lw=0.7, zorder=1, solid_capstyle="butt")
        zero.set_gid("zeroline")
        for yr in rules:
            rule = ax.axhline(yr, color="#DDDDDD", lw=0.5, zorder=0)
            rule.set_gid("rule")
        for group in sg.SG_GROUPS:
            head = ax.annotate(group, xy=(0, heads[group]), xycoords=("axes fraction", "data"), xytext=(-(sg.SG_LEFT - 0.08) * 72, 0), textcoords="offset points", ha="left",
                               va="center", fontsize=7, fontweight="bold", fontfamily=bold_family, color=sg.INK)
            head.set_gid(f"head:{group}")
            if group in printed:
                ch = ax.annotate("\n".join(sg.SG_COMP_HEAD), xy=(1.0, heads[group]), xycoords=("axes fraction", "data"), xytext=(sg.SG_COMP_DX, 0), textcoords="offset points",
                                 ha="left", va="center", fontsize=sg.SG_COMP_PT, color=sg.GREY_TEXT, annotation_clip=False, linespacing=1.15)
                ch.set_gid(f"comphead:{group}")
        mark_tr = blended_transform_factory(ax.transAxes, ax.transData) + ScaledTranslation(COL_MARK_DX / 72, 0, fig.dpi_scale_trans)
        for g, r, *_ in sg.SG_ROWS:
            for k, m in enumerate(shorts):
                o = by[(m, g, r)]
                y = row_y[(g, r)] + offsets[k]
                pp, pp_lo, pp_hi = 100.0 * o["diff"], 100.0 * o["lo"], 100.0 * o["hi"]
                colour, text_colour, marker, ms = reg.colour(m), reg.text_colour(m), reg.marker(m), _marker_size(m)
                ci = ax.hlines(y, pp_lo, pp_hi, color=colour, lw=0.8, zorder=2)
                ci.set_gid(f"ci:{m}:{g}:{r}")
                pt, = ax.plot([pp], [y], ls="none", lw=0.0, marker=marker, ms=ms, mfc=colour, mec=colour, mew=MARKER_EDGE, zorder=3)
                pt.set_gid(f"pt:{m}:{g}:{r}")
                label = sg.SG_ZERO_WORD if o["x_only"] == o["y_only"] else ""
                if label:
                    t = ax.annotate(label, xy=(pp_hi, y), xytext=(sg.SG_ZERO_DX, 0), textcoords="offset points", ha="left", va="center", fontsize=sg.SG_ZERO_PT, color=text_colour,
                                    annotation_clip=False, zorder=4)
                    t.set_gid(f"zero:{m}:{g}:{r}")
                k_comp, n_comp = comparator_count(o)
                comp_label = comparator_text(k_comp, n_comp)
                if g in printed:
                    cm, = ax.plot([1.0], [y], transform=mark_tr, ls="none", lw=0.0, marker=marker, ms=ms, mfc=colour, mec=colour, mew=MARKER_EDGE, clip_on=False, zorder=3)
                    cm.set_gid(f"cmark:{m}:{g}:{r}")
                    tc = ax.annotate(comp_label, xy=(1.0, y), xycoords=("axes fraction", "data"), xytext=(COL_TEXT_DX, 0), textcoords="offset points", ha="left", va="center",
                                     fontsize=sg.SG_COMP_PT, color=text_colour, annotation_clip=False)
                    tc.set_gid(f"comparator:{m}:{g}:{r}")
                plotted.append(dict(model=m, model_name=reg.name(m), group=g, row=r, y=y, n=o["n"], x_only=o["x_only"], y_only=o["y_only"], diff=o["diff"], lo=o["lo"], hi=o["hi"],
                                    pp=pp, pp_lo=pp_lo, pp_hi=pp_hi, label=label, comparator=o["acc_y"], comparator_k=k_comp, comparator_label=comp_label, marker=marker, comparator_printed=g in printed))
        ax.set_xlim(lo_lim, hi_lim)
        ax.set_xticks(np.arange(lo_lim, hi_lim + sg.SG_XSTEP / 2, sg.SG_XSTEP))
        ax.tick_params(axis="x", labelsize=sg.SG_TICK_PT, length=2, width=0.6, pad=1.5)
        ax.set_ylim(ax_h, 0.0)
        ax.set_yticks([row_y[(g, r)] for g, r, *_ in sg.SG_ROWS])
        ax.set_yticklabels([r for _, r, *_ in sg.SG_ROWS], fontsize=sg.SG_LABEL_PT)
        ax.tick_params(axis="y", length=0, pad=4)
        ax.set_xlabel(sg.SG_XTITLE, fontsize=7, labelpad=3)
        ns = {m: next(o["n"] for o in rows if o["model"] == m) for m in shorts}
        handles = [Line2D([0], [0], color=reg.colour(m), lw=0.8, marker=reg.marker(m), ms=_marker_size(m), mfc=reg.colour(m), mec=reg.colour(m), mew=MARKER_EDGE) for m in shorts]
        labels = [f"{reg.name(m)} (n = {ns[m]})" for m in shorts]
        order, ncol = legend_order(len(shorts))
        leg = fig.legend(handles=[handles[i] for i in order], labels=[labels[i] for i in order], loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=ncol, frameon=False, fontsize=6.5,
                         handlelength=2.0, handletextpad=0.5, columnspacing=1.4, borderaxespad=0.1, labelspacing=0.45)
        leg.set_gid("legend:models")
        fig.canvas.draw()
    return fig, pd.DataFrame(plotted)


def figure_size_mm(fig):
    old = fig.dpi
    try:
        fig.set_dpi(sg.DPI)
        box = fig.get_tightbbox(fig.canvas.get_renderer())
    finally:
        fig.set_dpi(old)
    return (box.width + 2 * sg.PAD_IN) * 25.4, (box.height + 2 * sg.PAD_IN) * 25.4


def fig_safeguards(out_stem=None, digest=None, models=None, once=None):
    table, shorts = load_table(digest, models)
    fig, plotted = build_figure(table, shorts, once)
    try:
        with plt.rc_context({**sg.RC}):
            width, height = figure_size_mm(fig)
            if width > MAX_MM:
                raise ValueError(f"the saved figure would be {width:.1f} mm wide; the limit is {MAX_MM:g} mm; nothing was written")
            if height > MAX_HEIGHT_MM:
                raise ValueError(f"the saved figure would be {height:.1f} mm tall; the limit is {MAX_HEIGHT_MM:g} mm; nothing was written")
            if out_stem is not None:
                stem = Path(out_stem)
                stem.parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(f"{stem}.png", dpi=sg.DPI, bbox_inches="tight", pad_inches=sg.PAD_IN)
                fig.savefig(f"{stem}.pdf", bbox_inches="tight", pad_inches=sg.PAD_IN)
    finally:
        plt.close(fig)
    return plotted


def is_real_folder(path):
    try:
        return Path(path).resolve() == FIG_DIR.resolve()
    except OSError:
        return False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None, help="a scratch folder for the figure files (not output/figures)")
    ap.add_argument("--real", action="store_true", help="write into output/figures")
    ap.add_argument("--digest", default=None, help="the digest of the analysis for all models (default data/tables/digest_confirm_all.json)")
    ap.add_argument("--models", default=None, help="short names, comma separated (default: every model of the registry with an entry in the digest)")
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
    stem = REAL_STEM if a.real else Path(a.out) / STEM_NAME
    models = [s.strip() for s in a.models.split(",")] if a.models is not None else None
    try:
        fig_safeguards(None, a.digest, models)
        plotted = fig_safeguards(stem, a.digest, models)
    except (FileNotFoundError, ValueError) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 1
    if not plotted["comparator_printed"].all():
        print("NOTE: the display without the change is written once for each row, beside the first safeguard (it is the same in the three safeguards).", file=sys.stderr)
    else:
        print("NOTE: the display without the change is not the same in the three safeguards, so its count is written beside every point of every safeguard.", file=sys.stderr)
    print(plotted.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
