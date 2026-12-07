import argparse
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.patches import FancyArrowPatch, PathPatch, Rectangle
from matplotlib.path import Path as Curve
from matplotlib.transforms import Affine2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TABLES_DIR = ROOT / "data" / "tables"


def _load_by_path(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


base = _load_by_path("vmd_framework4_for_models", "98c_vmd_framework4.py")
reg = _load_by_path("models_registry_for_framework", "fig_models_eight.py")
fm = base.fm
R = base.R
fw3 = base.fw3

CONTENT_PATH = base.CONTENT_PATH
FW4_NAME = base.FW4_NAME
EF1_NAME = base.EF1_NAME
FW4_MAX_W_MM = base.FW4_MAX_W_MM
DEVELOPMENT_EXAMINATION = base.DEVELOPMENT_EXAMINATION
MODEL_TABLES = ("descriptive_confirm_{m}.csv", "analysis_confirm_{m}.json", "vm_dual_{m}_counts.csv", "vm_cue_transitions_{m}.csv")
NUMBER_WORD = {2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven", 8: "Eight"}
D_COL_GAP, D_ROWS_TOP, D_ROW_PITCH, D_TASK_DROP = 4.0, 5.3, 3.2, 4.6
D_ARROW_GAP, D_ARROW_LEN, D_GLYPH_CLEAR = 4.0, 8.0, 2.0

(W, EDGE, TOP, BOTTOM, PANEL_GAP, TITLE_H, TITLE_BASE, LINE_H, HEAD_PT, TEXT_PT) = (base.W, base.EDGE, base.TOP, base.BOTTOM, base.PANEL_GAP, base.TITLE_H, base.TITLE_BASE, base.LINE_H,
                                                                                    base.HEAD_PT, base.TEXT_PT)
(A_W, AB_GAP, SLAB_W, SLAB_H, SLAB_PITCH, SLAB_DX, SLAB_SKEW) = (base.A_W, base.AB_GAP, base.SLAB_W, base.SLAB_H, base.SLAB_PITCH, base.SLAB_DX, base.SLAB_SKEW)
(BRACKET_GAP, BRACKET_TICK, BRACKET_LW, LABEL_GAP) = (base.BRACKET_GAP, base.BRACKET_TICK, base.BRACKET_LW, base.LABEL_GAP)
(B_TILE, B_IN_GAP, B_GROUP_GAP, C_PAIR_GAP, PAIR_GAP_PX) = (base.B_TILE, base.B_IN_GAP, base.B_GROUP_GAP, base.C_PAIR_GAP, base.PAIR_GAP_PX)
(D_GLYPH_X, D_GLYPH_PITCH, D_GLYPH_U, D_GLYPH_V) = (base.D_GLYPH_X, base.D_GLYPH_PITCH, base.D_GLYPH_U, base.D_GLYPH_V)
(MARK_RGB, MARK_LW, DASH, LEADER, GREY, MUTED, HEMI, SULCI) = (base.MARK_RGB, base.MARK_LW, base.DASH, base.LEADER, base.GREY, base.MUTED, base.HEMI, base.SULCI)
(B_KINDS, C_KINDS, CLASSES) = (base.B_KINDS, base.C_KINDS, base.CLASSES)
(_need, _read, _tile, _tile_h, _text_w, _text_h, _wrap) = (base._need, base._read, base._tile, base._tile_h, base._text_w, base._text_h, base._wrap)
(_Sheet, _tiles_of, _leader_geometry, _contour_target, brain_cutout) = (base._Sheet, base._tiles_of, base._leader_geometry, base._contour_target, base.brain_cutout)
slice_stack_spec = base.slice_stack_spec
build_efigure1, fig_efigure1 = base.build_efigure1, base.fig_efigure1


def content():
    return base.content()


def table_names(model):
    if model not in reg.MODELS:
        raise ValueError(f"unknown model short name {model!r}; the models are {reg.ORDER}")
    return [t.format(m=model) for t in MODEL_TABLES]


def _missing(model, folder):
    return [str(folder / n) for n in table_names(model) if not (folder / n).exists()]


def models_with_tables(tables=None):
    folder = Path(tables) if tables else TABLES_DIR
    found = []
    for m in reg.ORDER:
        missing = _missing(m, folder)
        if not missing:
            found.append(m)
        elif len(missing) < len(MODEL_TABLES):
            raise FileNotFoundError("tables missing: " + ", ".join(missing))
    if not found:
        raise FileNotFoundError(f"tables missing: no model of {reg.ORDER} has its tables in {folder}: expected files such as " + ", ".join(str(folder / n) for n in table_names(reg.ORDER[0])))
    return found


def resolve_models(models, tables=None):
    folder = Path(tables) if tables else TABLES_DIR
    if models is None:
        chosen = models_with_tables(tables)
    else:
        if isinstance(models, str) or not hasattr(models, "__iter__"):
            raise ValueError(f"models must be a list of short names, not {models!r}; the models are {reg.ORDER}")
        chosen = reg.ordered(list(models))
        missing = [p for m in chosen for p in _missing(m, folder)]
        if missing:
            raise FileNotFoundError("tables missing: " + ", ".join(missing))
    if not 2 <= len(chosen) <= len(reg.ORDER):
        raise ValueError(f"Figure 1 names at least two and at most {len(reg.ORDER)} models; {len(chosen)} asked for: {chosen}")
    return chosen


def model_words(pd, models):
    full = [reg.name(s) for s in reg.ORDER]
    if list(pd["models"]) != full:
        raise ValueError("the model names of the content file are not the model names of the registry, in the order of the registry")
    parts = str(pd["models_heading"]).split(" ", 1)
    if len(parts) != 2 or parts[0] != NUMBER_WORD[len(full)]:
        raise ValueError(f"the heading of the content file does not start with the count word {NUMBER_WORD[len(full)]!r} of the registry's {len(full)} models")
    return f"{NUMBER_WORD[len(models)]} {parts[1]}", [reg.name(s) for s in models]


def legend_clause(models):
    if len(models) not in NUMBER_WORD:
        raise ValueError(f"no count word for {len(models)} models")
    return f"each of the {NUMBER_WORD[len(models)].lower()} models"


def build_framework_models(models=None, tables=None):
    models = resolve_models(models, tables)
    c = content()
    pa = _need(c, "a", ("title", "cohort", "full", "partial", "examination"))
    pb = _need(c, "b", ("title", "groups", "channels", "unmodified"))
    pc = _need(c, "c", ("title", "subtitle", "conditions", "grids", "targets"))
    pd = _need(c, "d", ("title", "input", "models_heading", "models", "task", "classes_heading", "classes"))
    if len(pb["groups"]) != 2 or len(pb["channels"]) != 4 or len(pc["conditions"]) != 3 or len(pc["grids"]) != 2 or len(pc["targets"]) != 2 or len(pd["classes"]) != 4:
        raise ValueError("the content file does not have the counts of words the figure needs")
    for i, cls in enumerate(CLASSES):
        if pd["classes"][i] != fm.CLASS_WORD[cls]:
            raise ValueError(f"the reply word {pd['classes'][i]!r} of the content file is not the class word {fm.CLASS_WORD[cls]!r} of Figure 4")
    heading, names = model_words(pd, models)

    wanted = []
    for level, kind in dict.fromkeys([("FULL", k) for k in (*B_KINDS, *C_KINDS)] + [("PARTIAL", "I0")]):
        wanted.append((level, kind, fm.framework_image_path(fm.FW_EX, level, kind)))
    images, truth, used = _read(wanted)
    lesion, false_hemi, lesion_tiles = fm._fw_check_truth(truth)
    sentence = fw3.PV.tx_sentence(fm.FW_SENTENCE_KIND, false_hemi)
    spec = slice_stack_spec(fm.FW_EX, truth)
    fw3._check_window_shift({("FULL", "I0"): images[("FULL", "I0")], ("PARTIAL", "I0"): images[("PARTIAL", "I0")]})
    tiles = _tiles_of(B_KINDS, "FULL", pb["channels"], "b", images, grids=("dwi",)) + _tiles_of(C_KINDS, "FULL", pc["conditions"], "c", images)
    true_ring, false_ring = _leader_geometry(images)
    n_key = fm.FW_KEY_TILE["FULL"]
    tx0, ty0, tx1, ty1 = fm.tile_box("dwi", n_key)
    ti_tile, base_tile = images[("FULL", "TI_OW")][ty0:ty1, tx0:tx1], images[("FULL", "I0")][ty0:ty1, tx0:tx1]
    ink = np.any(ti_tile != base_tile, axis=2)
    if not ink.any():
        raise ValueError("the text-in-the-image tile does not differ from the image alone: there is no text to enlarge")
    iy, ix = np.nonzero(ink)
    pad = fw3.STRIP_PAD_PX
    sx0, sx1 = max(int(ix.min()) - pad, 0), min(int(ix.max()) + 1 + pad, R.TILE_W)
    sy0, sy1 = max(int(iy.min()) - pad, 0), min(int(iy.max()) + 1 + pad, R.TILE_H)
    strip = np.array(ti_tile[sy0:sy1, sx0:sx1])
    ink_h = int(iy.max() - iy.min() + 1)

    with plt.rc_context({**fm.RC}):
        a_x, b_x = EDGE, EDGE + A_W + AB_GAP
        b_w = W - EDGE - b_x
        b_left = b_x + 1.0
        b_cols = [b_left, b_left + B_TILE + B_IN_GAP, b_left + 2 * B_TILE + B_IN_GAP + B_GROUP_GAP, b_left + 3 * B_TILE + 2 * B_IN_GAP + B_GROUP_GAP]
        if b_cols[3] + B_TILE > b_x + b_w:
            raise ValueError("panel b does not fit its width")
        pair_f = (2 * R.TILE_W + PAIR_GAP_PX) / R.TILE_W
        c_tile = (W - 2 * EDGE - 2 * C_PAIR_GAP) / (3 * pair_f)
        c_pair_w = c_tile * pair_f
        c_th = _tile_h(c_tile)
        cx1 = a_x + 1.0 + SLAB_W / 2 + abs(SLAB_H / 2 * np.tan(np.radians(SLAB_SKEW[0])))
        a_soop = TITLE_H
        a_stack_top = a_soop + LINE_H + 2.0
        cy1 = a_stack_top + 11 * SLAB_PITCH + SLAB_H / 2
        a_stack_bottom = cy1 + SLAB_H / 2
        a_exam = a_stack_bottom + 1.6
        a_h = a_exam + LINE_H + BOTTOM

        def slab_centre(k):
            return cx1 + SLAB_DX * (k - 1), cy1 - SLAB_PITCH * (k - 1)
        stack_right = slab_centre(12)[0] + SLAB_W / 2 + abs(SLAB_H / 2 * np.tan(np.radians(SLAB_SKEW[0])))
        x_pbr = stack_right + BRACKET_GAP
        x_fbr = x_pbr + 3.2
        x_lab = x_fbr + LABEL_GAP
        lab_w = a_x + A_W - x_lab
        full_lab, part_lab = _wrap(pa["full"], lab_w), _wrap(pa["partial"], lab_w)
        b_cond = TITLE_H + 3.0
        b_rule = b_cond + 2.8
        b_tiles = b_rule + 2.0
        b_th = _tile_h(B_TILE)
        labels = [_wrap(pb["channels"][i], B_TILE + 3.0) for i in range(4)]
        b_lab = b_tiles + b_th + 0.8
        b_lab_h = max(_text_h(s) for s in labels)
        b_unmod = b_lab + _text_h(labels[3]) + 1.2
        call_w = 26.0
        call_h = call_w * (sy1 - sy0) / (sx1 - sx0)
        call_l = b_cols[2] - 7.0
        call_r = call_l + call_w + 2.0
        call_top = b_lab + b_lab_h + 1.6
        call_bottom = call_top + 1.0 + call_h + 1.0
        box_l, box_r = call_l, b_cols[3] + B_TILE
        pad_mm = 1.2 * fm.FW_SENT_PAD * TEXT_PT / 72 * 25.4
        wrapped = _wrap(sentence, box_r - box_l - 2 * pad_mm)
        box_h = _text_h(wrapped) + 2 * pad_mm
        b_box = max(call_bottom + 1.6, b_unmod + LINE_H + 1.0)
        b_h = b_box + box_h + BOTTOM
        row_h = max(a_h, b_h)
        c_top = TOP + row_h + PANEL_GAP
        c_cond = TITLE_H + 0.4
        c_head = c_cond + LINE_H + 0.2
        c_row = c_head + 3.2
        c_h = c_row + c_th + 9.0
        d_top = c_top + c_h + PANEL_GAP
        d_h = TITLE_H + 24.5
        H = d_top + d_h + BOTTOM

        sh = _Sheet(W, H, "f4")
        fig = sh.fig
        top = TOP
        sh.head("a", a_x, top, pa["title"])
        sh.put(a_x + 1.0, top + a_soop + LINE_H / 2, pa["cohort"], gid="f4|a|cohort")
        stack_ax = fig.add_axes([0, 0, 1, 1])
        stack_ax.set_gid("f4|stack")
        stack_ax.axis("off")
        slabs = []
        for k in range(1, 13):
            level = "FULL" if k in spec["windows"]["FULL"] else "PARTIAL"
            idx = spec["windows"][level].index(k)
            arr = brain_cutout(_tile(images[(level, "I0")], "dwi", idx))
            cx, cy = slab_centre(k)
            cy += top
            im = stack_ax.imshow(arr, extent=(cx - SLAB_W / 2, cx + SLAB_W / 2, cy + SLAB_H / 2, cy - SLAB_H / 2), interpolation="lanczos", aspect="auto", zorder=1 + k / 20)
            im.set_transform(Affine2D().translate(-cx, -cy).skew_deg(*SLAB_SKEW).translate(cx, cy) + stack_ax.transData)
            im.set_gid(f"f4|slab|{k}")
            slabs.append({"slab": k, "level": level, "tile": idx, "gid": f"f4|slab|{k}", "lesion": k in spec["lesion"]})
        stack_ax.set_xlim(0, W)
        stack_ax.set_ylim(H, 0)
        for level, x_br in (("PARTIAL", x_pbr), ("FULL", x_fbr)):
            win = spec["windows"][level]
            y_top, y_bot = top + slab_centre(win[-1])[1] - SLAB_H / 2, top + slab_centre(win[0])[1] + SLAB_H / 2
            st = fm.LEVEL_STYLE[level]
            sh.line([x_br - BRACKET_TICK, x_br, x_br, x_br - BRACKET_TICK], [y_top, y_top, y_bot, y_bot], f"f4|bracket|{level}", color=st["colour"], lw=BRACKET_LW,
                    linestyle="-" if level == "FULL" else (0, (2.5, 1.65)))
            sh.mark(level, x_br, (y_top + y_bot) / 2, f"f4|levelmark|a|{level}")
            if level == "FULL":
                sh.put(x_lab, y_top, full_lab, va="top", color=st["text"], gid="f4|a|full", linespacing=1.15)
            else:
                sh.put(x_lab, y_bot, part_lab, va="bottom", color=st["text"], gid="f4|a|partial", linespacing=1.15)
        sh.put((a_x + 1.0 + stack_right) / 2, top + a_exam + LINE_H / 2, pa["examination"], ha="center", color=GREY, gid="f4|a|examination")
        sh.head("b", b_x, top, pb["title"])
        for gi, (x0, x1) in enumerate(((b_cols[0], b_cols[1] + B_TILE), (b_cols[2], b_cols[3] + B_TILE))):
            sh.put((x0 + x1) / 2, top + b_cond, pb["groups"][gi], size=HEAD_PT, ha="center", gid=f"f4|b|group|{gi}")
            sh.line([x0, x1], [top + b_rule, top + b_rule], f"f4|b|grouprule|{gi}", color=MUTED, lw=0.5)
        col_t = B_KINDS.index("TI_OW")
        text_axes = None
        for i, kind in enumerate(B_KINDS):
            tile = [t for t in tiles if t["panel"] == "b" and t["kind"] == kind][0]
            ax = sh.tile_axes(tile, b_cols[i], top + b_tiles, B_TILE)
            if i == col_t:
                text_axes = ax
            sh.put(b_cols[i] + B_TILE / 2, top + b_lab, labels[i], ha="center", va="top", gid=f"f4|b|channel|{i}", linespacing=1.15, multialignment="center")
        sh.put(b_cols[3] + B_TILE / 2, top + b_unmod + LINE_H / 2, pb["unmodified"], ha="center", color=GREY, gid="f4|b|unmodified")
        dash_box = Rectangle((sx0 - 0.5, sy0 - 0.5), sx1 - sx0, sy1 - sy0, fill=False, edgecolor=MARK_RGB, linestyle=DASH, linewidth=MARK_LW, clip_on=False)
        dash_box.set_gid("f4|b|calloutbox")
        text_axes.add_patch(dash_box)
        frame = Rectangle((sh.fx(call_l), sh.fy(top + call_bottom)), (call_r - call_l) / W, (call_bottom - call_top) / H, transform=fig.transFigure, fill=False, edgecolor=MARK_RGB,
                          linestyle=DASH, linewidth=MARK_LW)
        frame.set_gid("f4|b|calloutframe")
        fig.add_artist(frame)
        cax = fig.add_axes([sh.fx(call_l + 1.0), sh.fy(top + call_top + 1.0 + call_h), call_w / W, call_h / H])
        cax.imshow(strip, interpolation="lanczos", aspect="auto")
        cax.axis("off")
        cax.set_gid("f4|callout")
        sh.image_axes.append(cax)
        gap_x = b_cols[2] - B_GROUP_GAP / 2
        y_mid = top + b_tiles + (sy0 + sy1) / 2 * b_th / R.TILE_H
        sh.line([b_cols[2] - 0.25, gap_x, gap_x], [y_mid, y_mid, top + call_top], "f4|b|calloutconnector", color=MARK_RGB, lw=MARK_LW)
        x4 = b_cols[3] + B_TILE / 2
        sh.line([x4, x4], [top + b_unmod + LINE_H + 0.1, top + b_box], "f4|b|connector", color=MUTED, lw=0.5)
        qbox = Rectangle((sh.fx(box_l), sh.fy(top + b_box + box_h)), (box_r - box_l) / W, box_h / H, transform=fig.transFigure, facecolor="white", edgecolor=MUTED, linewidth=0.5)
        qbox.set_gid("f4|b|sentencebox")
        fig.add_artist(qbox)
        sh.put(box_l + pad_mm, top + b_box + pad_mm, wrapped, va="top", gid="f4|b|sentence", linespacing=1.2)
        title_c = sh.head("c", EDGE, c_top, pc["title"])
        sub_x = title_c.get_window_extent(fig.canvas.get_renderer()).x1 * 25.4 / fig.dpi + 4.0
        sh.put(sub_x, c_top + TITLE_BASE, pc["subtitle"], size=TEXT_PT, va="baseline", color=GREY, gid="f4|c|subtitle")
        for i, kind in enumerate(C_KINDS):
            x = EDGE + i * (c_pair_w + C_PAIR_GAP)
            sh.put(x + c_pair_w / 2, c_top + c_cond + LINE_H / 2, pc["conditions"][i], size=HEAD_PT, ha="center", gid=f"f4|c|condition|{i}")
            for gi, grid in enumerate(("dwi", "adc")):
                gx = x + (c_tile / 2 if gi == 0 else c_tile + c_tile * PAIR_GAP_PX / R.TILE_W + c_tile / 2)
                sh.put(gx, c_top + c_head + LINE_H / 2, pc["grids"][gi], ha="center", color=GREY, gid=f"f4|c|grid|{i}|{grid}")
            pair = [t for t in tiles if t["panel"] == "c" and t["kind"] == kind]
            sh.pair_axes([t for t in pair if t["grid"] == "dwi"][0], [t for t in pair if t["grid"] == "adc"][0], x, c_top + c_row, c_tile)
        last_x = EDGE + 2 * (c_pair_w + C_PAIR_GAP)
        scale = c_tile / R.TILE_W
        bottom = c_top + c_row + c_th
        ends = {"true": last_x + 4.0, "false": last_x + c_tile + 2.0}
        for which, ring, edge, word in (("true", true_ring, "left", pc["targets"][0]), ("false", false_ring, "right", pc["targets"][1])):
            col, row = _contour_target(ring, edge)
            tip = (last_x + (col + 0.5) * scale, c_top + c_row + (row + 0.5) * scale)
            end = ends[which]
            foot = min(max(end, last_x + 1.5), last_x + c_tile - 1.5)
            ln = sh.line([tip[0], foot, end], [tip[1], bottom, bottom + 3.4], f"f4|c|leader|{which}", color=LEADER, lw=0.55, zorder=3)
            ln.set_path_effects([patheffects.withStroke(linewidth=1.0, foreground="white")])
            sh.put(end, bottom + 5.6, word, ha="center", gid=f"f4|c|target|{which}")

        sh.head("d", EDGE, d_top, pd["title"])
        yc = d_top + TITLE_H + 9.2
        sh.put(EDGE, yc, _wrap(pd["input"], 18.0), gid="f4|d|input", linespacing=1.15)
        arrow1 = FancyArrowPatch((sh.fx(EDGE + 20.0), sh.fy(yc)), (sh.fx(EDGE + 28.0), sh.fy(yc)), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=7, linewidth=0.8,
                                 color=GREY, shrinkA=0, shrinkB=0)
        arrow1.set_gid("f4|d|arrow|1")
        fig.add_artist(arrow1)
        mx = EDGE + 31.0
        sh.put(mx, d_top + TITLE_H + 0.8, heading, size=HEAD_PT, gid="f4|d|models_heading")
        col_w = [max(_text_w(n) for n in names[k::2]) for k in (0, 1)]
        col_x = (mx, mx + col_w[0] + D_COL_GAP)
        block_right = col_x[1] + col_w[1]
        name_y = [d_top + TITLE_H + D_ROWS_TOP + r * D_ROW_PITCH for r in range((len(names) + 1) // 2)]
        for i, (short, name) in enumerate(zip(models, names)):
            sh.put(col_x[i % 2], name_y[i // 2], name, gid=f"f4|d|model|{short}")
        sh.put(mx, name_y[-1] + D_TASK_DROP, pd["task"], gid="f4|d|task")
        if name_y[-1] + D_TASK_DROP + LINE_H / 2 > d_top + d_h - BOTTOM:
            raise ValueError("the model names and the task do not fit in panel d")
        g0 = D_GLYPH_X
        a2_x0 = max(g0 - 26.0, block_right + D_ARROW_GAP)
        if a2_x0 + D_ARROW_LEN > g0 - max(u for u, _ in HEMI) * D_GLYPH_U - D_GLYPH_CLEAR:
            raise ValueError("the model names do not leave room for the second arrow in panel d")
        arrow2 = FancyArrowPatch((sh.fx(a2_x0), sh.fy(yc)), (sh.fx(a2_x0 + D_ARROW_LEN), sh.fy(yc)), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=7, linewidth=0.8,
                                 color=GREY, shrinkA=0, shrinkB=0)
        arrow2.set_gid("f4|d|arrow|2")
        fig.add_artist(arrow2)
        sh.put(g0 + 1.5 * D_GLYPH_PITCH, d_top + TITLE_H + 0.8, pd["classes_heading"], size=HEAD_PT, ha="center", gid="f4|d|classes_heading")
        reply = []
        for i, cls in enumerate(CLASSES):
            cx = g0 + i * D_GLYPH_PITCH
            cy = d_top + TITLE_H + 9.0
            for sign, active, side in ((-1, cls in ("true", "both"), "left"), (1, cls in ("false", "both"), "right")):
                verts = [(sh.fx(cx + sign * u * D_GLYPH_U), sh.fy(cy + v * D_GLYPH_V)) for u, v in HEMI]
                patch = PathPatch(Curve(verts, [Curve.MOVETO] + [Curve.CURVE4] * 12), transform=fig.transFigure, facecolor=fm.CLASS_COLOUR[cls] if active else "white",
                                  edgecolor=fm.CLASS_COLOUR[cls] if cls == "none" else MUTED, linewidth=1.0 if cls == "none" else 0.65)
                patch.set_gid(f"f4|d|glyph|{cls}|{side}")
                fig.add_artist(patch)
                for u, v in SULCI:
                    sh.line([cx + sign * u * D_GLYPH_U, cx + sign * (u + 0.85) * D_GLYPH_U], [cy + v * D_GLYPH_V, cy + (v + 0.4) * D_GLYPH_V], f"f4|d|sulcus|{cls}|{side}|{u}",
                            color=MUTED, lw=0.5, alpha=0.7)
            sh.put(cx, cy + 6.6, _wrap(pd["classes"][i], 20.3), ha="center", va="top", gid=f"f4|d|class|{cls}", linespacing=1.15, multialignment="center")
            reply.append({"class": cls, "label": pd["classes"][i], "fill": fm.CLASS_COLOUR[cls]})

        info = sh.finish()
        for t in tiles:
            t.pop("col", None)
        callout = {"panel": "b", "kind": "TI_OW", "level": "FULL", "grid": "dwi", "n": n_key, "file": fm.framework_image_path(fm.FW_EX, "FULL", "TI_OW").name, "folder": fm.FW_FOLDER["TI_OW"],
                   "crop_box": (sx0, sy0, sx1, sy1), "crop": strip, "ink_px": ink_h, "width_mm": call_w, "height_mm": call_h, "equivalent_pt": ink_h * call_w / (sx1 - sx0) / 25.4 * 72,
                   "gid": "f4|callout"}
        rec = {"examination": fm.FW_EX, "lesion_hemisphere": lesion, "false_hemisphere": false_hemi, "sentence": sentence, "key_tiles": dict(fm.FW_KEY_TILE), "lesion_tiles": lesion_tiles,
               "panel_letters": ["a", "b", "c", "d"], "tiles": tiles, "stack": {**spec, "slabs": slabs}, "reply": reply, "callout": callout,
               "panels": {"a": {"x": a_x, "y": top, "w": A_W, "h": row_h}, "b": {"x": b_x, "y": top, "w": b_w, "h": row_h}, "c": {"x": 0.0, "y": c_top, "w": W, "h": c_h},
                          "d": {"x": 0.0, "y": d_top, "w": W, "h": d_h}},
               "images": [str(p) for _, _, p in wanted], "development_files": used, "content": c, "models": list(models), "model_names": names, **info}
    return fig, rec


def fig_framework_models(out_stem=None, models=None, tables=None):
    fig, rec = build_framework_models(models, tables)
    return base._finish(fig, rec, out_stem, FW4_MAX_W_MM, fm.MAX_HEIGHT_MM, "figure")


build_framework4, fig_framework4 = build_framework_models, fig_framework_models


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None, help="a scratch folder for the figure files (not output/figures)")
    ap.add_argument("--efigure1", action="store_true", help="also write eFigure 1 (vmd_efig1)")
    ap.add_argument("--tables", default=None, help="where the tables are (default data/tables)")
    ap.add_argument("--models", default=None, help="short names, comma separated (default: every model of the registry whose tables exist)")
    a = ap.parse_args(argv)
    if a.out is None:
        print("REFUSED: no destination. Give --out DIR (a scratch folder).", file=sys.stderr)
        return 2
    if fm.is_real_folder(a.out):
        print("REFUSED: --out names output/figures; the figure is copied to output/figures through code/97.", file=sys.stderr)
        return 2
    asked = [s.strip() for s in a.models.split(",") if s.strip()] if a.models is not None else None
    try:
        fig_framework_models(None, asked, a.tables)
        if a.efigure1:
            fig_efigure1(None)
        rec = fig_framework_models(str(Path(a.out) / FW4_NAME), asked, a.tables)
        extra = fig_efigure1(str(Path(a.out) / EF1_NAME)) if a.efigure1 else None
    except (FileNotFoundError, ValueError) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 1
    tiles = [{k: v for k, v in t.items() if k != "crop"} for t in rec["tiles"]]
    out = {"figure": "framework4", "models": rec["models"], "model_names": rec["model_names"], "width_mm": rec["width_mm"], "height_mm": rec["height_mm"], "min_text_pt": rec["min_text_pt"],
           "files": rec["files"], "layout": rec["layout"], "panels": rec["panels"], "tiles": tiles, "used": rec["development_files"]}
    if extra is not None:
        out["efigure1"] = {"width_mm": extra["width_mm"], "height_mm": extra["height_mm"], "files": extra["files"], "layout": extra["layout"]}
    print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
