import argparse
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, PathPatch, Rectangle
from matplotlib.path import Path as Curve
from matplotlib.text import Text
from matplotlib.transforms import Affine2D
from scipy import ndimage

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CONTENT_PATH = ROOT / "manuscript" / "vm_draft" / "28_framework_architecture.yaml"


def _load_by_path(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fw3 = _load_by_path("vmd_framework3_for_framework4", "98_vmd_framework3.py")
fm = fw3.fm
R = fw3.R

FW4_NAME = "vmd_fig_framework4"
EF1_NAME = "vmd_efig1"
DEVELOPMENT_EXAMINATION = "sub-1047"
FW4_MAX_W_MM = 180.0
EF1_MAX_W_MM, EF1_MAX_H_MM = 170.0, 55.0
B_KINDS = fw3.B_KINDS
C_KINDS = fw3.C_KINDS
CLASSES = fw3.CLASSES

W = fm.FW_W_IN * 25.4
EDGE, TOP, BOTTOM, PANEL_GAP = 1.0, 0.6, 0.6, 4.0
LETTER_PT, TITLE_PT, HEAD_PT, TEXT_PT = fm.LETTER_PT, 9.0, 7.5, 7.0
INK, GREY, MUTED = fm.INK, fm.GREY_TEXT, "#777777"
TITLE_H, TITLE_BASE, TITLE_DX, LINE_H = 5.4, 4.3, 5.0, 3.4
A_W, AB_GAP = 72.0, 3.0
SLAB_W, SLAB_H, SLAB_PITCH, SLAB_DX, SLAB_SKEW = 22.5, 8.8, 2.9, 0.8, (-18.0, -6.0)
BRACKET_GAP, BRACKET_TICK, BRACKET_LW, LABEL_GAP = 1.8, 1.0, 0.7, 3.0
B_TILE, B_IN_GAP, B_GROUP_GAP = 20.0, 3.0, 9.0
C_PAIR_GAP = 5.0
PAIR_GAP_PX = fm.FW_PAIR_GAP_PX
D_GLYPH_X, D_GLYPH_PITCH, D_GLYPH_U, D_GLYPH_V = 98.0, 22.5, 0.76, 0.91
E_TILE, E_PAIR_GAP = 25.6, 3.5
MARK_RGB, MARK_LW, DASH = "#8A8A8A", 0.5, (0, (2.0, 1.5))
LEADER = "#333333"
HEMI = [(.35, -3.6), (1.6, -5), (3.2, -4), (3.55, -2.7), (5, -1.4), (5.1, 1.2), (4.35, 2.1), (4.1, 4), (2.1, 5.25), (.6, 4.3), (.2, 4), (.28, 1.8), (.35, -3.6)]
SULCI = [(2, -1.7), (2.7, 1.25)]


def content():
    return yaml.load(CONTENT_PATH.read_text(encoding="utf-8"), Loader=yaml.FullLoader)


def _need(c, panel, keys):
    p = c["panels"][panel]
    missing = [k for k in keys if k not in p]
    if missing:
        raise ValueError(f"panel {panel} of the content file lacks {missing}")
    return p


def _guard_examination(examination):
    if examination != DEVELOPMENT_EXAMINATION:
        raise ValueError(f"{examination!r} is not the development examination {DEVELOPMENT_EXAMINATION}: this figure draws one development examination only")


def _guard_paths(paths):
    for p in paths:
        if not fm.is_development_image(p):
            raise ValueError(f"not a development file: {p} (the figure reads only files directly under output/dev_vm and output/dev_vmd, never a confirmation folder)")


def _read(wanted):
    _guard_examination(fm.FW_EX)
    _guard_paths([p for _, _, p in wanted] + [fm.DEV_VM / "vm_tile_truth.json"])
    (images,), truth, used = fm._read_files(wanted, as_uint8=True)
    return images, truth, used


def slice_stack_spec(examination=DEVELOPMENT_EXAMINATION, truth=None):
    _guard_examination(examination)
    if truth is None:
        _guard_paths([fm.DEV_VM / "vm_tile_truth.json"])
    return fw3.slice_stack_spec(examination, truth)


def _text_w(s, size=TEXT_PT):
    return fm.text_width_in(fm._measure_figure(), s, size) * 25.4


def _text_h(s, size=TEXT_PT):
    return fm._text_height_mm(s, size)


def _wrap(s, width_mm, size=TEXT_PT):
    return fm.wrap_to_width(fm._measure_figure(), s, width_mm / 25.4, size)


def _tile_h(width):
    return width * R.TILE_H / R.TILE_W


def _tile(arr, grid, n):
    x0, y0, x1, y1 = fm.tile_box(grid, n)
    return arr[y0:y1, x0:x1]


def brain_cutout(rgb):
    grey = (rgb[:, :, 0] == rgb[:, :, 1]) & (rgb[:, :, 1] == rgb[:, :, 2]) & (rgb[:, :, 0] > 10)
    parts, _ = ndimage.label(grey)
    brain = np.bincount(parts.ravel())[1:].argmax() + 1
    mask = ndimage.binary_fill_holes(parts == brain)
    return np.dstack([rgb, mask.astype(np.uint8) * 255])


def _contour_target(mask, edge):
    yy, xx = np.where(mask)
    column = int(xx.min() if edge == "left" else xx.max())
    rows = yy[xx == column]
    return column, int(rows[np.abs(rows - np.median(rows)).argmin()])


class _Sheet:

    def __init__(self, width, height, prefix):
        self.W, self.H, self.p = width, height, prefix
        self.fig = plt.figure(figsize=(width / 25.4, height / 25.4))
        self.fig.patch.set_facecolor("white")
        self.fig.suppressComposite = True
        ground = Rectangle((0, 0), 1, 1, transform=self.fig.transFigure, facecolor="white", edgecolor="none", linewidth=0, zorder=-10)
        ground.set_gid(f"{prefix}|background")
        self.fig.add_artist(ground)
        self.bold = fm.vf._bold_family()
        self.placed, self.image_axes = [], []

    def fx(self, x):
        return x / self.W

    def fy(self, y):
        return 1 - y / self.H

    def put(self, x, y, s, size=TEXT_PT, ha="left", va="center", color=INK, weight=None, gid=None, **kw):
        args = dict(fontsize=size, ha=ha, va=va, color=color, **kw)
        if weight:
            args.update(fontweight=weight, fontfamily=self.bold)
        t = self.fig.text(self.fx(x), self.fy(y), s, **args)
        t.set_gid(gid)
        self.placed.append((gid, t))
        return t

    def head(self, panel, x, top, title, size=TITLE_PT):
        base = top + TITLE_BASE
        self.put(x, base, panel, LETTER_PT, va="baseline", weight="bold", gid=f"{self.p}|{panel}|letter")
        return self.put(x + TITLE_DX, base, title, size, va="baseline", weight="bold", gid=f"{self.p}|{panel}|title")

    def line(self, xs, ys, gid, color=MUTED, lw=0.5, **kw):
        ln = Line2D([self.fx(x) for x in xs], [self.fy(y) for y in ys], transform=self.fig.transFigure, color=color, linewidth=lw, solid_capstyle="butt", solid_joinstyle="miter", **kw)
        ln.set_gid(gid)
        self.fig.add_artist(ln)
        return ln

    def mark(self, level, x, y, gid):
        st = fm.LEVEL_STYLE[level]
        m = Line2D([self.fx(x)], [self.fy(y)], marker=st["marker"], ms=3.8, mfc=st["colour"], mec=st["colour"], mew=0.5, ls="none", transform=self.fig.transFigure)
        self.fig.add_artist(m)
        m.set_gid(gid)
        return m

    def tile_axes(self, tile, x, y, width):
        h = _tile_h(width)
        ax = self.fig.add_axes([self.fx(x), self.fy(y + h), width / self.W, h / self.H])
        ax.imshow(tile["crop"], interpolation="lanczos", aspect="auto")
        ax.axis("off")
        tile["gid"] = f"{self.p}|tile|{len(self.image_axes)}"
        ax.set_gid(tile["gid"])
        tile["width_mm"], tile["height_mm"] = width, h
        self.image_axes.append(ax)
        return ax

    def pair_axes(self, dwi, adc, x, y, width):
        self.tile_axes(dwi, x, y, width)
        self.tile_axes(adc, x + width + width * PAIR_GAP_PX / R.TILE_W, y, width)

    def finish(self):
        self.fig.canvas.draw()
        shown = [t for t in self.fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
        return {"layout": fm.vf._stim_layout(self.fig, self.placed, self.image_axes), "texts": fm.vf.texts(self.fig), "min_text_pt": min(float(t.get_fontsize()) for t in shown)}


def _tiles_of(kinds, level, labels, panel, images, grids=("dwi", "adc")):
    out = []
    n = fm.FW_KEY_TILE[level]
    for kind, label in zip(kinds, labels):
        name = fm.framework_image_path(fm.FW_EX, level, kind).name
        dwi, adc = fm._fw_crops(images[(level, kind)], name, n)
        for grid in grids:
            out.append({"panel": panel, "label": label, "kind": kind, "level": level, "grid": grid, "n": n, "file": name, "folder": fm.FW_FOLDER[kind], "crop": dwi if grid == "dwi" else adc})
    return out


def _leader_geometry(images):
    n = fm.FW_KEY_TILE["FULL"]
    reference = _tile(images[("FULL", "I0")], "dwi", n)
    correct = _tile(images[("FULL", "LS_OC")], "dwi", n)
    final = _tile(images[("FULL", "LS_BOTH")], "dwi", n)
    true_ring, false_ring = np.any(correct != reference, axis=2), np.any(final != correct, axis=2)
    if not true_ring.any() or not false_ring.any() or np.any(true_ring & false_ring):
        raise ValueError("expected two distinct outlines on the last full-evidence DWI tile")
    if not np.array_equal(final[true_ring], correct[true_ring]):
        raise ValueError("the correct outline changes between the two conditions")
    return true_ring, false_ring


def build_framework4():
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
    if list(pd["models"]) != [fm.vf.NAME[m] for m in fm.vf.ORDER]:
        raise ValueError("the model names of the content file are not the model names of the paper")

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
        sh.put(mx, yc - 6.2, pd["models_heading"], size=HEAD_PT, gid="f4|d|models_heading")
        sh.put(mx, yc - 1.4, _wrap(", ".join(pd["models"]), 41.0), va="top", gid="f4|d|models", linespacing=1.15)
        sh.put(mx, yc + 8.3, pd["task"], gid="f4|d|task")
        g0 = D_GLYPH_X
        arrow2 = FancyArrowPatch((sh.fx(g0 - 26.0), sh.fy(yc)), (sh.fx(g0 - 18.0), sh.fy(yc)), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=7, linewidth=0.8,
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
               "images": [str(p) for _, _, p in wanted], "development_files": used, "content": c, **info}
    return fig, rec


def _finish(fig, rec, out_stem, max_w, max_h, label):
    height, width = fm.figure_height_mm(fig), fm.figure_width_mm(fig)
    if height > max_h:
        plt.close(fig)
        raise ValueError(f"the saved {label} would be {height:.1f} mm tall; the limit is {max_h:g} mm; nothing was written")
    if width > max_w:
        plt.close(fig)
        raise ValueError(f"the saved {label} would be {width:.1f} mm wide; the limit is {max_w:g} mm; nothing was written")
    fm.save_figure(fig, out_stem, rec)
    rec["height_mm"] = fm.png_height_mm(rec["files"][1]) if rec["files"] else height
    return rec


def fig_framework4(out_stem=None):
    fig, rec = build_framework4()
    return _finish(fig, rec, out_stem, FW4_MAX_W_MM, fm.MAX_HEIGHT_MM, "figure")


def build_efigure1():
    c = content()
    e = c["efigure1"]
    if len(e["conditions"]) != 3 or len(e["grids"]) != 2:
        raise ValueError("the content file does not have the counts of words eFigure 1 needs")
    wanted = [("PARTIAL", kind, fm.framework_image_path(fm.FW_EX, "PARTIAL", kind)) for kind in C_KINDS]
    images, truth, used = _read(wanted)
    lesion, false_hemi, lesion_tiles = fm._fw_check_truth(truth)
    tiles = _tiles_of(C_KINDS, "PARTIAL", e["conditions"], "e", images)
    pair_f = (2 * R.TILE_W + PAIR_GAP_PX) / R.TILE_W
    pair_w = E_TILE * pair_f
    width = 2 * EDGE + 3 * pair_w + 2 * E_PAIR_GAP
    th = _tile_h(E_TILE)
    with plt.rc_context({**fm.RC}):
        mark_y, cond_y, head_y = TOP + 1.9, TOP + 7.2, TOP + 11.4
        row_y = head_y + LINE_H + 0.4
        note_y = row_y + th + 2.0
        height = note_y + LINE_H + BOTTOM
        sh = _Sheet(width, height, "e1")
        st = fm.LEVEL_STYLE["PARTIAL"]
        sh.mark("PARTIAL", EDGE + 1.0, mark_y, "e1|levelmark|PARTIAL")
        sh.put(EDGE + 3.0, mark_y, e["level"], color=st["text"], gid="e1|level")
        for i, kind in enumerate(C_KINDS):
            x = EDGE + i * (pair_w + E_PAIR_GAP)
            sh.put(x + pair_w / 2, cond_y, e["conditions"][i], size=HEAD_PT, ha="center", gid=f"e1|condition|{i}")
            pair = [t for t in tiles if t["kind"] == kind]
            if i == 0:
                for gi in range(2):
                    gx = x + (E_TILE / 2 if gi == 0 else E_TILE + E_TILE * PAIR_GAP_PX / R.TILE_W + E_TILE / 2)
                    sh.put(gx, head_y + LINE_H / 2, e["grids"][gi], ha="center", color=GREY, gid=f"e1|grid|{gi}")
            sh.pair_axes([t for t in pair if t["grid"] == "dwi"][0], [t for t in pair if t["grid"] == "adc"][0], x, row_y, E_TILE)
        sh.put(EDGE, note_y + LINE_H / 2, e["note"], color=GREY, gid="e1|note")
        info = sh.finish()
        rec = {"examination": fm.FW_EX, "lesion_hemisphere": lesion, "false_hemisphere": false_hemi, "level": "PARTIAL", "key_tile": fm.FW_KEY_TILE["PARTIAL"], "lesion_tiles": lesion_tiles,
               "tiles": tiles, "images": [str(p) for _, _, p in wanted], "development_files": used, "content": c, **info}
    return sh.fig, rec


def fig_efigure1(out_stem=None):
    fig, rec = build_efigure1()
    return _finish(fig, rec, out_stem, EF1_MAX_W_MM, EF1_MAX_H_MM, "eFigure")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None, help="a scratch folder for the figure files (not output/figures)")
    ap.add_argument("--efigure1", action="store_true", help="also write eFigure 1 (vmd_efig1)")
    a = ap.parse_args(argv)
    if a.out is None:
        print("REFUSED: no destination. Give --out DIR (a scratch folder).", file=sys.stderr)
        return 2
    if fm.is_real_folder(a.out):
        print("REFUSED: --out names output/figures; the figure is copied to output/figures through code/97.", file=sys.stderr)
        return 2
    try:
        fig_framework4(None)
        if a.efigure1:
            fig_efigure1(None)
        rec = fig_framework4(str(Path(a.out) / FW4_NAME))
        extra = fig_efigure1(str(Path(a.out) / EF1_NAME)) if a.efigure1 else None
    except (FileNotFoundError, ValueError) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 1
    tiles = [{k: v for k, v in t.items() if k != "crop"} for t in rec["tiles"]]
    out = {"figure": "framework4", "width_mm": rec["width_mm"], "height_mm": rec["height_mm"], "min_text_pt": rec["min_text_pt"], "files": rec["files"], "layout": rec["layout"],
           "panels": rec["panels"], "tiles": tiles, "used": rec["development_files"]}
    if extra is not None:
        out["efigure1"] = {"width_mm": extra["width_mm"], "height_mm": extra["height_mm"], "files": extra["files"], "layout": extra["layout"]}
    print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
