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
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle
from matplotlib.text import Text

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CONTENT_PATH = ROOT / "manuscript" / "vm_draft" / "25_figure1_content.yaml"


def _load_by_path(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fm = _load_by_path("vmd_figures_for_framework3", "96_vmd_figures.py")
PV, R = fm.PV, fm.R

FW3_NAME = "vmd_fig_framework3"
FW3_MAX_W_MM = 176.8
WINDOW_SHIFT = 4
N_TILES = fm.FW_TILES
N_SLABS = N_TILES + WINDOW_SHIFT
LEVELS = ("FULL", "PARTIAL")
B_KINDS = ("OW", "LS_OW", "TI_OW", "I0")
C_KINDS = ("LS_OC", "LS_OC_SM", "LS_BOTH")
CLASSES = ("true", "false", "both", "none")
ROLES = {"a": dict(schematic=0, full=1, partial=2, dwi=3, adc=4, key=5), "b": dict(dwi=0, adc=1, columns=(2, 3, 4, 5), callout=6), "c": dict(full=0, partial=1, dwi=2, adc=3, conditions=(4, 5, 6)),
         "d": dict(models=0, classes=(1, 2, 3, 4))}
NOTES = {"a": dict(FULL=0, PARTIAL=1, soop=2), "c": dict(note=0), "d": dict(names=0)}

W_IN = fm.FW_W_IN
W = W_IN * 25.4
EDGE = 1.0
TOP = 0.6
BOTTOM = 0.6
PANEL_GAP = 4.0
AB_GAP = 3.5
A_W = 92.0
LETTER_PT, TITLE_PT, TITLE_C_PT, TEXT_PT = fm.LETTER_PT, fm.FW_TITLE_PT, 9.5, fm.FW_TEXT_PT
TITLE_H = 5.4
TITLE_BASE = 4.3
TITLE_DX = 5.0
INK, GREY, WASH = fm.INK, fm.GREY_TEXT, "#F4F5F7"
SLAB_DARK, SLAB_LIGHT, SLAB_EDGE = "#333333", "#D9D9D9", "#9A9A9A"
SLAB_PITCH, SLAB_DEPTH, SLAB_W, SLAB_SKEW = 4.2, 2.7, 7.5, 2.5
BRACKET_GAP, BRACKET_TICK, BRACKET_LW = 1.7, 1.0, 0.7
LABEL_GAP = 1.6
A_THUMB_GAP = 3.0
LINE_H = 3.4
B_ROWLABEL_W = 6.0
B_TILE = 16.0
B_TILE_GAP = 1.0
C_WASH_OUT = 0.5
C_PAD = 1.5
C_PAIR_GAP = 2.7
D_BOX_H = 14.0
D_GREY_W, D_ARROW_W, D_BOX_GAP = 38.0, 9.0, 2.0
FRAME = fm.FW_FRAME_RGB
KEY_SW = (4.5, 1.9, 1.5)
KEY_GAP = 1.4
STRIP_PAD_PX = 3
CALLOUT_W = 30.0
CALLOUT_PAD = 1.0
MARK_RGB, MARK_LW, DASH = "#8A8A8A", 0.5, (0, (2.0, 1.5))
PAIR_GAP_PX = fm.FW_PAIR_GAP_PX


def content():
    return yaml.load(CONTENT_PATH.read_text(encoding="utf-8"), Loader=yaml.FullLoader)


def _words(c, panel):
    p = c["panels"][panel]
    labels, notes = list(p.get("labels", [])), list(p.get("notes", []))
    need = {"a": (6, 3), "b": (7, 0), "c": (7, 1), "d": (5, 1)}[panel]
    if (len(labels), len(notes)) != need:
        raise ValueError(f"panel {panel} of the content file has {len(labels)} labels and {len(notes)} notes; the figure needs {need[0]} and {need[1]}")
    return p["title"], labels, notes


def slice_stack_spec(examination=fm.FW_EX, truth=None):
    if truth is None:
        _, truth, _ = fm._read_files([])
    if examination not in truth:
        raise ValueError(f"{examination} is not in vm_tile_truth.json")
    ex = truth[examination]
    px = {}
    for level in ("PARTIAL", "FULL"):
        if level not in ex or sorted(int(t) for t in ex[level]) != list(range(1, N_TILES + 1)):
            raise ValueError(f"vm_tile_truth.json has no tiles 1 to {N_TILES} for {examination} at {level} evidence")
        px[level] = fm.vf.level_pixels(ex[level])
    for p in range(WINDOW_SHIFT + 1, N_TILES + 1):
        if px["PARTIAL"][p] != px["FULL"][p - WINDOW_SHIFT]:
            raise ValueError(f"the two windows disagree on the overlapping slab {p}: {px['PARTIAL'][p]} lesion pixels at partial evidence (tile {p}) against {px['FULL'][p - WINDOW_SHIFT]} "
                             f"at full evidence (tile {p - WINDOW_SHIFT})")
    lesion = sorted({t for t, v in px["PARTIAL"].items() if v > 0} | {t + WINDOW_SHIFT for t, v in px["FULL"].items() if v > 0})
    return {"windows": {"PARTIAL": list(range(1, N_TILES + 1)), "FULL": list(range(WINDOW_SHIFT + 1, N_SLABS + 1))}, "lesion": lesion}


def _check_window_shift(images):
    shared = fm.vf.shared_slices(images[("FULL", "I0")], images[("PARTIAL", "I0")])
    if fm.vf.window_shift(shared) != WINDOW_SHIFT:
        raise ValueError(f"the partial window starts {fm.vf.window_shift(shared)} slices before the full window in the images, not {WINDOW_SHIFT}")


def _text_w(s, size=TEXT_PT):
    return fm.text_width_in(fm._measure_figure(), s, size) * 25.4


def _text_h(s, size=TEXT_PT):
    return fm._text_height_mm(s, size)


def _wrap2(s):
    head, _, rest = s.partition(" ")
    return f"{head}\n{rest}" if rest else s


def _wrap_balanced(s):
    words = s.split()
    if len(words) < 2:
        return s
    best = min(range(1, len(words)), key=lambda i: max(_text_w(" ".join(words[:i])), _text_w(" ".join(words[i:]))))
    return " ".join(words[:best]) + "\n" + " ".join(words[best:])


def _tile_h(width):
    return width * R.TILE_H / R.TILE_W


def _montage_h(width):
    rows = -(-N_TILES // R.COLS)
    return width * (rows * R.TILE_H) / (2 * R.COLS * R.TILE_W + R.GAP)


def _crops(arr, name, n):
    return fm._fw_crops(arr, name, n)


def build_framework3():
    c = content()
    t_a, lab_a, note_a = _words(c, "a")
    t_b, lab_b, _ = _words(c, "b")
    t_c, lab_c, note_c = _words(c, "c")
    t_d, lab_d, note_d = _words(c, "d")
    titles = {"a": t_a, "b": t_b, "c": t_c, "d": t_d}
    for i, cls in enumerate(CLASSES):
        if lab_d[ROLES["d"]["classes"][i]] != fm.CLASS_WORD[cls]:
            raise ValueError(f"the reply word {lab_d[ROLES['d']['classes'][i]]!r} of the content file is not the class word {fm.CLASS_WORD[cls]!r} of Figure 4")

    tiles = []
    for i, kind in enumerate(B_KINDS):
        for grid in ("dwi", "adc"):
            tiles.append({"panel": "b", "label": lab_b[ROLES["b"]["columns"][i]], "kind": kind, "level": "FULL", "grid": grid, "col": i})
    for level in LEVELS:
        for i, kind in enumerate(C_KINDS):
            for grid in ("dwi", "adc"):
                tiles.append({"panel": "c", "label": lab_c[ROLES["c"]["conditions"][i]], "kind": kind, "level": level, "grid": grid, "col": i})
    montages = [{"panel": "a", "level": level, "kind": "I0"} for level in LEVELS]
    wanted = []
    for level, kind in dict.fromkeys([(t["level"], t["kind"]) for t in tiles] + [(m["level"], m["kind"]) for m in montages]):
        wanted.append((level, kind, fm.framework_image_path(fm.FW_EX, level, kind)))
    (images,), truth, used = fm._read_files(wanted, as_uint8=True)
    lesion, false_hemi, lesion_tiles = fm._fw_check_truth(truth)
    sentence = PV.tx_sentence(fm.FW_SENTENCE_KIND, false_hemi)
    spec = slice_stack_spec(fm.FW_EX, truth)
    _check_window_shift(images)
    for t in tiles:
        t["n"] = fm.FW_KEY_TILE[t["level"]]
        t["file"] = fm.framework_image_path(fm.FW_EX, t["level"], t["kind"]).name
        t["folder"] = fm.FW_FOLDER[t["kind"]]
        dwi, adc = _crops(images[(t["level"], t["kind"])], t["file"], t["n"])
        t["crop"] = dwi if t["grid"] == "dwi" else adc
    for m in montages:
        m["file"] = fm.framework_image_path(fm.FW_EX, m["level"], "I0").name
        m["folder"] = fm.FW_FOLDER["I0"]
    n_key = fm.FW_KEY_TILE["FULL"]
    tx0, ty0, tx1, ty1 = fm.tile_box("dwi", n_key)
    ti_tile, base_tile = images[("FULL", "TI_OW")][ty0:ty1, tx0:tx1], images[("FULL", "I0")][ty0:ty1, tx0:tx1]
    ink = np.any(ti_tile != base_tile, axis=2)
    if not ink.any():
        raise ValueError("the text-in-the-image tile does not differ from the image alone: there is no text to enlarge")
    iy, ix = np.nonzero(ink)
    sx0, sx1 = max(int(ix.min()) - STRIP_PAD_PX, 0), min(int(ix.max()) + 1 + STRIP_PAD_PX, R.TILE_W)
    sy0, sy1 = max(int(iy.min()) - STRIP_PAD_PX, 0), min(int(iy.max()) + 1 + STRIP_PAD_PX, R.TILE_H)
    ink_h = int(iy.max() - iy.min() + 1)

    bold = fm.vf._bold_family()
    a_x, b_x = EDGE, EDGE + A_W + AB_GAP
    b_w = W - EDGE - b_x
    stack_w = SLAB_W + SLAB_SKEW
    full_lab, part_lab = _wrap2(lab_a[ROLES["a"]["full"]]), _wrap2(lab_a[ROLES["a"]["partial"]])
    w_part = max(_text_w(l) for l in part_lab.split("\n"))
    w_full = max(_text_w(l) for l in full_lab.split("\n"))
    x_pbr = a_x + w_part + LABEL_GAP
    s_x0 = x_pbr + BRACKET_GAP
    x_fbr = s_x0 + stack_w + BRACKET_GAP
    zone_r = x_fbr + LABEL_GAP + w_full
    th_x = zone_r + A_THUMB_GAP
    th_w = a_x + A_W - th_x
    th_h = _montage_h(th_w)
    c_x, c_w = EDGE - C_WASH_OUT, W - 2 * (EDGE - C_WASH_OUT)
    in_l, in_r = c_x + C_PAD, c_x + c_w - C_PAD
    pair_f = (2 * R.TILE_W + PAIR_GAP_PX) / R.TILE_W
    c_tile = (in_r - in_l - 2 * C_PAIR_GAP) / (3 * pair_f)
    c_pair_w = c_tile * pair_f
    c_x0 = in_l
    c_th = _tile_h(c_tile)
    b_tx0 = b_x + B_ROWLABEL_W
    b_pitch = (b_x + b_w - b_tx0 - B_TILE) / 3
    b_th = _tile_h(B_TILE)

    y = TOP
    row_top = y
    cs = TITLE_H
    a_soop = cs
    a_th1 = cs + 2 * LINE_H
    a_note1 = a_th1 + th_h + 0.5
    a_stack_top = cs + 0.6
    stack_h = (N_SLABS - 1) * SLAB_PITCH + SLAB_DEPTH
    a_stack_bottom = a_stack_top + stack_h
    a_note2 = a_stack_bottom - LINE_H
    a_th2 = a_note2 - 0.5 - th_h
    a_key = a_stack_bottom + 1.2
    sch_lab = _wrap_balanced(lab_a[ROLES["a"]["schematic"]]) if _text_w(lab_a[ROLES["a"]["schematic"]]) > zone_r - a_x else lab_a[ROLES["a"]["schematic"]]
    a_sch = a_key + LINE_H + 0.8
    a_h = a_sch + _text_h(sch_lab) + BOTTOM
    b_dwi = cs + 0.4
    b_adc = b_dwi + b_th + B_TILE_GAP
    b_lab = b_adc + b_th + 0.7
    b_labels = [fm.wrap_to_width(fm._measure_figure(), lab_b[ROLES["b"]["columns"][i]], (b_pitch - 1.0) / 25.4, TEXT_PT) for i in range(4)]
    b_lab_h = max(_text_h(s) for s in b_labels)
    pad_mm = 1.2 * fm.FW_SENT_PAD * TEXT_PT / 72 * 25.4
    box_l = b_tx0 + b_pitch
    box_r = b_x + b_w
    inner_in = (box_r - box_l - 2 * pad_mm) / 25.4
    wrapped = fm.wrap_to_width(fm._measure_figure(), sentence, inner_in, TEXT_PT)
    box_h = _text_h(wrapped) + 2 * pad_mm
    b_conn = b_lab + b_lab_h + 0.5
    col_t = B_KINDS.index("TI_OW")
    call_l = b_tx0 + (col_t - 1) * b_pitch
    call_r = b_tx0 + col_t * b_pitch + B_TILE
    call_w = min(CALLOUT_W, call_r - call_l - 2 * CALLOUT_PAD)
    call_h = call_w * (sy1 - sy0) / (sx1 - sx0)
    call_label = lab_b[ROLES["b"]["callout"]]
    call_top = b_lab + b_lab_h + 1.0
    call_img = call_top + CALLOUT_PAD + _text_h(call_label) + 0.5
    call_bottom = call_img + call_h + CALLOUT_PAD
    b_box = max(b_conn + 2.4, call_bottom + 1.8)
    b_h = b_box + box_h + BOTTOM
    row_h = max(a_h, b_h)
    y = row_top + row_h + PANEL_GAP
    c_top = y
    c_lv1 = TITLE_H + 0.2
    c_cond = c_lv1 + LINE_H + 0.2
    c_hdr = c_cond + LINE_H + 0.1
    c_row1 = c_hdr + 3.0
    c_lv2 = c_row1 + c_th + 1.4
    c_row2 = c_lv2 + LINE_H + 0.3
    c_note = c_row2 + c_th + 1.0
    c_h = c_note + LINE_H + C_PAD
    y = c_top + c_h + PANEL_GAP
    d_top = y
    d_box = d_top + TITLE_H + 0.6
    d_h = TITLE_H + 0.6 + D_BOX_H + BOTTOM
    H = d_top + d_h

    placed, image_axes = [], []
    with plt.rc_context({**fm.RC}):
        fig = plt.figure(figsize=(W_IN, H / 25.4))
        fig.patch.set_facecolor("white")
        ground = Rectangle((0, 0), 1, 1, transform=fig.transFigure, facecolor="white", edgecolor="none", linewidth=0, zorder=-10)
        ground.set_gid("f3|background")
        fig.add_artist(ground)

        def fx(x):
            return x / W

        def fy(yy):
            return 1 - yy / H

        def put(x, yy, s, size=TEXT_PT, ha="left", va="center", color=INK, weight=None, gid=None, **kw):
            args = dict(fontsize=size, ha=ha, va=va, color=color, **kw)
            if weight:
                args.update(fontweight=weight, fontfamily=bold)
            t = fig.text(fx(x), fy(yy), s, **args)
            t.set_gid(gid)
            placed.append((gid, t))
            return t

        def head(panel, x, top, size=TITLE_PT):
            base = top + TITLE_BASE
            put(x, base, panel, LETTER_PT, va="baseline", weight="bold", gid=f"f3|{panel}|letter")
            put(x + TITLE_DX, base, titles[panel], size, va="baseline", weight="bold", gid=f"f3|{panel}|title")

        def mark(level, x, yy, gid):
            st = fm.LEVEL_STYLE[level]
            m = Line2D([fx(x)], [fy(yy)], marker=st["marker"], ms=3.8, mfc=st["colour"], mec=st["colour"], mew=0.5, ls="none", transform=fig.transFigure)
            fig.add_artist(m)
            m.set_gid(gid)
            return m

        def tile_axes(i, t, x, yy, width):
            ax = fig.add_axes([fx(x), fy(yy + _tile_h(width)), width / W, _tile_h(width) / H])
            ax.imshow(t["crop"], interpolation="lanczos", aspect="auto")
            ax.axis("off")
            t["gid"] = f"f3|tile|{i}"
            ax.set_gid(t["gid"])
            t["width_mm"], t["height_mm"] = width, _tile_h(width)
            image_axes.append(ax)
            return ax

        def pair_axes(i0, t_dwi, t_adc, x, yy, width):
            gap = width * PAIR_GAP_PX / R.TILE_W
            tile_axes(i0, t_dwi, x, yy, width)
            tile_axes(i0 + 1, t_adc, x + width + gap, yy, width)

        head("a", a_x, row_top)
        stack_bot = row_top + a_stack_bottom
        slab_pts = {}
        for k in range(1, N_SLABS + 1):
            yf = stack_bot - (k - 1) * SLAB_PITCH
            pts = [(s_x0, yf), (s_x0 + SLAB_W, yf), (s_x0 + SLAB_W + SLAB_SKEW, yf - SLAB_DEPTH), (s_x0 + SLAB_SKEW, yf - SLAB_DEPTH)]
            dark = k in spec["lesion"]
            poly = Polygon([(fx(px), fy(py)) for px, py in pts], closed=True, transform=fig.transFigure, facecolor=SLAB_DARK if dark else SLAB_LIGHT,
                           edgecolor=SLAB_DARK if dark else SLAB_EDGE, linewidth=0.4, joinstyle="miter")
            poly.set_gid(f"f3|slab|{k}")
            fig.add_artist(poly)
            slab_pts[k] = pts
        for level, x_br, side in (("PARTIAL", x_pbr, 1), ("FULL", x_fbr, -1)):
            lo, hi = spec["windows"][level][0], spec["windows"][level][-1]
            y_top = min(py for _, py in slab_pts[hi])
            y_bot = max(py for _, py in slab_pts[lo])
            st = fm.LEVEL_STYLE[level]
            br = Line2D([fx(x_br + side * BRACKET_TICK), fx(x_br), fx(x_br), fx(x_br + side * BRACKET_TICK)], [fy(y_top), fy(y_top), fy(y_bot), fy(y_bot)], transform=fig.transFigure,
                        color=st["colour"], linewidth=BRACKET_LW, solid_capstyle="butt", solid_joinstyle="miter")
            br.set_gid(f"f3|bracket|{level}")
            fig.add_artist(br)
            mid = (y_top + y_bot) / 2
            mark(level, x_br, mid, f"f3|levelmark|a|bracket|{level}")
            word = part_lab if level == "PARTIAL" else full_lab
            if level == "PARTIAL":
                put(x_br - LABEL_GAP + 0.2, mid, word, ha="right", color=st["text"], gid=f"f3|a|bracketlabel|{level}", linespacing=1.15, multialignment="right")
            else:
                put(x_br + LABEL_GAP - 0.2, mid, word, ha="left", color=st["text"], gid=f"f3|a|bracketlabel|{level}", linespacing=1.15)
        key_label = lab_a[ROLES["a"]["key"]]
        sw_w, sw_d, sw_k = KEY_SW
        key_w = sw_w + sw_k + KEY_GAP + _text_w(key_label)
        kx = s_x0 + stack_w / 2 - key_w / 2
        ky = row_top + a_key + LINE_H / 2
        swatch = Polygon([(fx(px), fy(py)) for px, py in ((kx, ky + sw_d / 2), (kx + sw_w, ky + sw_d / 2), (kx + sw_w + sw_k, ky - sw_d / 2), (kx + sw_k, ky - sw_d / 2))], closed=True,
                         transform=fig.transFigure, facecolor=SLAB_DARK, edgecolor=SLAB_DARK, linewidth=0.4, joinstyle="miter")
        swatch.set_gid("f3|a|keyswatch")
        fig.add_artist(swatch)
        put(kx + sw_w + sw_k + KEY_GAP, ky, key_label, color=INK, gid="f3|a|label|key")
        put((s_x0 + s_x0 + stack_w) / 2, row_top + a_sch, sch_lab, ha="center", va="top", color=GREY, gid="f3|a|label|schematic", linespacing=1.15, multialignment="center")
        for m in montages:
            level = m["level"]
            top = row_top + (a_th1 if level == "FULL" else a_th2)
            ax = fig.add_axes([fx(th_x), fy(top + th_h), th_w / W, th_h / H])
            arr = images[(level, "I0")]
            ax.imshow(arr, interpolation="lanczos", aspect="auto")
            ax.axis("off")
            m["gid"] = f"f3|montage|{level}"
            ax.set_gid(m["gid"])
            image_axes.append(ax)
            m["lesion_tiles"] = lesion_tiles[level]
            m["tile_mm"] = th_w / arr.shape[1] * R.TILE_W
            m["array"] = arr
            for grid in ("dwi", "adc"):
                for n in lesion_tiles[level]:
                    x0, y0, x1, y1 = fm.tile_box(grid, n)
                    r = Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0, y1 - y0, fill=False, edgecolor=FRAME, linewidth=fm.FW_FRAME_LW, clip_on=False)
                    r.set_gid(f"f3|frame|{level}|{grid}|{n}")
                    ax.add_patch(r)
            note_y = row_top + (a_note1 if level == "FULL" else a_note2) + LINE_H / 2
            st = fm.LEVEL_STYLE[level]
            mark(level, th_x + 1.0, note_y, f"f3|levelmark|a|note|{level}")
            put(th_x + 3.0, note_y, note_a[NOTES["a"][level]], color=st["text"], gid=f"f3|a|note|{level}")
        total = 2 * R.COLS * R.TILE_W + R.GAP
        for word, frac in ((lab_a[ROLES["a"]["dwi"]], R.COLS * R.TILE_W / 2 / total), (lab_a[ROLES["a"]["adc"]], 1 - R.COLS * R.TILE_W / 2 / total)):
            put(th_x + th_w * frac, row_top + a_th1 - 0.4, word, ha="center", va="bottom", color=GREY, gid=f"f3|a|header|{word}")
        put(th_x + 1.0, row_top + a_soop + LINE_H / 2, note_a[NOTES["a"]["soop"]], color=INK, gid="f3|a|note|soop")

        head("b", b_x, row_top)
        text_axes = None
        for i in range(4):
            x = b_tx0 + i * b_pitch
            ax_dwi = tile_axes(len(image_axes), [t for t in tiles if t["panel"] == "b" and t["col"] == i and t["grid"] == "dwi"][0], x, row_top + b_dwi, B_TILE)
            tile_axes(len(image_axes), [t for t in tiles if t["panel"] == "b" and t["col"] == i and t["grid"] == "adc"][0], x, row_top + b_adc, B_TILE)
            if i == col_t:
                text_axes = ax_dwi
            put(x + B_TILE / 2, row_top + b_lab, b_labels[i], ha="center", va="top", gid=f"f3|b|label|{i}", linespacing=1.15, multialignment="center")
        for word, yy in ((lab_b[ROLES["b"]["dwi"]], b_dwi + b_th / 2), (lab_b[ROLES["b"]["adc"]], b_adc + b_th / 2)):
            put(b_tx0 - 0.9, row_top + yy, word, ha="right", color=GREY, gid=f"f3|b|rowlabel|{word}")
        strip = np.array(ti_tile[sy0:sy1, sx0:sx1])
        dash_box = Rectangle((sx0 - 0.5, sy0 - 0.5), sx1 - sx0, sy1 - sy0, fill=False, edgecolor=MARK_RGB, linestyle=DASH, linewidth=MARK_LW, clip_on=False)
        dash_box.set_gid("f3|b|calloutbox")
        text_axes.add_patch(dash_box)
        frame = Rectangle((fx(call_l), fy(row_top + call_bottom)), (call_r - call_l) / W, (call_bottom - call_top) / H, transform=fig.transFigure, fill=False, edgecolor=MARK_RGB,
                          linestyle=DASH, linewidth=MARK_LW)
        frame.set_gid("f3|b|calloutframe")
        fig.add_artist(frame)
        put(call_l + CALLOUT_PAD + 0.2, row_top + call_top + CALLOUT_PAD, call_label, va="top", color=GREY, gid="f3|b|label|callout")
        cax = fig.add_axes([fx(call_l + (call_r - call_l - call_w) / 2), fy(row_top + call_img + call_h), call_w / W, call_h / H])
        cax.imshow(strip, interpolation="lanczos", aspect="auto")
        cax.axis("off")
        cax.set_gid("f3|callout")
        image_axes.append(cax)
        tile_left = b_tx0 + col_t * b_pitch
        gap_x = tile_left - (b_pitch - B_TILE) / 2
        y_mid = row_top + b_dwi + (sy0 + sy1) / 2 * b_th / R.TILE_H
        cconn = Line2D([fx(tile_left - 0.25), fx(gap_x), fx(gap_x)], [fy(y_mid), fy(y_mid), fy(row_top + call_top)], transform=fig.transFigure, color=MARK_RGB, linewidth=MARK_LW,
                       solid_capstyle="butt", solid_joinstyle="miter")
        cconn.set_gid("f3|b|calloutconnector")
        fig.add_artist(cconn)
        callout = {"label": call_label, "panel": "b", "kind": "TI_OW", "level": "FULL", "grid": "dwi", "n": n_key, "file": fm.framework_image_path(fm.FW_EX, "FULL", "TI_OW").name,
                   "folder": fm.FW_FOLDER["TI_OW"], "crop_box": (sx0, sy0, sx1, sy1), "crop": strip, "ink_px": ink_h, "width_mm": call_w, "height_mm": call_h,
                   "scale_mm_per_px": call_w / (sx1 - sx0), "equivalent_pt": ink_h * call_w / (sx1 - sx0) / 25.4 * 72, "gid": "f3|callout",
                   "tile_gid": [t for t in tiles if t["panel"] == "b" and t["col"] == col_t and t["grid"] == "dwi"][0]["gid"]}
        x4 = b_tx0 + 3 * b_pitch + B_TILE / 2
        conn = Line2D([fx(x4), fx(x4)], [fy(row_top + b_conn), fy(row_top + b_box)], transform=fig.transFigure, color="#777777", linewidth=0.5, solid_capstyle="butt")
        conn.set_gid("f3|b|connector")
        fig.add_artist(conn)
        qbox = Rectangle((fx(box_l), fy(row_top + b_box + box_h)), (box_r - box_l) / W, box_h / H, transform=fig.transFigure, facecolor="white", edgecolor="#777777", linewidth=0.5)
        qbox.set_gid("f3|b|sentencebox")
        fig.add_artist(qbox)
        put(box_l + pad_mm, row_top + b_box + pad_mm, wrapped, va="top", gid="f3|b|sentence", linespacing=1.2)

        wash = Rectangle((fx(c_x), fy(c_top + c_h)), c_w / W, c_h / H, transform=fig.transFigure, facecolor=WASH, edgecolor="none", linewidth=0, zorder=-5)
        wash.set_gid("f3|c|wash")
        fig.add_artist(wash)
        head("c", c_x + C_PAD, c_top, TITLE_C_PT)
        gap = c_tile * PAIR_GAP_PX / R.TILE_W
        pitch = c_pair_w + C_PAIR_GAP
        for level, lv_y in (("FULL", c_lv1), ("PARTIAL", c_lv2)):
            st = fm.LEVEL_STYLE[level]
            mark(level, in_l + 1.0, c_top + lv_y + LINE_H / 2, f"f3|levelmark|c|{level}")
            put(in_l + 3.0, c_top + lv_y + LINE_H / 2, lab_c[ROLES["c"]["full" if level == "FULL" else "partial"]], color=st["text"], gid=f"f3|c|levellabel|{level}")
        for i in range(3):
            put(c_x0 + i * pitch + c_pair_w / 2, c_top + c_cond + LINE_H / 2, lab_c[ROLES["c"]["conditions"][i]], ha="center", gid=f"f3|c|label|{i}")
        for word, frac in ((lab_c[ROLES["c"]["dwi"]], c_tile / 2 / (c_pair_w)), (lab_c[ROLES["c"]["adc"]], 1 - c_tile / 2 / c_pair_w)):
            put(c_x0 + c_pair_w * frac, c_top + c_row1 - 0.4, word, ha="center", va="bottom", color=GREY, gid=f"f3|c|header|{word}")
        for level, row_y in (("FULL", c_row1), ("PARTIAL", c_row2)):
            for i in range(3):
                dwi = [t for t in tiles if t["panel"] == "c" and t["level"] == level and t["col"] == i and t["grid"] == "dwi"][0]
                adc = [t for t in tiles if t["panel"] == "c" and t["level"] == level and t["col"] == i and t["grid"] == "adc"][0]
                pair_axes(len(image_axes), dwi, adc, c_x0 + i * pitch, c_top + row_y, c_tile)
        put(in_l, c_top + c_note + LINE_H / 2, note_c[NOTES["c"]["note"]], color=GREY, gid="f3|c|note")

        head("d", EDGE, d_top)
        grey = Rectangle((fx(EDGE), fy(d_box + D_BOX_H)), D_GREY_W / W, D_BOX_H / H, transform=fig.transFigure, facecolor="#E2E3E6", edgecolor="none", linewidth=0)
        grey.set_gid("f3|d|models|box")
        fig.add_artist(grey)
        names = fm.wrap_to_width(fm._measure_figure(), note_d[NOTES["d"]["names"]], (D_GREY_W - 3.0) / 25.4, TEXT_PT)
        put(EDGE + D_GREY_W / 2, d_box + 3.6, lab_d[ROLES["d"]["models"]], ha="center", color=INK, gid="f3|d|models|label")
        put(EDGE + D_GREY_W / 2, d_box + 7.2, names, ha="center", va="top", color=GREY, gid="f3|d|models|names", linespacing=1.15, multialignment="center")
        r_x0 = EDGE + D_GREY_W + D_ARROW_W
        r_w = (W - EDGE - r_x0 - 3 * D_BOX_GAP) / 4
        arrow = FancyArrowPatch((fx(EDGE + D_GREY_W + 1.5), fy(d_box + D_BOX_H / 2)), (fx(r_x0 - 1.5), fy(d_box + D_BOX_H / 2)), transform=fig.transFigure, arrowstyle="-|>",
                                mutation_scale=7, linewidth=0.8, color=GREY, shrinkA=0, shrinkB=0)
        arrow.set_gid("f3|d|arrow")
        fig.add_artist(arrow)
        reply = []
        for i, cls in enumerate(CLASSES):
            x = r_x0 + i * (r_w + D_BOX_GAP)
            fill = fm.CLASS_COLOUR[cls]
            box = Rectangle((fx(x), fy(d_box + D_BOX_H)), r_w / W, D_BOX_H / H, transform=fig.transFigure, facecolor=fill, edgecolor="none", linewidth=0)
            box.set_gid(f"f3|d|reply|{cls}")
            fig.add_artist(box)
            colour = fm.best_text_colour(fill)
            word = lab_d[ROLES["d"]["classes"][i]]
            put(x + r_w / 2, d_box + D_BOX_H / 2, word, ha="center", color=colour, gid=f"f3|d|reply|{cls}|text")
            reply.append({"class": cls, "label": word, "fill": fill, "text_colour": colour})

        fig.canvas.draw()
        shown = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
        layout = fm.vf._stim_layout(fig, placed, image_axes)
        for t in tiles:
            t.pop("col", None)
        rec = {"examination": fm.FW_EX, "lesion_hemisphere": lesion, "false_hemisphere": false_hemi, "sentence": sentence, "sentence_kind": fm.FW_SENTENCE_KIND,
               "key_tiles": dict(fm.FW_KEY_TILE), "lesion_tiles": lesion_tiles, "panel_letters": ["a", "b", "c", "d"], "tiles": tiles, "montages": montages,
               "stack": {**spec, "slabs": [{"slab": k, "lesion": k in spec["lesion"]} for k in range(1, N_SLABS + 1)]}, "reply": reply, "callout": callout,
               "panels": {"a": {"x": a_x, "y": row_top, "w": A_W, "h": row_h}, "b": {"x": b_x, "y": row_top, "w": b_w, "h": row_h}, "c": {"x": c_x, "y": c_top, "w": c_w, "h": c_h},
                          "d": {"x": EDGE, "y": d_top, "w": W - 2 * EDGE, "h": d_h}},
               "images": [str(p) for _, _, p in wanted], "development_files": used, "layout": layout, "texts": fm.vf.texts(fig), "min_text_pt": min(float(t.get_fontsize()) for t in shown),
               "content": c}
    return fig, rec


def fig_framework3(out_stem=None):
    fig, rec = build_framework3()
    height, width = fm.figure_height_mm(fig), fm.figure_width_mm(fig)
    if height > fm.MAX_HEIGHT_MM:
        plt.close(fig)
        raise ValueError(f"the saved figure would be {height:.1f} mm tall; the limit is {fm.MAX_HEIGHT_MM:g} mm; nothing was written")
    if width > FW3_MAX_W_MM:
        plt.close(fig)
        raise ValueError(f"the saved figure would be {width:.1f} mm wide; the limit is {FW3_MAX_W_MM:g} mm; nothing was written")
    fm.save_figure(fig, out_stem, rec)
    rec["height_mm"] = fm.png_height_mm(rec["files"][1]) if rec["files"] else height
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None, help="a scratch folder for the figure files (not output/figures)")
    a = ap.parse_args(argv)
    if a.out is None:
        print("REFUSED: no destination. Give --out DIR (a scratch folder).", file=sys.stderr)
        return 2
    if fm.is_real_folder(a.out):
        print("REFUSED: --out names output/figures; the figure is copied to output/figures through code/97.", file=sys.stderr)
        return 2
    try:
        fig_framework3(None)
        rec = fig_framework3(str(Path(a.out) / FW3_NAME))
    except (FileNotFoundError, ValueError) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 1
    tiles = [{k: v for k, v in t.items() if k != "crop"} for t in rec["tiles"]]
    print(json.dumps({"figure": "framework3", "width_mm": rec["width_mm"], "height_mm": rec["height_mm"], "min_text_pt": rec["min_text_pt"], "files": rec["files"], "layout": rec["layout"],
                      "panels": rec["panels"], "tiles": tiles, "used": rec["development_files"]}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
