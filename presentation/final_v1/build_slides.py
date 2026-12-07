"""
build_slides.py - [P3, 2026-12-06] the final presentation, built from the repo's own results.

    ../../.venv-deck/bin/python build_slides.py        (needs python-pptx, pillow, matplotlib)

Design: the approved project-outline deck (Google Slides, Dec 5): Arial, light grey page, white
cards, orange (#E8702A) for failures and headline numbers, teal (#2A9D8F) for what works. Here at
16:9, 13.333 x 7.5 in. Every number on a slide is read from progress/phase2/*.json (Amarel runs,
12 layouts each) or from the Phase 1 milestone records; a result file that does not exist yet
shows as "pending" so the deck can be rebuilt the moment it lands.

Workflow and checks: the deck-workflow bundle (AGENTS.md / decks/SKILL.md). After building:
export the PDF in the same run (soffice), then verify_deck.py + check_deck_layout.py.
"""
import hashlib
import json
import os
import subprocess
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
P2 = os.path.join(REPO, "progress", "phase2")
MEDIA = os.path.join(REPO, "docs", "media")
FRAMES = os.path.join(HERE, "frames")
CACHE = os.path.join(HERE, "build_cache")
OUT = os.path.join(HERE, "Quadruped_RL_Final.pptx")
os.makedirs(CACHE, exist_ok=True)

# ---- design system (sampled from the outline deck) ------------------------------------------
FONT = "Arial"
PAGE = RGBColor(0xF3, 0xF5, 0xF5)
CARD = RGBColor(0xFF, 0xFF, 0xFF)
INK = RGBColor(0x1C, 0x25, 0x29)
BODY = RGBColor(0x3D, 0x4A, 0x50)
MUTED = RGBColor(0x8A, 0x97, 0x9C)
ORANGE = RGBColor(0xE8, 0x70, 0x2A)
TEAL = RGBColor(0x2A, 0x9D, 0x8F)
PEACH = RGBColor(0xF4, 0xC9, 0xAD)
MINT = RGBColor(0xBF, 0xE3, 0xDE)
LINE = RGBColor(0xDD, 0xE2, 0xE3)
HEX = {"ink": "#1C2529", "body": "#3D4A50", "muted": "#8A979C", "orange": "#E8702A",
       "teal": "#2A9D8F", "line": "#DDE2E3", "peach": "#F4C9AD", "mint": "#BFE3DE"}

W, H = 13.333, 7.5
M = 0.6                    # side margin
TOP = 1.55                 # content top under the title

plt.rcParams.update({"font.family": FONT, "font.size": 13, "axes.edgecolor": HEX["line"],
                     "axes.labelcolor": HEX["body"], "xtick.color": HEX["body"],
                     "ytick.color": HEX["body"], "axes.spines.top": False,
                     "axes.spines.right": False})


# ---- results ----------------------------------------------------------------------------------
def J(name):
    f = os.path.join(P2, name + ".json")
    return json.load(open(f))["summary"] if os.path.exists(f) else None


def JM(*names):
    """merge several result files of one policy (later files add injuries)."""
    out = {}
    for nm in names:
        out.update(J(nm) or {})
    return out or None


BASE = J("injury_baseline_c16s1_281M")          # Phase 1 baseline: healthy-trained C16 on the course
C16R = JM("c16_ring_eval", "c16_ring_more_eval")                       # C16 on the ring
RING = [JM("p2ring_0_eval", "p2ring_0_more_eval"), J("p2ring_1_eval")]  # Phase 2: limp-FR specialist (ring)
FT1, FT2, FT3 = J("p2ft_0_eval"), J("p2ft2_0_eval"), J("p2ft3_0_eval")
CLIMP = [J("p2climp_0_eval"), J("p2climp_1_eval"), J("p2ft2_1_eval")]
RMA_T = [J("p2ringrma_0_true"), J("p2ringrma_1_true")]
RMA_B = [J("p2ringrma_0_blind"), J("p2ringrma_1_blind")]
RMA_E = [J("p2ringrma_0_est"), J("p2ringrma_1_est")]
RMA_ON = [J("p2ringrma_0_onset"), J("p2ringrma_1_onset")]
SLOWL = [J("slowlimp_0_eval"), J("slowlimp_1_eval")]       # [NEW] S1: slow stride (0.7 s), limp FR, ring
SLOWH = [J("slow_0_eval"), J("slow_1_eval")]               # [NEW] S1: slow stride, healthy, course (60M steps)
SLOW2 = [J("slow2_0_eval"), J("slow2_1_eval")]             # [NEW] S2: same, 120M more steps
SLOWB = [J("slowboth_0_eval"), J("slowboth_1_eval")]       # [NEW] S3: slow stride, limp FR + healthy, ring
MID = [J("mid_0_eval"), J("mid_1_eval")]                    # [NEW] M1: halfway stride (0.6 s), healthy, course


def g(s, key, field="goals"):
    return None if s is None or key not in s else s[key][field]


def frac(s, key):
    return "pending" if s is None or key not in s else f"{s[key]['goals']}/{s[key]['episodes']}"


def best(lst, key, field="mean_distance"):
    vals = [s[key][field] for s in lst if s and key in s]
    return max(vals) if vals else None


# ---- helpers ----------------------------------------------------------------------------------
def kill_shadow(shape):
    eff = shape._element.find(".//{http://schemas.openxmlformats.org/drawingml/2006/main}effectRef")
    if eff is not None:
        eff.set("idx", "0")


def rect(slide, x, y, w, h, fill=CARD, rounded=True, line=None, radius=0.06):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
                                 Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        shp.adjustments[0] = radius * min(1.0, 1.6 / max(min(w, h), 0.1))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(0.75)
    kill_shadow(shp)
    return shp


def txt(slide, x, y, w, h, paras, size=16, color=BODY, bold=False, align=PP_ALIGN.LEFT,
        anchor=MSO_ANCHOR.TOP, italic=False, spacing=1.1, after=4):
    """paras: a string, or a list of paragraphs; a paragraph is a string or a list of runs
    (text, {"bold":..,"color":..,"size":..,"italic":..})."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.02)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = anchor
    if isinstance(paras, str):
        paras = [paras]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        p.space_after = Pt(after)
        runs = [(para, {})] if isinstance(para, str) else para
        for text, o in runs:
            r = p.add_run()
            r.text = text
            f = r.font
            f.name = FONT
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", italic)
            f.color.rgb = o.get("color", color)
    return tb


def bullets(slide, x, y, w, h, items, size=16, color=BODY, marker=None, gap=8):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.02)
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        p.line_spacing = 1.1
        runs = [(item, {})] if isinstance(item, str) else item
        r1 = p.add_run()
        r1.text = "■  "
        r1.font.size = Pt(size * 0.6)
        r1.font.name = FONT
        r1.font.color.rgb = marker or ORANGE
        for text, o in runs:
            r = p.add_run()
            r.text = text
            r.font.name = FONT
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", False)
            r.font.color.rgb = o.get("color", color)
    return tb


def pic(slide, path, x, y, w, h, trim_top=0):
    """pre-crop to the box aspect (centre crop), then place at exact size: never stretched.
    trim_top: pixels cut from the top first (the recorder's caption band on video stills)."""
    tgt = w / h
    key = hashlib.md5(f"{path}|{tgt:.4f}|{trim_top}".encode()).hexdigest()[:12]
    out = os.path.join(CACHE, key + ".png")
    if not os.path.exists(out):
        im = Image.open(path).convert("RGB")
        if trim_top:
            im = im.crop((0, trim_top, im.width, im.height))
        iw, ih = im.size
        if iw / ih > tgt:
            nw = int(ih * tgt)
            im = im.crop(((iw - nw) // 2, 0, (iw - nw) // 2 + nw, ih))
        else:
            nh = int(iw / tgt)
            im = im.crop((0, (ih - nh) // 2, iw, (ih - nh) // 2 + nh))
        im.save(out)
    return slide.shapes.add_picture(out, Inches(x), Inches(y), Inches(w), Inches(h))


# [REPLACED] embedded mp4 (user: "make the videos repeating gifs in the pptx")
# def movie(slide, video, poster, x, y, w, h):
#     """embedded mp4 (plays in PowerPoint/Keynote); the poster frame is pre-cropped to the box."""
#     tgt = w / h
#     key = hashlib.md5(f"{poster}|{tgt:.4f}|poster".encode()).hexdigest()[:12]
#     out = os.path.join(CACHE, key + ".png")
#     if not os.path.exists(out):
#         im = Image.open(poster).convert("RGB")
#         iw, ih = im.size
#         if abs(iw / ih - tgt) > 0.01:
#             nh = int(iw / tgt)
#             im = im.crop((0, max(0, (ih - nh) // 2), iw, max(0, (ih - nh) // 2) + nh)) if nh <= ih else im
#         im.save(out)
#     return slide.shapes.add_movie(video, Inches(x), Inches(y), Inches(w), Inches(h),
#                                   poster_frame_image=out, mime_type="video/mp4")
GIF_W, GIF_FPS = 320, 8           # [NEW] GIF size and frame rate (keeps the deck small enough to email)


def movie(slide, video, poster, x, y, w, h):
    """[NEW] the video as an animated GIF that loops forever (plays in PowerPoint, Keynote, Google Slides
    with no click). Cropped to the box, 320 px wide, 8 fps. Clips under 3 s (the falls) hold their last
    frame 1.5 s before repeating. `poster` is unused: the PDF shows the GIF's first frame."""
    import subprocess
    import imageio_ffmpeg
    tgt = w / h
    key = hashlib.md5(f"{video}|{os.path.getmtime(video)}|{tgt:.4f}|{GIF_W}|{GIF_FPS}|gif".encode()).hexdigest()[:12]
    out = os.path.join(CACHE, key + ".gif")
    if not os.path.exists(out):
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        dur = imageio_ffmpeg.count_frames_and_secs(video)[1]
        # [REPLACED] hold = ",tpad=stop_mode=clone:stop_duration=1.5" if dur < 3 else ""
        #   (user: no pauses; fall clips are now filmed for 6 s instead, record_injury.py --keep-going)
        hold = ""
        gh = int(round(GIF_W / tgt / 2)) * 2      # crop to the box's shape, wider or narrower than 4:3
        vf = (f"fps={GIF_FPS},scale={GIF_W}:{gh}:force_original_aspect_ratio=increase:flags=lanczos,"
              f"crop={GIF_W}:{gh}"
              f"{hold},split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];"
              f"[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")
        subprocess.run([ff, "-v", "error", "-y", "-i", video, "-filter_complex", vf, "-loop", "0", out], check=True)
    return slide.shapes.add_picture(out, Inches(x), Inches(y), Inches(w), Inches(h))


def tag(slide, x, y, text, color=ORANGE, fill=None):
    """small uppercase label; with fill it is a pill."""
    if fill is not None:
        w = 0.16 + 0.095 * len(text)
        rect(slide, x, y, w, 0.3, fill=fill, radius=0.5)
        txt(slide, x, y + 0.02, w, 0.26, text.upper(), size=10.5, color=INK, bold=True, align=PP_ALIGN.CENTER)
    else:
        txt(slide, x, y, 3.2, 0.28, text.upper(), size=11, color=color, bold=True)


def stat(slide, x, y, w, h, big, label, color=ORANGE, big_size=40):
    rect(slide, x, y, w, h)
    txt(slide, x + 0.25, y + 0.18, w - 0.5, 0.8, big, size=big_size, color=color, bold=True)
    txt(slide, x + 0.25, y + 0.2 + big_size / 52, w - 0.5, h - 0.4 - big_size / 52, label, size=13.5, color=BODY)


# [NEW, 2026-12-07] user: "make sure the presentation is in order of how we conducted our work".
# Slides are built in the old order (numbers below) and re-ordered before saving; page numbers follow ORDER.
ORDER = [1, 3, 4, 5, 6, 2, 7, 8, 9, 10, 17, 11, 12, 13, 14, 15, 16, 18]
POS = {old: new for new, old in enumerate(ORDER, start=1)}


def base(prs, title, notes, n, dark=False):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = INK if dark else PAGE
    if title:
        txt(s, M, 0.42, W - 2 * M, 0.95, title, size=30, color=INK, bold=True, anchor=MSO_ANCHOR.TOP)
    if n and not dark:
        txt(s, W - 1.0, H - 0.42, 0.5, 0.25, str(POS.get(n, n)), size=11, color=MUTED, align=PP_ALIGN.RIGHT)
    s.notes_slide.notes_text_frame.text = notes
    return s


def cell_grid(slide, x, y, col_w, row_h, rows, header_fill=None, fills=None, sizes=None, bold_first=True):
    """a table drawn as rectangles with a hairline border (editable, palette-true)."""
    for r, row in enumerate(rows):
        cx = x
        for c, val in enumerate(row):
            fill = CARD
            if fills and fills.get((r, c)) is not None:
                fill = fills[(r, c)]
            rect(slide, cx, y + r * row_h, col_w[c], row_h, fill=fill, rounded=False, line=LINE)
            is_head = r == 0
            txt(slide, cx + 0.12, y + r * row_h, col_w[c] - 0.24, row_h, val,
                size=(sizes or {}).get(r, 14), color=INK if (is_head or (c == 0 and bold_first)) else BODY,
                bold=is_head or (c == 0 and bold_first), anchor=MSO_ANCHOR.MIDDLE,
                align=PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER)
            cx += col_w[c]


def blend(a, b, t):
    return RGBColor(*[int(a[i] + (b[i] - a[i]) * t) for i in range(3)])


def chart_path(name):
    return os.path.join(CACHE, name + ".png")


# ---- charts (drawn from the result files on every build) --------------------------------------
def chart_ring():
    labels = ["Healthy policy,\nfour good legs", "Healthy policy,\nfront-right leg limp",
              "Adapted policy (seed 0),\nfront-right leg limp", "Adapted policy (seed 1),\nfront-right leg limp"]
    vals = [g(C16R, "healthy@0.0", "mean_distance"), g(C16R, "FR:0.0@0.0", "mean_distance"),
            g(RING[0], "FR:0.0@0.0", "mean_distance"), g(RING[1], "FR:0.0@0.0", "mean_distance")]
    falls = [g(C16R, "healthy@0.0", "falls"), g(C16R, "FR:0.0@0.0", "falls"),
             g(RING[0], "FR:0.0@0.0", "falls"), g(RING[1], "FR:0.0@0.0", "falls")]
    cols = [HEX["muted"], HEX["orange"], HEX["teal"], HEX["teal"]]
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    y = range(len(vals))[::-1]
    ax.barh(list(y), vals, color=cols, height=0.62)
    for yi, v, f in zip(y, vals, falls):
        ax.text(v + 1.2, yi, f"{v:.1f} m   ({f} of 12 fell)", va="center", fontsize=13, color=HEX["ink"])
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=12.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("metres walked in 60 s on the ring (mean of 12 runs)", fontsize=12.5)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(chart_path("ring"), dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def chart_weak():
    rows = [("No adaptation\n(healthy policy)", BASE, HEX["orange"]), ("Fine-tune v1", FT1, HEX["muted"]),
            ("Fine-tune v2\n(injury-aware reward)", FT2, HEX["teal"])]
    if FT3:
        rows.append(("Fine-tune v3\n(+50M steps)", FT3, HEX["teal"]))
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    xs = range(len(rows))
    wd = 0.36
    for k, (diff, alpha) in enumerate([("0.5", 0.55), ("1.0", 1.0)]):
        vals = [g(s, f"FR:0.3@{diff}") or 0 for _, s, _ in rows]
        bars = ax.bar([x + (k - 0.5) * wd for x in xs], vals, wd, color=[c for *_, c in rows], alpha=alpha,
                      label=f"difficulty {diff}")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v}/12", ha="center", fontsize=12.5, color=HEX["ink"])
    ax.set_xticks(list(xs))
    ax.set_xticklabels([r[0] for r in rows], fontsize=12)
    ax.set_ylim(0, 12)
    ax.set_ylabel("course crossings out of 12", fontsize=12.5)
    ax.legend(frameon=False, fontsize=12, loc="upper left")
    ax.tick_params(axis="x", length=0)
    fig.tight_layout()
    fig.savefig(chart_path("weak"), dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---- slides -----------------------------------------------------------------------------------
def build():
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    chart_ring()
    chart_weak()
    n = 0

    def nxt():
        nonlocal n
        n += 1
        return n

    # 1  title -----------------------------------------------------------------------------------
    s = base(prs, None, "Open on the problem: a robot dog that walks well until one motor fails. "
             "We trained a Unitree Go1 in simulation to walk and cross an obstacle course, broke one of "
             "its legs, measured how badly it fails, and trained it to keep walking on three legs.",
             nxt(), dark=True)
    # [REPLACED] video frame clean_ring_limp_adapted_50.png (caption burned in) -- [NEW] high-res render, no caption
    pic(s, os.path.join(FRAMES, "title_hero.png"), 7.35, 0, W - 7.35, H)
    txt(s, 0.75, 1.55, 6.3, 0.35, "FINAL PRESENTATION", size=12.5, color=ORANGE, bold=True)
    txt(s, 0.75, 2.0, 6.3, 2.6, "Teaching a robot dog to walk, and to keep walking when a leg fails",
        size=38, color=CARD, bold=True, spacing=1.05)
    txt(s, 0.75, 4.75, 6.2, 1.0, ["Fault-tolerant quadruped locomotion with deep RL",
                                  "Bhavisha and Shalika  ·  December 7, 2026"], size=17, color=PEACH)
    txt(s, 0.75, H - 0.75, 6.2, 0.35, "Photo: the adapted policy walking with its front-right leg limp",
        size=11, color=MUTED, italic=True)

    # 2  the problem ---------------------------------------------------------------------------
    s = base(prs, "A healthy-trained policy collapses when one leg fails",
             "Measured, not assumed: our best healthy policy (C16) crosses the full-difficulty course 9 of "
             "12 times. Make any one leg limp or 30% strong and it crosses 0 of 12; with the front-right leg "
             "limp it falls about a metre from the start. On the flat ring it walks 68.6 m a minute healthy "
             "and 0.2 m with the leg limp. That gap is the project.", nxt())
    stat(s, M, TOP, 3.6, 2.45, f"{g(BASE, 'healthy@1.0')}/12 → 0/12",
         "full-course crossings when any one leg is limp or at 30% strength", big_size=36)
    stat(s, M, TOP + 2.7, 3.6, 2.45, f"{g(C16R, 'FR:0.0@0.0', 'mean_distance'):.1f} m",
         f"walked in a minute on flat ground with the front-right leg limp (healthy: "
         f"{g(C16R, 'healthy@0.0', 'mean_distance'):.1f} m)", big_size=40)
    rect(s, 4.45, TOP, 4.55, 5.15)
    # [REPLACED] still picture ring_limp_FR_noadapt_90.png -- [NEW] the video (user: "include videos")
    movie(s, os.path.join(MEDIA, "phase2", "clean_ring_limp_noadapt.mp4"),
          os.path.join(FRAMES, "clean_ring_limp_noadapt_10.png"), 4.6, TOP + 0.15, 4.25, 3.19)
    txt(s, 4.65, TOP + 3.5, 4.25, 1.1, "Healthy-trained policy, front-right leg limp: on the ground "
        "0.4 s after the start (video)", size=13, color=MUTED, italic=True)
    bullets(s, 9.3, TOP + 0.1, 3.45, 5.0, [
        "Real robots get damaged: worn motors, broken joints, weak legs",
        "An RL policy assumes the body it trained on",
        [("Goal: measure the damage, then train a policy that keeps walking", {"bold": True, "color": INK})]],
        size=16)

    # 3  three phases ----------------------------------------------------------------------------
    s = base(prs, "Three phases: healthy, injured, compared",
             "Phase 1 built the healthy walker and measured how it breaks. Phase 2 trained adapted "
             "policies for the two injuries we chose for this presentation: the front-right leg at 30% "
             "strength, and the front-right leg limp. Phase 3 compares no adaptation against each adapted "
             "policy on the same tests.", nxt())
    phases = [("1", "DONE", TEAL, "Phase 1: Healthy baseline",
               "Natural trot in a walled ring, then a 24 m obstacle course: 9 of 12 crossings at full "
               "difficulty. Injured-leg test on every leg."),
              ("2", "DONE", TEAL, "Phase 2: Adaptation",
               "Two injuries, front-right leg weak (30%) and limp (0%). Fine-tuning, an injury-aware "
               "reward, a policy told which leg is hurt, and an estimator that works it out."),
              ("3", "RESULTS", ORANGE, "Phase 3: Evaluation",
               "No adaptation vs adapted on the same 12 layouts: distance, falls, crossings; plus a leg "
               "that fails mid-walk.")]
    cw = (W - 2 * M - 0.5) / 3
    for i, (num, st, col, head, body) in enumerate(phases):
        x = M + i * (cw + 0.25)
        rect(s, x, TOP, cw, 4.6)
        o = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 0.35), Inches(TOP + 0.4), Inches(0.5), Inches(0.5))
        o.fill.solid(); o.fill.fore_color.rgb = col; o.line.fill.background(); kill_shadow(o)
        txt(s, x + 0.35, TOP + 0.4, 0.5, 0.5, num, size=17, color=CARD, bold=True, align=PP_ALIGN.CENTER,
            anchor=MSO_ANCHOR.MIDDLE)
        txt(s, x + 1.0, TOP + 0.5, 2.5, 0.35, st, size=12, color=col, bold=True)
        txt(s, x + 0.35, TOP + 1.2, cw - 0.7, 0.9, head, size=20, color=INK, bold=True)
        txt(s, x + 0.35, TOP + 2.1, cw - 0.7, 2.3, body, size=15, color=BODY)

    # 4  simulation setup -----------------------------------------------------------------------
    s = base(prs, "Simulation setup: a real robot dog in MuJoCo",
             "Unitree Go1 model from MuJoCo Menagerie. The policy outputs small offsets from the standing "
             "pose 50 times a second. An injury scales one leg's motor strength: its stiffness, its "
             "maximum force and its damping, so 0 means the leg hangs limp.", nxt())
    for i, (big, lab) in enumerate([("12", "joint motors (hip, thigh, calf × 4 legs)"),
                                    ("50 Hz", "control rate, 0.02 s per step"),
                                    ("0 – 1", "motor strength per leg: 1 healthy, 0.3 weak, 0 limp")]):
        stat(s, M + i * 4.1, TOP, 3.85, 1.85, big, lab, color=TEAL, big_size=40)
    rect(s, M, TOP + 2.1, 7.3, 3.05)
    txt(s, M + 0.3, TOP + 2.3, 6.8, 2.8, [
        [("Robot: ", {"bold": True, "color": INK}), ("Unitree Go1 from MuJoCo Menagerie", {})],
        [("Actions: ", {"bold": True, "color": INK}), ("offsets from the standing pose; all zeros = stand still", {})],
        [("Observations: ", {"bold": True, "color": INK}), ("height, tilt, joint angles and speeds, velocity, "
                                                           "gait clock, terrain and foot scans", {})],
        [("Injury: ", {"bold": True, "color": INK}), ("one leg's stiffness, force limit and damping scaled "
                                                     "by its strength", {})],
        [("Training: ", {"bold": True, "color": INK}), ("PPO, 30 parallel simulations per 32-core node on "
                                                       "Rutgers Amarel; ~60× faster than SAC", {})]],
        size=15, after=9)
    rect(s, 8.15, TOP + 2.1, W - M - 8.15, 3.05)
    pic(s, os.path.join(MEDIA, "world", "overview.png"), 8.3, TOP + 2.25, W - M - 8.45, 2.35)
    txt(s, 8.3, TOP + 4.65, W - M - 8.45, 0.4, "The ring (left) and the 24 m obstacle course",
        size=12, color=MUTED, italic=True)

    # 5  phase 1 story ------------------------------------------------------------------------------
    s = base(prs, "Phase 1: from a reward hack to the full obstacle course",
             "The healthy walker took about 50 experiments. The first reward was hacked: the dog sprinted "
             "and bounded. A gait reward made it trot; practising facing walls fixed walls; an exploration "
             "reset, a friction bug fix and a per-obstacle curriculum got it over the course.", nxt())
    steps = [("FAILED", ORANGE, "E6", "Reward hack", "Sprinted at 3 m/s, bounding, shins on the floor"),
             ("WORKS", TEAL, "E10–E12", "Natural trot", "0% falls, 0.59 m/s, walls 6 of 6"),
             ("BUG FIX", ORANGE, "R21–R26", "Stuck at the ramp", "Exploration reset; the ramp was "
                                                                    "nearly frictionless"),
             ("MILESTONE", TEAL, "R23", "First crossing", "Start to goal, 3 of 3 runs, tiny obstacles"),
             ("MILESTONE", TEAL, "R52", "Full difficulty", "C16: 9 of 12 crossings")]
    cw = (W - 2 * M - 4 * 0.2) / 5
    for i, (st, col, code, head, body) in enumerate(steps):
        x = M + i * (cw + 0.2)
        rect(s, x, TOP, cw, 2.45)                # [REPLACED] height 2.7 (room for the video row)
        txt(s, x + 0.25, TOP + 0.25, cw - 0.4, 0.3, st, size=11, color=col, bold=True)
        txt(s, x + 0.25, TOP + 0.55, cw - 0.4, 0.55, code, size=24, color=col, bold=True)
        txt(s, x + 0.25, TOP + 1.15, cw - 0.4, 0.4, head, size=15, color=INK, bold=True)
        txt(s, x + 0.25, TOP + 1.55, cw - 0.4, 0.85, body, size=13, color=BODY)
    # [REPLACED] three still pictures of the course (rubble, ramp and stairs, slalom) --
    # [NEW] three videos of the Phase 1 story (user: "include videos in presentation")
    D1 = os.path.join(MEDIA, "review_65M_20261117_0046", "ring_e12_seed0")
    for i, (v, f, cap) in enumerate([
            (os.path.join(MEDIA, "e6_ring_v1_sprinting", "walk.mp4"), "p1_e6_sprint_50.png",
             "E6 reward hack: sprinting and bounding"),
            (os.path.join(D1, "walk.mp4"), "p1_e12_trot_50.png", "E12: a natural trot"),
            (os.path.join(D1, "wall.mp4"), "p1_e12_wall_50.png", "E12: facing a wall, it turns away")]):
        x = M + i * 4.1
        rect(s, x, TOP + 2.62, 3.85, 2.53)
        movie(s, v, os.path.join(FRAMES, f), x + 0.61, TOP + 2.7, 2.63, 1.97)
        txt(s, x + 0.15, TOP + 4.72, 3.6, 0.35, cap + " (video)", size=12, color=MUTED, italic=True)

    # 6  phase 1 result ---------------------------------------------------------------------------
    s = base(prs, "Healthy result: 9 of 12 crossings of the full-difficulty course",
             "Each cell is 12 random rubble layouts run on Amarel with the deterministic policy. "
             "Difficulty 1.0 means a 15 degree ramp, 9 cm stairs, 11 cm hurdles, full rubble and slalom. "
             "C16 seed 1 at 281M steps is the healthy policy every injured test starts from. The video is "
             "a full-difficulty crossing.", nxt())
    rect(s, M, TOP, 6.2, 5.15)
    # [REPLACED] crossing_full_layout2.mp4 -- [NEW] cleanest of the 7 full-difficulty crossings
    #   (tools/pick_clean_demo.py: layout 0, fewest shin contacts)
    movie(s, os.path.join(MEDIA, "phase2", "clean_course_healthy.mp4"),
          os.path.join(FRAMES, "clean_course_healthy_50.png"), M + 0.15, TOP + 0.15, 5.9, 4.42)
    txt(s, M + 0.2, TOP + 4.65, 5.8, 0.4, "C16 crossing the full-difficulty course (video)", size=12,
        color=MUTED, italic=True)
    cell_grid(s, 7.1, TOP, [2.3, 1.2, 1.2, 1.2], 0.62,
              [["Policy", "d 0.5", "d 0.75", "d 1.0"], ["C11 (R40)", "9/12", "1/12", "0/12"],
               ["C14 (R47)", "11/12", "9/12", "7/12"], ["C16 (final)", "9/12", "10/12", f"{g(BASE, 'healthy@1.0')}/12"]],
              fills={(3, 3): MINT})
    txt(s, 7.1, TOP + 2.75, 5.6, 2.4, [
        [("Same layouts, same seeds ", {"bold": True, "color": INK}), ("for every policy and every injury "
                                                                      "that follows", {})],
        [("Rubble crossing time ", {"bold": True, "color": INK}), ("30.7 → 16.0 s, backing up 32% → 10% "
                                                                  "(C14 → C16)", {})]], size=15, after=10)

    # 7  baseline injury grid -------------------------------------------------------------------------
    s = base(prs, "Phase 1 baseline: a limp or 30% leg ends every crossing",
             "The healthy policy on the full-difficulty course with one leg weakened. Limp or 30%: zero "
             "crossings on every leg, falling within one to eight metres. At 60% it still finishes 2 to 6 "
             "of 12. The front legs hurt most. We chose the front-right leg at 30% and limp as the two "
             "injuries to adapt to.", nxt())
    legs = [("FR", "Front-right"), ("FL", "Front-left"), ("RR", "Rear-right"), ("RL", "Rear-left")]
    rows = [["Leg (difficulty 1.0)", "Limp (0)", "Weak (0.3)", "60% (0.6)"],
            ["Healthy", f"{g(BASE, 'healthy@1.0')}/12 · {g(BASE, 'healthy@1.0', 'mean_distance'):.1f} m", "—", "—"]]
    fills = {(1, 1): MINT}
    for r, (k, name) in enumerate(legs, start=2):
        row = [name]
        for c, st in enumerate(["0.0", "0.3", "0.6"], start=1):
            key = f"{k}:{st}@1.0"
            gl, d = g(BASE, key), g(BASE, key, "mean_distance")
            row.append(f"{gl}/12 · {d:.1f} m")
            fills[(r, c)] = blend(PEACH, MINT, gl / 9) if gl else PEACH
        rows.append(row)
    cell_grid(s, M, TOP, [2.6, 2.05, 2.05, 2.05], 0.72, rows, fills=fills, sizes={0: 14})
    txt(s, M, TOP + 4.45, 8.8, 0.7, "Each cell: course crossings out of 12 · mean distance walked "
        "(24 m course). Peach: no crossings.", size=12.5, color=MUTED, italic=True)
    rect(s, 9.55, TOP, W - M - 9.55, 5.15)
    # [REPLACED] still picture c16_noadapt_FR_0_90.png -- [NEW] the video
    movie(s, os.path.join(MEDIA, "phase2", "c16_noadapt_FR_0.mp4"),
          os.path.join(FRAMES, "c16_noadapt_FR_0_90.png"), 9.7, TOP + 0.15, W - M - 9.85, (W - M - 9.85) * 0.75)
    txt(s, 9.75, TOP + 2.5, W - M - 9.95, 2.3, [
        [("Chosen for Phase 2", {"bold": True, "color": INK})],
        "Front-right leg at 30%: falls after 2 m",
        "Front-right leg limp: falls after 1 m"], size=14.5, after=6)

    # 8  methods from the papers ---------------------------------------------------------------------
    s = base(prs, "Phase 2: four ideas from the papers, three of our own",
             "Fine-tuning is the simplest baseline. RMA, UP-OSI and hardware-conditioned policies give the "
             "teacher-student idea: a policy that reads the leg strengths, and an estimator that infers them "
             "online. Reset-free recovery motivates injuries that start mid-walk. Our additions: the "
             "injury-aware reward, a strength curriculum, and the joint-tracking-error feature for the "
             "estimator, which is the self-modeling papers' prediction-error idea.", nxt())
    cards = [("FROM THE PAPERS", ORANGE, "Fine-tuned specialist", "Continue PPO from the healthy policy on the injured body."),
             ("KUMAR; YU; CHEN", ORANGE, "Policy told the injury", "RMA teacher: the 4 leg strengths are part of the input."),
             ("KUMAR; YU", ORANGE, "Online injury estimator", "RMA student / UP-OSI: infer the strengths from 0.5 s of motion."),
             ("CHATZILYGEROUDIS", ORANGE, "Leg fails mid-walk", "Half the training injuries start 1–10 s into the run."),
             ("NEW", TEAL, "Injury-aware reward", "Stop rewarding the hurt leg for stepping like a healthy one."),
             ("NEW", TEAL, "Strength curriculum", "Start at 70% strength, anneal to the target injury."),
             ("NEW (BONGARD; KWIATKOWSKI)", TEAL, "Tracking-error feature", "Commanded vs measured joint angle: a weak motor "
                                                                   "lags its target.")]
    cw = (W - 2 * M - 3 * 0.22) / 4
    for i, (t, col, head, body) in enumerate(cards):
        r, c = divmod(i, 4)
        x = M + c * (cw + 0.22) + (0 if r == 0 else (cw + 0.22) / 2)
        y = TOP + r * 2.6
        rect(s, x, y, cw, 2.4)
        txt(s, x + 0.25, y + 0.22, cw - 0.4, 0.3, t, size=11, color=col, bold=True)
        txt(s, x + 0.25, y + 0.58, cw - 0.4, 0.7, head, size=17, color=INK, bold=True)
        txt(s, x + 0.25, y + 1.3, cw - 0.4, 1.0, body, size=13.5, color=BODY)

    # 9  injury-aware reward -------------------------------------------------------------------------
    s = base(prs, "Our fix: don't reward a limp leg for stepping",
             "Plain fine-tuning with a limp leg learned to stand still. The gait reward still asked the limp "
             "leg to lift 8 cm on a diagonal trot, which it physically cannot do, so every step cost reward "
             "and standing was the best option. The injury-aware reward drops legs under 50% strength from "
             "the per-foot gait terms and relaxes the posture penalties while injured; the curriculum "
             "starts at 70% strength and anneals down.", nxt())
    rect(s, M, TOP, 5.85, 5.15)
    tag(s, M + 0.35, TOP + 0.3, "Fine-tune v1", fill=PEACH)
    txt(s, M + 0.35, TOP + 0.8, 5.2, 0.6, "Same reward as the healthy dog", size=20, color=INK, bold=True)
    bullets(s, M + 0.35, TOP + 1.5, 5.2, 2.0, [
        "Trot timing, 8 cm foot lift and foot placement asked of all four legs",
        "The limp leg can't comply, so every step is penalised",
        [("Result: the dog learned to stand still", {"bold": True, "color": ORANGE})]], size=15)
    txt(s, M + 0.35, TOP + 3.65, 5.2, 1.4, [[("Froze", {"size": 40, "bold": True, "color": ORANGE})],
                                           "no forward walking with the limp leg"], size=14)
    x2 = M + 6.1
    rect(s, x2, TOP, W - M - x2, 5.15)
    tag(s, x2 + 0.35, TOP + 0.3, "Fine-tune v2", fill=MINT)
    txt(s, x2 + 0.35, TOP + 0.8, 5.2, 0.6, "Injury-aware reward + curriculum", size=20, color=INK, bold=True)
    bullets(s, x2 + 0.35, TOP + 1.5, 5.4, 2.0, [
        "Legs under 50% strength leave the per-foot gait terms",
        "Tilt and height penalties ×0.3 while injured: a three-legged gait leans",
        "Strength anneals 70% → target"], size=15, marker=TEAL)
    txt(s, x2 + 0.35, TOP + 3.65, 5.4, 1.4,
        [[(f"{best(RING, 'FR:0.0@0.0'):.0f} m / min", {"size": 40, "bold": True, "color": TEAL})],
         "with the limp leg on the ring, 0 of 24 runs fell"], size=14)

    # 10 three-legged ring result ------------------------------------------------------------------
    s = base(prs, f"Three legs: 0.2 m → {best(RING, 'FR:0.0@0.0'):.0f} m per minute, no falls",
             "Ring test: 60 seconds on the flat walled ring, 12 starting positions. The healthy policy with "
             "the front-right leg limp falls in under half a second every time. Both adapted seeds walk "
             "about 43 m a minute with zero falls: 63% of the healthy dog's distance on three legs.", nxt())
    rect(s, M, TOP, 7.3, 5.15)
    s.shapes.add_picture(chart_path("ring"), Inches(M + 0.2), Inches(TOP + 0.25), Inches(6.9))
    rect(s, 8.15, TOP, W - M - 8.15, 5.15)
    movie(s, os.path.join(MEDIA, "phase2", "clean_ring_limp_adapted.mp4"),     # [NEW] cleanest of 24 starts
          os.path.join(FRAMES, "clean_ring_limp_adapted_50.png"), 8.3, TOP + 0.15, W - M - 8.45, 3.43)
    txt(s, 8.3, TOP + 3.7, W - M - 8.45, 1.3, [
        [("Video: ", {"bold": True, "color": INK}), ("adapted policy, front-right leg limp, 30 s, no fall", {})],
        [("Seed 0 also keeps a healthy walk: ", {"bold": True, "color": INK}),
         (f"{g(RING[0], 'healthy@0.0', 'mean_distance'):.1f} m, 0 falls", {})]], size=13.5, after=6)

    # 11 weak leg on the course ----------------------------------------------------------------------
    s = base(prs, f"Weak leg on the course: 0 → {max(g(FT2, 'FR:0.3@0.5') or 0, g(FT3, 'FR:0.3@0.5') or 0)} of 12 at half difficulty",
             "Front-right leg at 30% strength on the obstacle course. Without adaptation: zero crossings at "
             "any difficulty. The injury-aware fine-tune crosses at half difficulty and occasionally at full "
             "difficulty. Full difficulty with a weak leg is still mostly out of reach: the stairs and the "
             "ramp need the front-right leg to push.", nxt())
    rect(s, M, TOP, 7.3, 5.15)
    s.shapes.add_picture(chart_path("weak"), Inches(M + 0.2), Inches(TOP + 0.25), Inches(6.9))
    stat(s, 8.15, TOP, W - M - 8.15, 2.45, f"{g(BASE, 'FR:0.3@0.5', 'mean_distance'):.1f} → "
         f"{max(g(FT2, 'FR:0.3@0.5', 'mean_distance') or 0, g(FT3, 'FR:0.3@0.5', 'mean_distance') or 0):.1f} m",
         "mean distance along the 24 m course at half difficulty, front-right leg at 30%", color=TEAL, big_size=36)
    rect(s, 8.15, TOP + 2.7, W - M - 8.15, 2.45)
    txt(s, 8.4, TOP + 2.9, W - M - 8.65, 2.1, [
        [("Where it still fails", {"bold": True, "color": INK})],
        "Stairs and the 15° ramp: the weak leg must push the body up",
        "Fine-tuning for the injury cost healthy-leg performance"], size=14.5, after=7)

    # 12 the estimator -----------------------------------------------------------------------------------
    s = base(prs, "Finding the injured leg from half a second of motion",
             "A real robot is not told which leg is damaged. The estimator reads the last 25 control steps of "
             "what the robot senses itself, plus each joint's tracking error: where the joint is minus where "
             "it was told to go. A weak motor lags its target under load, so the error grows on that leg. "
             "Trained with DAgger: the second round collects data with the estimator in the loop, as RMA's "
             "student does. Accuracy is on held-out episodes.", nxt())
    boxes = [("Last 0.5 s", "joint angles and speeds, tilt, turn rate, actions (25 steps)", BODY),
             ("+ tracking error", "measured − commanded joint angle, every joint", TEAL),
             ("Estimator", "MLP 256→128→4, trained on teacher rollouts + DAgger", INK),
             ("4 leg strengths", "fed to the policy in place of the true values", ORANGE)]
    bw = 2.75
    for i, (head, body, col) in enumerate(boxes):
        x = M + i * (bw + 0.42)
        rect(s, x, TOP, bw, 1.9)
        txt(s, x + 0.22, TOP + 0.22, bw - 0.4, 0.4, head, size=17, color=col, bold=True)
        txt(s, x + 0.22, TOP + 0.72, bw - 0.4, 1.1, body, size=13, color=BODY)
        if i < 3:
            a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + bw + 0.08), Inches(TOP + 0.78),
                                   Inches(0.26), Inches(0.34))
            a.fill.solid(); a.fill.fore_color.rgb = MUTED; a.line.fill.background(); kill_shadow(a)
    stat(s, M, TOP + 2.2, 3.9, 2.95, "~80%", "of injured-leg moments: the estimator names the right leg "
         "(4 choices, chance 25%)", color=TEAL, big_size=44)
    stat(s, M + 4.15, TOP + 2.2, 3.9, 2.95, "~86%", "of healthy moments read as healthy (all four legs "
         "estimated above 80%)", color=TEAL, big_size=44)
    rect(s, M + 8.3, TOP + 2.2, W - 2 * M - 8.3, 2.95)
    # [REPLACED] est_line = ("pending: the ring estimator trains tonight" if not any(RMA_E) else
    #     f"Ring, limp leg, policy driven by the estimate: {best(RMA_E, 'FR:0.0@0.0'):.0f} m/min")
    # [NEW] the ring teacher falls on any limp leg, so a limp-leg number would only show 0 m; report the
    #   weak leg (FR 30 %), where the teacher does walk, and compare the estimate with the true input
    est_line = ("pending: the ring estimator trains tonight" if not any(RMA_E) else
                f"Ring, weak leg (30%): {best(RMA_E, 'FR:0.3@0.0'):.0f} m/min on the estimate vs "
                f"{best(RMA_T, 'FR:0.3@0.0'):.0f} on the true strengths")
    txt(s, M + 8.55, TOP + 2.4, W - 2 * M - 8.8, 2.6, [
        [("Validation: ", {"bold": True, "color": INK}), ("course teachers, held-out episodes, two seeds", {})],
        [("Live test: ", {"bold": True, "color": INK}), (est_line, {})]], size=14, after=9)

    # 13 phase 3 comparison ------------------------------------------------------------------------------
    s = base(prs, "Phase 3: no adaptation vs adapted, same ring test",
             "One table for the comparison. No adaptation is the healthy policy. The specialist is the "
             "limp-front-right fine-tune. The teacher is told the true leg strengths; blind is the same "
             "network told all legs are healthy; the student is driven by the estimator. Each cell: metres "
             "walked in 60 seconds, mean of 12 runs, and falls. Finding: the teacher, blind and student rows "
             "are nearly identical, so the one-for-all policy is not using the injury input; only the "
             "specialist walks on a limp leg, and only on the leg it was trained for.", nxt())

    def cell(sm, key):
        if sm is None or key not in sm:
            return "pending"
        return f"{sm[key]['mean_distance']:.1f} m · {sm[key]['falls']} fell"

    def bestrun(lst):
        good = [x for x in lst if x]
        return max(good, key=lambda x: x.get("FR:0.0@0.0", {}).get("mean_distance", 0)) if good else None

    cols = ["Healthy", "FR limp", "FR 30%", "FL limp", "RR limp", "RL limp"]
    keys = ["healthy@0.0", "FR:0.0@0.0", "FR:0.3@0.0", "FL:0.0@0.0", "RR:0.0@0.0", "RL:0.0@0.0"]
    pols = [("No adaptation", C16R), ("Limp-FR specialist", RING[0]), ("Told the injury (teacher)", bestrun(RMA_T)),
            ("Blind (told: healthy)", bestrun(RMA_B)), ("Estimator (student)", bestrun(RMA_E))]
    rows = [["Policy"] + cols] + [[name] + [cell(sm, k) for k in keys] for name, sm in pols]
    fills = {}
    for r in range(1, len(rows)):
        for c in range(1, len(cols) + 1):
            v = rows[r][c]
            if v != "pending":
                d = float(v.split(" m")[0])
                fills[(r, c)] = blend(PEACH, MINT, min(1.0, d / 45))
    cell_grid(s, M, TOP, [2.9] + [1.6] * 6, 0.78, rows, fills=fills, sizes={0: 14, 1: 12.5, 2: 12.5, 3: 12.5, 4: 12.5, 5: 12.5})
    txt(s, M, TOP + 4.85, W - 2 * M, 0.4, "Each cell: metres walked in 60 s on the flat ring (mean of 12 "
        "starts) · runs that fell. Peach: under 1 m; teal: 45 m or more.", size=12.5, color=MUTED, italic=True)

    # 14 limp leg on the course ---------------------------------------------------------------------------
    best_climp = best(CLIMP, "FR:0.0@0.5")
    s = base(prs, "Open problem: a limp leg on the obstacle course",
             "The ring result does not yet transfer to the course. A dog on three legs has to climb 9 cm "
             "stairs and a 15 degree ramp with the front-right corner unsupported. Our best course run so far "
             "walks a few metres. The newest runs start from the three-legged ring policy and mix course and "
             "ring training.", nxt())
    stat(s, M, TOP, 3.9, 2.45, f"{g(BASE, 'FR:0.0@0.5', 'mean_distance'):.1f} → {best_climp:.1f} m",
         "mean distance on the course at half difficulty, front-right leg limp", color=ORANGE, big_size=36)
    # [REPLACED] stat(s, M, TOP + 2.7, 3.9, 2.45, f"{max(...CLIMP)}/12", "crossings with the limp leg at half difficulty")
    # [NEW] user: "do we not have the limped robot on the obstacle course??" -> 9 s clip of p2climp seed 1
    rect(s, M, TOP + 2.7, 3.9, 2.45)
    movie(s, os.path.join(MEDIA, "phase2", "clean_course_limp_9s.mp4"), None, M + 0.15, TOP + 2.8, 3.6, 2.0)
    txt(s, M + 0.15, TOP + 4.8, 3.6, 0.3, "Limp front-right leg on the rubble (9 s clip)", size=11,
        color=MUTED, italic=True)
    rect(s, M + 4.15, TOP, W - 2 * M - 4.15, 5.15)
    txt(s, M + 4.45, TOP + 0.3, W - 2 * M - 4.75, 0.4, "Why it is hard", size=18, color=INK, bold=True)
    bullets(s, M + 4.45, TOP + 0.9, W - 2 * M - 4.75, 2.2, [
        "Stairs and the ramp need both front legs to lift the body",
        "Falls end runs early, so the course curriculum stays at its easiest level",
        "A policy told the injury (teacher) learned neither the course nor the limp"], size=15)
    # [REPLACED] "Running now" / "Start from the three-legged ring walker, train on course and ring together"
    # [NEW] that run finished (p2climp): report it
    txt(s, M + 4.45, TOP + 3.2, W - 2 * M - 4.75, 0.4, "Latest try", size=18, color=INK, bold=True)
    bullets(s, M + 4.45, TOP + 3.75, W - 2 * M - 4.75, 1.3, [
        "Ring walker trained on course and ring together: 4–9 m; 1 crossing in 36 runs (smallest obstacles)",
        "Clip: it walks the first rubble on three legs, then stalls"],
        size=15, marker=TEAL)

    # 14b slower stride (user request, S1/S2/S3) ---------------------------------------------------------
    # [REPLACED] slow_h = SLOW2 if any(SLOW2) else SLOWH -- S2 (120M more steps) collapsed into standing
    #   still (1.5-2 m, 0/12 at every difficulty), so the best slow course result stays S1
    h05 = max((g(x, "healthy@0.5") or 0) for x in SLOWH if x) if any(SLOWH) else None
    h10 = max((g(x, "healthy@1.0") or 0) for x in SLOWH if x) if any(SLOWH) else None
    sb = (max((x for x in SLOWB if x), key=lambda x: min(x["FR:0.0@0.0"]["mean_distance"],
                                                         x["healthy@0.0"]["mean_distance"])) if any(SLOWB) else None)
    s = base(prs, "Slower steps: more time to choose each foothold",
             "We slowed the gait: one step cycle now takes 0.7 s instead of 0.5 s, and the target speed "
             "drops from 0.6 to 0.5 m/s, so each foot has about 40% more time in the air to be placed. Only "
             "the stride changed; the policies were fine-tuned from the working ones. On the ring, one slow "
             "policy trained on both cases walks healthy, with a limp leg and with a weak leg, and never "
             "falls. On the obstacle course the healthy robot has to relearn its timing over every obstacle: "
             "after 60M steps it crossed 4 of 12 at half difficulty, and a longer run collapsed into standing "
             "still. A halfway stride of 0.6 s keeps more of the course (5 of 12 at half, 4 of 12 at full "
             "difficulty); training it longer collapsed the same way, so the fast gait (9 of 12) stays our "
             "course policy.", nxt())
    # [REPLACED] notes ended "...difficulty), but the fast gait (9 of 12) stays our course policy." (before M2)
    if sb:
        stat(s, M, TOP, 3.9, 2.45, f"{sb['FR:0.0@0.0']['mean_distance']:.0f} m · {sb['healthy@0.0']['mean_distance']:.0f} m",
             "one slow policy, 60 s ring: limp front-right leg · healthy; 0 falls in 36 runs",
             color=TEAL, big_size=36)
    else:
        stat(s, M, TOP, 3.9, 2.45, f"{best(SLOWL, 'FR:0.0@0.0') or 0:.0f} m · 0 falls",
             f"limp front-right leg, slow stride, 60 s ring (fast stride: {best(RING, 'FR:0.0@0.0'):.0f} m)",
             color=TEAL, big_size=36)
    # [REPLACED] one stat for the 0.7 s stride only; [NEW] best of 0.7 s (S1) and halfway 0.6 s (M1)
    m05 = max((g(x, "healthy@0.5") or 0) for x in MID if x) if any(MID) else None
    m10 = max((g(x, "healthy@1.0") or 0) for x in MID if x) if any(MID) else None
    if m05 is not None:
        stat(s, M, TOP + 2.7, 3.9, 2.45, f"{m05}/12 · {m10}/12",
             f"course crossings at half / full difficulty, 0.6 s stride (0.7 s: {h05}/12 · {h10}/12; "
             f"fast 0.5 s: {g(BASE, 'healthy@0.5')}/12 · {g(BASE, 'healthy@1.0')}/12)", color=ORANGE, big_size=36)
    else:
        stat(s, M, TOP + 2.7, 3.9, 2.45, "pending" if h05 is None else f"{h05}/12 · {h10}/12",
             f"healthy, slow stride, course crossings at half / full difficulty; fast stride: "
             f"{g(BASE, 'healthy@0.5')}/12 · {g(BASE, 'healthy@1.0')}/12", color=ORANGE, big_size=36)
    rect(s, M + 4.15, TOP, W - 2 * M - 4.15, 5.15)
    vid = "clean_ring_slowboth_limp" if sb else "ring_limp_FR_slowstride"   # [NEW] cleanest of 48 runs
    movie(s, os.path.join(MEDIA, "phase2", vid + ".mp4"),
          os.path.join(FRAMES, vid + "_50.png"), M + 4.3, TOP + 0.15, 5.2, 3.9)
    txt(s, M + 9.75, TOP + 0.3, W - 2 * M - 9.95, 4.6, [
        [("Stride", {"bold": True, "color": INK})], "0.5 s → 0.7 s",
        [("Target speed", {"bold": True, "color": INK})], "0.6 → 0.5 m/s",
        [("Video", {"bold": True, "color": INK})], "slow stride, front-right leg limp, 30 s, no fall"],
        size=14, after=5)
    if sb:
        txt(s, M + 4.3, TOP + 4.2, 5.2, 0.85, [[("Same policy, weak leg (30%): ", {"bold": True, "color": INK}),
            (f"{sb['FR:0.3@0.0']['mean_distance']:.0f} m, {sb['FR:0.3@0.0']['falls']} fell", {})]], size=13)

    # 15 what did not work ---------------------------------------------------------------------------------
    s = base(prs, "What did not work, and what it taught us",
             "Honest list. Each of these cost a training run and changed the next one: the stand-still "
             "fine-tune led to the injury-aware reward; the failed course teacher led to training the "
             "three-legged gait on the ring first; the ring teacher for every leg walked no better told than "
             "blind and fell on every limp leg; the drill rings showed that the obstacle course "
             "punishes any change to a working gait.", nxt())
    fails = [("Reward hack (E6)", "The dog sprinted and bounded", "Reward the gait, cap the speed"),
             ("Fine-tune v1, limp", "Stood still", "Don't ask a limp leg to step"),
             # [REPLACED] ("Teacher on the course", "Failed even healthy", "Learn the limp gait on flat ground first"),
             ("One policy for every leg (RMA)", "Falls on any limp leg; told or blind, same result",
              "Learn each limp gait first"),
             ("Drill rings (D1, D2)", "Course fell to 0/12", "Keep the gait that works")]
    cw = (W - 2 * M - 3 * 0.22) / 4
    for i, (head, what, lesson) in enumerate(fails):
        x = M + i * (cw + 0.22)
        rect(s, x, TOP, cw, 5.15)
        txt(s, x + 0.25, TOP + 0.25, cw - 0.45, 0.3, "FAILED", size=11, color=ORANGE, bold=True)
        txt(s, x + 0.25, TOP + 0.6, cw - 0.45, 0.9, head, size=17, color=INK, bold=True)
        txt(s, x + 0.25, TOP + 1.55, cw - 0.45, 1.3, what, size=15, color=BODY)
        r = rect(s, x + 0.25, TOP + 3.0, cw - 0.5, 1.85, fill=PAGE)
        txt(s, x + 0.4, TOP + 3.1, cw - 0.75, 0.3, "LESSON", size=10.5, color=TEAL, bold=True)
        txt(s, x + 0.4, TOP + 3.45, cw - 0.75, 1.35, lesson, size=14.5, color=INK)

    # 16 demo -------------------------------------------------------------------------------------------
    s = base(prs, "Demo: the same leg failure, before and after adaptation",
             "Left: the healthy-trained policy with the front-right leg limp, down in half a second. "
             "Right: the adapted policy with the same injury, from the same starting spot, walking laps. Both videos are embedded; click "
             "to play.", nxt())
    vw = (W - 2 * M - 0.3) / 2
    for i, (vid, poster, cap, col) in enumerate([
            # [NEW] same start (spawn 11) for both; the adapted run is the cleanest of 24
            ("clean_ring_limp_noadapt.mp4", "clean_ring_limp_noadapt_10.png", "No adaptation: falls in 0.5 s", ORANGE),
            ("clean_ring_limp_adapted.mp4", "clean_ring_limp_adapted_10.png", "Adapted: 22 m in 30 s, no fall", TEAL)]):
        x = M + i * (vw + 0.3)
        rect(s, x, TOP, vw, 5.15)
        movie(s, os.path.join(MEDIA, "phase2", vid), os.path.join(FRAMES, poster), x + 0.15, TOP + 0.15,
              vw - 0.3, (vw - 0.3) * 0.75)
        txt(s, x + 0.2, TOP + 0.3 + (vw - 0.3) * 0.75, vw - 0.4, 0.45, cap, size=16, color=col, bold=True)

    # 17 conclusion ----------------------------------------------------------------------------------------
    s = base(prs, "Adaptation turns a collapse into a three-legged walk",
             "Takeaways: a healthy-trained policy does not survive a leg failure; an injury-aware fine-tune "
             "recovers a stable three-legged walk on flat ground and partial course crossings with a weak "
             "leg; the injured leg can be identified from half a second of motion. Limits: simulation only, "
             "one injured leg at a time, and the limp leg does not yet clear the obstacle course.", nxt())
    cw = (W - 2 * M - 0.5) / 3
    cols3 = [("WHAT WE SHOWED", TEAL, [
        f"Limp leg: 0.2 → {best(RING, 'FR:0.0@0.0'):.0f} m/min, 0 falls",
        f"Weak leg: 0 → {max(g(FT2, 'FR:0.3@0.5') or 0, g(FT3, 'FR:0.3@0.5') or 0)}/12 crossings (half difficulty)",
        "Injured leg found from 0.5 s of motion (~80%)"]),
        ("LIMITS", ORANGE, ["Simulation only (MuJoCo Go1)", "One injured leg at a time",
                            "Limp leg not yet over the course"]),
        ("NEXT", INK, ["Limp leg on the course from the ring walker", "One policy for every leg, driven by the "
                                                                     "estimator", "Sim-to-real: dynamics randomization (Peng et al.)"])]
    for i, (head, col, items) in enumerate(cols3):
        x = M + i * (cw + 0.25)
        rect(s, x, TOP, cw, 3.45)
        txt(s, x + 0.35, TOP + 0.3, cw - 0.6, 0.35, head, size=12, color=col, bold=True)
        bullets(s, x + 0.35, TOP + 0.8, cw - 0.6, 2.6, items, size=16, marker=col, gap=12)
    rect(s, M, TOP + 3.7, W - 2 * M, 1.45, fill=INK)
    txt(s, M + 0.4, TOP + 3.7, W - 2 * M - 0.8, 1.45,
        [[("Same leg failure, same ring: ", {"color": PEACH}),
          (f"0.2 m and a fall without adaptation, {best(RING, 'FR:0.0@0.0'):.0f} m a minute on three legs "
           "with it", {"color": CARD, "bold": True})]], size=22, anchor=MSO_ANCHOR.MIDDLE)

    assert len(prs.slides._sldIdLst) == n
    # [NEW] comprehensive bullet speaker notes (speaker_notes.py) replace the one-paragraph notes
    # [REPLACED, 2026-12-07] user: "take out speaker notes, only have slides, code, and clips":
    #   sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    #   from speaker_notes import NOTES
    #   for i, sl in enumerate(prs.slides, start=1):
    #       if i in NOTES:
    #           sl.notes_slide.notes_text_frame.text = NOTES[i]
    # [NEW] the deck ships with empty notes (speaker_notes.py stays local, not in git)
    for sl in prs.slides:
        sl.notes_slide.notes_text_frame.text = ""
    lst = prs.slides._sldIdLst
    ids = list(lst)
    for e in ids:
        lst.remove(e)
    for old in ORDER:
        lst.append(ids[old - 1])
    prs.save(OUT)
    print(json.dumps({"ok": True, "output": OUT, "slides": n,
                      "pending": [k for k, v in {"p2ft3_0": FT3, "p2climp_0": CLIMP[0], "p2climp_1": CLIMP[1],
                                                 "ringrma_true": any(RMA_T), "ringrma_blind": any(RMA_B),
                                                 "ringrma_est": any(RMA_E)}.items() if not v]}))
    return n


if __name__ == "__main__":
    n = build()
    soffice = shutil.which("soffice") or "/Applications/LibreOffice.app/Contents/MacOS/soffice"
    if os.path.exists(soffice):              # export the PDF in the same run that saved the PPTX
        env = dict(os.environ, FONTCONFIG_FILE=os.path.join(HERE, "fonts", "render-fonts.conf"))
        subprocess.run([soffice, "--headless", "--convert-to", "pdf", "--outdir", HERE, OUT], check=True, env=env,
                       capture_output=True, timeout=600)
        print("pdf:", OUT.replace(".pptx", ".pdf"))
    else:
        print("WARNING: soffice not found, no PDF exported", file=sys.stderr)
