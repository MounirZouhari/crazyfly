"""Weekly update deck, Dec. 7, 2026: which model flies from the laptop. Same template as the Nov. 2 and Nov. 23 decks.

    .venv/bin/python code/src/tdmpc2_training/reports/make_update_2026_12_07.py

Numbers: outputs/laptop_pack/{scores,bench,summary,limits}.csv (wind_demo.py, laptop_scores.py).
"""
import csv

import numpy as np
import glob
import io
import zipfile
from collections import defaultdict
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_TICK_LABEL_POSITION
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
OLD_DECK = HERE / "Mounir_Crazyflie_Weekly_Update_2026-11-02.pptx"
OUT = HERE / "Mounir_Crazyflie_Weekly_Update_2026-12-07.pptx"
DATE = "Dec. 7, 2026"

NAVY = RGBColor(0x17, 0x3B, 0x57)
INK = RGBColor(0x17, 0x21, 0x2B)
MUTED = RGBColor(0x64, 0x70, 0x7D)
LINE = RGBColor(0xD7, 0xDD, 0xE3)
PANEL = RGBColor(0xF7, 0xF8, 0xFA)
TEAL = RGBColor(0x2F, 0x7F, 0x7A)
TEAL_SOFT = RGBColor(0xE3, 0xF0, 0xEE)
ORANGE = RGBColor(0xE5, 0x9B, 0x54)
RED = RGBColor(0xC9, 0x5D, 0x63)
GREY = RGBColor(0xA7, 0xB0, 0xBA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
page = [0]


# ---------------------------------------------------------------- helpers
def text(slide, x, y, w, h, runs, size=14, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         spacing=None, name=None):
    """runs: str, or list of paragraphs; a paragraph is a str or a list of (text, {opts})."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        box.name = name
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = runs if isinstance(runs, list) else [runs]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if spacing:
            p.space_after = Pt(spacing)
        parts = para if isinstance(para, list) else [(para, {})]
        for t, o in parts:
            r = p.add_run()
            r.text = t
            f = r.font
            f.name = FONT
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", False)
            f.color.rgb = o.get("color", color)
    return box


def box(slide, x, y, w, h, fill=WHITE, line=LINE, radius=0.05, shape=MSO_SHAPE.ROUNDED_RECTANGLE, name=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(0.75)
    s.shadow.inherit = False
    st = s._element.find(qn('p:style'))
    if st is not None:
        s._element.remove(st)
    if name:
        s.name = name
    return s


def circle(slide, x, y, d, fill, label=None, size=14):
    s = box(slide, x, y, d, d, fill=fill, line=None, shape=MSO_SHAPE.OVAL)
    if label:
        tf = s.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = label
        r.font.name, r.font.size, r.font.bold, r.font.color.rgb = FONT, Pt(size), True, WHITE
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    return s


def content_slide(eyebrow, title, notes):
    page[0] += 1
    s = prs.slides.add_slide(BLANK)
    box(s, 0, 0, 13.333, 0.07, fill=NAVY, line=None, shape=MSO_SHAPE.RECTANGLE)
    text(s, 0.6, 0.38, 8, 0.25, eyebrow.upper(), size=10, bold=True, color=TEAL)
    text(s, 0.6, 0.62, 12.1, 0.6, title, size=28, bold=True, color=INK)
    text(s, 0.6, 7.05, 4, 0.2, "WEEKLY RESEARCH UPDATE", size=8, bold=True, color=MUTED)
    text(s, 8.7, 7.05, 4.03, 0.2, f"Mounir Zouhari  |  {DATE}     {page[0]}", size=8, color=MUTED, align=PP_ALIGN.RIGHT)
    s.notes_slide.notes_text_frame.text = notes
    return s


def takeaway(slide, x, y, w, h, head, body):
    box(slide, x, y, w, h, fill=PANEL, line=None)
    text(slide, x + 0.3, y + 0.25, w - 0.6, h - 0.4,
         [[("Main takeaway", {"size": 12, "bold": True, "color": TEAL})],
          [(head, {"size": 17, "bold": True, "color": INK})]] +
         [[(b, {"size": 13, "color": MUTED})] for b in body], spacing=8)


def style_chart(chart, legend=True, size=11):
    chart.font.name = FONT
    chart.font.size = Pt(size)
    chart.font.color.rgb = MUTED
    chart.has_legend = legend
    if legend:
        chart.legend.position = XL_LEGEND_POSITION.TOP
        chart.legend.include_in_layout = False
        chart.legend.font.size = Pt(size)
    va = chart.value_axis
    va.major_gridlines.format.line.color.rgb = LINE
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(size - 1)
    ca = chart.category_axis
    ca.format.line.color.rgb = LINE
    ca.tick_labels.font.size = Pt(size)
    ca.has_major_gridlines = False


def bar_chart(slide, x, y, w, h, cats, series, colors, vmax=100, fmt='0"%"', legend=True, gap=60, overlap=-10,
              size=11, label_size=11):
    cd = CategoryChartData()
    cd.categories = cats
    for name, vals in series:
        cd.add_series(name, vals)
    gf = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart
    style_chart(ch, legend=legend, size=size)
    ch.has_title = False
    ch.value_axis.maximum_scale = vmax
    ch.value_axis.minimum_scale = 0
    ch.value_axis.tick_labels.number_format = fmt
    ch.value_axis.tick_labels.number_format_is_linked = False
    pl = ch.plots[0]
    pl.gap_width = gap
    pl.overlap = overlap
    pl.has_data_labels = True
    dl = pl.data_labels
    dl.number_format = fmt
    dl.number_format_is_linked = False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size = Pt(label_size)
    dl.font.bold = True
    dl.font.color.rgb = INK
    for s, c in zip(pl.series, colors):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = c
        s.format.line.fill.background()
    return ch


def logos(slide, x, y, w, h):
    z = zipfile.ZipFile(OLD_DECK)
    box(slide, x, y, w, h, fill=WHITE, line=None, radius=0.04)
    pad = 0.18
    imgs = [("ppt/media/image2.jpeg", 1.15), ("ppt/media/image3.png", 0.95), ("ppt/media/image1.png", 1.0)]
    slot = (w - 2 * pad) / 3
    for i, (name, scale) in enumerate(imgs):
        d = min(slot, h - 2 * pad) * scale * 0.92
        slide.shapes.add_picture(io.BytesIO(z.read(name)), Inches(x + pad + i * slot + (slot - d) / 2),
                                 Inches(y + (h - d) / 2), Inches(d), Inches(d))

# ---------------------------------------------------------------- data (laptop test pack)
PACK = REPO / "outputs" / "laptop_pack"
OPTS = [("medium256_plan64x2", "Medium\nsmall planner", RGBColor(0x2F, 0x85, 0x5A)),
        ("medium256_planner", "Medium\nfull planner", RGBColor(0x1C, 0x4E, 0x36)),
        ("small128_plan64x2", "Small\nsmall planner", RGBColor(0x31, 0x82, 0xBD)),
        ("small128_planner", "Small\nfull planner", RGBColor(0x17, 0x3B, 0x57))]
SCORES = {r["model"]: r for r in csv.DictReader(open(PACK / "scores.csv"))}
BENCH = {r["model"]: r for r in csv.DictReader(open(PACK / "bench.csv"))}
WIND = {(r["model"], r["scenario"]): r for r in csv.DictReader(open(PACK / "summary.csv"))}
LIM = list(csv.DictReader(open(PACK / "limits.csv")))


def f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def single_bars(slide, x, y, w, h, metric_vals, fmt, vmax, size=11):
    """One bar per option, coloured per option."""
    cd = CategoryChartData()
    cd.categories = [lab for _, lab, _ in OPTS]
    cd.add_series("v", metric_vals)
    gf = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart
    style_chart(ch, legend=False, size=size)
    ch.has_title = False
    ch.value_axis.minimum_scale, ch.value_axis.maximum_scale = 0, vmax
    ch.value_axis.tick_labels.number_format = fmt
    ch.value_axis.tick_labels.number_format_is_linked = False
    pl = ch.plots[0]
    pl.gap_width = 70
    pl.has_data_labels = True
    pl.data_labels.number_format = fmt
    pl.data_labels.number_format_is_linked = False
    pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    pl.data_labels.font.size = Pt(13)
    pl.data_labels.font.bold = True
    pl.data_labels.font.color.rgb = INK
    for i, (_, _, col) in enumerate(OPTS):
        pt = pl.series[0].points[i]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = col
    return ch


def holds_up_to(model, scenario):
    """Last ladder step still within 10 cm at every moment (after settling), and the first that is not."""
    rows = [r for r in LIM if r["model"] == model and r["scenario"] == scenario]
    ok, bad = None, None
    for r in rows:
        good = r["crashed"].lower() != "true" and f(r["max_distance_cm"]) < 10
        if good and bad is None:
            ok = r["segment"]
        elif not good and bad is None:
            bad = r["segment"] + (" (crashed)" if r["crashed"].lower() == "true" else "")
    return ok, bad


def ramp_limit(model, scenario):
    r = next((r for r in LIM if r["model"] == model and r["scenario"] == scenario), None)
    return r["fails_at"].replace("wind ", "") if r and r["fails_at"] else None


# ================================================================ 1. title
page[0] += 1
s = prs.slides.add_slide(BLANK)
box(s, 0, 0, 13.333, 7.5, fill=NAVY, line=None, shape=MSO_SHAPE.RECTANGLE)
circle(s, 9.9, 4.35, 3.2, TEAL)
circle(s, 10.6, -0.9, 2.2, RGBColor(0x1F, 0x5A, 0x7A))
text(s, 0.8, 1.55, 7.2, 1.6, ["Weekly Research", "Update"], size=44, bold=True, color=WHITE)
text(s, 0.8, 3.35, 7.5, 0.5, "Flying from the laptop: which model, how fast, how well", size=18, color=WHITE)
for i, (label, fill) in enumerate([("Mounir Zouhari", WHITE), (DATE, RGBColor(0xE3, 0xF0, 0xEE))]):
    b = box(s, 0.8 + i * 1.95, 4.15, 1.8, 0.36, fill=fill, line=None, radius=0.1)
    tf = b.text_frame
    tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    r.font.name, r.font.size, r.font.bold, r.font.color.rgb = FONT, Pt(11), True, NAVY
text(s, 0.8, 4.85, 6, 0.3, "Honours research · Prof. Colin Bellinger", size=12, color=RGBColor(0xCA, 0xD5, 0xDF))
logos(s, 7.6, 0.75, 4.3, 1.55)
s.notes_slide.notes_text_frame.text = (
    "Last time you asked me to run the model from my own laptop. This update shows which of our models are fast "
    "enough for it, how accurate they are, how they react to wind and delays, and then some simulation videos.")

# ================================================================ 2. timing
s = content_slide("01 / Timing", "How long each model takes to decide",
                  "The drone needs a new command every 20 milliseconds. My laptop has no graphics card, so the model "
                  "runs on the processor. This chart is every model we trained, in every mode, timed on my laptop. "
                  "The small planner fits for both the small and the medium model: about 6 and 13 ms. The full planner "
                  "fits for the small model, with little margin, but the medium one takes 30 ms, too slow. The big "
                  "width-512 model is too slow with any planner, so I left it out. One warning: on battery with other "
                  "programs open, the planners got three to four times slower, so in the lab the laptop stays plugged in.")
FIGS = HERE / "figures" / "laptop_pack"
s.shapes.add_picture(str(FIGS / "timing.png"), Inches(0.5), Inches(1.45), width=Inches(8.7))
sm, md = BENCH["small128_plan64x2"], BENCH["medium256_plan64x2"]
takeaway(s, 9.4, 1.55, 3.33, 5.2, "Small planners fit the laptop",
         [f"Small model, small planner: {f(sm['median_ms']):.1f} ms. Medium: {f(md['median_ms']):.1f} ms. Limit: 20 ms.",
          f"Full planner: small {f(BENCH['small128_planner']['median_ms']):.0f} ms (tight), "
          f"medium {f(BENCH['medium256_planner']['median_ms']):.0f} ms (too slow).",
          "Width 512: too slow with any planner.",
          "Laptop on battery and busy: planners 3–4× slower. Keep it plugged in."])

# ================================================================ 3. accuracy
s = content_slide("02 / Accuracy", "How close they stay to the target",
                  "This is accuracy in calm air for the options we would use: 550 test flights each, from 110 starting "
                  "points, 5 training runs. The first group is the usual test, ending within 10 centimetres: all three "
                  "pass every time, because they hover only 1 to 2 centimetres from the target. So I made the line "
                  "stricter: 5, 2 and 1 centimetre. At 2 centimetres the medium model is still at 100 percent with the "
                  "small planner and 99 with the full planner, and the small model at 89. The small model with the "
                  "small planner is a bit more precise than with the full planner, by about 3 millimetres; that comes "
                  "mostly from two of its five training runs, where the full planner settles 2 to 3 centimetres off. "
                  "My best explanation is that the full planner searches the model's imagination harder and chases its "
                  "small mistakes.")
USE = [("medium256_plan64x2", "Medium, small planner", RGBColor(0x2F, 0x85, 0x5A)),
       ("medium256_planner", "Medium, full planner (too slow for the laptop)", RGBColor(0x1C, 0x4E, 0x36)),
       ("small128_plan64x2", "Small, small planner", RGBColor(0x31, 0x82, 0xBD))]
box(s, 0.6, 1.55, 8.9, 5.2)
text(s, 0.85, 1.72, 8.4, 0.3, "Calm test flights ending within each distance of the target (550 flights each)",
     size=13, bold=True)
bar_chart(s, 0.7, 2.05, 8.7, 4.6, ["within 10 cm", "within 5 cm", "within 2 cm", "within 1 cm"],
          [(lab, [f(SCORES[m][k]) for k in ("normal", "within5", "within2", "within1")]) for m, lab, _ in USE],
          [c for _, _, c in USE], vmax=115, size=11, label_size=11, gap=60, overlap=-5)
box(s, 9.7, 1.55, 3.03, 5.2, fill=PANEL, line=None)
lines = [[("Typical distance at the end", {"size": 13, "bold": True, "color": TEAL})]]
for m, lab, _ in USE:
    lines.append([(lab.split(" (")[0] + ": ", {"size": 13, "color": MUTED}),
                  (f"{f(SCORES[m]['precision_cm']):.1f} cm", {"size": 13, "bold": True, "color": INK})])
lines.append([("Why everyone gets 100% at 10 cm", {"size": 13, "bold": True, "color": TEAL})])
lines.append([("They hover 1 to 2 cm from the target, so the 10 cm line is easy. The stricter lines show the "
               "differences.", {"size": 12, "color": MUTED})])
text(s, 9.95, 1.8, 2.6, 4.8, lines, spacing=6)

# ================================================================ 3b. accuracy in wind and with delays
COND_PATH = PACK / "conditions.csv"
if COND_PATH.exists():
    CROWS = list(csv.DictReader(open(COND_PATH)))
    s = content_slide("03 / Wind and delays", "How close they stay in wind and with late commands",
                      "The same chart as before, but now the 50 practice-area test flights of every training run are "
                      "flown in a steady 2 metre per second wind, with commands arriving 40 ms late, and with both "
                      "together. That is 250 flights per option and condition. Remember the models only practised "
                      "wind up to 1 metre per second and delays up to 20 ms, so this is beyond their practice. "
                      "At 10 cm they are all still at or near 100 percent; at 2 cm the medium model stays the most "
                      "precise.")
    conds = ["wind 2 m/s", "40 ms late", "wind 2 m/s + 40 ms late"]
    for j, cond in enumerate(conds):
        x = 0.6 + j * 4.1
        box(s, x, 1.55, 3.93, 5.2)
        text(s, x + 0.2, 1.7, 3.6, 0.3, cond[0].upper() + cond[1:] + " (250 flights each)", size=12, bold=True)
        series = []
        for m, lab, _ in USE:
            mine = [r for r in CROWS if r["model"] == m and r["condition"] == cond]
            vals = [100 * float(np.mean([r["crashed"] == "False" and float(r["late_error_m"]) < cm / 100 for r in mine]))
                    if mine else 0.0 for cm in (10, 5, 2, 1)]
            series.append((lab.split(" (")[0], vals))
        bar_chart(s, x + 0.05, 2.0, 3.83, 4.65, ["10 cm", "5 cm", "2 cm", "1 cm"], series, [c for _, _, c in USE],
                  vmax=118, size=9, label_size=8, gap=45, overlap=-5)
    text(s, 0.6, 6.78, 12.1, 0.25, "Share of flights ending within each distance of the target. The models practised "
         "wind up to 1 m/s and delays up to 20 ms.", size=10, color=MUTED)

# ================================================================ next steps
s = content_slide("Next steps", "Next: test the models in the lab",
                  "The next step is the lab. I add OptiTrack, the camera system, so the model knows exactly where the "
                  "drone is; the MAPPO team already has working code and settings for it with this drone. Then I fly "
                  "our models on the real drone: first the medium model with the small planner, then the small model "
                  "as a backup. And I compare them with the old model on the same flights, to see if the improvements "
                  "we see in simulation also show up on the real drone. If something does not work, I change one "
                  "thing at a time.")
plan = [("Add OptiTrack", "The cameras give the drone's exact position. The MAPPO team's code and settings already work with this drone."),
        ("Test our models on the real drone", "First the medium model with the small planner, then the small model as a backup. Short, safe hovers."),
        ("Compare with the old model", "Same flights, same conditions: does the improvement from simulation show up on the real drone?"),
        ("If it does not work", "Change one thing at a time, check it in simulation, try again.")]
cols = [NAVY, TEAL, ORANGE, RED]
for i, (h, b_) in enumerate(plan):
    y = 1.6 + i * 1.22
    circle(s, 0.6, y + 0.08, 0.55, cols[i], str(i + 1), 16)
    text(s, 1.4, y, 11.3, 1.1, [[(h, {"size": 17, "bold": True})], [(b_, {"size": 14, "color": MUTED})]], spacing=3)
box(s, 0.6, 6.25, 12.13, 0.6, fill=TEAL_SOFT, line=None)
text(s, 0.9, 6.25, 11.5, 0.6, "Goal: see if it flies the real Crazyflie better than the old model, and if not, find out why.",
     size=15, bold=True, color=TEAL, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

prs.core_properties.title = f"Weekly Research Update, {DATE}"
prs.core_properties.author = "Mounir Zouhari"
prs.save(OUT)
print("wrote", OUT, len(prs.slides), "slides")
