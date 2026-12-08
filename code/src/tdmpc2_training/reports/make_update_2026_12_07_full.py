"""Weekly update deck, Dec. 7, 2026: which model flies from the laptop. Same template as the Nov. 2 and Nov. 23 decks.

    .venv/bin/python code/src/tdmpc2_training/reports/make_update_2026_12_07.py

Numbers: outputs/laptop_pack/{scores,bench,summary,limits}.csv (wind_demo.py, laptop_scores.py).
"""
import csv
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
OUT = HERE / "Mounir_Crazyflie_Weekly_Update_2026-12-07_full.pptx"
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
                  "This is accuracy in calm air: 550 test flights per option, from 110 starting points, 5 training "
                  "runs each. I count a flight as accurate if it ends within 2 centimetres of the target. With the old "
                  "10 cm bar, every option scores 99 to 100 percent, so it does not tell them apart anymore. The medium "
                  "model with the small planner ends within 2 cm in every single flight, with no crash. The small model "
                  "with the small planner does it in about 9 flights out of 10.")
box(s, 0.6, 1.55, 8.6, 5.2)
text(s, 0.85, 1.72, 8.1, 0.3, "Calm test flights ending within 2 cm of the target (550 flights each)", size=13, bold=True)
single_bars(s, 0.7, 2.05, 8.4, 4.55, [f(SCORES[m]["within2"]) for m, _, _ in OPTS], '0"%"', 115)
box(s, 9.4, 1.55, 3.33, 5.2, fill=PANEL, line=None)
lines = [[("Typical distance at the end", {"size": 13, "bold": True, "color": TEAL})]]
for m, lab, col in OPTS:
    lines.append([(lab.replace("\n", ", ") + ": ", {"size": 13, "color": MUTED}),
                  (f"{f(SCORES[m]['precision_cm']):.1f} cm", {"size": 13, "bold": True, "color": INK})])
lines.append([("Crashes in calm air", {"size": 13, "bold": True, "color": TEAL})])
for m, lab, col in OPTS:
    lines.append([(lab.replace("\n", ", ") + ": ", {"size": 13, "color": MUTED}),
                  (f"{f(SCORES[m]['crash_pct']):.1f}%", {"size": 13, "bold": True, "color": INK})])
text(s, 9.7, 1.8, 2.8, 4.8, lines, spacing=5)

# ================================================================ 4. hard tests
s = content_slide("03 / Harder conditions", "Much harder tests than they practised",
                  "Then much harder tests than anything they practised: winds of 4 to 6 metres per second, gusts up "
                  "to 12, a drone 20 to 30 percent heavier, slow motors, commands up to 80 ms late, several at once. "
                  "Some are close to impossible, so nobody passes all of them. All four options pass between 56 and "
                  "60 percent, the medium model with the small planner the most. With 5 training runs each, "
                  "differences of a couple of points can be luck.")
box(s, 0.6, 1.55, 8.6, 5.2)
text(s, 0.85, 1.72, 8.1, 0.3, "Hard tests passed: ended within 10 cm without crashing (5 training runs each)",
     size=13, bold=True)
single_bars(s, 0.7, 2.05, 8.4, 4.55, [f(SCORES[m]["hard"]) for m, _, _ in OPTS], '0"%"', 100)
takeaway(s, 9.4, 1.55, 3.33, 5.2, "All four are close",
         ["Hard tests: winds 4–6 m/s, gusts to 12 m/s, 20–30% heavier, slow motors, up to 80 ms late.",
          "The models only practised wind up to 1 m/s, ±5% weight and up to 20 ms of delay.",
          "A few points apart can be luck (5 runs each)."])

# ================================================================ 5. reactions
s = content_slide("04 / How they react", "Pushed by wind, delays and extra weight",
                  "Here each option starts hovering on the target and something happens. On the left, everyday "
                  "trouble: a 3 metre per second wind, commands arriving 40 or 60 ms late in that wind, a heavier drone "
                  "with weaker motors, and everything at once. The bars are how far it gets pushed at most. On the "
                  "right, a sudden 8 metre per second gust: all of them get pushed half a metre or more, and all of them "
                  "are back within 10 cm in less than a second after the gust.")
situ = [("wind_on_off", "3 m/s wind"), ("delay40_wind", "40 ms late\n+ wind"), ("delay60_wind", "60 ms late\n+ wind"),
        ("heavy_weak_wind", "heavier, weaker\n+ wind"), ("everything", "everything\nat once")]
box(s, 0.6, 1.55, 8.3, 5.2)
text(s, 0.85, 1.72, 7.9, 0.3, "How far from the target at most (cm), starting on the target", size=13, bold=True)
bar_chart(s, 0.7, 2.05, 8.1, 4.6, [lab for _, lab in situ],
          [(lab.replace("\n", ", "), [f(WIND[(m, sc)]["max_distance_cm"]) for sc, _ in situ]) for m, lab, _ in OPTS],
          [c for _, _, c in OPTS], vmax=30, fmt='0', size=10, label_size=9, gap=55, overlap=-5)
box(s, 9.1, 1.55, 3.63, 5.2, fill=PANEL, line=None)
gl = [[("8 m/s gust for 1 second", {"size": 14, "bold": True, "color": TEAL})],
      [("Pushed at most, then back within 10 cm:", {"size": 12, "color": MUTED})]]
for m, lab, _ in OPTS:
    w = WIND[(m, "gust")]
    gl.append([(lab.replace("\n", ", ") + ": ", {"size": 13, "color": MUTED}),
               (f"{f(w['max_distance_cm']):.0f} cm, back in {f(w['recovery_s']):.1f} s", {"size": 13, "bold": True,
                                                                                          "color": INK})])
gl.append([("Nothing crashed in any of these.", {"size": 13, "bold": True, "color": INK})])
text(s, 9.4, 1.8, 3.1, 4.8, gl, spacing=6)

# ================================================================ 6. limits
s = content_slide("05 / Limits", "Where they break",
                  "To find the limits, I kept making things harder in one flight. The wind grows slowly until the "
                  "drone cannot hold the 10 cm zone. Commands arrive later and later, and the drone gets heavier and "
                  "heavier. Both models hold up to about 5 metres per second of wind, much more than the 1 they "
                  "practised with. They stay inside 10 cm up to about 40 ms of delay and 20 percent of extra weight, "
                  "and fail beyond that.")
hdr = ["Option", "Wind grows: limit reached at", "Delay: still within 10 cm up to", "Extra weight: still within 10 cm up to"]
rows_ = []
for m, lab, _ in OPTS:
    sc_r = "wind_ramp_away" if any(r["model"] == m and r["scenario"] == "wind_ramp_away" for r in LIM) else "wind_ramp"
    sc_d = "delay_ladder_away" if any(r["model"] == m and r["scenario"] == "delay_ladder_away" for r in LIM) else "delay_ladder"
    sc_w = "weight_ladder_away" if any(r["model"] == m and r["scenario"] == "weight_ladder_away" for r in LIM) else "weight_ladder"
    if not any(r["model"] == m for r in LIM):
        continue
    d_ok, _ = holds_up_to(m, sc_d)
    w_ok, w_bad = holds_up_to(m, sc_w)
    rows_.append([lab.replace("\n", ", "), ramp_limit(m, sc_r) or "not reached", (d_ok or "–").replace("commands ", ""),
                  (w_ok or "–") + (f"; past 10 cm at {w_bad}" if w_bad else "")])
tbl = s.shapes.add_table(len(rows_) + 1, 4, Inches(0.6), Inches(1.7), Inches(12.13), Inches(0.5 * (len(rows_) + 1))).table
for j, wdt in enumerate((2.6, 2.9, 3.0, 3.63)):
    tbl.columns[j].width = Inches(wdt)
for i, row in enumerate([hdr] + rows_):
    for j, val in enumerate(row):
        cell = tbl.cell(i, j)
        cell.text = val
        para = cell.text_frame.paragraphs[0]
        para.runs[0].font.name, para.runs[0].font.size = FONT, Pt(14 if i else 13)
        para.runs[0].font.bold = i == 0 or j == 0
        para.runs[0].font.color.rgb = WHITE if i == 0 else INK
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY if i == 0 else (PANEL if i % 2 else WHITE)
box(s, 0.6, 5.9, 12.13, 0.85, fill=TEAL_SOFT, line=None)
text(s, 0.9, 5.9, 11.5, 0.85, "They practised: wind up to 1 m/s, weight ±5%, delay up to 20 ms. "
     "They hold well beyond that before breaking.", size=15, bold=True, color=TEAL, align=PP_ALIGN.CENTER,
     anchor=MSO_ANCHOR.MIDDLE)

# ================================================================ 7. videos
s = content_slide("06 / Simulation videos", "Simulation videos",
                  "Now some videos from the simulator. The blue dots are the air moving with the wind, the yellow "
                  "arrows show its direction, the green ball is the 10 centimetre zone and the red ball is the target. "
                  "Each video starts with the drone about a metre away, so you see it fly to the target, and then the "
                  "wind, the delays or the extra weight kick in.")
VID = PACK / "mujoco_videos" / "new"
order = [("medium256_plan64x2__fly_in_wind.mp4", "Flies to the target in a 2 m/s side wind"),
         ("medium256_plan64x2__fly_in_wind_delay.mp4", "The same, commands 40 ms late"),
         ("medium256_plan64x2__fly_in_everything.mp4", "Gusty wind, late commands, heavier, weaker motors"),
         ("medium256_plan64x2__wind_ramp_away.mp4", "The wind keeps growing until it breaks"),
         ("medium256_plan64x2__delay_ladder_away.mp4", "Commands 0, 20, 40, 60, then 80 ms late"),
         ("medium256_plan64x2__weight_ladder_away.mp4", "0 to 40% heavier")]
thumbs = []
import subprocess
for i, (fn, cap) in enumerate(order[:3]):
    p = VID / fn
    png = PACK / "figures" / f"thumb_{i}.png"
    if p.exists():
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", "6", "-i", str(p), "-frames:v", "1", str(png)])
    if png.exists():
        s.shapes.add_picture(str(png), Inches(0.6 + i * 4.1), Inches(1.55), width=Inches(3.93))
        text(s, 0.6 + i * 4.1, 3.85, 3.93, 0.4, cap, size=12, bold=True)
listing = [[("Order to play (folder outputs/laptop_pack/mujoco_videos/new/):", {"size": 13, "bold": True, "color": TEAL})]]
for i, (fn, cap) in enumerate(order):
    listing.append([(f"{i + 1}.  {cap}   ", {"size": 13, "bold": True}), (fn, {"size": 11, "color": MUTED})])
text(s, 0.6, 4.45, 12.1, 2.5, listing, spacing=3)

# ================================================================ 8. next
s = content_slide("07 / Next steps", "Next: try it on the real drone",
                  "Next is the lab. First the radio and OptiTrack connection, using the MAPPO team's working code. "
                  "Then the flight script with safety: a box limit, automatic landing and a kill switch, tested "
                  "against the simulator first. Then bench checks with the propellers off: is the delay what we "
                  "expect, does the thrust match. Then short first hovers, with the drone's own autopilot doing the "
                  "take-off and landing. If it does not work, I change one thing at a time.")
plan = [("Connect", "Crazyradio + OptiTrack, using the MAPPO team's working code and settings."),
        ("Flight script with safety", "Box limit, automatic landing, kill switch. Tested against the simulator first."),
        ("Bench checks, propellers off", "Real delay, thrust per command, commands go the right way."),
        ("Short first hovers", "Autopilot takes off and lands; the model flies a few seconds in between.")]
cols = [NAVY, TEAL, ORANGE, RED]
for i, (h, b) in enumerate(plan):
    y = 1.6 + i * 1.22
    circle(s, 0.6, y + 0.08, 0.55, cols[i], str(i + 1), 16)
    text(s, 1.4, y, 11.3, 1.1, [[(h, {"size": 17, "bold": True})], [(b, {"size": 14, "color": MUTED})]], spacing=3)
box(s, 0.6, 6.25, 12.13, 0.6, fill=TEAL_SOFT, line=None)
text(s, 0.9, 6.25, 11.5, 0.6, "First model to try: medium model with the small planner. Backup: small model with the small planner.",
     size=15, bold=True, color=TEAL, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

prs.core_properties.title = f"Weekly Research Update, {DATE}"
prs.core_properties.author = "Mounir Zouhari"
prs.save(OUT)
print("wrote", OUT, len(prs.slides), "slides")
