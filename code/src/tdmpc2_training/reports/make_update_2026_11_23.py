"""Weekly update deck, Nov. 23, 2026 (Batch 3), in the style of the Nov. 2 deck.

    PYTHONPATH=<dir with python-pptx> python3 code/src/tdmpc2_training/reports/make_update_2026_11_23.py

Numbers: analyze_wave4.py / analyze_stress.py outputs of Nov. 23 (RESEARCH_LOG.md), the Nov. 2 deck
(model D), and the reward-per-step files outputs/batch3/<arm>/seed_*/snapshot_evaluation/reward_per_step.csv.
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
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
OLD_DECK = HERE / "Mounir_Crazyflie_Weekly_Update_2026-11-02.pptx"
OUT = HERE / "Mounir_Crazyflie_Weekly_Update_2026-11-23.pptx"
DATE = "Nov. 23, 2026"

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


# ---------------------------------------------------------------- data
def reward_curves(arm, checkpoints, test_set="train_area"):
    acc = {c: defaultdict(list) for c in checkpoints}
    for f in glob.glob(str(REPO / f"outputs/batch3/{arm}/seed_*/snapshot_evaluation/reward_per_step.csv")):
        for r in csv.DictReader(open(f)):
            if r["test_set"] == test_set and r["checkpoint_step"] in acc:
                acc[r["checkpoint_step"]][int(r["step"])].append(float(r["reward_mean"]))
    return {c: [sum(v[s]) / len(v[s]) for s in sorted(v)] for c, v in acc.items()}


def smooth(v, k):
    out = []
    for i in range(len(v)):
        lo, hi = max(0, i - k), min(len(v), i + k + 1)
        out.append(sum(v[lo:hi]) / (hi - lo))
    return out


CURVES = reward_curves("w6_combo_nofix", ["100000", "300000", "1000000"])

# ================================================================ 1. title
page[0] += 1
s = prs.slides.add_slide(BLANK)
box(s, 0, 0, 13.333, 7.5, fill=NAVY, line=None, shape=MSO_SHAPE.RECTANGLE)
circle(s, 9.9, 4.35, 3.2, TEAL)
c = circle(s, 10.6, -0.9, 2.2, RGBColor(0x1F, 0x5A, 0x7A))
text(s, 0.8, 1.55, 7.2, 1.6, ["Weekly Research", "Update"], size=44, bold=True, color=WHITE)
text(s, 0.8, 3.35, 7.5, 0.5, "Crazyflie hover: making it hold up for a real drone", size=18, color=WHITE)
for i, (label, fill, fg) in enumerate([("Mounir Zouhari", WHITE, NAVY), (DATE, RGBColor(0xE3, 0xF0, 0xEE), NAVY)]):
    b = box(s, 0.8 + i * 1.95, 4.15, 1.8, 0.36, fill=fill, line=None, radius=0.1)
    tf = b.text_frame
    tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    r.font.name, r.font.size, r.font.bold, r.font.color.rgb = FONT, Pt(11), True, fg
text(s, 0.8, 4.85, 6, 0.3, "Honours research · Prof. Colin Bellinger", size=12, color=RGBColor(0xCA, 0xD5, 0xDF))
logos(s, 7.6, 0.75, 4.3, 1.55)
s.notes_slide.notes_text_frame.text = (
    "This update covers the work since our last meeting. The short version: the drone now holds up in wind, "
    "with extra weight, weaker motors and command delays, and it sends the same commands a real Crazyflie accepts. "
    "The next step is the lab.")

# ================================================================ 2. where we were
s = content_slide("01 / Last time", "Where we were on Nov. 2",
                  "Last time, the small model was already safe: from the training area it almost never crashed, 0 to 3 "
                  "percent. The problem was precision. 78 percent of flights ended within 10 cm of the target, and the "
                  "others ended a bit farther away, about 7 cm on a typical flight. In a 2 metre per second wind it got "
                  "pushed away from the target, though it still didn't crash, and training it with random wind and weight made it "
                  "less precise, not more. It also sent motor forces, which the real Crazyflie does not accept over "
                  "the radio.")
stats = [("78%", "of flights ended within 10 cm", "the rest ended a bit farther away", TEAL),
         ("6.9 cm", "typical distance from the target", "about one drone-width", NAVY),
         ("1%", "within 10 cm in a 2 m/s wind", "pushed away, but no crashes", RED),
         ("13%", "within 10 cm with random physics", "the pilot made it less precise", ORANGE)]
for i, (big, label, small, col) in enumerate(stats):
    x = 0.6 + i * 3.07
    box(s, x, 1.65, 2.85, 2.6)
    text(s, x + 0.3, 1.95, 2.3, 0.9, big, size=44, bold=True, color=col)
    text(s, x + 0.3, 2.95, 2.3, 0.6, label, size=15, bold=True, color=INK)
    text(s, x + 0.3, 3.6, 2.3, 0.5, small, size=12, color=MUTED)
box(s, 0.6, 4.6, 12.13, 1.35, fill=PANEL, line=None)
text(s, 0.95, 4.85, 11.5, 1.0,
     [[("Already safe: it almost never crashed (0–3%). The problems were precision, wind, and one blocker", {"size": 16, "bold": True})],
      [("The model sent raw motor forces. A real Crazyflie only accepts “thrust + how fast to turn” over the radio, "
        "so nothing we had could fly the real drone yet.", {"size": 14, "color": MUTED})]], spacing=8)

# ================================================================ 3. what you asked
s = content_slide("02 / Your feedback", "What you asked for, and what I did",
                  "After the last meeting you asked for three things. First, a plot of the reward at each step of a "
                  "flight, which is the next slide. Second, a penalty for jumpy commands: I tried two strengths. It made "
                  "the commands five times smoother, but the drone got worse when commands arrive late or the motors are "
                  "slow, so I left it out of the final recipe. Third, random physics with small ranges plus a command "
                  "delay. That one is in, and with the other changes it now works.")
rows = [("1", "Plot the reward at each step of a flight", "Done", "Next slide. Later training stages earn more reward, sooner.", TEAL),
        ("2", "Add a penalty for jumpy commands", "Tried",
         "5× smoother commands, but worse with delays and slow motors. Left out for now.", ORANGE),
        ("3", "Random physics with small ranges, plus a command delay", "Done",
         "Started small, then a bit wider: weight ±15%, motors ±10%, delay 0–2 steps, wind 0–3 m/s. It works now (slide 8).", TEAL)]
for i, (n, ask, status, what, col) in enumerate(rows):
    y = 1.7 + i * 1.6
    box(s, 0.6, y, 12.13, 1.35)
    circle(s, 0.95, y + 0.4, 0.55, col, n, 16)
    text(s, 1.8, y + 0.3, 4.6, 0.8, ask, size=17, bold=True, color=INK, anchor=MSO_ANCHOR.MIDDLE)
    chip = box(s, 6.6, y + 0.47, 0.95, 0.4, fill=TEAL_SOFT if status == "Done" else RGBColor(0xFB, 0xEE, 0xE1),
               line=None, radius=0.2)
    tf = chip.text_frame
    tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = status
    r.font.name, r.font.size, r.font.bold = FONT, Pt(12), True
    r.font.color.rgb = TEAL if status == "Done" else RGBColor(0xA8, 0x5E, 0x1A)
    text(s, 7.85, y + 0.25, 4.6, 0.9, what, size=14, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)

# ================================================================ 4. reward per step
s = content_slide("03 / Reward per step", "Reward at each step of a flight",
                  "This is the plot you asked for. The x axis is the step of the flight, 50 steps per second, so 500 is "
                  "the end of the 10 seconds. The y axis is the reward at that step, averaged over 10 training runs and "
                  "50 test flights each. I show the same model at three points of its training. Most of the reward comes "
                  "in the first second, while the drone flies to the target. After that it is the hovering reward, "
                  "which is at most about 0.011 per step, when the drone sits exactly on the target. Later in training, "
                  "the peak is higher, so it gets there faster, and the hovering part is higher, so it sits closer to the "
                  "target.")
SERIES = [("after 100k", "100000", GREY), ("300k", "300000", ORANGE), ("1M (end)", "1000000", TEAL)]


def xy_chart(slide, x, y, w, h, lo, hi, step, ymin, ymax, yfmt, k, title_y):
    cd = XyChartData()
    for name, key, _ in SERIES:
        ser = cd.add_series(name)
        v = smooth(CURVES[key], k)
        for i in range(lo, hi, step):
            ser.add_data_point(i, v[i])
    gf = slide.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart
    style_chart(ch, legend=True, size=11)
    ch.value_axis.minimum_scale, ch.value_axis.maximum_scale = ymin, ymax
    ch.value_axis.tick_labels.number_format = yfmt
    ch.value_axis.tick_labels.number_format_is_linked = False
    ch.category_axis.minimum_scale, ch.category_axis.maximum_scale = lo, hi
    ch.category_axis.major_unit = 100
    ch.value_axis.has_title = True
    ch.value_axis.axis_title.text_frame.text = title_y
    ch.value_axis.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(10)
    ch.value_axis.axis_title.text_frame.paragraphs[0].runs[0].font.bold = False
    ch.category_axis.has_title = True
    ch.category_axis.axis_title.text_frame.text = "step of the flight (50 steps = 1 s)"
    ch.category_axis.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(10)
    ch.category_axis.axis_title.text_frame.paragraphs[0].runs[0].font.bold = False
    for ser, (_, _, col) in zip(ch.plots[0].series, SERIES):
        ser.format.line.color.rgb = col
        ser.format.line.width = Pt(2.25 if col == TEAL else 1.75)
        ser.smooth = False
        ser.marker.style = XL_MARKER_STYLE.NONE
    return ch


box(s, 0.6, 1.55, 4.55, 5.2)
text(s, 0.85, 1.72, 4.1, 0.3, "Whole flight", size=13, bold=True)
xy_chart(s, 0.7, 2.05, 4.35, 4.6, 0, 500, 2, 0.0, 0.03, "0.000", 1, "reward at that step")
box(s, 5.35, 1.55, 4.55, 5.2)
text(s, 5.6, 1.72, 4.1, 0.3, "Zoom: hovering part (after 2 s)", size=13, bold=True)
xy_chart(s, 5.45, 2.05, 4.35, 4.6, 100, 500, 4, 0.0098, 0.0112, "0.0000", 8, "reward at that step")
takeaway(s, 10.1, 1.55, 2.63, 5.2, "More reward, sooner, as it trains",
         ["First second: it flies in. A higher peak = it arrives faster.",
          "After that: it hovers. Max ≈ 0.011 when exactly on target.",
          "Average of 10 runs × 50 flights."])

# ================================================================ 5. commands
s = content_slide("04 / Biggest change", "Speaking the drone’s language",
                  "This was the biggest single change. Before, the model sent raw motor forces 50 times a second, so it "
                  "had to balance the drone and steer it at the same time. Now it sends thrust and how fast to turn, "
                  "exactly what the Crazyflie accepts over the radio. The drone's own built-in controller, which I copied "
                  "from the Crazyflie firmware code, turns that into motor commands 500 times a second. So small wobbles "
                  "get corrected ten times faster. Same model, same training, same seeds: wind at 2 metres per second "
                  "went from 3 percent to 100 percent.")
# flow diagram
steps = [("Learned model", "decides 50× per second", NAVY),
         ("Thrust + turn speed", "what the real Crazyflie accepts", TEAL),
         ("Drone’s own controller", "corrects 500× per second", ORANGE),
         ("4 motors", "spin the propellers", MUTED)]
for i, (head, sub, col) in enumerate(steps):
    y = 1.65 + i * 1.28
    b = box(s, 0.6, y, 4.3, 0.95, fill=WHITE, line=col)
    b.line.width = Pt(1.5)
    text(s, 0.9, y + 0.14, 3.8, 0.4, head, size=16, bold=True, color=col)
    if sub:
        text(s, 0.9, y + 0.52, 3.8, 0.35, sub, size=12, color=MUTED)
    if i < 3:
        a = s.shapes.add_shape(MSO_SHAPE.DOWN_ARROW, Inches(2.6), Inches(y + 0.98), Inches(0.3), Inches(0.27))
        a.fill.solid()
        a.fill.fore_color.rgb = LINE
        a.line.fill.background()
text(s, 0.6, 6.55, 4.3, 0.35, "Before: the model sent the motor forces itself.", size=12, color=MUTED)
box(s, 5.2, 1.55, 7.53, 5.2)
text(s, 5.45, 1.72, 7, 0.3, "Same model, same training, only the commands changed (10 runs each)", size=13, bold=True)
bar_chart(s, 5.3, 2.1, 7.3, 4.2, ["Normal tests", "Wind 2 m/s", "Gust 6 m/s", "Everything at once*"],
          [("Motor forces (before)", (90, 3, 15, 8)), ("Thrust + turn speed (now)", (100, 100, 100, 77))],
          [GREY, TEAL], vmax=110)
text(s, 5.45, 6.38, 7, 0.25, "* wind 2 m/s + 10% heavier + 10% weaker motors + 40 ms delay, all together",
     size=10, color=MUTED)

# ================================================================ 6. many drones
s = content_slide("05 / Faster training", "Many drones practising at once",
                  "To run many more experiments, I let several simulated drones practise at the same time. There is "
                  "still one model: it flies all of them, each one gets slightly different physics, and everything they "
                  "experience goes into one shared memory it learns from. Deciding and moving all the drones happens "
                  "in one go on the GPU, so that part is almost free. The learning itself is not, which is why it stops "
                  "getting faster after about 16 to 32 drones. With too many drones the model also learns less well, so "
                  "16 to 32 is the sweet spot: a training run went from about 3.5 hours to about 1 hour.")
box(s, 0.6, 1.55, 4.6, 5.2, fill=PANEL, line=None)
text(s, 0.9, 1.8, 4.0, 0.4, "How it works", size=16, bold=True)
how = [("One model", "flies all the drones at the same time"),
       ("Each drone is different", "own start, own wind, weight, motors, delay"),
       ("One shared memory", "every drone’s experience goes in, the model learns from all of it")]
for i, (h, b) in enumerate(how):
    y = 2.4 + i * 1.35
    circle(s, 0.9, y + 0.05, 0.5, [NAVY, TEAL, ORANGE][i], str(i + 1), 14)
    text(s, 1.6, y, 3.4, 1.2, [[(h, {"size": 15, "bold": True})], [(b, {"size": 13, "color": MUTED})]], spacing=3)
box(s, 5.4, 1.55, 7.33, 5.2)
text(s, 5.65, 1.72, 6.9, 0.3, "Hours to train 1 million steps", size=13, bold=True)
bar_chart(s, 5.5, 2.05, 7.1, 4.0, ["1", "2", "4", "8", "16", "32", "64", "128"],
          [("hours", (3.51, 2.15, 1.64, 1.29, 1.00, 0.93, 0.90, 0.92))], [TEAL], vmax=4, fmt='0.0', legend=False,
          gap=45, overlap=0)
text(s, 5.65, 6.05, 6.9, 0.3, "drones practising at the same time", size=11, color=MUTED, align=PP_ALIGN.CENTER)
text(s, 5.65, 6.38, 6.9, 0.3, "16 drones: 3.5× faster. Past 16–32, no faster, and learning gets worse.",
     size=13, bold=True, color=INK, align=PP_ALIGN.CENTER)

# ================================================================ 7. other things that mattered
s = content_slide("06 / What else mattered", "Two more changes that made the difference",
                  "Two more things mattered a lot. First, the models used to get worse near the end of training. They "
                  "were great around half a million steps and then drifted. Slowing the learning down over the second "
                  "half fixed that, so the model at the end is now as good as its best moment. Second, a bigger model "
                  "with more variety in practice: 32 drones, stronger wind up to 3 metres per second, and a bit wider "
                  "random physics. Each helped a little, and together, also leaving out some code fixes that hurt with these commands, they took the hard-test score from 51 to 72 percent.")
cards = [("Training no longer forgets", NAVY,
          "Models used to be great halfway through, then drift. Slowing the learning down in the second half fixed it.",
          [("Best moment → end, before", "86% → 63%"), ("Best moment → end, after", "96% → 91%")]),
         ("Bigger model, more variety", TEAL,
          "Bigger network, 32 drones, practice wind up to 3 m/s, a bit wider random physics. Each helped a little.",
          [("Hard tests, one change", "+6 to +10 pts"), ("Hard tests, all together", "51% → 72%")])]
for i, (head, col, body, kv) in enumerate(cards):
    x = 0.6 + i * 6.17
    box(s, x, 1.65, 5.96, 4.9)
    circle(s, x + 0.35, 1.95, 0.55, col, str(i + 1), 16)
    text(s, x + 1.1, 2.0, 4.6, 0.5, head, size=19, bold=True)
    text(s, x + 0.35, 2.75, 5.3, 1.2, body, size=14, color=MUTED)
    for j, (k, v) in enumerate(kv):
        y = 4.15 + j * 1.1
        box(s, x + 0.35, y, 5.26, 0.9, fill=PANEL, line=None)
        text(s, x + 0.6, y + 0.27, 2.9, 0.4, k, size=13, color=MUTED)
        text(s, x + 3.2, y + 0.18, 2.25, 0.55, v, size=20, bold=True, color=col, align=PP_ALIGN.RIGHT)

# ================================================================ 8. range problem fixed
s = content_slide("07 / The problem from last time", "Wind, weight and delay: then vs now",
                  "This is the problem from last time. On November 2, extra weight, weaker motors and delay were fine, "
                  "but wind of 2 metres per second broke the model, and training with random physics made it worse. "
                  "Now, with random physics in practice, a command delay in practice, a short memory, the new commands and "
                  "the calmer end of training, every one of these tests is at 100 percent, including wind of 3 and 4 "
                  "metres per second. 4 is stronger than anything it practised with.")
box(s, 0.6, 1.55, 8.6, 5.2)
text(s, 0.85, 1.72, 8.1, 0.3, "Flights that reached the target (same tests as Nov. 2, 50 starts each)", size=13, bold=True)
bar_chart(s, 0.7, 2.05, 8.4, 4.6, ["No change", "+15% weight", "−10% motors", "40 ms delay", "Wind 1 m/s", "Wind 2 m/s"],
          [("Nov. 2 (small model)", (77, 72, 73, 76, 60, 1)), ("Now", (100, 100, 100, 100, 100, 100))],
          [GREY, TEAL], vmax=115, size=11, label_size=10)
takeaway(s, 9.4, 1.55, 3.33, 5.2, "The wind limit is gone",
         ["Wind 3 and 4 m/s: 100% too, even though it only practised up to 3.",
          "Random physics now helps instead of hurting: small ranges, a delay in practice and a short memory."])

# ================================================================ 9. hard tests vs PID
s = content_slide("08 / Harder tests", "Much harder tests, against a classic controller",
                  "Once everything passed the normal tests, I wrote harder ones, beyond anything it practised with, and "
                  "wrote them down before seeing any results. I compare with a classic PID controller I tuned by hand, "
                  "with the same built-in rate controller. Our model wins clearly with a heavier drone, weaker motors "
                  "and strong wind, where the PID fails completely. The PID still wins with very long command delays "
                  "and it is more precise: 0.3 cm against 0.9 cm. Overall our model passes 72 to 76 percent of the hard "
                  "tests and the PID 47.")
box(s, 0.6, 1.55, 8.6, 5.2)
text(s, 0.85, 1.72, 8.1, 0.3, "Hard tests: flights that reached the target", size=13, bold=True)
text(s, 0.85, 6.42, 8.1, 0.25, "* motors that take 150 ms to react (normal is about 20 ms)", size=10, color=MUTED)
bar_chart(s, 0.7, 2.05, 8.4, 4.3, ["20% heavier", "Motors at 80%", "Wind 5 m/s", "80 ms delay", "Slow motors*"],
          [("Our model", (100, 97, 100, 58, 33)), ("Our model, delay-trained", (99, 94, 95, 92, 100)),
           ("Classic PID", (18, 0, 0, 100, 100))], [TEAL, NAVY, ORANGE], vmax=115, size=11, label_size=10,
          gap=50, overlap=-5)
box(s, 9.4, 1.55, 3.33, 5.2, fill=PANEL, line=None)
text(s, 9.7, 1.8, 2.8, 0.3, "All hard tests together", size=12, bold=True, color=TEAL)
for i, (num, lab, col) in enumerate([("72–76%", "our model", TEAL), ("47%", "classic PID", ORANGE)]):
    text(s, 9.7, 2.2 + i * 1.3, 2.8, 0.7, num, size=36, bold=True, color=col)
    text(s, 9.7, 2.9 + i * 1.3, 2.8, 0.3, lab, size=13, color=MUTED)
text(s, 9.7, 4.85, 2.8, 1.8,
     [[("Where the PID still wins", {"size": 13, "bold": True})],
      [("Long delays, and precision: 0.3 cm vs our 0.9 cm.", {"size": 13, "color": MUTED})]], spacing=4)

# ================================================================ 10. then vs now
s = content_slide("09 / Summary", "Then vs now",
                  "Putting it together. From the training area, success went from 78 to 100 percent. The typical "
                  "distance from the target went from about 7 cm to under 1 cm. Wind at 2 metres per second went from "
                  "1 to 100 percent. And on the much harder tests it passes 72 to 76 percent, against 47 for the "
                  "hand-tuned PID. Every one of these numbers is an average over 10 training runs.")
pairs = [("Ended within 10 cm", "78%", "100%"), ("Distance from target", "6.9 cm", "0.9 cm"),
         ("Wind 2 m/s", "1%", "100%"), ("Hard tests (new)", "–", "72–76%")]
for i, (lab, a, b) in enumerate(pairs):
    x = 0.6 + i * 3.07
    box(s, x, 1.65, 2.85, 3.9)
    text(s, x + 0.3, 1.9, 2.3, 0.4, lab, size=15, bold=True)
    text(s, x + 0.3, 2.55, 2.3, 0.3, "Nov. 2", size=12, color=MUTED)
    text(s, x + 0.3, 2.85, 2.3, 0.7, a, size=30, bold=True, color=GREY)
    text(s, x + 0.3, 3.75, 2.3, 0.3, "Now", size=12, color=MUTED)
    text(s, x + 0.3, 4.05, 2.3, 0.8, b, size=38, bold=True, color=TEAL)
box(s, 0.6, 5.85, 12.13, 0.85, fill=TEAL_SOFT, line=None)
text(s, 0.9, 5.85, 11.5, 0.85, "Every number is an average over 10 training runs (11 on Nov. 2). Everything is still in simulation.",
     size=15, bold=True, color=TEAL, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

# ================================================================ 11. two versions
s = content_slide("10 / Final models", "Two final versions, one choice to make",
                  "The last runs gave two versions, each confirmed on 10 training runs. One is the most precise, it "
                  "sits under 1 cm from the target and is the best in strong wind. The other practised with longer "
                  "command delays. It is the toughest when commands arrive late or the motors are slow, but it sits "
                  "about 2 cm from the target. Which one is right depends on the real drone: how late its commands "
                  "arrive and how fast its motors react. That is something we can measure in the lab.")
vers = [("Precise version", TEAL, [("Distance from target", "0.9 cm"), ("Wind 6 m/s", "77%"), ("80 ms delay", "58%"),
                                    ("Slow motors", "33%")]),
        ("Tough version", NAVY, [("Distance from target", "2.0 cm"), ("Wind 6 m/s", "36%"), ("80 ms delay", "92%"),
                                  ("Slow motors", "100%")])]
for i, (head, col, kv) in enumerate(vers):
    x = 0.6 + i * 4.15
    box(s, x, 1.65, 3.95, 4.95)
    text(s, x + 0.35, 1.9, 3.3, 0.5, head, size=20, bold=True, color=col)
    for j, (k, v) in enumerate(kv):
        y = 2.65 + j * 0.95
        box(s, x + 0.3, y, 3.35, 0.78, fill=PANEL, line=None)
        text(s, x + 0.55, y + 0.22, 1.9, 0.4, k, size=13, color=MUTED)
        text(s, x + 2.2, y + 0.14, 1.3, 0.5, v, size=20, bold=True, color=col, align=PP_ALIGN.RIGHT)
takeaway(s, 9.0, 1.65, 3.73, 4.95, "The real drone decides",
         ["Both pass 99–100% of the normal tests.",
          "If the real drone’s commands arrive late or its motors are slow, use the tough one. Otherwise the precise one.",
          "We can measure both in the lab."])

# ================================================================ 12. next steps
s = content_slide("11 / Next steps", "Next: try it in the lab",
                  "The next goal is the lab. First, measure the real drone without flying it: how late commands arrive "
                  "over the radio, how fast the motors react, and how much thrust each motor command gives. That tells "
                  "us which version to use. Then, with your approval, short careful test flights. If it does not work, "
                  "I change one thing at a time, check it in simulation, and try again, so we always know what made "
                  "the difference.")
plan = [("Measure the real drone", "No flying: command delay over the radio, how fast the motors react, thrust per command."),
        ("Pick the version", "Precise or tough, depending on what we measure."),
        ("Careful first flights", "Short, safe hover tests in the lab, with your approval."),
        ("If it doesn’t work", "Change one thing at a time, check it in simulation, try again.")]
cols = [NAVY, TEAL, ORANGE, RED]
for i, (h, b) in enumerate(plan):
    y = 1.6 + i * 1.22
    circle(s, 0.6, y + 0.08, 0.55, cols[i], str(i + 1), 16)
    text(s, 1.4, y, 7.3, 1.1, [[(h, {"size": 17, "bold": True})], [(b, {"size": 14, "color": MUTED})]], spacing=3)
qb = box(s, 9.1, 1.6, 3.63, 3.4, fill=NAVY, line=None)
text(s, 9.45, 1.9, 3.0, 3.9,
     [[("Questions for you", {"size": 18, "bold": True, "color": WHITE})],
      [("Can I start the bench measurements on the lab’s Crazyflie?", {"size": 14, "color": WHITE})],
      [("Which version should we try first?", {"size": 14, "color": WHITE})],
      [("What safety setup do you want for the first flights?", {"size": 14, "color": WHITE})]], spacing=12)
box(s, 0.6, 6.25, 12.13, 0.6, fill=TEAL_SOFT, line=None)
text(s, 0.9, 6.25, 11.5, 0.6, "Goal: see if it flies the real Crazyflie, and if not, find out why, one change at a time.",
     size=15, bold=True, color=TEAL, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

prs.core_properties.title = "Weekly Research Update, Nov. 23, 2026"
prs.core_properties.author = "Mounir Zouhari"
prs.save(OUT)
print("wrote", OUT, len(prs.slides), "slides")
