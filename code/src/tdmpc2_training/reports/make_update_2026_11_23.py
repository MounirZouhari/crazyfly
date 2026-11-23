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
from pptx.enum.chart import XL_TICK_LABEL_POSITION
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
s = content_slide("01 / Last time", "Where we were last time",
                  "Last time, the small model was already safe: from the training area it almost never crashed, 0 to 3 "
                  "percent. The problem was precision. 78 percent of flights ended within 10 cm of the target at the end "
                  "of training, 97 percent if we kept its best saved copy, because its precision jumped around between "
                  "saved copies. A typical flight ended about "
                  "7 cm from the target. In a 2 metre per second wind it got "
                  "pushed away from the target, though it still didn't crash, and training it with random wind and weight made it "
                  "less precise, not more. It also sent motor forces, which the real Crazyflie does not accept over "
                  "the radio.")
stats = [("78%", "of flights ended within 10 cm", "end of training (97% with its best copy)", TEAL),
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
                  "flight, which is the next slide. Second, a penalty for jumpy commands: I tried two strengths. It works: "
                  "the commands get five times smoother and it still passes all the normal tests. But the drone got worse "
                  "when commands arrive late or the motors are slow, so it is off in the final model for now. We can turn "
                  "it back on if the real motors need smoother commands. Third, random physics with small ranges plus a command "
                  "delay. That one is in, and with the other changes it now works.")
rows = [("1", "Plot the reward at each step of a flight", "Done", "Next slide. Later training stages earn more reward, sooner.", TEAL),
        ("2", "Add a penalty for jumpy commands", "Done",
         "Works: 5× smoother. Off for now: worse with delays.", ORANGE),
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
SERIES = [("early in training", "100000", GREY), ("middle", "300000", ORANGE), ("finished", "1000000", TEAL)]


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
         ["Each line = one 10 s test flight, flown by the model early, midway and at the end of its training.",
          "First second: it flies in. Higher peak = it arrives faster.",
          "Then it hovers: early ≈ 8 cm from the target, finished ≈ 1 cm. Max 0.011."])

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

# ================================================================ 6. why commands helped
s = content_slide("05 / Is it real?", "Why did changing the commands help so much?",
                  "A jump from 3 to 100 percent looks suspicious, so I checked it. There are three reasons. One: the "
                  "drone's own controller corrects wobbles 500 times a second, ten times faster than the model decides. "
                  "Two: in the lab's simulator, the old turning commands are scaled down a lot, about 1000 times weaker "
                  "than what the real Crazyflie's motors can do, so the old setup was very slow to tilt against wind. Now "
                  "the turning comes from the four motors at their real strength. Three: the model's job is simpler, it "
                  "only says which way to tilt. To make sure it's real: it is the same code, training and 10 seeds, only "
                  "the commands differ; I checked the controller copy against the firmware code with 11 tests; and a "
                  "plain hand-tuned controller using the same drone controller also holds the 2 metre per second wind. "
                  "It is still simulation, so the real drone will be the final check.")
reasons = [("The drone’s own controller is 10× faster",
            "It corrects wobbles 500× per second. The model only decides 50× per second.", ORANGE),
           ("The old setup could barely turn",
            "In the lab’s simulator, the old turning commands were about 1000× weaker than the real motors. "
            "Now turning comes from the 4 motors at their real strength.", RED),
           ("The model’s job is simpler",
            "It only says “tilt this way, this fast”. The balancing is done for it.", TEAL)]
for i, (h, b, col) in enumerate(reasons):
    y = 1.6 + i * 1.72
    box(s, 0.6, y, 7.4, 1.5)
    circle(s, 0.9, y + 0.45, 0.6, col, str(i + 1), 16)
    text(s, 1.8, y + 0.22, 5.95, 1.2, [[(h, {"size": 17, "bold": True})], [(b, {"size": 13.5, "color": MUTED})]],
         spacing=4)
box(s, 8.25, 1.6, 4.48, 4.94, fill=PANEL, line=None)
text(s, 8.55, 1.85, 3.9, 4.6,
     [[("How I checked it’s real", {"size": 16, "bold": True, "color": TEAL})],
      [("Same code, same training, same 10 seeds. Only the commands differ.", {"size": 13.5})],
      [("The controller copy matches the Crazyflie firmware code: 11 checks passed (signs, limits, hover, "
        "40 ms response).", {"size": 13.5})],
      [("A simple hand-tuned controller using the same drone controller also holds the 2 m/s wind: 100%.",
        {"size": 13.5})],
      [("Still simulation: the real drone is the final check.", {"size": 13.5, "bold": True})]], spacing=10)

# ================================================================ 7. many drones
def success_curve(pattern):
    per = defaultdict(lambda: defaultdict(list))
    for f in glob.glob(str(REPO / pattern)):
        for r in csv.DictReader(open(f)):
            if r["test_set"] not in ("train_area", "held_out", "outside"):
                continue
            ok = str(r["crashed"]).lower() not in ("true", "1") and float(r["late_error_m"]) < 0.10
            per[int(float(r["env_steps"]))][f].append(ok)
    return [(s / 1000, 100 * sum(sum(v) / len(v) for v in per[s].values()) / len(per[s])) for s in sorted(per)]


s = content_slide("06 / Faster training", "Many drones practising at once",
                  "To run many more experiments, I let several simulated drones practise at the same time. There is "
                  "still one model: it flies all of them, each one gets its own physics, and everything they experience "
                  "goes into one shared memory it learns from. With 32 drones, one training run takes about 1 hour "
                  "instead of 3.5. On the right, the check flights flown during training. The model from last time, practising "
                  "with one drone, went up and down and never settled. The new model, practising with 32 drones, gets "
                  "to 100 percent by about 225 thousand steps on all 10 runs, and stays there. To be fair, that "
                  "steadiness comes from the whole recipe, the new commands and slowing the learning at the end, not "
                  "only from the drones. What the drones give is the speed, without losing any quality.")
text(s, 0.6, 1.4, 12.1, 0.35,
     [[("How it works: ", {"bold": True, "color": INK}),
       ("one model flies 32 drones at once, each with its own physics, all learning from one shared memory.",
        {"color": MUTED})]], size=14)
box(s, 0.6, 1.95, 3.6, 4.8, fill=PANEL, line=None)
text(s, 0.9, 2.2, 3.0, 0.3, "Time for one training run", size=13, bold=True)
text(s, 0.9, 2.75, 3.0, 0.7, "3.5 h", size=40, bold=True, color=GREY)
text(s, 0.9, 3.5, 3.0, 0.3, "1 drone", size=13, color=MUTED)
text(s, 0.9, 4.2, 3.0, 0.7, "1 h", size=48, bold=True, color=TEAL)
text(s, 0.9, 5.05, 3.0, 0.3, "32 drones at once", size=13, color=MUTED)
text(s, 0.9, 5.75, 3.0, 0.6, "3.5× faster, so many more experiments", size=13, bold=True, color=INK)
box(s, 4.45, 1.95, 8.28, 4.8)
text(s, 4.7, 2.1, 7.8, 0.3, "Check flights within 10 cm during training (average of all runs)", size=13, bold=True)
cd = XyChartData()
for name, pattern in (("Last time (1 drone, 11 runs)", "outputs/batch2/random_start_small_1M/seed_*/learning_curve.csv"),
                      ("Now (32 drones, 10 runs)", "outputs/batch3/w6_combo_nofix/seed_*/learning_curve.csv")):
    ser = cd.add_series(name)
    for xk, yv in success_curve(pattern):
        ser.add_data_point(xk, yv)
gf = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS, Inches(4.55), Inches(2.4), Inches(8.08),
                        Inches(3.85), cd)
ch = gf.chart
style_chart(ch, legend=True, size=11)
ch.value_axis.minimum_scale, ch.value_axis.maximum_scale = 0, 100
ch.value_axis.tick_labels.number_format = '0"%"'
ch.value_axis.tick_labels.number_format_is_linked = False
ch.category_axis.minimum_scale, ch.category_axis.maximum_scale = 0, 1000
ch.category_axis.major_unit = 200
for ser, col in zip(ch.plots[0].series, (GREY, TEAL)):
    ser.format.line.color.rgb = col
    ser.format.line.width = Pt(2.5)
    ser.smooth = False
    ser.marker.style = XL_MARKER_STYLE.NONE
text(s, 4.7, 6.3, 7.8, 0.3, "practice steps (thousands)  ·  before: up and down  ·  now: 100% from 225k, all runs",
     size=12, color=MUTED, align=PP_ALIGN.CENTER)

# ================================================================ 8. random physics before / after
s = content_slide("07 / Random physics", "Random physics in practice: before vs after",
                  "This is the domain randomisation you asked for. Same model, same training, 5 runs each, the only "
                  "difference is whether the physics changes a little in every practice flight. With random weight, "
                  "motor strength and command delay, the model roughly triples its success on those tests. Wind is the "
                  "exception: it only practised with wind up to 1 metre per second here, so wind didn't improve. "
                  "Practising with wind up to 3 later fixed that. These are end-of-training numbers from the older setup, "
                  "before the forgetting was fixed, so the absolute numbers are low: what matters is the difference. "
                  "Last time random physics hurt because the ranges were too wide and the model had no memory of the "
                  "last few steps. Now the ranges start small and it remembers the last 5 steps.")
box(s, 0.6, 1.55, 8.6, 5.2)
text(s, 0.85, 1.72, 8.1, 0.3, "Flights within 10 cm, same model with and without random physics (5 runs each)",
     size=13, bold=True)
bar_chart(s, 0.7, 2.05, 8.4, 4.6, ["No change", "+15% weight", "−10% motors", "40 ms delay", "Gust 2 m/s", "Wind 1 m/s"],
          [("Without random physics", (26, 22, 22, 21, 24, 39)), ("With random physics", (68, 58, 61, 67, 69, 36))],
          [GREY, TEAL], vmax=100, size=11, label_size=10)
takeaway(s, 9.4, 1.55, 3.33, 5.2, "About 3× better on weight, motors and delay",
         ["Wind didn’t improve: it only practised up to 1 m/s. Practising up to 3 m/s fixed that later.",
          "Why it works now: small ranges, a delay in practice, and memory of the last 5 steps."])

# ================================================================ 9. settings that helped
s = content_slide("08 / Settings", "Other settings that helped",
                  "After that I changed one setting at a time, 5 runs each, and measured the change on the hard tests. "
                  "Slowing the learning down at the end mattered most: without it, runs drift and some collapse. Then a "
                  "bigger network, practising in wind up to 3 metres per second, 32 drones at once, slightly wider "
                  "random physics and a more decisive planner each added 6 to 10 points. The penalty for jumpy commands "
                  "and training twice as long didn't help. Putting the helpful ones together took the hard tests from "
                  "51 to 72 percent.")
rows = [("Slowing learning at the end", 14), ("Bigger network (512)", 10), ("Practise in wind up to 3 m/s", 9),
        ("32 drones at once (more variety)", 9), ("Slightly wider random physics", 8), ("More decisive planner", 6),
        ("Penalty for jumpy commands", -2), ("Training twice as long", 0)]
cd = CategoryChartData()
cd.categories = [r[0] for r in rows]
cd.add_series("points", [r[1] for r in rows])
box(s, 0.6, 1.55, 8.6, 5.2)
text(s, 0.85, 1.72, 8.1, 0.3, "Change on the hard tests, one setting at a time (points, 5 runs each)", size=13, bold=True)
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.7), Inches(2.05), Inches(8.4), Inches(4.6), cd)
ch = gf.chart
style_chart(ch, legend=False, size=12)
ch.has_title = False
ch.category_axis.reverse_order = True
ch.category_axis.tick_label_position = XL_TICK_LABEL_POSITION.LOW
ch.value_axis.minimum_scale, ch.value_axis.maximum_scale = -5, 16
ch.value_axis.tick_labels.number_format = '+0;-0;0'
ch.value_axis.tick_labels.number_format_is_linked = False
pl = ch.plots[0]
pl.gap_width = 45
pl.has_data_labels = True
pl.data_labels.number_format = '+0;-0;0'
pl.data_labels.number_format_is_linked = False
pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
pl.data_labels.font.size = Pt(12)
pl.data_labels.font.bold = True
pl.data_labels.font.color.rgb = INK
for i, (_, v) in enumerate(rows):
    pt = pl.series[0].points[i]
    pt.format.fill.solid()
    pt.format.fill.fore_color.rgb = TEAL if v > 0 else GREY
box(s, 9.4, 1.55, 3.33, 5.2, fill=PANEL, line=None)
text(s, 9.7, 1.8, 2.8, 0.3, "All the helpful ones together", size=12, bold=True, color=TEAL)
text(s, 9.7, 2.25, 2.8, 0.5, "new commands only", size=13, color=MUTED)
text(s, 9.7, 2.6, 2.8, 0.7, "51%", size=36, bold=True, color=GREY)
text(s, 9.7, 3.45, 2.8, 0.5, "all together", size=13, color=MUTED)
text(s, 9.7, 3.8, 2.8, 0.7, "72%", size=40, bold=True, color=TEAL)
text(s, 9.7, 4.85, 2.8, 1.7, "of the hard tests passed. Grey bars: tried, didn’t help, left out.", size=13, color=MUTED)

# ================================================================ 10. range problem fixed
s = content_slide("09 / The problem from last time", "Wind, weight and delay: then vs now",
                  "This is the problem from last time, on the same tests. Last time, extra weight, weaker motors "
                  "and delay were fine, but wind of 2 metres per second pushed the model away from the target. Now every "
                  "one of these tests is at 100 percent, including wind of 3 and 4 metres per second. 4 is stronger "
                  "than anything it practised with.")
box(s, 0.6, 1.55, 8.6, 5.2)
text(s, 0.85, 1.72, 8.1, 0.3, "Flights within 10 cm (same tests as last time, 50 starts each)", size=13, bold=True)
bar_chart(s, 0.7, 2.05, 8.4, 4.6, ["No change", "+15% weight", "−10% motors", "40 ms delay", "Wind 1 m/s", "Wind 2 m/s"],
          [("Last time", (77, 72, 73, 76, 60, 1)), ("Now", (100, 100, 100, 100, 100, 100))],
          [GREY, TEAL], vmax=115, size=11, label_size=10)
takeaway(s, 9.4, 1.55, 3.33, 5.2, "The wind limit is gone",
         ["Wind 3 and 4 m/s: 100% too, even though it only practised up to 3.",
          "Same tests, same 50 starts as last time."])

# ================================================================ 11. hard tests vs PID
s = content_slide("10 / Harder tests", "Much harder tests, against a classic controller",
                  "Once everything passed the normal tests, I wrote harder ones, beyond anything it practised with, and "
                  "wrote them down before seeing any results. I compare with a classic PID controller I tuned by hand, "
                  "using the same drone controller. Our model wins clearly with a heavier drone, weaker motors and "
                  "strong wind, where the PID fails completely. The PID still wins when commands arrive very late or "
                  "the motors are very slow, and it is more precise: 0.3 cm against 0.9 cm. Overall our model passes 72 "
                  "percent of the hard tests and the PID 47.")
box(s, 0.6, 1.55, 8.6, 5.2)
text(s, 0.85, 1.72, 8.1, 0.3, "Hard tests: flights within 10 cm", size=13, bold=True)
bar_chart(s, 0.7, 2.05, 8.4, 4.3, ["20% heavier", "Motors at 80%", "Wind 5 m/s", "80 ms delay", "Slow motors*"],
          [("Our model", (100, 97, 100, 58, 33)), ("Classic PID", (18, 0, 0, 100, 100))], [TEAL, ORANGE],
          vmax=115, size=11, label_size=11)
text(s, 0.85, 6.42, 8.1, 0.25, "* motors that take 150 ms to react (normal is about 20 ms)", size=10, color=MUTED)
box(s, 9.4, 1.55, 3.33, 5.2, fill=PANEL, line=None)
text(s, 9.7, 1.8, 2.8, 0.3, "All hard tests together", size=12, bold=True, color=TEAL)
for i, (num, lab, col) in enumerate([("72%", "our model", TEAL), ("47%", "classic PID", ORANGE)]):
    text(s, 9.7, 2.2 + i * 1.3, 2.8, 0.7, num, size=36, bold=True, color=col)
    text(s, 9.7, 2.9 + i * 1.3, 2.8, 0.3, lab, size=13, color=MUTED)
text(s, 9.7, 4.85, 2.8, 1.8,
     [[("Where the PID still wins", {"size": 13, "bold": True})],
      [("Very late commands, very slow motors, and precision: 0.3 cm vs our 0.9 cm.", {"size": 13, "color": MUTED})]],
     spacing=4)

# ================================================================ 12. then vs now
s = content_slide("11 / Summary", "Then vs now",
                  "Putting it together. From the training area, flights ending within 10 cm went from 78 to 100 "
                  "percent at the end of training. Last time we had to pick the best saved copy to get 97; now the "
                  "end-of-training copy is already at 100, no picking needed. The typical distance from the target went from about 7 cm to under 1 cm. Wind at 2 metres "
                  "per second went from 1 to 100 percent. And on the much harder tests it passes 72 percent, against 47 "
                  "for the hand-tuned PID.")
pairs = [("Ended within 10 cm", "78%", "100%"), ("Distance from target", "6.9 cm", "0.9 cm"),
         ("Wind 2 m/s", "1%", "100%"), ("Hard tests (new)", "–", "72%")]
for i, (lab, a, b) in enumerate(pairs):
    x = 0.6 + i * 3.07
    box(s, x, 1.65, 2.85, 3.9)
    text(s, x + 0.3, 1.9, 2.3, 0.4, lab, size=15, bold=True)
    text(s, x + 0.3, 2.55, 2.3, 0.3, "Last time", size=12, color=MUTED)
    text(s, x + 0.3, 2.85, 2.3, 0.7, a, size=30, bold=True, color=GREY)
    text(s, x + 0.3, 3.75, 2.3, 0.3, "Now", size=12, color=MUTED)
    text(s, x + 0.3, 4.05, 2.3, 0.8, b, size=38, bold=True, color=TEAL)
box(s, 0.6, 5.85, 12.13, 0.85, fill=TEAL_SOFT, line=None)
text(s, 0.9, 5.85, 11.5, 0.85,
     "Every number is an average over 10 training runs (11 last time). Everything is still in simulation.",
     size=15, bold=True, color=TEAL, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

# ================================================================ 13. the model for the lab
s = content_slide("12 / The model for the lab", "The model we’re taking to the lab",
                  "This is the model I propose for the lab, and its main settings. It sends thrust and turn speed through "
                  "the Crazyflie's own controller. The network is 512 wide and remembers the last 5 steps. It plans with "
                  "128 candidate plans, 3 steps ahead. It trained for 1 million steps with 32 drones at once, about 1.2 "
                  "hours, with the learning slowed down over the second half. In practice, the physics changed in every "
                  "flight: weight plus or minus 15 percent, motors plus or minus 10, motor reaction 10 to 50 ms, command "
                  "delay up to 40 ms and wind up to 3 metres per second. The reward is the lab's reward, unchanged. "
                  "On all 10 training runs it passes 100 percent of the normal tests. If the lab shows much longer "
                  "delays, I also have a run trained with longer delays as a backup.")
params = [("Commands", "Thrust + turn speed (up to 2 rad/s), through the Crazyflie’s own controller", NAVY),
          ("Model", "Network size 512, remembers the last 5 steps", TEAL),
          ("Planner", "128 candidate plans, 3 steps ahead, 3 rounds, more decisive (temperature 0.5)", TEAL),
          ("Training", "1M steps, 32 drones at once (~1.2 h), learning slowed over the second half", NAVY),
          ("Random physics", "Weight ±15%, motors ±10%, motor reaction 10–50 ms, delay 0–40 ms, wind 0–3 m/s",
           ORANGE),
          ("Reward", "The lab’s reward, unchanged. No penalty, no bonus.", MUTED)]
for i, (h, b, col) in enumerate(params):
    cx = 0.6 + (i % 2) * 4.2
    cy = 1.55 + (i // 2) * 1.75
    box(s, cx, cy, 4.0, 1.55)
    text(s, cx + 0.3, cy + 0.22, 3.4, 1.2, [[(h, {"size": 15, "bold": True, "color": col})],
                                            [(b, {"size": 13, "color": MUTED})]], spacing=4)
box(s, 9.1, 1.55, 3.63, 5.05, fill=NAVY, line=None)
text(s, 9.45, 1.8, 3.0, 4.7,
     [[("How it does", {"size": 16, "bold": True, "color": WHITE})],
      [("100%", {"size": 30, "bold": True, "color": WHITE})],
      [("normal tests, all 10 runs", {"size": 12, "color": RGBColor(0xCA, 0xD5, 0xDF)})],
      [("0.9 cm", {"size": 30, "bold": True, "color": WHITE})],
      [("from the target", {"size": 12, "color": RGBColor(0xCA, 0xD5, 0xDF)})],
      [("72%", {"size": 30, "bold": True, "color": WHITE})],
      [("hard tests (PID: 47%)", {"size": 12, "color": RGBColor(0xCA, 0xD5, 0xDF)})]], spacing=2)

# ================================================================ 14. next steps
s = content_slide("13 / Next steps", "Next: try it in the lab",
                  "The next goal is the lab. First, measure the real drone without flying it: how late commands arrive "
                  "over the radio, how fast the motors react, and how much thrust each motor command gives. Then check "
                  "those numbers are inside what the model practised with. Then, with your approval, short careful test "
                  "flights. If it does not work, I change one thing at a time, check it in simulation, and try again, so "
                  "we always know what made the difference.")
plan = [("Measure the real drone", "No flying: command delay over the radio, how fast the motors react, thrust per command."),
        ("Check it’s inside what it practised", "Delay up to 40 ms, motor reaction 10–50 ms, weight and motors within range."),
        ("Careful first flights", "Short, safe hover tests in the lab, with your approval."),
        ("If it doesn’t work", "Change one thing at a time, check it in simulation, try again.")]
cols = [NAVY, TEAL, ORANGE, RED]
for i, (h, b) in enumerate(plan):
    y = 1.6 + i * 1.22
    circle(s, 0.6, y + 0.08, 0.55, cols[i], str(i + 1), 16)
    text(s, 1.4, y, 7.3, 1.1, [[(h, {"size": 17, "bold": True})], [(b, {"size": 14, "color": MUTED})]], spacing=3)
qb = box(s, 9.1, 1.6, 3.63, 3.4, fill=NAVY, line=None)
text(s, 9.45, 1.9, 3.0, 3.0,
     [[("Questions for you", {"size": 18, "bold": True, "color": WHITE})],
      [("Can I start the bench measurements on the lab’s Crazyflie?", {"size": 14, "color": WHITE})],
      [("What safety setup do you want for the first flights?", {"size": 14, "color": WHITE})],
      [("Anything you want changed before the lab?", {"size": 14, "color": WHITE})]], spacing=12)
box(s, 0.6, 6.25, 12.13, 0.6, fill=TEAL_SOFT, line=None)
text(s, 0.9, 6.25, 11.5, 0.6, "Goal: see if it flies the real Crazyflie, and if not, find out why, one change at a time.",
     size=15, bold=True, color=TEAL, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

prs.core_properties.title = "Weekly Research Update, Nov. 23, 2026"
prs.core_properties.author = "Mounir Zouhari"
prs.save(OUT)
print("wrote", OUT, len(prs.slides), "slides")
