"""Figures for BATCH3_EXPLAINED.pdf (numbers copied from analyze_wave4.py / analyze_stress.py /
analyze_parallel.py / analyze_fixabl.py outputs of Nov 23, 2026; see RESEARCH_LOG.md).

    PYTHONPATH=<dir with matplotlib> python3 code/src/tdmpc2_training/reports/make_batch3_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
INK, GREY, BLUE, ORANGE, GREEN, RED = "#1f2933", "#9aa5b1", "#1f6f8b", "#d9822b", "#2f855a", "#c53030"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GREY,
                     "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)


def bars(ax, labels, values, colors, fmt="{:.0f}", horizontal=False):
    if horizontal:
        b = ax.barh(labels, values, color=colors)
        for r, v in zip(b, values):
            ax.text(r.get_width() + max(values) * 0.01, r.get_y() + r.get_height() / 2, fmt.format(v),
                    va="center", fontsize=9)
        ax.invert_yaxis()
    else:
        b = ax.bar(labels, values, color=colors)
        for r, v in zip(b, values):
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + max(values) * 0.01, fmt.format(v),
                    ha="center", va="bottom", fontsize=9)


# 1. The whole story: Thursday -> now, two measures.
labels = ["Thursday\n(wave 3)", "Wave 4\n(rate)", "Wave 6\nbest", "Wave 8\nbest",
          "Hand-tuned\nPID"]
cols = [GREY, BLUE, GREEN, GREEN, ORANGE]
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
bars(a, labels, [27, 54, 80, 79, 43], cols, "{:.0f}%")
a.set_title("Hard (stress) tests passed\n(the ones every controller can take; higher = better)", fontsize=10)
a.set_ylim(0, 100)
a.tick_params(axis="x", labelsize=8)
bars(b, labels, [3.1, 1.6, 0.92, 1.99, 0.28], cols, "{:.2g} cm")
b.set_title("Distance from the target while hovering\n(lower = better)", fontsize=10)
b.tick_params(axis="x", labelsize=8)
save(fig, "b3x_story.png")

# 2. Wave 3: best vs final snapshot.
labels = ["width 256", "+ fixes", "+ DR", "+ DR + fixes", "+ DR + fixes\n+ LR decay"]
best = [(72 + 53 + 44) / 3, (100 + 94 + 79) / 3, (100 + 95 + 90) / 3, (90 + 95 + 72) / 3, (100 + 100 + 89) / 3]
final = [(27 + 26 + 23) / 3, (62 + 66 + 45) / 3, (66 + 44 + 74) / 3, (71 + 61 + 58) / 3, (93 + 100 + 79) / 3]
fig, ax = plt.subplots(figsize=(8.5, 3.6))
x = range(len(labels))
ax.bar([i - 0.2 for i in x], best, 0.4, color=GREY, label="best moment in training")
ax.bar([i + 0.2 for i in x], final, 0.4, color=BLUE, label="end of training")
for i, (p, q) in enumerate(zip(best, final)):
    ax.text(i - 0.2, p + 1, f"{p:.0f}", ha="center", fontsize=8)
    ax.text(i + 0.2, q + 1, f"{q:.0f}", ha="center", fontsize=8)
ax.set_xticks(list(x), labels, fontsize=8.5)
ax.set_ylabel("normal tests passed (%)")
ax.set_ylim(0, 110)
ax.legend(frameon=False, fontsize=8.5, loc="upper left")
ax.set_title("Wave 3 (16 drones at once): slowing the learning at the end (LR decay) stops the forgetting",
             fontsize=10)
save(fig, "b3x_wave3.png")

# 3. Parallel sweep: hours per 1M steps.
n = [1, 2, 4, 8, 16, 32, 64, 128]
h = [3.51, 2.15, 1.64, 1.29, 1.00, 0.93, 0.90, 0.92]
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(n, h, "o-", color=BLUE)
for xi, yi in zip(n, h):
    ax.text(xi, yi + 0.12, f"{yi:.2f} h", ha="center", fontsize=8)
ax.set_xscale("log", base=2)
ax.set_xticks(n, [str(i) for i in n])
ax.set_xlabel("drones practising at the same time")
ax.set_ylabel("hours for 1 million steps")
ax.set_ylim(0, 4.1)
ax.set_title("Wave 2: more drones at once = faster, until about 16-32 drones", fontsize=10)
save(fig, "b3x_parallel.png")

# 4. Wave 4: torque vs rate.
labels = ["normal tests\n(end of training)", "steady wind\n2 m/s", "gust\n6 m/s", "everything at once\n(combined 2)"]
torque, rate = [90, 3, 15, 8], [99.7, 100, 100, 77]
fig, ax = plt.subplots(figsize=(8, 3.4))
x = range(len(labels))
ax.bar([i - 0.2 for i in x], torque, 0.4, color=GREY, label="torque commands (old way)")
ax.bar([i + 0.2 for i in x], rate, 0.4, color=BLUE, label="rate commands (new way)")
for i, (p, q) in enumerate(zip(torque, rate)):
    ax.text(i - 0.2, p + 1.5, f"{p:.0f}%", ha="center", fontsize=8.5)
    ax.text(i + 0.2, q + 1.5, f"{q:.0f}%", ha="center", fontsize=8.5)
ax.set_xticks(list(x), labels, fontsize=9)
ax.set_ylim(0, 115)
ax.set_ylabel("flights passed (%)")
ax.legend(frameon=False, fontsize=8.5, loc="upper right")
ax.set_title("Wave 4: same brain, same training, only the way it talks to the drone changed (10 seeds each)",
             fontsize=10)
save(fig, "b3x_wave4.png")


def effects(name, title, rows, xlabel, size=(8, 4.2)):
    fig, ax = plt.subplots(figsize=size)
    labels = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    lo = [r[1] - r[2] for r in rows]
    hi = [r[3] - r[1] for r in rows]
    cols = [GREEN if r[2] > 0 else (RED if r[3] < 0 else GREY) for r in rows]
    y = range(len(rows))
    ax.barh(list(y), vals, color=cols, xerr=[lo, hi], ecolor=INK, capsize=3)
    ax.set_yticks(list(y), labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=10)
    save(fig, name)


# 5. Wave 5 (+ wave 4 side arms): one change at a time, stress score vs rate + inner-loop DR.
effects("b3x_wave5.png",
        "Waves 4-5: one change at a time (5 seeds each)\n"
        "green = surely helps, red = surely hurts, grey = can't tell",
        [("bigger brain (width 512)", 10, 6, 13), ("32 drones at once", 9, 4, 13), ("practise in wind 0-3 m/s", 9, 5, 14),
         ("no fixes", 8, 5, 12), ("wider random physics", 8, 2, 14), ("gentler rates (±1 rad/s)", 7, 1, 13),
         ("more learning per step (utd 2)", 6, 1, 12), ("bolder planner (temperature 0.5)", 6, 2, 9),
         ("smaller brain (width 128)", 6, 0, 12), ("batch 256", 5, 2, 8), ("practise in wind 0-2 m/s", 5, 2, 9),
         ("bigger planner (256x4)", 4, -3, 11), ("width 384", 2, -2, 6), ("plan further (horizon 5)", 2, -8, 10),
         ("2M steps", 0, -4, 4), ("smoothness 0.0003", 0, -6, 5), ("smoothness 0.001", -2, -7, 2),
         ("wild rates (±4 rad/s)", -9, -30, 5), ("no LR decay", -14, -29, -1)],
        "change in stress score (points) vs the wave-4 model, with 95% range", size=(8, 5.6))

# 6. Fix ablation.
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
names = ["obs (see last command)", "drop (no dropout)", "ent (entropy)", "eps (Adam eps)", "cont (crash prediction)",
         "fresh (fresh plan)"]
alone = [2, -7, 8, -1, 27, 0]
allbut = [14, 1, 5, 33, 6, 2]
a.barh(names, alone, color=BLUE)
a.axvline(0, color=INK, lw=0.8)
a.set_title("Add ONE fix to a model with none\n(vs no fixes: 25%)", fontsize=9.5)
a.invert_yaxis()
b.barh(names, allbut, color=ORANGE)
b.axvline(0, color=INK, lw=0.8)
b.set_title("Remove ONE fix from a model with all\n(how much is lost; all fixes: 57%)", fontsize=9.5)
for ax, v in ((a, alone), (b, allbut)):
    for i, val in enumerate(v):
        ax.text(val + (1 if val >= 0 else -1), i, f"{val:+d}", va="center", ha="left" if val >= 0 else "right",
                fontsize=8)
    ax.set_xlabel("points of normal-test success (end of training)")
save(fig, "b3x_fixabl.png")

# 7. Wave 7: add one fix back.
effects("b3x_wave7.png", "Wave 7: changes to the wave-7 starting recipe (stress score, 95% range)",
        [("+ obs fix", 11, 6, 16), ("slower motors in training", 9, 3, 15), ("+ ent fix", 4, -1, 9),
         ("delays 0-3 in training", 4, -2, 10), ("+ cont fix", 3, -3, 9), ("+ drop fix", 2, -6, 10),
         ("+ fresh fix", 0, -7, 7), ("+ eps fix", -1, -9, 6)],
        "change in stress score (points)", size=(8, 3.4))

# 8. Final comparison per condition.
conds = ["delay 3", "delay 4", "motor lag\n150 ms", "motor lag\n200 ms", "wind\n5 m/s", "wind\n6 m/s", "gust\n12 m/s",
         "mass\nx1.3", "combined 2"]
w6 = [99, 58, 33, 0, 100, 77, 29, 56, 99]
w8 = [99, 92, 100, 46, 95, 36, 31, 51, 93]
pid = [100, 100, 100, 0, 0, 0, 0, 0, 0]
fig, ax = plt.subplots(figsize=(10, 3.6))
x = range(len(conds))
for off, v, c, lab in ((-0.27, w6, GREEN, "wave 6 best (precise)"), (0, w8, BLUE, "wave 8 delay-trained (tough)"),
                       (0.27, pid, ORANGE, "hand-tuned PID")):
    ax.bar([i + off for i in x], v, 0.27, color=c, label=lab)
ax.set_xticks(list(x), conds, fontsize=8.5)
ax.set_ylabel("flights passed (%)")
ax.set_ylim(0, 112)
ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
save(fig, "b3x_final.png")
print("figures written to", OUT)
