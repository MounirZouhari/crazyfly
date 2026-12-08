"""Results figures for the wave-9 report, from analyse_b9.py's per-seed CSVs (outputs/batch3_w9/analysis).
Mean over seeds with a 95 % bootstrap interval (thin bar)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
A = REPO / "outputs/batch3_w9/analysis"
FIG = HERE / "fig"
BLUE, ORANGE, AQUA, GRAY, VIOLET = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#6a4ce2"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlecolor": TEXT, "axes.titlelocation": "left",
    "figure.dpi": 160, "savefig.bbox": "tight",
})
ARMS = [("w4_rate_idr_nofix", "model flown on Dec 7", GRAY), ("w9_lag4", "new: delay 0–4", BLUE),
        ("w9_lag8", "new: delay 0–8", AQUA), ("w9_follow_lag4", "new: follow, delay 0–4", ORANGE),
        ("w9_follow_lag8", "new: follow, delay 0–8", VIOLET)]
RNG = np.random.default_rng(0)


def mean_ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    b = RNG.choice(x, (5000, len(x))).mean(axis=1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def seed_score(e, c):
    """One flight-set score per seed: median error, crashed flights count as 50 cm."""
    e = np.where(np.isfinite(e), np.minimum(e, 50.0), 50.0)
    return e * (1 - c) + 50 * c


# R1: hover error vs delay ----------------------------------------------------------------------------------
real = pd.read_csv(A / "per_seed_stress_real.csv")
fig, ax = plt.subplots(figsize=(8.2, 3.3))
delays = [0, 3, 4, 5, 6, 8]
for k, (arm, name, color) in enumerate(ARMS):
    ys, los, his, crash = [], [], [], []
    for L in delays:
        d = real[(real.arm == arm) & (((real.disturbance == "none") & (L == 0)) |
                                      ((real.disturbance == "real") & (real.strength == float(L))))]
        m, lo, hi = mean_ci(seed_score(d.late_cm.values, d.crash.values))
        ys.append(m), los.append(lo), his.append(hi), crash.append(d.crash.mean() if len(d) else np.nan)
    x = np.array(delays) + (k - 2) * 0.07
    ax.errorbar(x, ys, yerr=[np.array(ys) - los, np.array(his) - ys], color=color, lw=2, elinewidth=1,
                capsize=0, marker="o", ms=5, mec="white", mew=1.2, label=name)
ax.axvspan(2.5, 4.5, color=ORANGE, alpha=0.10, lw=0, zorder=0)
ax.text(3.5, 47, "real drone\n(3–4 steps)", ha="center", va="top", color=TEXT, fontsize=8)
ax.set_xticks(delays, ["none", "3\n60 ms", "4\n80 ms", "5\n100 ms", "6\n120 ms", "8\n160 ms"])
ax.set_xlabel("command delay in the test (steps)")
ax.set_ylabel("hover error (cm)")
ax.set_ylim(0, 52)
ax.set_title("Hovering under delay: the new models stay within 2 cm where the flown one is at 7–15 cm")
ax.legend(loc="upper left", fontsize=8)
ax.text(7.2, 51.5, "a crashed flight counts as 50 cm", color=TEXT2, fontsize=7.5, ha="right")
fig.savefig(FIG / "r1_delay_curve.png")
plt.close(fig)

# R2: following error vs target motion at the best-estimate real delay ----------------------------------------
fol = pd.read_csv(A / "per_seed_follow.csv")
motions = [("still", "still"), ("line_0.5", "line\n0.5 m/s"), ("circle_0.5", "circle\n0.5 m/s"),
           ("random_0.5", "random\n0.5 m/s"), ("line_1.0", "line\n1 m/s"), ("random_1.0", "random\n1 m/s"),
           ("circle_1.0", "circle\n1 m/s")]
fig, ax = plt.subplots(figsize=(8.2, 3.2))
for k, (arm, name, color) in enumerate(ARMS):
    ys, los, his = [], [], []
    for mo, _ in motions:
        d = fol[(fol.arm == arm) & (fol.env == "real_est") & (fol.motion == mo)]
        m, lo, hi = mean_ci(seed_score(d.median_late_cm.astype(float).values, d.crash.astype(float).values))
        ys.append(m), los.append(lo), his.append(hi)
    x = np.arange(len(motions)) + (k - 2) * 0.13
    ax.errorbar(x, ys, yerr=[np.array(ys) - los, np.array(his) - ys], color=color, lw=0, elinewidth=1.2,
                marker="o", ms=6, mec="white", mew=1.2, label=name)
ax.set_xticks(range(len(motions)), [m[1] for m in motions])
ax.set_ylabel("distance to the target (cm)")
ax.set_title("Following a moving target at the real drone's delay (3 steps)")
ax.legend(loc="upper left", fontsize=8)
fig.savefig(FIG / "r2_follow.png")
plt.close(fig)
print("results figures in", FIG)
