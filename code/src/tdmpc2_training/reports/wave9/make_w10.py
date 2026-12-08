"""Wave-10 figures for the report: did more varied, faster practice targets (w10_mix), or the target's
acceleration as an extra input (w10_mix_acc), fix following fast targets? And does aiming ahead of or
behind the target at test time (follow_eval --lead) help? Reads every seed's follow_plan64x2*/conditions.csv
under outputs/batch3_w9; writes fig/r3_w10_follow.png, fig/r4_lead.png and outputs/batch3_w9/analysis/lead_follow.csv.
Mean over the 11 seeds, 95 % bootstrap interval (thin bar); a crashed flight counts as 50 cm."""
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
D = REPO / "outputs/batch3_w9"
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
RNG = np.random.default_rng(0)


def mean_ci(x):
    x = np.asarray(x, float)
    b = RNG.choice(x, (5000, len(x))).mean(axis=1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def load():
    rows = []
    for arm in ["w9_lag4", "w9_follow_lag4", "w10_mix", "w10_mix_acc"]:
        for f in glob.glob(str(D / arm / "seed_*/follow_plan64x2*/conditions.csv")):
            d = pd.read_csv(f)
            folder = Path(f).parent.name
            d["lead"] = float(folder.split("lead")[1]) if "lead" in folder else 0.0
            d["arm"] = arm
            rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    d["cm"] = np.where(d.crash > 0.5, 50.0, d.median_late_cm.fillna(50.0).clip(upper=50.0))
    return d


d = load()

# R3: wave 10 vs the wave-9 follow model, by target motion, at the best-estimate real delay ------------------
ARMS = [("w9_follow_lag4", "wave 9 follow model (in the flight pack)", ORANGE),
        ("w10_mix", "wave 10: faster, more varied practice targets", BLUE),
        ("w10_mix_acc", "wave 10: same + target acceleration as input", VIOLET)]
motions = [("still", "still"), ("line_0.5", "line\n0.5"), ("circle_0.5", "circle\n0.5"), ("eight_0.5", "eight*\n0.5"),
           ("line_1.0", "line\n1.0"), ("random_1.0", "random\n1.0"), ("eight_1.0", "eight*\n1.0"),
           ("circle_1.0", "circle\n1.0")]
fig, ax = plt.subplots(figsize=(8.2, 3.3))
for k, (arm, name, color) in enumerate(ARMS):
    ys, los, his = [], [], []
    for mo, _ in motions:
        s = d[(d.arm == arm) & (d.lead == 0) & (d.env == "real_est") & (d.motion == mo)]
        m, lo, hi = mean_ci(s.cm.values)
        ys.append(m), los.append(lo), his.append(hi)
    x = np.arange(len(motions)) + (k - 1) * 0.18
    ax.errorbar(x, ys, yerr=[np.array(ys) - los, np.array(his) - ys], color=color, lw=0, elinewidth=1.2,
                marker="o", ms=6, mec="white", mew=1.2, label=name)
ax.axvspan(3.5, 7.5, color=GRAY, alpha=0.08, lw=0, zorder=0)
ax.set_xticks(range(len(motions)), [m[1] for m in motions])
ax.set_xlabel("target motion, speed in m/s   (* figure eight: never practised by any model)")
ax.set_ylabel("distance to the target (cm)")
ax.set_title("Wave 10 did not fix fast targets: same or worse than the wave-9 follow model")
ax.legend(loc="upper left", fontsize=8)
fig.savefig(FIG / "r3_w10_follow.png")
plt.close(fig)

# R4: aiming ahead (+) or behind (-) of the target at test time ---------------------------------------------
LEAD_ARMS = [("w9_follow_lag4", "wave 9 follow model", ORANGE), ("w10_mix", "wave 10 mix", BLUE),
             ("w9_lag4", "Delay 4 (hover model)", AQUA)]
mov = d[(d.motion != "still") & d.env.isin(["real_est", "real", "real_wind"])]
table = []
fig, ax = plt.subplots(figsize=(8.2, 3.0))
for arm, name, color in LEAD_ARMS:
    per_seed = mov[mov.arm == arm].groupby(["lead", "seed"]).cm.mean().unstack(0)
    leads = sorted(per_seed.columns)
    ys, los, his = [], [], []
    for L in leads:
        m, lo, hi = mean_ci(per_seed[L].values)
        diff = per_seed[L].values - per_seed[0.0].values
        dm, dlo, dhi = mean_ci(diff)
        table.append({"arm": arm, "lead_s": L, "seeds": len(per_seed), "moving_cm": round(m, 2),
                      "diff_vs_no_lead_cm": round(dm, 2), "diff_lo": round(dlo, 2), "diff_hi": round(dhi, 2)})
        ys.append(m), los.append(lo), his.append(hi)
    x = np.array(leads) * 1000
    ax.errorbar(x, ys, yerr=[np.array(ys) - los, np.array(his) - ys], color=color, lw=2, elinewidth=1,
                marker="o", ms=5, mec="white", mew=1.2, label=name)
ax.axvline(0, color=TEXT2, lw=0.8, ls=":")
ax.set_xlabel("target shown to the model: ms ahead (+) or behind (−) along the target's velocity")
ax.set_ylabel("error, moving targets (cm)")
ax.set_title("Aiming ahead of the target makes following worse; slightly behind helps a little")
ax.legend(loc="upper left", fontsize=8)
fig.savefig(FIG / "r4_lead.png")
plt.close(fig)
pd.DataFrame(table).to_csv(D / "analysis/lead_follow.csv", index=False)
print(pd.DataFrame(table).to_string(index=False))
