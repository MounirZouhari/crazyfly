"""Figures for the wave-9 report (Dec 8, 2026): the delay evidence and the design, before any result.
Run from the repo root: python code/src/tdmpc2_training/reports/wave9/make_figs.py"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
FIG = HERE / "fig"
FIG.mkdir(exist_ok=True)
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from xcorr import peak  # noqa: E402

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9a9a9a"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlecolor": TEXT, "axes.titlelocation": "left",
    "figure.dpi": 160, "savefig.bbox": "tight",
})
FLIGHTS = REPO / "outputs/flights"
GOOD_REAL = ["20261207_191002", "20261207_195044", "20261207_195245", "20261207_195418"]   # long, clean hovers
SIM = {(int(L), float(t)): p for L, t, p in (ln.split() for ln in (HERE / "runs.txt").read_text().split("\n")
                                             if ln.strip() and ln != "DONE")}


def log(stamp):
    return pd.read_csv(next(FLIGHTS.glob(f"{stamp}_flight_*.csv")))


def curves(d):
    h = d[d.phase == "hover"]
    _, rot_x = peak(h.roll_dps.values, h.gx.values)
    _, rot_y = peak(h.pitch_dps.values, h.gy.values)
    acc = np.gradient(h.vz.values) / 0.02
    p, a = h.pct.values - h.pct.mean(), acc - acc.mean()
    thr = np.array([np.corrcoef(p[:len(p) - k], a[k:])[0, 1] for k in range(13)])
    return (rot_x + rot_y) / 2, thr


# 1. Cross-correlation: real vs simulator without and with delay -------------------------------------
real = [curves(log(s)) for s in GOOD_REAL]
sims = {"simulator, no delay (as trained)": (SIM[(0, 0.02)], GRAY),
        "simulator, 3-step delay + 50 ms motor lag": (SIM[(3, 0.05)], BLUE)}
fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.9))
k = np.arange(13)
for ax, idx, title in ((axes[0], 0, "Turn command → drone's gyro"), (axes[1], 1, "Thrust command → up/down acceleration")):
    for name, (path, color) in sims.items():
        c = curves(pd.read_csv(path))[idx]
        ax.plot(k * 20, c, color=color, label=name)
        ax.plot(k[np.nanargmax(c)] * 20, np.nanmax(c), "o", color=color, ms=6, mec="white", mew=1.5)
    r = np.mean([c[idx] for c in real], axis=0)
    ax.plot(k * 20, r, color=ORANGE, label="real drone, Dec 7 (4 good flights)")
    ax.plot(k[np.nanargmax(r)] * 20, np.nanmax(r), "o", color=ORANGE, ms=6, mec="white", mew=1.5)
    ax.set_title(title)
    ax.set_xlabel("time after the command (ms)")
    ax.set_xticks(range(0, 260, 40))
axes[0].set_ylabel("correlation")
axes[0].legend(loc="lower right", fontsize=8)
fig.savefig(FIG / "f1_delay_xcorr.png")
plt.close(fig)

# 2. Height wobble: real flight vs simulator ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.2, 2.6))
d = log("20261207_195044")
h = d[d.phase == "hover"]
h = h[h.t > h.t.min() + 3]
ax.plot(h.t - h.t.min(), 100 * (h.z - h.target_z), color=ORANGE, label="real drone (Dec 7, 19:50)")
for (L, tau), color, name in (((0, 0.02), GRAY, "simulator, no delay"), ((3, 0.05), BLUE, "simulator, 3-step delay")):
    s = pd.read_csv(SIM[(L, tau)])
    s = s[s.phase == "hover"]
    s = s[s.t > s.t.min() + 3]
    ax.plot(s.t - s.t.min(), 100 * (s.z - s.target_z), color=color, label=name, lw=1.6)
ax.axhline(0, color=TEXT2, lw=0.8)
ax.set_xlim(0, 5)
ax.set_xlabel("seconds of hover")
ax.set_ylabel("height − target (cm)")
ax.set_title("Same model hovering: with the delay added, the simulator wobbles up and down like the real drone")
ax.legend(loc="lower right", fontsize=8, ncol=3)
fig.savefig(FIG / "f2_height_wobble.png")
plt.close(fig)

# 3. Training ranges: before and after -------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.3))
rows = [("flown model (Dec 7)", 0, 1, GRAY), ("new: lag 4 models", 0, 4, BLUE), ("new: lag 8 models", 0, 8, AQUA)]
for i, (name, lo, hi, color) in enumerate(rows):
    axes[0].barh(i, hi - lo + 0.0001, left=lo, height=0.42, color=color)
    axes[0].text(hi + 0.15, i, f"{lo}–{hi} steps", va="center", color=TEXT, fontsize=8.5)
axes[0].axvspan(2, 3, color=ORANGE, alpha=0.18, lw=0, zorder=0)
axes[0].text(3.15, -0.42, "◀ real drone ≈ 2–3 steps", color=TEXT, fontsize=8)
axes[0].set_yticks(range(3), [r[0] for r in rows])
axes[0].set_xlim(0, 10)
axes[0].set_ylim(-0.75, 2.5)
axes[0].invert_yaxis()
axes[0].set_xlabel("command delay trained on (20 ms steps)")
axes[0].set_title("Command delay")
axes[0].grid(axis="y", visible=False)
rows = [("flown model", 10, 50, GRAY), ("all new models", 10, 100, BLUE)]
for i, (name, lo, hi, color) in enumerate(rows):
    axes[1].barh(i, hi - lo, left=lo, height=0.42, color=color)
    axes[1].text(hi + 2, i, f"{lo}–{hi} ms", va="center", color=TEXT, fontsize=8.5)
axes[1].axvspan(20, 100, color=ORANGE, alpha=0.18, lw=0, zorder=0)
axes[1].text(60, 1.75, "matches real logs: 20–100 ms", ha="center", color=TEXT, fontsize=8)
axes[1].set_yticks(range(2), [r[0] for r in rows])
axes[1].set_xlim(0, 130)
axes[1].set_ylim(-0.6, 2.1)
axes[1].invert_yaxis()
axes[1].set_xlabel("motor response time trained on (ms)")
axes[1].set_title("Motor lag")
axes[1].grid(axis="y", visible=False)
fig.tight_layout()
fig.savefig(FIG / "f3_ranges.png")
plt.close(fig)

# 4. Moving-target paths the follow models practise -------------------------------------------------------
sys.path.insert(0, str(REPO / "code/src/gpu_training"))
from hover_task import CONTROL_DT, TaskOptions, sample_target_paths  # noqa: E402
rng = np.random.default_rng(11)
paths = sample_target_paths(rng, 400, 1.0, 0.3, 0.6, 0.2)
amp, om, ph = paths["tgt_amp"], paths["tgt_omega"], paths["tgt_phase"]
t = np.arange(500) * CONTROL_DT
pos = np.sum(amp[:, :, :, None] * (np.sin(om[:, :, :, None] * t + ph[:, :, :, None]) - np.sin(ph[:, :, :, None])), axis=1)
vel = np.sum(amp[:, :, :, None] * om[:, :, :, None] * np.cos(om[:, :, :, None] * t + ph[:, :, :, None]), axis=1)
speed = np.linalg.norm(vel, axis=1).max(axis=1)
fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.0), gridspec_kw={"width_ratios": [1, 1.25]})
moving = np.where(speed > 0.05)[0]
for j, i in enumerate(moving[:6]):
    axes[0].plot(pos[i, 0], pos[i, 1], color=BLUE, lw=1.3, alpha=0.9)
    axes[0].plot(pos[i, 0, -1], pos[i, 1, -1], "o", color=BLUE, ms=4)
axes[0].plot(0, 0, "o", color=ORANGE, ms=7, mec="white", mew=1.5)
axes[0].text(-1.2, -1.15, "orange dot = start (the hover point)", color=TEXT, fontsize=8)
axes[0].set_aspect("equal")
axes[0].set_xlim(-1.3, 1.3)
axes[0].set_ylim(-1.3, 1.3)
axes[0].set_xlabel("x (m)")
axes[0].set_ylabel("y (m)")
axes[0].set_title("Six practice targets (top view, 10 s)")
axes[1].hist(speed, bins=np.arange(0, 1.05, 0.05), color=BLUE, rwidth=0.88)
axes[1].set_xlabel("top speed of the target in a flight (m/s)")
axes[1].set_ylabel("flights (of 400)")
axes[1].set_title(f"Top speeds: {np.mean(speed < 0.05):.0%} still, rest 0.1–1 m/s")
fig.tight_layout()
fig.savefig(FIG / "f4_targets.png")
plt.close(fig)

# 5. Follow mode in the flight script: simulated flight -----------------------------------------------------
sim_follow = sorted(FLIGHTS.glob("20261208_114149_sim_*.csv"))
if sim_follow:
    d = pd.read_csv(sim_follow[0])
    f = d[d.phase == "follow"]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.0), gridspec_kw={"width_ratios": [1, 1.5]})
    axes[0].plot(f.target_x, f.target_y, color=ORANGE, label="target (0.5 m above the object)", lw=2.4)
    axes[0].plot(f.x, f.y, color=BLUE, label="drone", lw=1.3)
    axes[0].set_aspect("equal")
    axes[0].set_xlabel("x (m)")
    axes[0].set_ylabel("y (m)")
    axes[0].set_title("Top view")
    axes[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    axes[1].plot(f.t - f.t.min(), 100 * f.err_m, color=BLUE)
    axes[1].set_xlabel("seconds since following started")
    axes[1].set_ylabel("distance to target (cm)")
    axes[1].set_title("Object circling at 0.5 m/s (simulator, no delay)")
    fig.tight_layout()
    fig.savefig(FIG / "f5_follow_sim.png")
    plt.close(fig)
print("figures in", FIG)
