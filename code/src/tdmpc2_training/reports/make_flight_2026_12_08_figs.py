"""Figures for FLIGHT_DAY_2026-12-08.md, from the flight logs in outputs/flights/.

  .venv/bin/python code/src/tdmpc2_training/reports/make_flight_2026_12_08_figs.py
"""
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent / "figures" / "flight_2026-12-08"
OUT.mkdir(parents=True, exist_ok=True)


def load(stamp):
    return pd.read_csv(glob.glob(str(REPO / f"outputs/flights/{stamp}_flight_*.csv"))[0])


# 1. Same settings, old model vs delay-trained model: height error and thrust over the hover
fig, axes = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True)
for stamp, name, colour in [("20261208_204227", "old model (medium, trained with 0-1 step lag)", "#d1495b"),
                            ("20261208_204507", "delay4 (trained with 0-4 steps lag)", "#00798c")]:
    d = load(stamp)
    h = d[d.phase == "hover"]
    h = h[h.target_z >= h.target_z.max() - 0.001]            # after the climb
    t = h.t - h.t.iloc[0]
    axes[0].plot(t, 100 * (h.z - h.target_z), color=colour, lw=1.2, label=name)
    axes[1].plot(t, h.pct, color=colour, lw=0.9)
axes[0].axhline(0, color="#888", lw=0.6)
axes[0].set_ylabel("height − target (cm)")
axes[0].legend(loc="lower right", fontsize=8, frameon=False)
axes[1].set_ylabel("thrust command (%)")
axes[1].set_xlabel("seconds at full hover height")
axes[0].set_title("Real Crazyflie, 8 Dec 2026: same settings (small planner, hover 69 %, 1.3 m)", fontsize=10)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "hover_old_vs_delay4.png", dpi=150)
plt.close(fig)

# 2. Jump mode: the target jumps 0.5 m and back, the model picks its own speed
d = load("20261208_213556")
p = d[d.phase.isin(["hover", "path", "return", "land"])]
t0 = d[d.phase == "path"].t.min()
fig, axes = plt.subplots(2, 1, figsize=(8, 4.8), sharex=True)
axes[0].plot(p.t - t0, p.target_x - p.target_x.iloc[0], color="#888", lw=1.2, ls="--", label="target point (x)")
axes[0].plot(p.t - t0, p.x - p.target_x.iloc[0], color="#00798c", lw=1.4, label="drone (x)")
axes[0].set_ylabel("x from hover point (m)")
axes[0].legend(loc="upper right", fontsize=8, frameon=False)
axes[1].plot(p.t - t0, np.hypot(p.vx, p.vy), color="#edae49", lw=1.2)
axes[1].set_ylabel("drone speed (m/s)")
axes[1].set_xlabel("seconds since the path started")
axes[0].set_title("Jump mode, real drone: target jumps 0.5 m and back; delay4 + small planner", fontsize=10)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "jump_0p5m.png", dpi=150)
plt.close(fig)
print("figures in", OUT)
