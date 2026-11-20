"""Batch 3, wave 3: width 256 at 16 drones (utd 1), DR x TD-MPC2 fixes + LR decay.

From the repository root, after pulling outputs/batch3/w3_*:

    .venv/bin/python code/src/tdmpc2_training/analyze_wave3.py

Per seed: success (no crash, late error < 10 cm) on the three test sets at the
snapshot chosen on the 40 validation starts ("best") and at the final snapshot,
the final snapshot with the 64x2 planner (fast enough for a laptop CPU), final
snapshot disturbances and training hours. Group effects are differences of seed
means with a 95% bootstrap interval over seeds. Wave 1's width 256 at one drone
(3 seeds) is shown as a reference.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("outputs/batch3")
SETS = ["train_area", "held_out", "outside"]
GROUPS = {
    "w256, 1 drone (wave 1)": "width_256",
    "w256": "w3_w256",
    "w256 + fixes": "w3_w256_fix",
    "w256 + DR": "w3_w256_dr",
    "w256 + DR + fixes": "w3_w256_dr_fix",
    "w256 + DR + fixes + LR decay": "w3_w256_dr_fix_decay",
}
EFFECTS = [  # (label, with, without)
    ("fixes, no DR", "w256 + fixes", "w256"),
    ("fixes, with DR", "w256 + DR + fixes", "w256 + DR"),
    ("DR, no fixes", "w256 + DR", "w256"),
    ("DR, with fixes", "w256 + DR + fixes", "w256 + fixes"),
    ("LR decay", "w256 + DR + fixes + LR decay", "w256 + DR + fixes"),
]
DISTURBANCES = ["none0", "wind0.5", "wind1", "wind2", "gust2", "gust4", "mass1.1", "mass1.15",
                "motor0.9", "delay1", "delay2", "combined1", "combined2"]
RNG = np.random.default_rng(0)


def tf(s):
    return s.astype(str).str.lower().isin(["true", "1"])


def success(d):
    return (~tf(d.crashed)) & (d.late_error_m < 0.10)


def seed_rows(folder):
    rows = []
    for run in sorted((ROOT / folder).glob("seed_*")):
        sn, ev = run / "snapshot_evaluation" / "summary.csv", run / "evaluation" / "summary.csv"
        if not (sn.exists() and ev.exists()):
            continue
        r = {"seed": run.name}
        d = pd.read_csv(sn)
        d["s"] = success(d)
        by = d.groupby(["checkpoint_step", "test_set"])["s"].mean().unstack()
        v = by["validation"]
        pick = v[v == v.max()].index.max()
        for s in SETS:
            r["best_" + s] = by.loc[pick, s]
        r["best_avg"], r["pick"] = by.loc[pick, SETS].mean(), pick
        e = pd.read_csv(ev)
        e["s"] = success(e)
        g = e.groupby("test_set")["s"].mean()
        for s in SETS:
            r["final_" + s] = g[s]
        r["final_avg"] = g[SETS].mean()
        p = run / "evaluation_plan64x2" / "summary.csv"
        if p.exists():
            e = pd.read_csv(p)
            r["final64_avg"] = success(e)[e.test_set.isin(SETS)].mean()
        di = run / "disturbances" / "summary.csv"
        if di.exists():
            x = pd.read_csv(di)
            x["s"] = tf(x["success"])
            for (k, st), gg in x.groupby(["disturbance", "strength"]):
                r[f"{k}{st:g}"] = gg["s"].mean()
        lc = run / "learning_curve.csv"
        if lc.exists():
            t = pd.read_csv(lc).groupby("env_steps")["train_seconds"].first()
            inc = np.diff(np.concatenate([[0], t.values]))
            r["hours"] = inc[inc > 0].sum() / 3600
        rows.append(r)
    return pd.DataFrame(rows)


def pct(x):
    return f"{np.nanmean(x) * 100:3.0f}"


def diff(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    boot = [RNG.choice(a, len(a)).mean() - RNG.choice(b, len(b)).mean() for _ in range(5000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return f"{(a.mean() - b.mean()) * 100:+4.0f} [{lo * 100:+.0f}, {hi * 100:+.0f}]"


def main():
    data = {name: seed_rows(folder) for name, folder in GROUPS.items()}
    print("| setting | seeds | hours | best train/held/outside | final train/held/outside | final 64x2 |")
    print("|---|---:|---:|---|---|---:|")
    for name, d in data.items():
        if d.empty:
            continue
        f64 = pct(d.final64_avg) if "final64_avg" in d else "-"
        print(f"| {name} | {len(d)} | {d.hours.mean():.2f} | {pct(d.best_train_area)}/{pct(d.best_held_out)}/"
              f"{pct(d.best_outside)} | {pct(d.final_train_area)}/{pct(d.final_held_out)}/"
              f"{pct(d.final_outside)} | {f64}% |")
    print("\nFinal-snapshot disturbances (success %):")
    print(pd.DataFrame({n: [np.nanmean(d[c]) * 100 if c in d else np.nan for c in DISTURBANCES]
                        for n, d in data.items() if not d.empty}, index=DISTURBANCES).round(0).to_string())
    print("\nEffects (difference of seed means, 95% bootstrap):")
    for label, a, b in EFFECTS:
        A, B = data[a], data[b]
        if A.empty or B.empty:
            continue
        print(f"  {label:15s} best mean {diff(A.best_avg, B.best_avg)}   final mean {diff(A.final_avg, B.final_avg)}   "
              f"final outside {diff(A.final_outside, B.final_outside)}   wind 1 m/s {diff(A.wind1, B.wind1)}   "
              f"combined 1 {diff(A.combined1, B.combined1)}")


if __name__ == "__main__":
    main()
