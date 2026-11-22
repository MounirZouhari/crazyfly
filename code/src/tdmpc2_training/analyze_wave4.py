"""Batch 3, wave 4: the wave-3 recipe with the real drone's commands (thrust + body rates).

From the repository root, after pulling outputs/batch3/w4_* (and running
pid_baseline.py for the classical reference):

    .venv/bin/python code/src/tdmpc2_training/analyze_wave4.py

Same measures as analyze_wave3.py (success = no crash and late error < 10 cm;
best = snapshot chosen on the 40 validation starts; final = last snapshot;
64x2 = the laptop-sized planner), plus the rate-mode-only tests: motor lag
(10, 50, 100 ms; trained at 20 ms or 10-50 ms) and rate-loop strength (x0.5 to
x2). The torque-command recipe of wave 3 and the cascaded PID are references.
Effects are differences of seed means with a 95 % bootstrap interval over seeds.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_wave3 import ROOT, SETS, diff, pct, seed_rows, success, tf  # noqa: E402

GROUPS = {
    "torque commands (wave 3 recipe)": "w3_w256_dr_fix_decay",
    "rate": "w4_rate",
    "rate + inner-loop DR": "w4_rate_idr",
    "rate + inner-loop DR + wind 0-2": "w4_rate_idr_wind2",
    "rate + inner-loop DR + batch 256": "w4_rate_idr_b256",
}
EFFECTS = [  # (label, with, without)
    ("rate vs torque", "rate", "torque commands (wave 3 recipe)"),
    ("inner-loop DR", "rate + inner-loop DR", "rate"),
    ("wind 0-2", "rate + inner-loop DR + wind 0-2", "rate + inner-loop DR"),
    ("batch 256", "rate + inner-loop DR + batch 256", "rate + inner-loop DR"),
]
DISTURBANCES = ["none0", "wind1", "wind2", "wind3", "gust4", "gust6", "mass1.15", "motor0.9", "delay2",
                "combined1", "combined2", "motor_lag0.01", "motor_lag0.05", "motor_lag0.1",
                "loop0.5", "loop0.7", "loop1.5", "loop2", "combined_rate1"]
EFFECT_TESTS = ["wind2", "motor_lag0.1", "loop0.5", "loop2", "combined_rate1"]


def pid_row():
    """The cascaded PID (one deterministic controller, no seeds) as one row."""
    base = ROOT / "pid_rate"
    ev, di = base / "evaluation" / "summary.csv", base / "disturbances" / "summary.csv"
    if not ev.exists():
        return pd.DataFrame()
    e = pd.read_csv(ev)
    e["s"] = success(e)
    g = e.groupby("test_set")["s"].mean()
    r = {"seed": "pid", **{"final_" + s: g[s] for s in SETS}, "final_avg": g[SETS].mean()}
    r.update({"best_" + s: g[s] for s in SETS})
    r["best_avg"] = r["final_avg"]
    if di.exists():
        x = pd.read_csv(di)
        x["s"] = tf(x["success"])
        for (k, st), gg in x.groupby(["disturbance", "strength"]):
            r[f"{k}{st:g}"] = gg["s"].mean()
    return pd.DataFrame([r])


def main():
    data = {name: seed_rows(folder) for name, folder in GROUPS.items()}
    data["cascaded PID (classical)"] = pid_row()
    print("| setting | seeds | hours | best train/held/outside | final train/held/outside | final 64x2 |")
    print("|---|---:|---:|---|---|---:|")
    for name, d in data.items():
        if d.empty:
            continue
        f64 = pct(d.final64_avg) + "%" if "final64_avg" in d else "-"
        hours = f"{d.hours.mean():.2f}" if "hours" in d else "-"
        print(f"| {name} | {len(d)} | {hours} | {pct(d.best_train_area)}/{pct(d.best_held_out)}/"
              f"{pct(d.best_outside)} | {pct(d.final_train_area)}/{pct(d.final_held_out)}/"
              f"{pct(d.final_outside)} | {f64} |")
    print("\nFinal-snapshot disturbances (success %, train_area starts; rate-only tests blank for torque):")
    table = pd.DataFrame({n: [np.nanmean(d[c]) * 100 if c in d else np.nan for c in DISTURBANCES]
                          for n, d in data.items() if not d.empty}, index=DISTURBANCES).round(0)
    print(table.to_string())
    print("\nEffects (difference of seed means, 95% bootstrap):")
    for label, a, b in EFFECTS:
        A, B = data[a], data[b]
        if A.empty or B.empty:
            continue
        parts = [f"best mean {diff(A.best_avg, B.best_avg)}", f"final mean {diff(A.final_avg, B.final_avg)}"]
        for c in EFFECT_TESTS:
            if c in A and c in B:
                parts.append(f"{c} {diff(A[c], B[c])}")
        print(f"  {label:14s} " + "   ".join(parts))


if __name__ == "__main__":
    main()
