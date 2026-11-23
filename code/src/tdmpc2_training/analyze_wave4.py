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
    "torque, wave 3 (seeds 0-4)": "w3_w256_dr_fix_decay",
    "torque (seeds 0-9)": "w4_torque",
    "torque + wind 0-2": "w4_torque_wind2",
    "rate": "w4_rate",
    "rate + inner-loop DR": "w4_rate_idr",
    "rate + inner-loop DR + wind 0-2": "w4_rate_idr_wind2",
    "rate + inner-loop DR + batch 256": "w4_rate_idr_b256",
    "idr, no LR decay": "w4_rate_idr_nodecay",
    "idr, no fixes": "w4_rate_idr_nofix",
    "idr, smoothness 0.001": "w4_rate_idr_smooth",
    "idr, rates +-1 rad/s": "w4_rate_idr_rmax1",
    "idr, rates +-4 rad/s": "w4_rate_idr_rmax4",
    "idr, width 128": "w4_rate_idr_w128",
    "idr, 2M steps": "w4_rate_idr_2M",
    "w5: width 384": "w5_w384",
    "w5: width 512": "w5_w512",
    "w5: utd 2": "w5_utd2",
    "w5: 32 drones": "w5_n32",
    "w5: planner 256x4": "w5_plan256x4",
    "w5: temperature 0.5": "w5_temp05",
    "w5: horizon 5": "w5_h5",
    "w5: wind 0-3": "w5_wind3",
    "w5: wider DR": "w5_drwide",
    "w5: smoothness 0.0003": "w5_smooth3e4",
    "w6: precision 0.01/3cm": "w6_prec1",
    "w6: precision 0.03/3cm": "w6_prec3",
    "w6: precision 0.01/1cm": "w6_prec1_s1",
    "w6: COMBINED": "w6_combo",
    "w6: COMBINED, no fixes": "w6_combo_nofix",
    "w7: BEST (combo, no fixes, precision)": "w7_best",
    "w7: best + obs": "w7_best_plus_obs",
    "w7: best + drop": "w7_best_plus_drop",
    "w7: best + ent": "w7_best_plus_ent",
    "w7: best + eps": "w7_best_plus_eps",
    "w7: best + cont": "w7_best_plus_cont",
    "w7: best + fresh": "w7_best_plus_fresh",
    "w7: best, lag 0-3": "w7_best_lag3",
    "w7: best, motor lag 10-100 ms": "w7_best_mlag",
    "w8: FINAL (combo + obs + slow motors)": "w8_final",
    "w8: FINAL + lag 0-3": "w8_final_lag3",
}
EFFECTS = [  # (label, with, without); side arms are seeds 0-4, compared with the same seeds
    ("rate vs torque", "rate", "torque (seeds 0-9)"),
    ("inner-loop DR", "rate + inner-loop DR", "rate"),
    ("wind 0-2 (rate)", "rate + inner-loop DR + wind 0-2", "rate + inner-loop DR"),
    ("wind 0-2 (torque)", "torque + wind 0-2", "torque (seeds 0-9)"),
    ("batch 256", "rate + inner-loop DR + batch 256", "rate + inner-loop DR"),
    ("LR decay", "rate + inner-loop DR", "idr, no LR decay"),
    ("fixes", "rate + inner-loop DR", "idr, no fixes"),
    ("smoothness", "idr, smoothness 0.001", "rate + inner-loop DR"),
    ("rates 1 vs 2", "idr, rates +-1 rad/s", "rate + inner-loop DR"),
    ("rates 4 vs 2", "idr, rates +-4 rad/s", "rate + inner-loop DR"),
    ("width 128 vs 256", "idr, width 128", "rate + inner-loop DR"),
    ("2M vs 1M steps", "idr, 2M steps", "rate + inner-loop DR"),
    ("width 384", "w5: width 384", "rate + inner-loop DR"),
    ("width 512", "w5: width 512", "rate + inner-loop DR"),
    ("utd 2", "w5: utd 2", "rate + inner-loop DR"),
    ("32 drones", "w5: 32 drones", "rate + inner-loop DR"),
    ("planner 256x4", "w5: planner 256x4", "rate + inner-loop DR"),
    ("temperature 0.5", "w5: temperature 0.5", "rate + inner-loop DR"),
    ("horizon 5", "w5: horizon 5", "rate + inner-loop DR"),
    ("wind 0-3", "w5: wind 0-3", "rate + inner-loop DR"),
    ("wider DR", "w5: wider DR", "rate + inner-loop DR"),
    ("smoothness 0.0003", "w5: smoothness 0.0003", "rate + inner-loop DR"),
    ("precision 0.01/3cm", "w6: precision 0.01/3cm", "rate + inner-loop DR"),
    ("precision 0.03/3cm", "w6: precision 0.03/3cm", "rate + inner-loop DR"),
    ("precision 0.01/1cm", "w6: precision 0.01/1cm", "rate + inner-loop DR"),
    ("COMBINED", "w6: COMBINED", "rate + inner-loop DR"),
    ("COMBINED, no fixes", "w6: COMBINED, no fixes", "rate + inner-loop DR"),
    ("COMBINED vs torque", "w6: COMBINED", "torque (seeds 0-9)"),
    ("w7 precision in combo", "w7: BEST (combo, no fixes, precision)", "w6: COMBINED, no fixes"),
    ("w7 + obs", "w7: best + obs", "w7: BEST (combo, no fixes, precision)"),
    ("w7 + drop", "w7: best + drop", "w7: BEST (combo, no fixes, precision)"),
    ("w7 + ent", "w7: best + ent", "w7: BEST (combo, no fixes, precision)"),
    ("w7 + eps", "w7: best + eps", "w7: BEST (combo, no fixes, precision)"),
    ("w7 + cont", "w7: best + cont", "w7: BEST (combo, no fixes, precision)"),
    ("w7 + fresh", "w7: best + fresh", "w7: BEST (combo, no fixes, precision)"),
    ("w7 lag 0-3", "w7: best, lag 0-3", "w7: BEST (combo, no fixes, precision)"),
    ("w7 motor lag 10-100", "w7: best, motor lag 10-100 ms", "w7: BEST (combo, no fixes, precision)"),
    ("w8 FINAL vs w6 best", "w8: FINAL (combo + obs + slow motors)", "w6: COMBINED, no fixes"),
    ("w8 FINAL+lag3 vs w6 best", "w8: FINAL + lag 0-3", "w6: COMBINED, no fixes"),
    ("w8 lag 0-3 in FINAL", "w8: FINAL + lag 0-3", "w8: FINAL (combo + obs + slow motors)"),
    ("w8 FINAL vs torque", "w8: FINAL (combo + obs + slow motors)", "torque (seeds 0-9)"),
]
SAME_SEEDS = {"torque + wind 0-2", "idr, no LR decay", "idr, no fixes", "idr, smoothness 0.001",
              "idr, rates +-1 rad/s", "idr, rates +-4 rad/s", "idr, width 128", "idr, 2M steps"} | {g for g in GROUPS if g.startswith("w5: ") or g.startswith("w6: precision") or (g.startswith("w7: ") and "BEST" not in g)}
DISTURBANCES = ["none0", "wind0.5", "wind1", "wind2", "wind3", "gust4", "gust6", "mass1.15", "motor0.9", "delay2",
                "combined1", "combined2", "motor_lag0.01", "motor_lag0.05", "motor_lag0.1",
                "loop0.5", "loop0.7", "loop1.5", "loop2", "combined_rate1"]
EFFECT_TESTS = ["wind1", "wind2", "gust4", "motor_lag0.1", "loop0.5", "loop2", "combined_rate1"]


def smoothness(folder):
    """Per seed: mean |delta a|^2 per step of the three attitude/rate commands ([-1, 1] units) and the
    fraction of saturated commands (|a| > 0.99), final-snapshot test flights after 2 s (hovering)."""
    out = []
    for run in sorted((ROOT / folder).glob("seed_*")):
        t = run / "evaluation" / "trajectories.csv"
        if not t.exists():
            continue
        d = pd.read_csv(t, usecols=["flight", "time_s", "roll", "pitch", "yaw"])
        a = d[["roll", "pitch", "yaw"]].to_numpy()
        da = np.diff(a, axis=0)
        same = (np.diff(d.flight.to_numpy()) == 0) & (d.time_s.to_numpy()[1:] > 2.0)
        out.append({"seed": run.name, "dA2": (da[same] ** 2).sum(1).mean(),
                    "sat": (np.abs(a[d.time_s.to_numpy() > 2.0]) > 0.99).mean()})
    return pd.DataFrame(out)


def precision(folder, sub="evaluation"):
    """Per seed, final snapshot on the three test sets: median late error (cm) and mean fraction of
    the flight within 10 cm of the target."""
    out = []
    for run in sorted((ROOT / folder).glob("seed_*")):
        f = run / sub / "summary.csv"
        if not f.exists():
            continue
        e = pd.read_csv(f)
        e = e[e.test_set.isin(SETS)]
        out.append({"seed": run.name, "late_cm": e.late_error_m.median() * 100, "in10": e.time_in_10cm.mean()})
    return pd.DataFrame(out)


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
    print("\nPrecision, final snapshot (three test sets): median late error (cm), time within 10 cm (%)")
    for name, folder in list(GROUPS.items()) + [("cascaded PID (classical)", "pid_rate")]:
        pr = precision(folder) if folder != "pid_rate" else pd.DataFrame()
        if folder == "pid_rate" and (ROOT / "pid_rate/evaluation/summary.csv").exists():
            e = pd.read_csv(ROOT / "pid_rate/evaluation/summary.csv")
            e = e[e.test_set.isin(SETS)]
            pr = pd.DataFrame([{"late_cm": e.late_error_m.median() * 100, "in10": e.time_in_10cm.mean()}])
        if not pr.empty:
            print(f"  {name:34s} {pr.late_cm.mean():5.2f} cm   {pr.in10.mean() * 100:4.1f}%")
    print("\nCommand smoothness while hovering (final snapshot, after 2 s): |delta a|^2 per step, % saturated")
    for name, folder in GROUPS.items():
        sm = smoothness(folder)
        if not sm.empty:
            print(f"  {name:34s} {sm.dA2.mean():6.3f}   {sm.sat.mean() * 100:4.1f}%")
    print("\nEffects (difference of seed means, 95% bootstrap):")
    for label, a, b in EFFECTS:
        A, B = data[a], data[b]
        if A.empty or B.empty:
            continue
        if a in SAME_SEEDS or b in SAME_SEEDS:   # 5-seed arm: compare on the seeds both have
            common = set(A.seed) & set(B.seed)
            A, B = A[A.seed.isin(common)], B[B.seed.isin(common)]
        parts = [f"best mean {diff(A.best_avg, B.best_avg)}", f"final mean {diff(A.final_avg, B.final_avg)}"]
        for c in EFFECT_TESTS:
            if c in A and c in B:
                parts.append(f"{c} {diff(A[c], B[c])}")
        print(f"  {label:14s} " + "   ".join(parts))


if __name__ == "__main__":
    main()
