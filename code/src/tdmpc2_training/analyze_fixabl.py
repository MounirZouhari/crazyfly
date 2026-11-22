"""Batch 3: which TD-MPC2 fix stops the 16-drone collapse? (launch_b3_fixabl.sh)

From the repository root, after pulling outputs/batch3/fa_* (and w3_w256, w3_w256_fix):

    .venv/bin/python code/src/tdmpc2_training/analyze_fixabl.py

Width 256, 16 drones, utd 1, no DR, no LR decay, 5 seeds. For each fix X:
  sufficiency  fa_only_X - w3_w256      (X alone, vs no fix)
  necessity    w3_w256_fix - fa_no_X    (all fixes, vs all but X)
Measures as analyze_wave3.py: success (no crash, late error < 10 cm) on the
three test sets at the validation-chosen ("best") and final snapshots, mean of
the three sets; effects are differences of seed means with a 95 % bootstrap
interval over seeds. Also the learning curve (training success over the last
100k steps) to show whether a run collapses.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_wave3 import ROOT, diff, pct, seed_rows, success  # noqa: E402

FIXES = {"obs": "observation shows the command sent",
         "drop": "no value dropout in targets/planning",
         "ent": "official entropy strength",
         "eps": "policy Adam eps 1e-5",
         "cont": "model predicts crashes",
         "fresh": "fresh plan after reset"}


def late_curve(folder):
    """Success (%) of the learning-curve test flights over the last 100k steps, per seed."""
    out = []
    for run in sorted((ROOT / folder).glob("seed_*")):
        lc = run / "learning_curve.csv"
        if not lc.exists():
            continue
        d = pd.read_csv(lc)
        d = d[(d.env_steps >= d.env_steps.max() - 100_000) & (d.test_set != "batch1")]
        out.append(success(d).mean() * 100)
    return np.array(out)


def row(name, d):
    if d.empty:
        return f"| {name} | 0 | - | - | - | - |"
    return (f"| {name} | {len(d)} | {pct(d.best_avg)} | {pct(d.final_train_area)}/{pct(d.final_held_out)}/"
            f"{pct(d.final_outside)} | {pct(d.final_avg)} | {pct(d.final64_avg) if 'final64_avg' in d else '-'} |")


def main():
    none, allf = seed_rows("w3_w256"), seed_rows("w3_w256_fix")
    only = {f: seed_rows(f"fa_only_{f}") for f in FIXES}
    no = {f: seed_rows(f"fa_no_{f}") for f in FIXES}
    print("| setting | seeds | best mean | final train/held/outside | final mean | final 64x2 |")
    print("|---|---:|---:|---|---:|---:|")
    print(row("no fix (w3_w256)", none))
    for f in FIXES:
        print(row(f"only {f}", only[f]))
    print(row("all fixes (w3_w256_fix)", allf))
    for f in FIXES:
        print(row(f"all but {f}", no[f]))

    print("\nEffects on the mean of the three sets (difference of seed means, 95 % bootstrap over seeds):")
    print(f"{'fix':6s} {'what':38s} {'alone vs none: best':>26s} {'final':>20s}   {'all vs all-but: best':>22s} {'final':>20s}")
    for f, what in FIXES.items():
        a = (diff(only[f].best_avg, none.best_avg), diff(only[f].final_avg, none.final_avg)) \
            if not only[f].empty and not none.empty else ("-", "-")
        b = (diff(allf.best_avg, no[f].best_avg), diff(allf.final_avg, no[f].final_avg)) \
            if not no[f].empty and not allf.empty else ("-", "-")
        print(f"{f:6s} {what:38s} {a[0]:>26s} {a[1]:>20s}   {b[0]:>22s} {b[1]:>20s}")

    print("\nLearning-curve success (%) over the last 100k steps (mean over seeds):")
    for name, folder in [("none", "w3_w256"), ("all", "w3_w256_fix")] + \
            [(f"only {f}", f"fa_only_{f}") for f in FIXES] + [(f"all but {f}", f"fa_no_{f}") for f in FIXES]:
        c = late_curve(folder)
        if len(c):
            print(f"  {name:14s} {np.mean(c):6.0f}  (seeds: {', '.join(f'{x:.0f}' for x in c)})")


if __name__ == "__main__":
    main()
