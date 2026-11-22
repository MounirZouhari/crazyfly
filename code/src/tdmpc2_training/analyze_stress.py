"""Stress tests (stress_eval.py) of every wave 3-6 arm and the cascaded PID.

From the repository root, after pulling outputs/batch3 (stress/ folders):

    .venv/bin/python code/src/tdmpc2_training/analyze_stress.py

Per arm (final snapshot, planner as trained unless --small): success on each
stress condition, a stress score = mean success over the conditions every
controller faces (torque runs skip the rate-only ones, so two scores are given:
"all" for rate runs and PID, "shared" for everyone), and the median late error
(cm) over all stress flights. Effects vs w4_rate_idr on the same seeds, 95 %
bootstrap over seeds.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_wave3 import ROOT, diff, tf  # noqa: E402
from analyze_wave4 import GROUPS as G4  # noqa: E402

GROUPS = dict(G4)
GROUPS.update({"w6: precision 0.01/3cm": "w6_prec1", "w6: precision 0.03/3cm": "w6_prec3",
               "w6: precision 0.01/1cm": "w6_prec1_s1"})
RATE_ONLY = {"motor_lag", "loop", "combined_rate"}
REF = "rate + inner-loop DR"


def load(folder, sub):
    out = []
    for f in sorted((ROOT / folder).glob(f"seed_*/{sub}/summary.csv")):
        d = pd.read_csv(f)
        d["seed_dir"] = f.parent.parent.name
        out.append(d)
    return pd.concat(out) if out else pd.DataFrame()


def per_seed(d):
    d = d.copy()
    d["s"] = tf(d["success"])
    d["cond"] = d.disturbance + d.strength.map(lambda x: f"{x:g}")
    rows = []
    for seed, g in d.groupby("seed_dir"):
        hard = g[g.disturbance != "none"]
        r = {"seed": seed, "all": hard.s.mean(), "shared": hard[~hard.disturbance.isin(RATE_ONLY)].s.mean(),
             "late_cm": g.late_error_m.median() * 100}
        r.update(g.groupby("cond").s.mean().to_dict())
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--small", action="store_true", help="the 64x2 planner (stress_plan64x2)")
    a = p.parse_args()
    sub = "stress_plan64x2" if a.small else "stress"
    data = {n: per_seed(d) for n, f in GROUPS.items() if not (d := load(f, sub)).empty}
    pid = ROOT / "pid_rate" / "stress" / "summary.csv"
    if pid.exists():
        x = pd.read_csv(pid)
        x["seed_dir"] = "pid"
        data["cascaded PID"] = per_seed(x)
    conds = sorted(set().union(*[set(d.columns) for d in data.values()]) - {"seed", "all", "shared", "late_cm"},
                   key=lambda c: (c.rstrip("0123456789."), float(c[len(c.rstrip("0123456789.")):] or 0)))
    print(f"Stress tests ({sub}): success % per arm (final snapshot)\n")
    print("| arm | seeds | stress score, all | shared | median late error (cm) |")
    print("|---|---:|---:|---:|---:|")
    for n, d in sorted(data.items(), key=lambda kv: -np.nanmean(kv[1]["shared"])):
        allv = f"{np.nanmean(d['all']) * 100:.0f}" if n.startswith(("rate", "idr", "w5", "w6", "cascaded")) else "-"
        print(f"| {n} | {len(d)} | {allv} | {np.nanmean(d['shared']) * 100:.0f} | {np.nanmean(d['late_cm']):.1f} |")
    print("\nPer condition:")
    print(pd.DataFrame({n: [np.nanmean(d[c]) * 100 if c in d else np.nan for c in conds] for n, d in data.items()},
                       index=conds).round(0).to_string())
    if REF in data:
        print(f"\nEffects on the stress score vs '{REF}' (same seeds; 95 % bootstrap):")
        R = data[REF]
        for n, d in data.items():
            if n in (REF, "cascaded PID") or "torque" in n:
                continue
            common = set(d.seed) & set(R.seed)
            A, B = d[d.seed.isin(common)], R[R.seed.isin(common)]
            print(f"  {n:34s} all {diff(A['all'], B['all'])}   late error {np.nanmean(A.late_cm) - np.nanmean(B.late_cm):+5.1f} cm")


if __name__ == "__main__":
    main()
