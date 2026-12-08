"""Wave 9 results (Dec 8, 2026): retrained medium model under the real drone's delays, and the follow models.

Reads, for every arm and seed under $SCRATCH/tdmpc2/batch3 (or --root):
  follow_plan64x2/conditions.csv      follow_eval: env x motion (still = hover), per seed
  stress_real_plan64x2/summary.csv    stress_eval --set real: measured delays + wind, gusts, mass, motor
  stress_plan64x2/summary.csv         stress_eval: the Nov 22 conditions (regression check)
  evaluation_plan64x2/summary.csv     task_eval: nominal hover from many starts (regression check)

and writes <out>/b9_report.md plus CSVs: every number is a mean over seeds with a 95 % bootstrap interval
(10 000 resamples of seeds), and every comparison is a bootstrap of the difference of the two arms' means.
The seed pick for the lab uses only the real-delay conditions; with 11 seeds the best seed's score is
optimistic (winner's curse), so the report also gives each arm's median seed.

  python analyse_b9.py [--root $SCRATCH/tdmpc2/batch3] [--out <dir>]
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = ["w9_lag4", "w9_lag8", "w9_follow_lag4", "w9_follow_lag8", "w10_mix", "w10_mix_acc"]
REFS = ["w4_rate_idr_nofix", "w4_rate_idr_w128"]       # the flown medium recipe, the flown small model
COMPARE = [("w10_mix", "w9_follow_lag4"), ("w10_mix_acc", "w10_mix"), ("w10_mix_acc", "w9_follow_lag4"),
           ("w9_lag8", "w9_lag4"), ("w9_follow_lag8", "w9_follow_lag4"),
           ("w9_lag4", "w4_rate_idr_nofix"), ("w9_lag8", "w4_rate_idr_nofix"),
           ("w9_follow_lag4", "w9_lag4"), ("w9_follow_lag8", "w9_lag8"),
           ("w9_follow_lag4", "w4_rate_idr_nofix"), ("w9_follow_lag8", "w4_rate_idr_nofix")]
RNG = np.random.default_rng(0)
B = 10000


def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan, 0
    boots = RNG.choice(x, (B, len(x))).mean(axis=1)
    return x.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5), len(x)


def diff_ci(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return np.nan, np.nan, np.nan
    d = RNG.choice(a, (B, len(a))).mean(axis=1) - RNG.choice(b, (B, len(b))).mean(axis=1)
    return a.mean() - b.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)


def fmt(m, lo, hi, n=None, unit=""):
    if not np.isfinite(m):
        return "–"
    return f"{m:.1f}{unit} [{lo:.1f}, {hi:.1f}]" + (f" n={n}" if n is not None else "")


def load(root, arm, sub, name):
    frames = []
    for seed_dir in sorted((root / arm).glob("seed_*")):
        p = seed_dir / sub / name
        if p.exists():
            d = pd.read_csv(p)
            d["arm"], d["seed_dir"] = arm, seed_dir.name
            frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def per_seed_stress(d):
    """One row per arm, seed, condition: median late error (cm), success and crash rates."""
    if d.empty:
        return d
    d = d.assign(late_cm=100 * d.late_error_m, crashed=d.crashed.astype(str).eq("True"),
                 success=d.success.astype(str).eq("True"))
    return (d.groupby(["arm", "seed_dir", "disturbance", "strength"])
             .agg(late_cm=("late_cm", "median"), success=("success", "mean"), crash=("crashed", "mean"))
             .reset_index())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(os.environ.get("SCRATCH", ".")) / "tdmpc2/batch3")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    out = a.out or a.root / "w9_analysis"
    out.mkdir(parents=True, exist_ok=True)
    arms = ARMS + REFS

    follow = pd.concat([load(a.root, x, "follow_plan64x2", "conditions.csv") for x in arms], ignore_index=True)
    real = pd.concat([per_seed_stress(load(a.root, x, "stress_real_plan64x2", "summary.csv")) for x in arms],
                     ignore_index=True)
    old = pd.concat([per_seed_stress(load(a.root, x, "stress_plan64x2", "summary.csv")) for x in arms],
                    ignore_index=True)
    ev = pd.concat([load(a.root, x, "evaluation_plan64x2", "summary.csv") for x in arms], ignore_index=True)
    for name, d in (("follow", follow), ("stress_real", real), ("stress_old", old)):
        d.to_csv(out / f"per_seed_{name}.csv", index=False)

    lines = ["# Wave 9 results", "",
             "Mean over seeds, 95 % bootstrap interval in brackets. Error = median distance to the target over the "
             "last 7 s of each flight (cm), lower is better. Success = that error under 10 cm. Planner 64x2 "
             "(the laptop's).", ""]
    seeds = {x: sorted(set(follow.seed_dir[follow.arm == x])) if not follow.empty else [] for x in arms}
    lines += ["Seeds with follow results: " + ", ".join(f"{x} {len(seeds[x])}" for x in arms), ""]

    # 1. Follow table: env x motion, error and crash rate per arm
    if not follow.empty:
        follow["median_late_cm"] = follow.median_late_cm.astype(float)
        lines += ["## Follow test (still = plain hover)", ""]
        envs = list(dict.fromkeys(follow.env))
        motions = list(dict.fromkeys(follow.motion))
        rows = []
        for env in envs:
            lines += [f"### {env}", "", "| motion | " + " | ".join(arms) + " |", "|---" * (len(arms) + 1) + "|"]
            for mo in motions:
                cells = []
                for x in arms:
                    s = follow[(follow.arm == x) & (follow.env == env) & (follow.motion == mo)]
                    m, lo, hi, n = ci(s.median_late_cm)
                    cr = s.crash.astype(float).mean() if len(s) else np.nan
                    cells.append(fmt(m, lo, hi) + (f", crash {100 * cr:.0f}%" if cr > 0 else ""))
                    rows.append({"env": env, "motion": mo, "arm": x, "error_cm": m, "lo": lo, "hi": hi, "n": n,
                                 "success": s.success.astype(float).mean() if len(s) else np.nan, "crash": cr})
                lines.append(f"| {mo} | " + " | ".join(cells) + " |")
            lines.append("")
        pd.DataFrame(rows).to_csv(out / "follow_table.csv", index=False)

    # 2. Real-delay stress table
    if not real.empty:
        lines += ["## Real-delay stress test (hover under measured delays + troubles)", "",
                  "| condition | " + " | ".join(arms) + " |", "|---" * (len(arms) + 1) + "|"]
        for (dist, st), _ in real.groupby(["disturbance", "strength"], sort=False):
            cells = []
            for x in arms:
                s = real[(real.arm == x) & (real.disturbance == dist) & (real.strength == st)]
                m, lo, hi, n = ci(s.late_cm)
                cr = s.crash.mean() if len(s) else np.nan
                cells.append(fmt(m, lo, hi) + (f", crash {100 * cr:.0f}%" if cr > 0 else ""))
            lines.append(f"| {dist} {st} | " + " | ".join(cells) + " |")
        lines.append("")

    # 3. Regression checks: nominal hover and the old stress set
    if not ev.empty:
        ev = ev.assign(late_cm=100 * ev.late_error_m, ok=ev.success.astype(str).eq("True"))
        lines += ["## Regression check: nominal hover (task_eval, all start sets)", "",
                  "| arm | success % | median error cm |", "|---|---|---|"]
        for x in arms:
            s = ev[ev.arm == x].groupby("seed_dir").agg(ok=("ok", "mean"), late=("late_cm", "median"))
            if len(s):
                lines.append(f"| {x} | {fmt(*ci(100 * s.ok)[:3])} | {fmt(*ci(s.late)[:3])} |")
        lines.append("")
    if not old.empty:
        lines += ["## Regression check: Nov 22 stress set (no extra delay unless named)", "",
                  "| condition | " + " | ".join(arms) + " |", "|---" * (len(arms) + 1) + "|"]
        for (dist, st), _ in old.groupby(["disturbance", "strength"], sort=False):
            cells = [fmt(*ci(old[(old.arm == x) & (old.disturbance == dist) & (old.strength == st)].late_cm)[:3])
                     for x in arms]
            lines.append(f"| {dist} {st} | " + " | ".join(cells) + " |")
        lines.append("")

    # 4. Comparisons on the conditions that matter for the lab: one score per seed
    def score(x, which):
        """Per seed mean of the error over a group of conditions (cm); crash counts as 50 cm."""
        res = {}
        if which == "hover_real" and not follow.empty:
            s = follow[(follow.arm == x) & (follow.motion == "still") & (follow.env != "nominal")]
        elif which == "follow_real" and not follow.empty:
            s = follow[(follow.arm == x) & (follow.motion != "still") & (follow.env != "nominal")]
        elif which == "follow_nominal" and not follow.empty:
            s = follow[(follow.arm == x) & (follow.motion != "still") & (follow.env == "nominal")]
        elif which == "stress_real" and not real.empty:
            s = real[real.arm == x].rename(columns={"late_cm": "median_late_cm"})
        else:
            return res
        for sd, g in s.groupby("seed_dir"):
            e = g.median_late_cm.astype(float).values
            c = g.crash.astype(float).values
            e = np.where(np.isfinite(e), e, 50.0)      # every flight crashed: no error to report
            res[sd] = float(np.mean(np.minimum(e, 50.0) * (1 - c) + 50 * c))
        return res

    groups = ["hover_real", "follow_real", "follow_nominal", "stress_real"]
    scores = {(x, g): score(x, g) for x in arms for g in groups}
    lines += ["## Summary scores (cm, crash = 50 cm; mean over seeds)", "",
              "hover_real: still target under real/real_wind/lag6/lag8. follow_real: moving targets under those. "
              "follow_nominal: moving targets, no delay. stress_real: the real-delay stress set.", "",
              "| arm | " + " | ".join(groups) + " |", "|---" * (len(groups) + 1) + "|"]
    for x in arms:
        lines.append(f"| {x} | " + " | ".join(fmt(*ci(list(scores[(x, g)].values()))[:3]) for g in groups) + " |")
    lines += ["", "## Comparisons (difference of means A − B, cm; negative = A better)", "",
              "| A − B | " + " | ".join(groups) + " |", "|---" * (len(groups) + 1) + "|"]
    for A, Bm in COMPARE:
        cells = []
        for g in groups:
            d, lo, hi = diff_ci(list(scores[(A, g)].values()), list(scores[(Bm, g)].values()))
            sig = " *" if np.isfinite(lo) and (hi < 0 or lo > 0) else ""
            cells.append(fmt(d, lo, hi) + sig)
        lines.append(f"| {A} − {Bm} | " + " | ".join(cells) + " |")
    lines += ["", "\\* = the 95 % interval excludes 0.", ""]

    # 5. Seed pick for the lab
    lines += ["## Seed ranking for the lab (lower = better)", ""]
    pick = {}
    for x in arms:
        main_g = ["hover_real", "stress_real"] + (["follow_real"] if ("follow" in x or x.startswith("w10")) else [])
        seeds_x = sorted(set().union(*[scores[(x, g)].keys() for g in main_g]))
        tot = {sd: np.nanmean([scores[(x, g)].get(sd, np.nan) for g in main_g]) for sd in seeds_x}
        tot = {k: v for k, v in tot.items() if np.isfinite(v)}
        if not tot:
            continue
        order = sorted(tot, key=tot.get)
        pick[x] = order[0]
        lines.append(f"- {x} ({' + '.join(main_g)}): " + ", ".join(f"{sd[5:]} {tot[sd]:.1f}" for sd in order)
                     + f"  → best {order[0]}, median seed {order[len(order) // 2]}")
    lines.append("")
    pd.Series(pick).to_csv(out / "seed_pick.csv", header=["seed_dir"])
    (out / "b9_report.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
