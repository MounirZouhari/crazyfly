"""Batch 3 analysis: every experiment against D (the small random-start agents of Batch 2).

From the repository root, after pulling the results (cluster/pull_b3.sh):

    .venv/bin/python code/src/tdmpc2_training/analyze_batch3.py

Writes outputs/batch3/analysis/summary.md and figures. Per seed, success means
a complete flight whose late error is below 10 cm. Every difference to D is
the difference of seed means with a 95% bootstrap interval over seeds
(10,000 resamples of the seeds of each group); with 3 seeds these intervals
are wide and give directions, not sizes.

Experiments missing on disk are skipped, so the script can run while jobs are
still going (it says which runs are incomplete).
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("outputs")
OUT = ROOT / "batch3" / "analysis"
GROUPS = {   # label -> folder; D first (the reference)
    "D (Batch 2 small)": "batch2/random_start_small_1M",
    "H3a DR+lag": "batch3/dr_lag",
    "H3b DR+lag+memory": "batch3/dr_lag_memory",
    "S smooth 0.001": "batch3/smooth_w0.001",
    "S smooth 0.003": "batch3/smooth_w0.003",
    "W width 64": "batch3/width_64",
    "W width 256": "batch3/width_256",
    "P 8 drones": "batch3/parallel8",
    "P 8 drones, half updates": "batch3/parallel8_utd05",
}
REF = "D (Batch 2 small)"
SETS = ["train_area", "held_out", "outside"]
RNG = np.random.default_rng(0)


def seeds_of(folder):
    return sorted(glob.glob(str(ROOT / folder / "seed_*")))


def read(run, name, ref_suffix=""):
    """summary.csv of a test folder; D's disturbance/snapshot tests from Batch 3 end in _b3."""
    for cand in (f"{name}{ref_suffix}", name):
        p = Path(run) / cand / "summary.csv"
        if p.exists():
            df = pd.read_csv(p)
            if "success" not in df:
                df["success"] = (~df["crashed"].astype(bool)) & (df["late_error_m"] < 0.10)
            df["success"] = df["success"].astype(str).str.lower().isin(["true", "1"]) if df["success"].dtype == object else df["success"].astype(bool)
            df["crashed"] = df["crashed"].astype(str).str.lower().isin(["true", "1"]) if df["crashed"].dtype == object else df["crashed"].astype(bool)
            return df
    return None


def per_seed(group, name, by, value, suffix=""):
    """{key: array over seeds} of the mean of `value` within each `by` key."""
    out = {}
    for run in seeds_of(GROUPS[group]):
        df = read(run, name, suffix)
        if df is None:
            continue
        for key, g in df.groupby(by):
            out.setdefault(key if not isinstance(key, tuple) or len(key) > 1 else key[0], []).append(g[value].mean())
    return {k: np.array(v) for k, v in out.items()}


def boot_diff(a, b, n=10000):
    if len(a) == 0 or len(b) == 0:
        return np.nan, np.nan, np.nan
    da = RNG.choice(a, (n, len(a))).mean(1)
    db = RNG.choice(b, (n, len(b))).mean(1)
    d = da - db
    return a.mean() - b.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)


def fmt_pct(x):
    return "-" if x is None or len(x) == 0 else f"{100 * x.mean():.0f} ± {100 * x.std(ddof=1) if len(x) > 1 else 0:.0f}"


def fmt_diff(a, b):
    d, lo, hi = boot_diff(a, b)
    return "-" if np.isnan(d) else f"{100 * d:+.0f} [{100 * lo:+.0f}, {100 * hi:+.0f}]"


def present():
    return {g: seeds_of(f) for g, f in GROUPS.items() if seeds_of(f)}


def status_table(lines):
    lines += ["## Runs on disk", "", "| Experiment | Seeds | Trained to | Final tests | Disturbances | Snapshots |",
              "|---|---:|---:|:-:|:-:|:-:|"]
    for g, runs in present().items():
        steps = []
        for r in runs:
            lc = Path(r) / "learning_curve.csv"
            steps.append(int(pd.read_csv(lc)["env_steps"].max()) if lc.exists() else 0)
        suf = "_b3" if g == REF else ""
        def have(name):
            return sum((Path(r) / f"{name}{suf}" / "summary.csv").exists() or (Path(r) / name / "summary.csv").exists() for r in runs)
        lines.append(f"| {g} | {len(runs)} | {min(steps):,}-{max(steps):,} | {have('evaluation')}/{len(runs)} | "
                     f"{sum((Path(r) / ('disturbances' + suf) / 'summary.csv').exists() for r in runs)}/{len(runs)} | "
                     f"{sum((Path(r) / ('snapshot_evaluation' + suf) / 'summary.csv').exists() for r in runs)}/{len(runs)} |")
    lines.append("")


def nominal_tables(lines):
    for name, title in [("evaluation", "planner as trained"), ("evaluation_policy_only", "policy network only"),
                        ("evaluation_plan64x2", "64x2 planner")]:
        ref = per_seed(REF, name, "test_set", "success")
        lines += [f"## Nominal physics, {title}: success (%), mean ± SD over seeds; difference to D [95% CI]", "",
                  "| Experiment | " + " | ".join(SETS) + " | " + " | ".join(f"vs D {s}" for s in SETS) + " | crashes outside |",
                  "|---|" + "---:|" * (2 * len(SETS) + 1)]
        for g in present():
            s = per_seed(g, name, "test_set", "success")
            c = per_seed(g, name, "test_set", "crashed")
            if not s:
                continue
            lines.append(f"| {g} | " + " | ".join(fmt_pct(s.get(k, np.array([]))) for k in SETS) + " | "
                         + " | ".join("" if g == REF else fmt_diff(s.get(k, np.array([])), ref.get(k, np.array([]))) for k in SETS)
                         + f" | {fmt_pct(c.get('outside', np.array([])))} |")
        lines.append("")


def disturbance_table(lines, policy=False):
    name = "disturbances_policy_only" if policy else "disturbances"
    groups = [g for g in present() if per_seed(g, name, ["disturbance", "strength"], "success", "_b3" if g == REF else "")]
    if not groups:
        return
    data = {g: per_seed(g, name, ["disturbance", "strength"], "success", "_b3" if g == REF else "") for g in groups}
    crashes = {g: per_seed(g, name, ["disturbance", "strength"], "crashed", "_b3" if g == REF else "") for g in groups}
    conds = list(data[groups[0]].keys())
    lines += [f"## Disturbances, 50 train_area starts, {'policy network only' if policy else 'planner'}: "
              "success % (crash %); difference to D in success [95% CI]", "",
              "| Condition | " + " | ".join(groups) + " |", "|---|" + "---:|" * len(groups)]
    for cond in conds:
        cells = []
        for g in groups:
            s, c = data[g].get(cond, np.array([])), crashes[g].get(cond, np.array([]))
            cell = f"{100 * s.mean():.0f} ({100 * c.mean():.0f})" if len(s) else "-"
            if g != REF and REF in data and len(s):
                cell += f"<br>{fmt_diff(s, data[REF].get(cond, np.array([])))}"
            cells.append(cell)
        lines.append(f"| {cond[0]} {cond[1]:g} | " + " | ".join(cells) + " |")
    lines.append("")


def smoothness_table(lines):
    lines += ["## Command smoothness (nominal, planner, all test starts): mean |a_t - a_t-1|^2 in [-1, 1] units, "
              "share of saturated commands", "", "| Experiment | jump | saturation | late error median (cm) |", "|---|---:|---:|---:|"]
    for g, runs in present().items():
        jumps, sats, late = [], [], []
        for r in runs:
            t = Path(r) / "evaluation" / "trajectories.csv"
            if not t.exists():
                continue
            df = pd.read_csv(t, usecols=["flight", "step", "thrust", "roll", "pitch", "yaw", "error_m"])
            low, high = np.array([0, -1, -1, -1.]), np.array([0.35, 1, 1, 1.])
            for _, f in df.groupby("flight"):
                a = 2 * (f[["thrust", "roll", "pitch", "yaw"]].values - low) / (high - low) - 1
                if len(a) > 101:
                    jumps.append(np.mean(np.sum(np.diff(a[100:], axis=0) ** 2, axis=1)))
                    sats.append(np.mean(np.abs(a[100:]) > 0.98))
                    late.append(f["error_m"].values[-100:].mean())
        if jumps:
            lines.append(f"| {g} | {np.mean(jumps):.3f} | {np.mean(sats):.2f} | {100 * np.median(late):.1f} |")
    lines.append("")


def snapshot_table(lines):
    lines += ["## Checkpoint chosen on the 40 validation starts vs final (planner): test success %", "",
              "| Experiment | final train/held/outside | best-on-validation train/held/outside | chosen steps |", "|---|---|---|---|"]
    for g, runs in present().items():
        fin, best, chosen = [], [], []
        for r in runs:
            df = read(r, "snapshot_evaluation", "_b3" if g == REF else "")
            if df is None:
                continue
            by = df.groupby(["checkpoint_step", "test_set"])["success"].mean().unstack()
            if "validation" not in by:
                continue
            last = by.index.max()
            pick = by["validation"].idxmax()
            fin.append([by.loc[last, s] for s in SETS])
            best.append([by.loc[pick, s] for s in SETS])
            chosen.append(pick)
        if fin:
            f, b = np.array(fin) * 100, np.array(best) * 100
            lines.append(f"| {g} | {' / '.join(f'{x:.0f}' for x in f.mean(0))} | {' / '.join(f'{x:.0f}' for x in b.mean(0))} | "
                         f"{', '.join(f'{c // 1000}k' for c in chosen)} |")
    lines.append("")


def speed_table(lines):
    lines += ["## Training wall-clock (test flights excluded)", "",
              "| Experiment | seeds | env steps | hours (mean) | env steps / s |", "|---|---:|---:|---:|---:|"]
    for g, runs in present().items():
        hours, rates, steps = [], [], []
        for r in runs:
            lc = Path(r) / "learning_curve.csv"
            if not lc.exists():
                continue
            df = pd.read_csv(lc).groupby("env_steps")["train_seconds"].first()
            # Pieces restart the clock: sum the increments, ignoring negative jumps.
            inc = np.diff(np.concatenate([[0], df.values]))
            total = inc[inc > 0].sum()
            hours.append(total / 3600)
            steps.append(df.index.max())
            rates.append(df.index.max() / total if total > 0 else np.nan)
        if hours:
            lines.append(f"| {g} | {len(hours)} | {int(np.mean(steps)):,} | {np.mean(hours):.2f} | {np.nanmean(rates):.0f} |")
    lines.append("")


def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT.mkdir(parents=True, exist_ok=True)
    made = []
    # Reward per step, per snapshot (the professor's plot), for each experiment with snapshots.
    for g, runs in present().items():
        frames = []
        for r in runs:
            for cand in ("snapshot_evaluation_b3", "snapshot_evaluation"):
                p = Path(r) / cand / "reward_per_step.csv"
                if p.exists():
                    frames.append(pd.read_csv(p))
                    break
        if not frames:
            continue
        df = pd.concat(frames)
        df = df[df.test_set == "train_area"]
        fig, ax = plt.subplots(figsize=(7, 4))
        steps = sorted(df.checkpoint_step.unique())
        cmap = plt.get_cmap("viridis")
        for i, s in enumerate(steps):
            m = df[df.checkpoint_step == s].groupby("step")["reward_mean"].mean()
            ax.plot(m.index, m.values, color=cmap(i / max(1, len(steps) - 1)), lw=1.2, label=f"{s // 1000}k")
        ax.set_xlabel("control step in the flight (50 per second)")
        ax.set_ylabel("reward at that step (mean over flights and seeds)")
        ax.set_title(f"{g}: reward per step, 50 train-area starts, by training stage")
        ax.legend(title="snapshot", fontsize=7, ncol=2)
        ax.grid(alpha=0.3)
        name = "reward_per_step_" + GROUPS[g].split("/")[-1] + ".png"
        fig.tight_layout(); fig.savefig(OUT / name, dpi=150); plt.close(fig)
        made.append(name)
    # Learning curves: success from the 21 curve flights.
    fig, ax = plt.subplots(figsize=(7, 4))
    for g, runs in present().items():
        curves = []
        for r in runs:
            lc = Path(r) / "learning_curve.csv"
            if lc.exists():
                df = pd.read_csv(lc)
                df["ok"] = (~df["crashed"].astype(str).str.lower().isin(["true", "1"])) & (df["late_error_m"] < 0.10)
                curves.append(df.groupby("env_steps")["ok"].mean())
        if curves:
            m = pd.concat(curves, axis=1).mean(axis=1)
            ax.plot(m.index / 1e6, 100 * m.rolling(4, min_periods=1).mean(), label=f"{g} ({len(curves)})")
    ax.set_xlabel("environment steps (millions)"); ax.set_ylabel("success of the 21 curve flights (%)")
    ax.set_title("Learning curves (rolling mean of 4 tests)"); ax.grid(alpha=0.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "learning_curves.png", dpi=150); plt.close(fig)
    made.append("learning_curves.png")
    return made


def main():
    if not present():
        sys.exit("no runs found under outputs/")
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["# Batch 3 analysis (generated by analyze_batch3.py)", "",
             "Success: complete 10 s flight with late error < 10 cm. Differences to D: seed means, "
             "95% bootstrap interval over seeds. 3 seeds per Batch 3 experiment: directions, not sizes.", ""]
    status_table(lines)
    nominal_tables(lines)
    disturbance_table(lines)
    disturbance_table(lines, policy=True)
    snapshot_table(lines)
    smoothness_table(lines)
    speed_table(lines)
    made = figures()
    lines += ["## Figures", ""] + [f"- `{m}`" for m in made]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
