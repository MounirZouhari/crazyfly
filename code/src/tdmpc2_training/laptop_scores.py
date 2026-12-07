"""Scores, ranking and figures of the laptop candidates (wind_demo.CANDIDATES). Nothing is flown.

    .venv/bin/python code/src/tdmpc2_training/laptop_scores.py            # scores.csv + ranking
    .venv/bin/python code/src/tdmpc2_training/laptop_scores.py --figure   # figures/timing.png, figures/ranking.png

Reads the summaries already written by task_eval.py and stress_eval.py in outputs/batch3/<folder>/seed_*/,
for the mode each candidate runs in:
  full planner   evaluation/        disturbances/              stress/
  small planner  evaluation_plan64x2/   (never run)            stress_plan64x2/
  no planner     evaluation_policy_only/ disturbances_policy_only/ stress_policy_only/
Every number is the mean over all training runs (seeds) of the model that have the file.
"""
import csv
import glob
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from wind_demo import CANDIDATES, OUT, RUNS, TIMING_ONLY  # noqa: E402

GROUPS = ("train_area", "held_out", "outside")
DISTURBANCES = (("wind", "1"), ("wind", "2"), ("mass", "1.15"), ("motor", "0.9"), ("delay", "2"), ("gust", "4"),
                ("combined", "2"))


def folders(mpc, plan):
    if not mpc:
        return "evaluation_policy_only", "disturbances_policy_only", "stress_policy_only"
    if plan:
        return "evaluation_plan64x2", None, "stress_plan64x2"
    return "evaluation", "disturbances", "stress"


def ok(r):
    return str(r["crashed"]).lower() not in ("true", "1") and float(r["late_error_m"]) < 0.10


def final_rows(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if rows and "checkpoint_step" in rows[0]:
        last = max(int(r["checkpoint_step"]) for r in rows)
        rows = [r for r in rows if int(r["checkpoint_step"]) == last]
    return rows


def seed_scores(seed_dir, mpc, plan):
    ev, di, st = folders(mpc, plan)
    out = {}
    p = seed_dir / ev / "summary.csv"
    if p.exists():
        rows = [r for r in final_rows(p) if r["test_set"] in GROUPS]
        for g in GROUPS:
            out[g] = 100 * np.mean([ok(r) for r in rows if r["test_set"] == g])
        out["normal"] = 100 * np.mean([ok(r) for r in rows])
        alive = [str(r["crashed"]).lower() not in ("true", "1") for r in rows]
        for cm in (5, 2, 1):                           # stricter bars: the 10 cm one is passed by everything now
            out[f"within{cm}"] = 100 * float(np.mean([a and float(r["late_error_m"]) < cm / 100
                                                      for a, r in zip(alive, rows)]))
        out["precision_cm"] = 100 * float(np.median([float(r["late_error_m"]) for r in rows]))
        out["crash_pct"] = 100 * float(np.mean([str(r["crashed"]).lower() in ("true", "1") for r in rows]))
    if di and (seed_dir / di / "summary.csv").exists():
        rows = final_rows(seed_dir / di / "summary.csv")
        vals = []
        for kind, strength in DISTURBANCES:
            mine = [r for r in rows if r["disturbance"] == kind and r["strength"] == strength]
            if mine:
                out[f"{kind}{strength}"] = 100 * float(np.mean([ok(r) for r in mine]))
                vals.append(out[f"{kind}{strength}"])
        out["disturbance"] = float(np.mean(vals)) if vals else np.nan
    if (seed_dir / st / "summary.csv").exists():
        rows = [r for r in final_rows(seed_dir / st / "summary.csv") if r["disturbance"] != "none"]
        out["hard"] = 100 * float(np.mean([ok(r) for r in rows]))
    return out


KEYS = ("train_area", "held_out", "outside", "normal", "within5", "within2", "within1", "precision_cm", "crash_pct",
        "disturbance", "hard") + tuple(
    f"{k}{s}" for k, s in DISTURBANCES)
# metric, better when higher?, label
RANKED = (("within2", True, "Ended within 2 cm (normal tests)"), ("precision_cm", False, "Precision"),
          ("hard", True, "Hard-test success"))
SHOWN = RANKED[:2] + (("crash_pct", False, "Crashes (normal tests)"),) + RANKED[2:]
ROUND = {"within2": 0, "precision_cm": 1, "hard": 0}    # values equal at this rounding share a rank


def main():
    bench = {}
    if (OUT / "bench.csv").exists():
        bench = {r["model"]: r for r in csv.DictReader(open(OUT / "bench.csv"))}
    out_rows = []
    for name, (folder, seed, mpc, plan, label) in CANDIDATES.items():
        per = [seed_scores(Path(s), mpc, plan) for s in sorted(glob.glob(str(RUNS / folder / "seed_*")))]
        row = {"model": name, "label": label, "folder": folder, "runs": len(per)}
        for k in KEYS:
            vals = [x[k] for x in per if k in x and not np.isnan(x[k])]
            row[k] = round(float(np.mean(vals)), 2) if vals else ""
            if k in ("normal", "hard"):
                row[f"{k}_runs"] = len(vals)
        row["median_ms"] = bench.get(name, {}).get("median_ms", "")
        row["p99_ms"] = bench.get(name, {}).get("p99_ms", "")
        out_rows.append(row)
    # ranking: rank on each metric (1 = best), overall = mean rank over the metrics the model has
    for metric, higher, _ in RANKED:
        have = [r for r in out_rows if r[metric] != ""]
        key = lambda r: round(r[metric], ROUND[metric]) * (-1 if higher else 1)  # noqa: E731
        have.sort(key=key)
        for r in have:                                  # tied values get the average of their positions
            pos = [i + 1 for i, x in enumerate(have) if key(x) == key(r)]
            r[f"rank_{metric}"] = float(np.mean(pos))
    for r in out_rows:
        ranks = [r[f"rank_{m}"] for m, _, _ in RANKED if f"rank_{m}" in r]
        r["rank_mean"] = round(float(np.mean(ranks)), 2)
    out_rows.sort(key=lambda r: r["rank_mean"])
    for i, r in enumerate(out_rows):
        r["overall_rank"] = i + 1
    keys = []
    for r in out_rows:
        keys += [k for k in r if k not in keys]
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(out_rows)
    print(f"{'#':>2} {'model':36s} {'within2':>7} {'precision':>9} {'crashes':>8} {'hard':>6}  ms")
    for r in out_rows:
        print(f"{r['overall_rank']:>2} {r['label']:36s} {r['within2']:>7} {r['precision_cm']:>8} {r['crash_pct']:>8} "
              f"{r['hard']:>6}  {r['median_ms']}")


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from wind_demo import COLORS
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    # 1. time per command, every model and mode (why these candidates)
    bench = list(csv.DictReader(open(OUT / "bench.csv")))
    table = {**CANDIDATES, **TIMING_ONLY}
    bench = [r for r in bench if r["model"] in table]
    bench.sort(key=lambda r: float(r["median_ms"]))
    fig, ax = plt.subplots(figsize=(11, 5.2))
    y = np.arange(len(bench))
    for i, r in enumerate(bench):
        med, p99 = float(r["median_ms"]), float(r["p99_ms"])
        chosen = r["model"] in CANDIDATES
        ax.barh(i, med, color=COLORS.get(r["model"], "#c8ccd2"), edgecolor="none")
        ax.plot([med, min(p99, 58)], [i, i], color="#17212b", lw=1)
        note = "" if chosen else "  (width 512: left out, too slow)"
        if p99 > 58:
            note += f"  [99% under {p99:.0f} ms]"
        ax.text(max(med, min(p99, 58)) + 1, i, f"{med:.1f} ms{note}", va="center", fontsize=9,
                color="#17212b" if chosen else "#7b8794",
                bbox=dict(facecolor="white", edgecolor="none", pad=1, alpha=0.85))
    ax.set_xlim(0, 125)
    ax.axvline(20, color="#c53030", lw=1.5, ls="--")
    ax.text(20.5, -0.6, "limit: one command every 20 ms", color="#c53030", fontsize=9, va="top")
    ax.set_yticks(y, [table[r["model"]][4] for r in bench], fontsize=9)
    ax.set_xlabel("time per command on this laptop (ms): bar = typical, thin line = 99% of commands under")
    ax.set_title("Time per command on this laptop (Intel i5 CPU, no graphics card)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "timing.png", dpi=150)
    plt.close(fig)
    # 2. ranking: the four accuracy metrics side by side, models in ranking order
    scores = list(csv.DictReader(open(OUT / "scores.csv")))
    scores.sort(key=lambda r: int(r["overall_rank"]))
    fig, axes = plt.subplots(1, len(SHOWN), figsize=(16, 4.6), sharey=True)
    y = np.arange(len(scores))
    labels = [f"#{r['overall_rank']}  {r['label'].replace(', ', chr(10))}" for r in scores]
    for ax, (metric, higher, title) in zip(axes, SHOWN):
        vals = [float(r[metric]) if r[metric] != "" else np.nan for r in scores]
        ax.barh(y, np.nan_to_num(vals), color=[COLORS[r["model"]] for r in scores])
        top = max(np.nanmax(vals), 1.0)
        for i, v in enumerate(vals):
            ax.text((0 if np.isnan(v) else v) + top * 0.02, i,
                    "not tested" if np.isnan(v) else (f"{v:.1f} cm" if metric == "precision_cm"
                                                      else f"{v:.1f}%" if metric == "crash_pct" else f"{v:.0f}%"),
                    va="center", fontsize=9)
        ax.set_xlim(0, top * 1.3)
        ax.set_title(title + ("\n(lower = better)" if not higher else "\n(higher = better)")
                     + ("" if metric in ROUND else ", not used to rank"), fontsize=10)
    axes[0].set_yticks(y, labels, fontsize=9)
    axes[0].invert_yaxis()
    fig.suptitle("Ranking of the small and medium models: average place on ending within 2 cm, precision and hard-test success (all training runs)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "ranking.png", dpi=150)
    plt.close(fig)
    print("wrote", OUT / "figures" / "timing.png", "and ranking.png")


if __name__ == "__main__":
    figure() if "--figure" in sys.argv else main()
