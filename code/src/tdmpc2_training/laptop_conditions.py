"""Accuracy of the laptop options in wind and with late commands (simulation, no drone).

    .venv/bin/python code/src/tdmpc2_training/laptop_conditions.py [--models ...]

For each option (wind_demo.CANDIDATES) and each of its training runs, flies the 50 practice-area test starts
under: steady 2 m/s wind, commands 40 ms late, and both together (same starts and seeds as the tests).
Writes outputs/laptop_pack/conditions.csv (one row per flight), then prints the share of flights ending within
10, 5, 2 and 1 cm of the target, per option and condition.
"""
import argparse
import csv
import glob
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "gpu_training"))

import numpy as np  # noqa: E402

from wind_demo import CANDIDATES, OUT, RUNS  # noqa: E402

CONDITIONS = [("wind 2 m/s", "wind", {"wind": (2.0, 0.0, 0.0)}),
              ("40 ms late", "delay", {"lag": 2}),
              ("wind 2 m/s + 40 ms late", "combined", {"wind": (2.0, 0.0, 0.0), "lag": 2})]
THRESHOLDS = (10, 5, 2, 1)


def main():
    from hover_eval import TEST_SETS
    from task_eval import TaskFlightTester, load_agent, run_options, wind_profile
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["medium256_plan64x2", "medium256_planner", "small128_plan64x2"])
    a = p.parse_args()
    path = OUT / "conditions.csv"
    rows = list(csv.DictReader(open(path))) if path.exists() else []
    rows = [r for r in rows if r["model"] not in a.models]
    for name in a.models:
        folder, _, mpc, plan, label = CANDIDATES[name]
        for seed_dir in sorted(glob.glob(str(RUNS / folder / "seed_*"))):
            agent, _, cfg = load_agent(Path(seed_dir))
            if plan:
                plans, rounds = (int(x) for x in plan.split("x"))
                agent = agent.replace(population_size=plans, mppi_iterations=rounds, num_elites=max(1, plans // 8),
                                      policy_prior_samples=min(agent.policy_prior_samples, plans // 4))
            tester = TaskFlightTester(run_options(cfg).nominal(), mpc=mpc)
            for cond, kind, change in CONDITIONS:
                flights = tester.fly(agent, TEST_SETS["train_area"], seed=cfg.seed + 7000, **tester.physics(change),
                                     wind=wind_profile(kind, change, 500))
                for i, fl in enumerate(flights):
                    s = fl.summary()
                    rows.append({"model": name, "seed": Path(seed_dir).name, "condition": cond, "flight": i,
                                 "crashed": s["crashed"], "late_error_m": s["late_error_m"]})
                done = [r for r in rows if r["model"] == name and r["seed"] == Path(seed_dir).name and r["condition"] == cond]
                print(f"{name:20s} {Path(seed_dir).name} {cond:26s} within 2 cm "
                      f"{100 * np.mean([str(r['crashed']) == 'False' and float(r['late_error_m']) < 0.02 for r in done]):5.1f}%",
                      flush=True)
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    for name in a.models:
        for cond, _, _ in CONDITIONS:
            mine = [r for r in rows if r["model"] == name and r["condition"] == cond]
            ok = lambda cm: 100 * np.mean([str(r["crashed"]) == "False" and float(r["late_error_m"]) < cm / 100  # noqa: E731
                                           for r in mine])
            print(f"{CANDIDATES[name][4]:36s} {cond:26s} " + "  ".join(f"<{cm}cm {ok(cm):5.1f}%" for cm in THRESHOLDS))


if __name__ == "__main__":
    main()
