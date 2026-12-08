"""Stress tests: harder disturbances than task_eval.py, for models that pass all of those. Nothing is trained.

Added Nov 22, 2026, after wave 4: with rate commands nearly every arm scores
~100 % on task_eval's disturbances, so those tests no longer separate arms.
These conditions go beyond every training range (written down before any
stress result was seen) and are scored by success AND by continuous measures
(late error in cm, time within 10 cm, command jumps), so ceiling effects do
not hide differences.

    .venv/bin/python code/src/tdmpc2_training/stress_eval.py <run_dir>    # final snapshot
    .venv/bin/python code/src/tdmpc2_training/stress_eval.py --pid --out outputs/batch3/pid_rate

-> <run_dir>/stress/summary.csv (planner as trained) and stress_plan64x2/summary.csv
(laptop-sized planner), the 50 train_area starts per condition, seed + 5000.
Rate-only conditions (motor lag, loop strength) are skipped for torque runs.
"""
import argparse
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "gpu_training"))

import numpy as np  # noqa: E402

STRESS = (
    [("none", 0.0, {})]
    + [("wind", s, {"wind": (s, 0.0, 0.0)}) for s in (4.0, 5.0, 6.0)]
    + [("wind_diag", 4.0, {"wind": (2.83, 2.83, 0.0)})]
    + [("gust", s, {"gust": s}) for s in (8.0, 10.0, 12.0)]
    + [("mass", s, {"mass": s}) for s in (1.2, 1.3)]
    + [("motor", s, {"motor": s}) for s in (0.85, 0.8)]
    + [("delay", s, {"lag": int(s)}) for s in (3, 4)]
    + [("combined", 2.0, {"wind": (2.0, 0.0, 0.0), "mass": 1.10, "motor": 0.90, "lag": 2}),
       ("combined", 3.0, {"wind": (3.0, 0.0, 0.0), "mass": 1.15, "motor": 0.85, "lag": 2})]
)
RATE_STRESS = (
    [("motor_lag", s, {"motor_tau": s}) for s in (0.15, 0.2)]
    + [("loop", s, {"torque_scale": s}) for s in (0.3, 3.0)]
    + [("combined_rate", 3.0, {"wind": (3.0, 0.0, 0.0), "mass": 1.15, "motor": 0.85, "lag": 2,
                               "motor_tau": 0.08, "torque_scale": 0.6})]
)

# Wave 9 (Dec 8, 2026): the real drone's measured delays (flight logs of Dec 7: rotation command ->
# gyro 80 ms = 4 steps, thrust -> height 100-120 ms) with other troubles on top. --set real.
REAL_STRESS = (
    [("real", float(L), {"lag": L, "motor_tau": tau}) for L, tau in ((3, 0.05), (4, 0.05), (5, 0.08), (6, 0.08),
                                                                   (8, 0.05))]
    + [("real_wind", s, {"lag": 4, "motor_tau": 0.05, "wind": (s, 0.0, 0.0)}) for s in (2.0, 4.0)]
    + [("real_gust", 8.0, {"lag": 4, "motor_tau": 0.05, "gust": 8.0})]
    + [("real_mass", 1.2, {"lag": 4, "motor_tau": 0.05, "mass": 1.2})]
    + [("real_motor", 0.85, {"lag": 4, "motor_tau": 0.05, "motor": 0.85})]
    + [("real_combined", 3.0, {"wind": (3.0, 0.0, 0.0), "mass": 1.15, "motor": 0.85, "lag": 4,
                               "motor_tau": 0.08, "torque_scale": 0.6})]
)


def run(fly_fn, tester, conditions, seed, step, decision, path):
    from hover_eval import TEST_SETS, _write_rows
    from task_eval import rows_for, wind_profile
    rows = []
    for kind, strength, change in conditions:
        flights = fly_fn(tester, TEST_SETS["train_area"], seed + 5000, change, kind)
        mine = rows_for(flights, disturbance=kind, strength=strength, seed=seed, checkpoint_step=step,
                        decision=decision)
        rows += mine
        late = np.median([r["late_error_m"] for r in mine]) * 100
        print(f"  {decision:<14} {kind:<13} {strength:>5}: success {np.mean([r['success'] for r in mine]):4.0%} "
              f"crash {np.mean([r['crashed'] for r in mine]):4.0%} median late error {late:6.1f} cm", flush=True)
    os.makedirs(path.parent, exist_ok=True)
    _write_rows(path, rows, append=False)


def main():
    from task_eval import TaskFlightTester, load_agent, run_options, wind_profile
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run_dir", type=Path, nargs="?")
    p.add_argument("--pid", action="store_true", help="fly the cascaded PID (pid_baseline.py) instead")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--set", default="stress", choices=["stress", "real"],
                   help="stress: the Nov 22 conditions; real: the real drone's delays (rate runs, -> stress_real*)")
    p.add_argument("--modes", default="planner,plan64x2",
                   help="comma list of planner (as trained, -> stress/), plan64x2 (-> stress_plan64x2/), "
                        "policy (policy network alone, the laptop mode, -> stress_policy_only/)")
    a = p.parse_args()
    modes = a.modes.split(",")
    t0 = time.time()

    def fly(agent):
        return lambda t, starts, seed, change, kind: t.fly(agent, starts, seed=seed, **t.physics(change),
                                                           wind=wind_profile(kind, change, 500))

    if a.pid:
        from hover_task import TaskOptions
        from pid_baseline import CascadePID
        out = a.out or Path("outputs/batch3/pid_rate")
        tester = TaskFlightTester(TaskOptions(control="rate", history_len=5, obs_command="latest"), mpc=True)
        run(fly(CascadePID()), tester, STRESS + RATE_STRESS, 0, 0, "cascade_pid", out / "stress" / "summary.csv")
    else:
        agent, step, cfg = load_agent(a.run_dir)
        options = run_options(cfg).nominal()
        out = a.out or a.run_dir
        conds = STRESS + (RATE_STRESS if options.control == "rate" else [])
        if a.set == "real":
            conds = [("none", 0.0, {})] + REAL_STRESS
        testers = {True: TaskFlightTester(options, mpc=True), False: TaskFlightTester(options, mpc=False)}
        small = agent.replace(population_size=64, mppi_iterations=2, num_elites=8,
                              policy_prior_samples=min(agent.policy_prior_samples, 16))
        planner = f"planner_{agent.population_size}x{agent.mppi_iterations}"
        print(f"{a.run_dir}: step {step}, seed {cfg.seed}, commands '{options.control}'", flush=True)
        jobs = {"planner": ("stress", agent, planner, True),
                "plan64x2": ("stress_plan64x2", small, "planner_64x2", True),
                "policy": ("stress_policy_only", agent, "policy_only", False)}
        for mode in modes:
            name, ag, decision, mpc = jobs[mode]
            if a.set == "real":
                name = name.replace("stress", "stress_real")
            path = out / name / "summary.csv"
            if path.exists() and not a.overwrite:
                print(f"  {path} exists, skipped")
                continue
            run(fly(ag), testers[mpc], conds, cfg.seed, step, decision, path)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
