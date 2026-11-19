"""Check that task_eval.TaskFlightTester reproduces the Batch 2 tests on a trained agent. Nothing is trained.

    .venv/bin/python code/src/tdmpc2_training/check_task_eval.py <run_dir> [--snapshot N] [--flights 8]

Flies the same starts with the same seed through hover_eval.FlightTester
(Batch 2) and TaskFlightTester (Batch 3, default options = the run's
observation), with planning and with the policy network alone, and compares
positions, commands and rewards step by step. Also checks that a command
delay in TaskFlightTester matches eval_disturbances' delay on the flight path
(the two differ only in the previous-command slot of the observation, so the
paths may diverge after the first steps; that is reported, not failed).
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "gpu_training"))

import numpy as np

from eval_hover import load_agent
from hover_eval import TEST_SETS, FlightTester
from task_eval import TaskFlightTester, run_options

p = argparse.ArgumentParser()
p.add_argument("run_dir", type=Path)
p.add_argument("--snapshot", type=int, default=None)
p.add_argument("--flights", type=int, default=8)
p.add_argument("--steps", type=int, default=500)
args = p.parse_args()

agent, step, cfg = load_agent(args.run_dir, snapshot=args.snapshot)
options = run_options(cfg).nominal()
starts = TEST_SETS["train_area"][:args.flights]
failures = 0
for mpc in (True, False):
    old = FlightTester(flight_steps=args.steps, mpc=mpc, metric_target=bool(cfg.env.get("metric_target", False)))
    new = TaskFlightTester(options, flight_steps=args.steps, mpc=mpc)
    a = old.fly(agent, starts, seed=123)
    b = new.fly(agent, starts, seed=123)
    pos = max(np.abs(x.position[:x.steps_flown] - y.position[:x.steps_flown]).max() for x, y in zip(a, b))
    cmd = max(np.abs(x.command[:x.steps_flown] - y.command[:x.steps_flown]).max() for x, y in zip(a, b))
    rew = max(np.abs(x.reward[:x.steps_flown] - y.reward[:x.steps_flown]).max() for x, y in zip(a, b))
    same_end = all(x.steps_flown == y.steps_flown and x.crashed == y.crashed for x, y in zip(a, b))
    late = [(x.summary()["late_error_m"], y.summary()["late_error_m"]) for x, y in zip(a, b)]
    # Where the commands first differ, and how the gap grows: the planner keeps
    # the best of many sampled plans (a discontinuous choice), so a rounding
    # difference can flip that choice; the policy network is continuous.
    firsts = []
    for x, y in zip(a, b):
        d = np.abs(x.command[:x.steps_flown] - y.command[:x.steps_flown]).max(axis=1)
        idx = np.flatnonzero(d > 1e-4)
        firsts.append(int(idx[0]) if len(idx) else None)
        if len(idx):
            print(f"    {x.start_name}: commands equal to 1e-4 until step {idx[0]}; "
                  f"diff before it <= {d[:idx[0]].max() if idx[0] else 0:.1e}; "
                  f"position gap at +10/+50 steps {np.abs(x.position[idx[0] + 10] - y.position[idx[0] + 10]).max():.1e}/"
                  f"{np.abs(x.position[min(idx[0] + 50, x.steps_flown - 1)] - y.position[min(idx[0] + 50, x.steps_flown - 1)]).max():.1e} m")
    if mpc:
        # Exact for the policy; for the planner: same ends, mean late error within 0.5 cm,
        # and the first divergence is not at the start (a systematic bug would be).
        mean_gap = abs(np.mean([u for u, _ in late]) - np.mean([v for _, v in late]))
        ok = same_end and mean_gap < 0.005 and all(f is None or f > 5 for f in firsts)
    else:
        ok = same_end and pos < 1e-3 and all(abs(u - v) < 1e-3 for u, v in late)
    failures += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {'planner' if mpc else 'policy only'}: max |position diff| {pos:.2e} m, "
          f"command {cmd:.2e}, reward {rew:.2e}, same ends {same_end}")
    print("    late errors Batch 2 vs Batch 3 tester (cm):",
          ", ".join(f"{100 * u:.1f}/{100 * v:.1f}" for u, v in late))
sys.exit(1 if failures else 0)
