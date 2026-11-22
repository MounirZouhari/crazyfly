"""Batch 3 tests of a trained TD-MPC2 hover agent, for Batch 2 and Batch 3 runs alike. Nothing is trained.

One process does every test of a run, so the flight is compiled once:

    .venv/bin/python code/src/tdmpc2_training/task_eval.py <run_dir> --final
    .venv/bin/python code/src/tdmpc2_training/task_eval.py <run_dir> --disturbances
    .venv/bin/python code/src/tdmpc2_training/task_eval.py <run_dir> --snapshots
    .venv/bin/python code/src/tdmpc2_training/task_eval.py <run_dir> --all

Flights run on hover_task.HoverTask with the run's own observation (memory,
previous-command convention) and NOMINAL physics unless a disturbance is
applied. A Batch 2 run (no env.task in its config) is flown with the default
TaskOptions, which reproduce its training environment exactly; under a command
delay its previous-command slot then holds the command SENT (Batch 2's
eval_disturbances.py put the received command there), so Batch 2 and Batch 3
agents face identical delays here. Output folders end in `_b3` for Batch 2
runs so their earlier results are never overwritten.

--final        all test sets (hover_eval.TEST_SETS): planner as trained, policy
               network only, 64x2 planner -> evaluation*/summary.csv,
               trajectories.csv for the planner
--disturbances the 50 train_area starts under every condition of CONDITIONS,
               planner and policy network -> disturbances*/summary.csv
--snapshots    every kept snapshot on the 40 validation starts and all test
               starts (planner) -> snapshot_evaluation/summary.csv, plus the
               reward of every step averaged per snapshot and test set
               (reward_per_step.csv: the professor's reward-per-step plot)

Seeds of the sensor and planner noise follow the Batch 2 scripts (training
seed + 2000 final, + 3000 disturbances, + 4000 snapshots), so conditions are
paired within a run.
"""
import argparse
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "gpu_training"))

import jax
import jax.numpy as jnp
import numpy as np

from constants import TARGET_POS
from eval_hover import load_agent
from eval_snapshots import validation_starts
from hover_eval import TEST_SETS, Flight, _write_rows, resolve_starts, write_trajectories
from hover_task import HoverTask, TaskOptions, nominal_dynamics, to_agent_units, to_drone_units

CONTROL_DT = 0.02
SUCCESS_M = 0.10

# (name, strength, physics changes). Wind along +x unless stated. The first
# block repeats the Batch 2 disturbance tests; the second adds the lighter and
# stronger sides of the Batch 3 training ranges and a combined condition.
CONDITIONS = (
    [("none", 0.0, {})]
    + [("wind", s, {"wind": (s, 0.0, 0.0)}) for s in (0.5, 1.0, 2.0, 3.0, 4.0)]
    + [("gust", s, {"gust": s}) for s in (2.0, 4.0, 6.0)]
    + [("mass", s, {"mass": s}) for s in (0.95, 1.05, 1.10, 1.15)]
    + [("motor", s, {"motor": s}) for s in (1.05, 0.95, 0.90)]
    + [("delay", s, {"lag": int(s)}) for s in (1, 2)]
    + [("combined", 1.0, {"wind": (1.0, 0.0, 0.0), "mass": 1.05, "motor": 0.95, "lag": 1}),
       ("combined", 2.0, {"wind": (2.0, 0.0, 0.0), "mass": 1.10, "motor": 0.90, "lag": 2})]
)
# Rate-command runs only (control='rate', rate_control.py): the parts of the
# real drone's inner loop that are not known. Motor lag (nominal 0.02 s; with
# no lag at all the firmware's D term makes the simulated loop unstable, so
# 0.01 s is the fastest tested) and the rate-loop strength (moments times the
# strength: inertia, arm, PWM-to-force slope, battery).
RATE_CONDITIONS = (
    [("motor_lag", s, {"motor_tau": s}) for s in (0.01, 0.05, 0.1)]
    + [("loop", s, {"torque_scale": s}) for s in (0.5, 0.7, 1.5, 2.0)]
    + [("combined_rate", 1.0, {"wind": (1.0, 0.0, 0.0), "mass": 1.05, "motor": 0.95, "lag": 1,
                               "motor_tau": 0.05, "torque_scale": 0.7})]
)
GUST_START_S, GUST_LENGTH_S = 3.0, 1.0


def run_options(cfg):
    """TaskOptions describing what the agent of a run observes."""
    if cfg.env.get("task") is not None:
        return TaskOptions.from_config(cfg.env.task, cfg.env)
    return TaskOptions(metric_target=bool(cfg.env.get("metric_target", False)))


class TaskFlightTester:
    """Flies a batch of flights on HoverTask; physics and lag can differ per call."""

    def __init__(self, options: TaskOptions, flight_steps=500, mpc=True):
        self.task = HoverTask(options)
        self.flight_steps = int(flight_steps)
        self.mpc = bool(mpc)
        self._fly = jax.jit(self._fly_batch)

    def physics(self, change):
        """Keyword arguments of fly() for one entry of CONDITIONS / RATE_CONDITIONS (wind apart)."""
        return {"mass": change.get("mass", 1.0), "motor": change.get("motor", 1.0), "lag": change.get("lag", 0),
                "motor_tau": change.get("motor_tau"), "torque_scale": change.get("torque_scale", 1.0)}

    def fly(self, agent, starts, seed, mass=1.0, motor=1.0, lag=0, wind=None, motor_tau=None, torque_scale=1.0):
        """wind: (flight_steps, 3) m/s per control step, or None. motor_tau (s; default the
        run's nominal) and torque_scale act only with control='rate'."""
        names, starts = resolve_starts(starts)
        n = len(starts)
        targets = np.tile(np.asarray(TARGET_POS, np.float32), (n, 1))
        motor_tau = self.task.options.motor_tau if motor_tau is None else motor_tau
        dyn = nominal_dynamics(n, lag=lag, mass=mass, motor=motor, motor_tau=motor_tau, torque_scale=torque_scale)
        if wind is None:
            wind = np.zeros((self.flight_steps, 3), np.float32)
        reset_key, plan_key = jax.random.split(jax.random.PRNGKey(seed))
        keys = jax.random.split(reset_key, n)
        traj = jax.device_get(self._fly(agent, keys, starts, targets, dyn, plan_key,
                                        jnp.asarray(wind, jnp.float32)))
        flights = []
        for i, name in enumerate(names):
            steps_flown = int(traj["alive"][:, i].sum())
            flights.append(Flight(
                start_name=name, start=starts[i], target=targets[i],
                position=traj["position"][:, i], command=traj["command"][:, i],
                reward=traj["reward"][:, i], steps_flown=steps_flown,
                crashed=bool(traj["done"][:steps_flown, i].any())))
        return flights

    def _fly_batch(self, agent, keys, starts, targets, dyn, plan_key, wind):
        states = jax.vmap(self.task.init)(keys, starts, targets, dyn)
        step_all = jax.vmap(self.task.step)
        n, horizon, action_dim = len(starts), agent.horizon, agent.model.action_dim
        plan = (jnp.zeros((n, horizon, action_dim)), jnp.full((n, horizon, action_dim), agent.max_plan_std))

        def control_step(carry, inputs):
            states, plan, alive = carry
            key, wind_now = inputs
            if self.mpc:
                action, plan = agent.act(states.obs, prev_plan=plan, deterministic=True, train=False, key=key)
            else:
                action, _ = agent.act(states.obs, mpc=False, deterministic=True, train=False, key=key)
            command = to_drone_units(action)
            info = dict(states.info)
            info["wind"] = jnp.broadcast_to(wind_now, (n, 3))
            # The reward recorded is the lab's: HoverTask.step subtracted the
            # smoothness penalty (if any), so it is added back here and every
            # run is compared on the same scale.
            w = self.task.options.smooth_weight
            change = to_agent_units(command) - to_agent_units(info["prev_sent"])
            penalty = w * jnp.sum(change ** 2, axis=1) * info["has_prev"]
            states = step_all(states.replace(info=info), command)
            done = states.done > 0
            record = {"position": states.data.qpos[:, :3], "command": command,
                      "reward": states.reward + penalty, "done": done, "alive": alive}
            return (states, plan, alive & ~done), record

        steps_keys = jax.random.split(plan_key, self.flight_steps)
        _, traj = jax.lax.scan(control_step, (states, plan, jnp.ones(n, bool)), (steps_keys, wind))
        return traj


def command_stats(flight):
    """Mean squared change of the command between steps ([-1, 1] units) and saturation share."""
    sent = np.asarray(to_agent_units(jnp.asarray(flight.command[:flight.steps_flown])))
    if len(sent) < 2:
        return float("nan"), float("nan")
    jump = float(np.mean(np.sum(np.diff(sent, axis=0) ** 2, axis=1)))
    saturated = float(np.mean(np.abs(sent) > 0.98))
    return jump, saturated


def rows_for(flights, **extra):
    rows = []
    for i, f in enumerate(flights):
        s = f.summary()
        jump, sat = command_stats(f)
        s["success"] = (not s["crashed"]) and s["late_error_m"] < SUCCESS_M
        s["command_jump"] = jump
        s["saturation"] = sat
        rows.append({**extra, "flight": i, **s})
    return rows


def wind_profile(kind, change, steps):
    wind = np.zeros((steps, 3), np.float32)
    if "wind" in change:
        wind[:] = change["wind"]
    if "gust" in change:
        t = np.arange(steps) * CONTROL_DT
        wind[(t >= GUST_START_S) & (t < GUST_START_S + GUST_LENGTH_S), 0] = change["gust"]
    return wind


def print_groups(label, rows, groups):
    parts = []
    for g in groups:
        mine = [r for r in rows if r["test_set"] == g]
        if mine:
            parts.append(f"{g} {np.mean([r['success'] for r in mine]):.0%}/{np.mean([r['crashed'] for r in mine]):.0%}")
    print(f"{label}: success/crash " + ", ".join(parts), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run_dir", type=Path)
    p.add_argument("--final", action="store_true")
    p.add_argument("--disturbances", action="store_true")
    p.add_argument("--snapshots", action="store_true")
    p.add_argument("--all", action="store_true")
    p.add_argument("--snapshot", type=int, default=None, help="use this snapshot for --final/--disturbances")
    p.add_argument("--suffix", default=None, help="output folder suffix (default '' for Batch 3 runs, '_b3' otherwise)")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    if args.all:
        args.final = args.disturbances = args.snapshots = True
    if not (args.final or args.disturbances or args.snapshots):
        p.error("choose --final, --disturbances, --snapshots or --all")

    agent, step, cfg = load_agent(args.run_dir, snapshot=args.snapshot)
    options = run_options(cfg).nominal()
    suffix = args.suffix if args.suffix is not None else ("" if cfg.env.get("task") is not None else "_b3")
    if args.snapshot is not None:
        suffix = f"_snapshot{args.snapshot}{suffix}"
    print(f"{args.run_dir}: step {step}, seed {cfg.seed}, observation {options.obs_size} numbers "
          f"(memory {options.history_len}), previous command '{options.obs_command}', "
          f"commands '{options.control}'", flush=True)
    planner = f"planner_{agent.population_size}x{agent.mppi_iterations}"
    t0 = time.time()

    def out(name):
        d = args.run_dir / f"{name}{suffix}"
        if (d / "summary.csv").exists() and not args.overwrite:
            print(f"  {d} exists, skipped")
            return None
        os.makedirs(d, exist_ok=True)
        return d

    testers = {}

    def tester(mpc):
        if mpc not in testers:
            testers[mpc] = TaskFlightTester(options, mpc=mpc)
        return testers[mpc]

    if args.final:
        starts = [e for name in TEST_SETS for e in TEST_SETS[name]]
        small = agent.replace(population_size=64, mppi_iterations=2, num_elites=8,
                              policy_prior_samples=min(agent.policy_prior_samples, 16))
        for name, ag, mpc, decision in [("evaluation", agent, True, planner),
                                        ("evaluation_policy_only", agent, False, "policy_only"),
                                        ("evaluation_plan64x2", small, True, "planner_64x2")]:
            d = out(name)
            if d is None:
                continue
            flights = tester(mpc).fly(ag, starts, seed=cfg.seed + 2000)
            rows = rows_for(flights, seed=cfg.seed, checkpoint_step=step, decision=decision)
            _write_rows(d / "summary.csv", rows, append=False)
            if name == "evaluation":
                write_trajectories(d / "trajectories.csv", flights)
            print_groups(f"  {name}", rows, list(TEST_SETS))

    if args.disturbances:
        starts = TEST_SETS["train_area"]
        for name, mpc, decision in [("disturbances", True, planner), ("disturbances_policy_only", False, "policy_only")]:
            d = out(name)
            if d is None:
                continue
            rows = []
            conditions = CONDITIONS + (RATE_CONDITIONS if options.control == "rate" else [])
            for kind, strength, change in conditions:
                t = tester(mpc)
                flights = t.fly(agent, starts, seed=cfg.seed + 3000, **t.physics(change),
                                wind=wind_profile(kind, change, 500))
                mine = rows_for(flights, disturbance=kind, strength=strength, seed=cfg.seed,
                                checkpoint_step=step, decision=decision)
                rows += mine
                print(f"  {name} {kind:<8} {strength:>5}: success {np.mean([r['success'] for r in mine]):.0%} "
                      f"crash {np.mean([r['crashed'] for r in mine]):.0%}", flush=True)
            _write_rows(d / "summary.csv", rows, append=False)

    if args.snapshots:
        d = out("snapshot_evaluation")
        snap_dir = args.run_dir / "snapshots"
        steps = sorted(int(q.name) for q in snap_dir.iterdir() if q.name.isdigit()) if snap_dir.exists() else []
        if d is not None and steps:
            starts = validation_starts() + [e for g in ("train_area", "held_out", "outside") for e in TEST_SETS[g]]
            rows, reward_rows = [], []
            for s in steps:
                snap, _, _ = load_agent(args.run_dir, snapshot=s)
                flights = tester(True).fly(snap, starts, seed=cfg.seed + 4000)
                mine = rows_for(flights, seed=cfg.seed, checkpoint_step=s, decision=planner)
                rows += mine
                print_groups(f"  snapshot {s:>8}", mine, ["validation", "train_area", "held_out", "outside"])
                groups = {}
                for f in flights:
                    g = f.start_name.split("/")[0]
                    r = np.where(np.arange(500) < f.steps_flown, f.reward, 0.0)   # 0 after a crash
                    groups.setdefault(g, []).append(r)
                for g, rs in groups.items():
                    rs = np.stack(rs)
                    for t in range(rs.shape[1]):
                        reward_rows.append({"seed": cfg.seed, "checkpoint_step": s, "test_set": g, "step": t,
                                            "reward_mean": rs[:, t].mean(), "reward_median": np.median(rs[:, t]),
                                            "alive_fraction": float(np.mean([t < f.steps_flown for f in flights
                                                                             if f.start_name.startswith(g)]))})
            _write_rows(d / "summary.csv", rows, append=False)
            _write_rows(d / "reward_per_step.csv", reward_rows, append=False)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
