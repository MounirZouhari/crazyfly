"""Target-following tests (wave 9, Dec 8, 2026): still and moving targets under real-drone delays. Nothing is trained.

Every model is flown on the same 50 train_area starts (seed + 6000) for each MOTION x ENV
condition, 10 s per flight, and scored on the last 7 s (the first 3 s are the approach):
tracking error to the CURRENT target position, the share of time within 5 / 10 / 20 cm,
crashes, command jumps and saturation. Hover-only models are flown exactly as the real
drone's flight script feeds them: position as if the target sat at TARGET_POS and velocity
relative to the target's (hover_task.relative_obs); for a still target that is their usual
observation.

The conditions were fixed before any wave-9 model was tested:
  ENV     nominal   no delay, motor lag 20 ms (the simulator as trained before)
          real_est  3 steps (60 ms) command delay, motor lag 50 ms: the best match to the Dec 7
                    flight logs (closed-loop cross-correlation, command -> gyro peak 4 steps and
                    thrust -> height acceleration 6-7 steps in both; added Dec 8 after the sysid runs)
          real      4 steps (80 ms) command delay, motor lag 50 ms: one step harsher than real_est
                    (command -> gyro peaks at 80 ms, thrust -> height at 100-120 ms in the raw logs)
          real_wind real + steady wind 2 m/s along x
          lag6      6 steps (120 ms), motor lag 80 ms (worse than measured)
          lag8      8 steps (160 ms), motor lag 50 ms
  MOTION  still; back-and-forth along x with peak speed 0.25 / 0.5 / 1.0 m/s (0.6 m amplitude);
          circle of radius 0.5 m at 0.5 / 1.0 m/s; vertical bobbing 0.2 m at 0.3 m/s peak;
          random smooth hand-like paths (hover_task's path family, out-of-training seeds)
          at 0.5 / 1.0 m/s peak speed; figure eight (0.6 x 0.3 m) at 0.5 / 1.0 m/s peak, a shape no
          model trained on (added Dec 8 with wave 10)

    .venv/bin/python code/src/tdmpc2_training/follow_eval.py <run_dir> [--modes plan64x2,planner,policy]
-> <run_dir>/follow_<mode>/summary.csv (one row per flight) and conditions.csv (medians per condition)
"""
import argparse
import csv
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "gpu_training"))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from constants import TARGET_POS  # noqa: E402
from hover_eval import TEST_SETS, resolve_starts  # noqa: E402
from hover_task import TARGET_WAVES, HoverTask, nominal_dynamics, to_agent_units, to_drone_units  # noqa: E402

STEPS, LATE_FROM = 500, 150
ENVS = {
    "nominal": dict(lag=0, motor_tau=0.02, wind=(0.0, 0.0, 0.0)),
    "real_est": dict(lag=3, motor_tau=0.05, wind=(0.0, 0.0, 0.0)),
    "real": dict(lag=4, motor_tau=0.05, wind=(0.0, 0.0, 0.0)),
    "real_wind": dict(lag=4, motor_tau=0.05, wind=(2.0, 0.0, 0.0)),
    "lag6": dict(lag=6, motor_tau=0.08, wind=(0.0, 0.0, 0.0)),
    "lag8": dict(lag=8, motor_tau=0.05, wind=(0.0, 0.0, 0.0)),
}
MOTIONS = ["still", "line_0.25", "line_0.5", "line_1.0", "circle_0.5", "circle_1.0", "vertical_0.3",
           "random_0.5", "random_1.0", "eight_0.5", "eight_1.0"]


def motion_paths(name, n, seed):
    """(amp, omega, phase), each (n, TARGET_WAVES, 3), for hover_task.target_at."""
    amp = np.zeros((n, TARGET_WAVES, 3))
    omega = np.ones((n, TARGET_WAVES, 3))
    phase = np.zeros((n, TARGET_WAVES, 3))
    kind = name.split("_")[0]
    speed = float(name.split("_")[1]) if "_" in name else 0.0
    if kind == "line":                       # x = 0.6 sin(w t), peak speed 0.6 w
        amp[:, 0, 0], omega[:, 0, 0] = 0.6, speed / 0.6
    elif kind == "circle":                   # radius 0.5 around (T0x - 0.5, T0y), speed 0.5 w
        amp[:, 0, 0], omega[:, 0, 0], phase[:, 0, 0] = 0.5, speed / 0.5, np.pi / 2
        amp[:, 0, 1], omega[:, 0, 1] = 0.5, speed / 0.5
    elif kind == "eight":                    # figure eight, never trained on: x = A sin wt, y = A/2 sin 2wt
        a8 = 0.6                             # peak speed A w sqrt(2) at the crossing
        amp[:, 0, 0], omega[:, 0, 0] = a8, speed / (a8 * np.sqrt(2))
        amp[:, 0, 1], omega[:, 0, 1] = a8 / 2, 2 * speed / (a8 * np.sqrt(2))
    elif kind == "vertical":                 # z = 0.2 sin(w t)
        amp[:, 0, 2], omega[:, 0, 2] = 0.2, speed / 0.2
    elif kind == "random":                   # hover_task's family at a FIXED peak-speed bound
        rng = np.random.default_rng(seed)
        omega = 2 * np.pi * rng.uniform(0.05, 0.5, (n, TARGET_WAVES, 3))
        phase = rng.uniform(0.0, 2 * np.pi, (n, TARGET_WAVES, 3))
        weight = rng.uniform(0.0, 1.0, (n, TARGET_WAVES, 3)) * np.array([1.0, 1.0, 0.3])
        bound = np.sqrt(np.sum(np.sum(weight * omega, axis=1) ** 2, axis=1))
        amp = weight * (speed / bound)[:, None, None]
        cap = np.array([0.6, 0.6, 0.2])
        amp = amp * np.minimum(1.0, cap / np.maximum(amp.sum(axis=1), 1e-9))[:, None, :]
    else:
        assert kind == "still", name
    f = lambda x: np.asarray(x, np.float32)  # noqa: E731
    return f(amp), f(omega), f(phase)


class FollowTester:
    """Flies batches on HoverTask with the moving target switched on (paths given per call)."""

    def __init__(self, options, mpc=True):
        self.task = HoverTask(replace(options, target_speed_max=1.0))   # turns the moving target on
        self.mpc = bool(mpc)
        self._fly = jax.jit(self._fly_batch)

    def fly(self, agent, starts, seed, motion, env):
        _, starts = resolve_starts(starts)
        n = len(starts)
        targets = np.tile(np.asarray(TARGET_POS, np.float32), (n, 1))
        dyn = nominal_dynamics(n, lag=env["lag"], motor_tau=env["motor_tau"])
        dyn["tgt_amp"], dyn["tgt_omega"], dyn["tgt_phase"] = motion_paths(motion, n, seed + 17)
        wind = np.tile(np.asarray(env["wind"], np.float32), (STEPS, 1))
        reset_key, plan_key = jax.random.split(jax.random.PRNGKey(seed))
        keys = jax.random.split(reset_key, n)
        return jax.device_get(self._fly(agent, keys, starts, targets, dyn, plan_key, jnp.asarray(wind)))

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
            states = step_all(states.replace(info=info), command)
            done = states.done > 0
            record = {"position": states.data.qpos[:, :3], "target": jnp.reshape(states.info["target_pos"], (n, 3)),
                      "command": command, "done": done, "alive": alive}
            return (states, plan, alive & ~done), record

        steps_keys = jax.random.split(plan_key, STEPS)
        _, traj = jax.lax.scan(control_step, (states, plan, jnp.ones(n, bool)), (steps_keys, wind))
        return traj


def score(traj, motion, env_name, seed, step, decision):
    rows = []
    n = traj["position"].shape[1]
    for i in range(n):
        alive = traj["alive"][:, i]
        flown = int(alive.sum())
        crashed = bool(traj["done"][:flown, i].any())
        err = np.linalg.norm(traj["position"][:, i] - traj["target"][:, i], axis=1)
        late = err[LATE_FROM:flown] if flown > LATE_FROM else np.array([np.nan])
        sent = np.asarray(to_agent_units(jnp.asarray(traj["command"][:flown, i])))
        jump = float(np.mean(np.sum(np.diff(sent, axis=0) ** 2, axis=1))) if flown > 1 else np.nan
        sat = float(np.mean(np.abs(sent) > 0.98)) if flown else np.nan
        ok = (not crashed) and flown == STEPS
        rows.append({
            "motion": motion, "env": env_name, "seed": seed, "checkpoint_step": step, "decision": decision,
            "flight": i, "crashed": int(crashed), "steps_flown": flown,
            "late_median_cm": round(100 * float(np.median(late)), 3) if ok else "",
            "late_mean_cm": round(100 * float(np.mean(late)), 3) if ok else "",
            "within5": round(float(np.mean(late < 0.05)), 4) if ok else 0.0,
            "within10": round(float(np.mean(late < 0.10)), 4) if ok else 0.0,
            "within20": round(float(np.mean(late < 0.20)), 4) if ok else 0.0,
            "success": int(ok and float(np.median(late)) < 0.10),
            "command_jump": round(jump, 5), "saturated": round(sat, 4),
        })
    return rows


def write(path, rows):
    os.makedirs(path.parent, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    from task_eval import load_agent, run_options
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run_dir", type=Path)
    p.add_argument("--modes", default="plan64x2", help="comma list of plan64x2 (the laptop planner), planner, policy")
    p.add_argument("--motions", default=",".join(MOTIONS))
    p.add_argument("--envs", default=",".join(ENVS))
    p.add_argument("--starts", type=int, default=50, help="first N of the 50 train_area starts")
    p.add_argument("--lead", type=float, default=0.0,
                   help="show the model the target this many seconds ahead (target + lead * velocity)")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    t0 = time.time()
    agent, step, cfg = load_agent(a.run_dir)
    options = replace(run_options(cfg).nominal(), target_lead=a.lead)
    small = agent.replace(population_size=64, mppi_iterations=2, num_elites=8,
                          policy_prior_samples=min(agent.policy_prior_samples, 16))
    jobs = {"plan64x2": (small, "planner_64x2", True), "planner": (agent, "planner", True),
            "policy": (agent, "policy_only", False)}
    starts = TEST_SETS["train_area"][:a.starts]
    print(f"{a.run_dir}: step {step}, seed {cfg.seed}, trained lag {run_options(cfg).lag_min}-"
          f"{run_options(cfg).lag_max}, target speed {run_options(cfg).target_speed_max}", flush=True)
    for mode in a.modes.split(","):
        ag, decision, mpc = jobs[mode]
        out = a.run_dir / (f"follow_{mode}" + (f"_lead{a.lead:g}" if a.lead else ""))
        if (out / "summary.csv").exists() and not a.overwrite:
            print(f"  {out}/summary.csv exists, skipped")
            continue
        tester = FollowTester(options, mpc=mpc)
        rows, table = [], []
        for env_name in a.envs.split(","):
            for motion in a.motions.split(","):
                traj = tester.fly(ag, starts, cfg.seed + 6000, motion, ENVS[env_name])
                mine = score(traj, motion, env_name, cfg.seed, step, decision)
                rows += mine
                done = [r for r in mine if r["late_median_cm"] != ""]
                med = np.median([r["late_median_cm"] for r in done]) if done else float("nan")
                summary = {"env": env_name, "motion": motion, "decision": decision, "seed": cfg.seed,
                           "success": np.mean([r["success"] for r in mine]),
                           "crash": np.mean([r["crashed"] for r in mine]),
                           "median_late_cm": med,
                           "within10": np.mean([r["within10"] for r in mine]),
                           "saturated": np.nanmean([r["saturated"] for r in mine])}
                table.append(summary)
                print(f"  {decision:<12} {env_name:<9} {motion:<12} success {summary['success']:4.0%} "
                      f"crash {summary['crash']:4.0%} median error {med:6.1f} cm within 10 cm "
                      f"{summary['within10']:4.0%} saturated {summary['saturated']:4.0%}", flush=True)
        write(out / "summary.csv", rows)
        write(out / "conditions.csv", table)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
