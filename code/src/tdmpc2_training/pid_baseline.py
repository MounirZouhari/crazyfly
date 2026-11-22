"""A hand-tuned cascaded PID hover controller for the rate-command task: the classical baseline.

It flies the same simulated drone as TD-MPC2 with control='rate': position
PID -> desired acceleration -> thrust along the body z axis and a tilt to
reach it -> body-rate commands, which the simulated firmware rate controller
(rate_control.py) then tracks. This is the standard structure of the
Crazyflie's own on-board position controller, so it answers two questions:
can the rate-command task be solved at all with these limits, and does
TD-MPC2 beat a classical controller on the same tests?

It plugs into task_eval.TaskFlightTester like a TD-MPC2 agent (mpc=True):
`act` returns the command in [-1, 1] and carries its integral state in the
"plan" that the tester threads from one control step to the next.

It knows the target and the NOMINAL mass (27 g); it is not told the wind,
mass, motor strength or delay of a flight. Gains were set by hand once on the
train_area starts at nominal physics and are not tuned per test, with one
exception, recorded here: the first version capped the integral at 0.3 m s
(ki * cap = 6 % of the weight) and failed only mass x1.15, wind 4 m/s and
combined 2 (no crashes, late error > 10 cm: not enough integral to carry the
extra weight); the cap was raised to 1.0 m s (20 % of the weight) after that
run (outputs/batch3/pid_rate_ilim0.3 keeps its results). With the larger cap
the integral wound up during long approaches (an outside start overshot by
~0.3 m and was still 10-20 cm off after 3 s: plot_rate_mode.py), so it now
integrates only within i_zone of the target (standard conditional-integration
anti-windup). These two changes are the only ones made after seeing results.

    .venv/bin/python code/src/tdmpc2_training/pid_baseline.py [--out DIR]
"""
import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "gpu_training"))

import jax
import jax.numpy as jnp
import numpy as np

from constants import BASE_HOVER_THRUST
from hover_task import to_agent_units
from rate_control import DEFAULT_RATE_MAX

GRAVITY = 9.81
MASS = BASE_HOVER_THRUST / GRAVITY        # nominal 27 g
CONTROL_DT = 0.02


@jax.tree_util.register_static
@dataclass(frozen=True)
class CascadePID:
    kp: float = 5.0          # position (1/s^2)
    kd: float = 4.0          # velocity (1/s)
    ki: float = 2.0          # position integral (1/s^3)
    i_limit: float = 1.0     # m s: ki * i_limit = 2 m/s^2, ~20 % of the weight
    i_zone: float = 0.3      # m: integrate only this close to the target (anti-windup)
    k_att: float = 8.0       # tilt error -> rate (1/s)
    k_yaw: float = 2.0       # yaw angle -> yaw rate (1/s)
    max_tilt_deg: float = 30.0
    rate_max: tuple = DEFAULT_RATE_MAX
    horizon: int = 1         # the tester's plan shape: (n, horizon, 4)
    max_plan_std: float = 0.0

    @property
    def model(self):
        return self

    @property
    def action_dim(self):
        return 4

    def act(self, obs, prev_plan=None, mpc=True, deterministic=True, train=False, *, key=None):
        """obs: (n, obs_size) with the newest 31 numbers first. Returns (action in [-1, 1], plan)."""
        R = obs[:, 9:18].reshape(-1, 3, 3)                       # body -> world
        err = jnp.einsum("nij,nj->ni", R, obs[:, 18:21])          # target - position, world (metric target)
        vel = obs[:, 3:6]
        integ = prev_plan[0][:, 0, :3]
        near = jnp.abs(err) < self.i_zone
        integ = jnp.clip(integ + jnp.where(near, err, 0.0) * CONTROL_DT, -self.i_limit, self.i_limit)

        acc = self.kp * err - self.kd * vel + self.ki * integ + jnp.array([0.0, 0.0, GRAVITY])
        acc = acc.at[:, 2].set(jnp.maximum(acc[:, 2], 0.2 * GRAVITY))
        # Limit the tilt of the desired thrust direction.
        horiz = jnp.linalg.norm(acc[:, :2], axis=1, keepdims=True)
        max_h = acc[:, 2:3] * jnp.tan(jnp.radians(self.max_tilt_deg))
        acc = acc.at[:, :2].multiply(jnp.minimum(1.0, max_h / jnp.maximum(horiz, 1e-6)))

        thrust = MASS * jnp.einsum("ni,ni->n", acc, R[:, :, 2])
        z_des = acc / jnp.linalg.norm(acc, axis=1, keepdims=True)
        zb = jnp.einsum("nji,nj->ni", R, z_des)                   # desired thrust axis in the body frame
        yaw = jnp.arctan2(R[:, 1, 0], R[:, 0, 0])
        rates = jnp.stack([-self.k_att * zb[:, 1], self.k_att * zb[:, 0], -self.k_yaw * yaw], axis=1)
        rates = rates / jnp.asarray(self.rate_max)
        command = jnp.concatenate([thrust[:, None], rates], axis=1)
        command = jnp.clip(command, jnp.array([0.0, -1, -1, -1]), jnp.array([0.35, 1, 1, 1]))
        action = to_agent_units(command)
        plan_mean = prev_plan[0].at[:, 0, :3].set(integ)
        return action, (plan_mean, prev_plan[1])


def main():
    """Fly the PID on every test set and disturbance, like task_eval.py does for an agent."""
    import os
    from hover_eval import TEST_SETS, _write_rows
    from hover_task import TaskOptions
    from task_eval import CONDITIONS, RATE_CONDITIONS, TaskFlightTester, print_groups, rows_for, wind_profile

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=Path("outputs/batch3/pid_rate"))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    os.makedirs(args.out / "evaluation", exist_ok=True)
    os.makedirs(args.out / "disturbances", exist_ok=True)

    pid = CascadePID()
    print(pid)
    tester = TaskFlightTester(TaskOptions(control="rate", history_len=5, obs_command="latest"), mpc=True)
    starts = [e for name in TEST_SETS for e in TEST_SETS[name]]
    rows = rows_for(tester.fly(pid, starts, seed=args.seed + 2000), seed=args.seed, checkpoint_step=0,
                    decision="cascade_pid")
    _write_rows(args.out / "evaluation" / "summary.csv", rows, append=False)
    print_groups("evaluation", rows, list(TEST_SETS))
    rows = []
    for kind, strength, change in CONDITIONS + RATE_CONDITIONS:
        flights = tester.fly(pid, TEST_SETS["train_area"], seed=args.seed + 3000, **tester.physics(change),
                             wind=wind_profile(kind, change, 500))
        mine = rows_for(flights, disturbance=kind, strength=strength, seed=args.seed, checkpoint_step=0,
                        decision="cascade_pid")
        rows += mine
        print(f"  {kind:<9} {strength:>5}: success {np.mean([r['success'] for r in mine]):.0%} "
              f"crash {np.mean([r['crashed'] for r in mine]):.0%}", flush=True)
    _write_rows(args.out / "disturbances" / "summary.csv", rows, append=False)


if __name__ == "__main__":
    main()
