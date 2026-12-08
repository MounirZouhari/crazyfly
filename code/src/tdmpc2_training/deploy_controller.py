"""Simulation-only deployment adapter for a trained TD-MPC2 hover agent. It never talks to a drone.

It turns a drone state given in the units and conventions of the Crazyflie's
own state estimate into exactly the 31-number observation the agent was
trained on, runs the agent (with its planner or its policy network alone),
returns the command in simulator units and times every decision.
check_deployment.py tests it against the simulator; see
reports/DEPLOYMENT_READINESS.md for what still blocks a real flight.

Runs trained with control='torque' (collective thrust in N plus three body
moments, the lab's simulator) output a command the Crazyflie firmware does not
accept, so to_crazyflie_command() refuses to convert it. Runs trained with
control='rate' (rate_control.py) output thrust + body rates; for those
to_crazyflie_command() returns the four arguments of cflib's
send_setpoint_manual(roll, pitch, yawrate, thrust_percentage, rate=True), the
same conversion the simulator itself runs through. This module still never
sends anything.

Observation memory (history_len > 1) and the previous-command slot follow the
run's training options (hover_task.TaskOptions): the newest frame first, the
first frame repeated at the start of a flight.

Conventions, matching gpu_training/crazyflie_env.py and MuJoCo's free joint:
  position          m, world frame, z up
  velocity          m/s, world frame        (Crazyflie stateEstimate.vx/vy/vz)
  quaternion        w, x, y, z, body to world (Crazyflie logs qx, qy, qz, qw)
  angular velocity  rad/s, body frame        (Crazyflie gyro.x/y/z is in deg/s)
  previous action   obs_command 'sent' (Batch 1/2 default): the frame built for
                    decision t carries the command sent at decision t-2 (the
                    simulator records an action only after building the next
                    observation); 'latest' (Batch 3 wave 2+): the command sent
                    at decision t-1. Zeros at the start.
"""
import sys
import time
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "gpu_training"))

import jax
import jax.numpy as jnp
import numpy as np

from crazyflie_hover import ACTION_HIGH, ACTION_LOW
from eval_hover import load_agent
from rate_control import cflib_manual_args

OBSERVATION_SIZE = 31


@dataclass
class DroneState:
    """One state estimate in SI units and the simulator's conventions."""
    position: np.ndarray           # (3,) m
    velocity: np.ndarray           # (3,) m/s, world frame
    quaternion: np.ndarray         # (4,) w, x, y, z
    angular_velocity: np.ndarray   # (3,) rad/s, body frame

    @classmethod
    def from_crazyflie_log(cls, x, y, z, vx, vy, vz, qx, qy, qz, qw, gyro_x, gyro_y, gyro_z):
        """Values as the Crazyflie logs them: stateEstimate.x/y/z (m), stateEstimate.vx/vy/vz
        (m/s, world frame), stateEstimate.qx/qy/qz/qw, gyro.x/y/z (deg/s, body frame)."""
        quaternion = np.array([qw, qx, qy, qz], dtype=np.float64)
        return cls(position=np.array([x, y, z], dtype=np.float64),
                   velocity=np.array([vx, vy, vz], dtype=np.float64),
                   quaternion=quaternion / np.linalg.norm(quaternion),
                   angular_velocity=np.radians([gyro_x, gyro_y, gyro_z]))

    @classmethod
    def from_simulator(cls, qpos, qvel):
        """True state of the one-drone simulator (MuJoCo free joint)."""
        qpos, qvel = np.asarray(qpos, dtype=np.float64), np.asarray(qvel, dtype=np.float64)
        return cls(position=qpos[0:3], velocity=qvel[0:3], quaternion=qpos[3:7], angular_velocity=qvel[3:6])


def rotation_matrix(q):
    """Same formula as gpu_training/math_utils.quat_to_rotation_matrix, quaternion w, x, y, z."""
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y**2 + z**2), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x**2 + z**2), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x**2 + y**2)],
    ])


def build_observation(state, target, previous_command, metric_target, initial_distance, target_acc=None):
    """The simulator's 31-number observation for one drone, without its sensor noise.
    target_acc (world frame, m/s^2): runs trained with target_acc_obs read it in body axes at 24:27."""
    rot = rotation_matrix(state.quaternion)
    scale = 1.0 if metric_target else initial_distance
    offset = (np.asarray(target, dtype=np.float64) - state.position) / (scale + 1e-9)
    return np.concatenate([
        state.position, state.velocity, state.angular_velocity, rot.reshape(-1),
        rot.T @ offset, rot.T @ state.velocity,
        # offset to itself (the multi-drone feature, 0), or the moving target's acceleration
        np.zeros(3) if target_acc is None else rot.T @ np.asarray(target_acc, dtype=np.float64),
        np.asarray(previous_command, dtype=np.float64),
    ]).astype(np.float32)


class TDMPC2Controller:
    """Runs a trained agent on hardware-style state estimates (simulation only)."""

    def __init__(self, run_dir, use_planner=True, plan=None, snapshot=None, target=(0.0, 0.0, 1.0), seed=0):
        self.agent, self.checkpoint_step, cfg = load_agent(Path(run_dir), snapshot=snapshot)
        if plan:
            plans, rounds = (int(n) for n in plan.lower().split("x"))
            self.agent = self.agent.replace(population_size=plans, mppi_iterations=rounds,
                                            num_elites=max(1, plans // 8),
                                            policy_prior_samples=min(self.agent.policy_prior_samples, plans // 4))
        self.use_planner = use_planner
        # 0: act on the planner's best candidate (as trained); 1: act on its averaged plan, which
        # eval_smoothing.py found keeps the precision with far fewer commands at their limits.
        self.mean_weight = 0.0
        from task_eval import run_options
        self.options = run_options(cfg)
        if self.options.obs_command not in ("sent", "latest"):
            raise NotImplementedError(f"obs_command '{self.options.obs_command}' is simulator-only")
        self.metric_target = bool(cfg.env.get("metric_target", False))
        self.target = np.asarray(target, dtype=np.float64)
        self.target_acc = np.zeros(3)   # moving target's acceleration (world), for target_acc_obs runs
        self.key = jax.random.PRNGKey(seed)
        self.latencies_ms = []
        self.reset(start_position=(0.0, 0.0, 0.2))

    def reset(self, start_position):
        """Call at the start of every flight, with the position the flight starts from."""
        self.initial_distance = float(np.linalg.norm(np.asarray(start_position) - self.target))
        self.sent = [np.zeros(4), np.zeros(4)]          # commands sent at decisions t-2 and t-1
        self.frames = []                                # newest first, history_len of them
        horizon = self.agent.horizon
        self.plan = (jnp.zeros((1, horizon, 4)), jnp.full((1, horizon, 4), self.agent.max_plan_std))
        self.step = 0

    def frame(self, state):
        """The newest 31 numbers of the observation for this state (does not change the memory)."""
        previous = self.sent[1] if self.options.obs_command == "latest" else self.sent[0]
        acc = self.target_acc if getattr(self.options, "target_acc_obs", False) else None
        return build_observation(state, self.target, previous, self.metric_target, self.initial_distance, acc)

    def observation(self, state):
        """The full observation the agent would get for this state (memory included)."""
        frame = self.frame(state)
        frames = [frame] + self.frames[:-1] if self.frames else [frame] * self.options.history_len
        return np.concatenate(frames)

    def decide(self, state):
        """One control decision: state estimate in, command out (thrust N + 3 moments or 3 rates in -1..1)."""
        frame = self.frame(state)
        self.frames = [frame] + self.frames[:-1] if self.frames else [frame] * self.options.history_len
        obs = np.concatenate(self.frames)[None]
        key = jax.random.fold_in(self.key, self.step)
        start = time.perf_counter()
        if self.use_planner:
            action, self.plan = self.agent.act(obs, prev_plan=self.plan, deterministic=True, train=False, key=key)
            if self.mean_weight:
                action = (1.0 - self.mean_weight) * action + self.mean_weight * self.plan[0][:, 0, :]
        else:
            action, _ = self.agent.act(obs, mpc=False, deterministic=True, train=False, key=key)
        action = np.asarray(action)[0]                  # waits for the device
        self.latencies_ms.append(1000 * (time.perf_counter() - start))
        # The same mapping as Gymnasium's RescaleAction in training: [-1, 1] -> drone units.
        command = np.clip(ACTION_LOW + (action + 1.0) * 0.5 * (ACTION_HIGH - ACTION_LOW), ACTION_LOW, ACTION_HIGH)
        self.sent = [self.sent[1], command.astype(np.float64)]
        self.step += 1
        return command

    def warm_up(self, calls=5):
        """Compile before take-off: the first decision takes seconds, not milliseconds."""
        dummy = DroneState(np.array([0.0, 0.0, 0.2]), np.zeros(3), np.array([1.0, 0, 0, 0]), np.zeros(3))
        for _ in range(calls):
            self.decide(dummy)
        compile_ms = self.latencies_ms[0]
        self.latencies_ms = []
        self.reset(start_position=(0.0, 0.0, 0.2))
        return compile_ms

    def to_crazyflie_command(self, command):
        """Rate-command runs: the arguments of cflib send_setpoint_manual(..., rate=True).

        Returns {'roll': deg/s, 'pitch': deg/s, 'yawrate': deg/s, 'thrust_percentage': 0..100}.
        Body rates about x (forward), y (left), z (up) map to roll, pitch and
        yawrate with the same sign (rate_control.to_firmware_setpoint). The
        thrust uses the simulator's PWM-to-force curve, which is NOT calibrated
        on the lab's drone. Nothing is sent.
        """
        if self.options.control != "rate":
            raise NotImplementedError(
                "This run outputs collective thrust (N) and three body moments, the simulator's actuators. "
                "The Crazyflie firmware takes attitude or body-rate setpoints with a thrust value, or motor "
                "powers; none of these is the same quantity, and the lab's earlier mapping (moments sent as "
                "rate setpoints clamped to 1 deg/s) is not physically equivalent. Use a run trained with "
                "control='rate'. See reports/DEPLOYMENT_READINESS.md.")
        roll, pitch, yawrate, pct = cflib_manual_args(np.asarray(command, np.float64), self.options.rate_max)
        return {"roll": float(roll), "pitch": float(pitch), "yawrate": float(yawrate),
                "thrust_percentage": float(pct)}
