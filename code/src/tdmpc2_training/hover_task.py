"""Batch 3 hover task: one functional implementation used for training and for testing.

Batch 2 trained on CrazyflieHoverEnv (crazyflie_hover.py), a Gymnasium wrapper
around one drone, and tested with hover_eval.FlightTester. Batch 3 needs four
things those do not have, all off by default:

  dynamics randomisation  mass and inertia, motor strength and a steady wind,
                          drawn per flight from ranges CENTRED on the nominal
                          drone (H2 used one-sided ranges, see STATUS_2026-11-09.md)
  command lag             each flight draws a lag of 0..lag_max control steps;
                          the drone receives the command sent `lag` steps ago
  observation memory      history_len > 1 stacks the last history_len
                          observations (newest first), each with its command
  smoothness penalty      reward - smooth_weight * |a_t - a_(t-1)|^2, with the
                          commands scaled to [-1, 1] as the agent outputs them
  rate commands           control='rate': the agent sends thrust and body RATES,
                          turned into motor forces by a simulated Crazyflie
                          firmware rate controller every 2 ms (rate_control.py),
                          as the real drone accepts; 'torque' (default) is the
                          lab's thrust + moments. motor_tau (motor lag) and
                          torque_scale (rate-loop strength) can be randomised

and it runs many flights at once (jax.vmap), so training can collect from
several drones per step (HoverVectorEnv, num_envs > 1).

The previous-command slot of the observation (its last 4 numbers): the lab's
environment builds the observation before it records the newest command, so
the observation after command a_t carries a_(t-1) (deploy_controller.py
reproduces this). obs_command='sent' keeps that timing but uses the command
the controller SENT; 'applied' keeps the lab's command as received by the
drone. With no lag they are identical. With either, the command the agent
sent last never appears in its observation: with a lag of 1 step it is the
command about to act, and the smoothness penalty is measured against it.
obs_command='latest' (Batch 3 wave 2) puts the command just sent there, which
is what a real controller knows when it decides.

With every option at its default the physics, observation and reward are
those of CrazyflieHoverEnv(random_starts=True, metric_target=True): rewards and
ends bit for bit, observations to within float rounding (check_hover_task.py).
"""
from dataclasses import dataclass, fields

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np

from constants import BASE_HOVER_THRUST, TARGET_POS
from crazyflie_hover import ACTION_HIGH, ACTION_LOW, HoverDrone, place_drone, sample_training_start
import rate_control

BASE_OBS_SIZE = 31
CONTROL_DT = 0.02             # control step (s), crazyflie_env cfg.ctrl_dt
QUEUE = 8                     # longest command lag that can be simulated (control steps; 4 until Dec 8, 2026)
HOVER_COMMAND = np.array([BASE_HOVER_THRUST, 0.0, 0.0, 0.0], dtype=np.float32)
_LOW, _HIGH = jnp.asarray(ACTION_LOW), jnp.asarray(ACTION_HIGH)


class WindyDrone(HoverDrone):
    """HoverDrone flying in the wind given by state.info['wind'] (m/s, world axes).

    Same as eval_disturbances.WindyDrone (copied so that training does not
    import the test scripts).
    """

    def step(self, state, action):
        base = self._mjx_model
        self._mjx_model = base.replace(opt=base.opt.replace(wind=state.info["wind"]))
        try:
            return super().step(state, action)
        finally:
            self._mjx_model = base


class _StepShim:
    """Stands in for the mujoco_playground mjx_env module inside crazyflie_env while a step is traced."""

    def __init__(self, module, step):
        self._module, self.step = module, step

    def __getattr__(self, name):
        return getattr(self._module, name)


class RateDrone(WindyDrone):
    """WindyDrone commanded in thrust + body rates through the simulated firmware (rate_control.py).

    The lab's step (crazyflie_env.CrazyflieEnv.step: clipping, reward, ends,
    observation) is used unchanged; only its physics call, mjx_env.step, is
    replaced while the step is traced by one that runs the firmware rate
    controller and motors before each 2 ms physics step, and the actuators get
    unit gear. Controller state lives in state.info['rate_ctl'].
    """

    def __init__(self, metric_target=False, rate_max=rate_control.DEFAULT_RATE_MAX):
        super().__init__(metric_target=metric_target)
        self.rate_max = tuple(float(x) for x in rate_max)
        self._rate_base = rate_control.rate_model(self._mjx_model)

    def step(self, state, action):
        import crazyflie_env
        command = jnp.clip(action, _LOW, _HIGH)
        stepper, record = rate_control.make_rate_stepper(
            command, state.info["rate_ctl"], self.rate_max, state.info["motor_tau"], state.info["torque_scale"])
        real_module, base = crazyflie_env.mjx_env, self._mjx_model
        crazyflie_env.mjx_env, self._mjx_model = _StepShim(real_module, stepper), self._rate_base
        try:
            new = super().step(state, action)
        finally:
            crazyflie_env.mjx_env, self._mjx_model = real_module, base
        assert "ctl" in record, "the lab's step did not call mjx_env.step"
        info = dict(new.info)
        info["rate_ctl"] = record["ctl"]
        return new.replace(info=info)


@dataclass(frozen=True)
class TaskOptions:
    metric_target: bool = True
    random_starts: bool = True
    history_len: int = 1
    lag_max: int = 0
    lag_min: int = 0              # Dec 8, 2026: lag drawn from lag_min..lag_max (real drone: ~3-5 steps)
    mass_range: tuple = (1.0, 1.0)
    motor_range: tuple = (1.0, 1.0)
    wind_max: float = 0.0
    smooth_weight: float = 0.0
    obs_command: str = "sent"
    control: str = "torque"
    rate_max: tuple = rate_control.DEFAULT_RATE_MAX
    motor_tau: float = 0.02
    motor_tau_range: tuple = None
    torque_scale_range: tuple = (1.0, 1.0)
    # Precision bonus (Nov 22, 2026; off by default): reward + w * exp(-d / scale), d = distance
    # to the target in metres. The lab's proximity term 0.01 * (1 - tanh d) barely separates
    # 1.4 cm from 0.3 cm (1e-4 per step); with w = 0.01, scale = 0.03 m the gap is 2.7e-3.
    precision_weight: float = 0.0
    precision_scale: float = 0.03
    # Moving target (Dec 8, 2026; off by default). With target_speed_max > 0 each flight's target
    # follows a smooth random path (two sines per axis, anchored at the usual target at t = 0) whose
    # peak speed is drawn from 0.1..target_speed_max m/s; a share target_still_frac of flights keep a
    # still target. Positions and velocities in the observation are then RELATIVE to the target
    # (position as if the target sat at TARGET_POS, velocity minus the target's), which is exactly
    # the hover observation when the target does not move.
    target_speed_max: float = 0.0
    target_still_frac: float = 0.3
    target_amp_xy: float = 0.6    # max sum of the two sine amplitudes per horizontal axis (m)
    target_amp_z: float = 0.2     # the same, vertical (m)
    # Wave 10 (Dec 8, 2026): wave 9's random waves almost never reach their speed bound (target faster
    # than 0.8 m/s 0.6 % of the time, never for 2 s). "mix": each moving flight is a random wave path,
    # a constant-speed circle (radius 0.3-0.8 m) or a back-and-forth line (amplitude 0.3-0.8 m, any
    # horizontal direction), a third each, at a speed drawn from 0.1..target_speed_max that the circle
    # and line really reach. target_acc_obs: the target's acceleration in body axes goes in the
    # observation slot of the (absent) other drones, obs[24:27], always 0 for one drone.
    target_paths: str = "waves"
    target_acc_obs: bool = False
    # Test-time only (0 in training): the model is shown the target target_lead seconds ahead along
    # its current velocity, target + lead * velocity, to make up for the command delay. Scoring and
    # reward still use where the target really is. fly_tdmpc2 --follow-lead does the same in the lab.
    target_lead: float = 0.0

    def __post_init__(self):
        assert self.history_len >= 1
        assert 0 <= self.lag_min <= self.lag_max <= QUEUE
        assert self.target_speed_max >= 0 and 0 <= self.target_still_frac <= 1
        assert self.target_amp_xy > 0 and self.target_amp_z > 0
        assert self.target_paths in ("waves", "mix")
        assert self.obs_command in ("sent", "applied", "latest")
        assert self.control in ("torque", "rate")
        assert len(self.rate_max) == 3 and min(self.rate_max) > 0 and self.motor_tau >= 0
        if self.motor_tau_range is not None:
            assert 0 <= self.motor_tau_range[0] <= self.motor_tau_range[1]
        assert 0 < self.torque_scale_range[0] <= self.torque_scale_range[1]
        assert self.mass_range[0] <= self.mass_range[1] and self.motor_range[0] <= self.motor_range[1]
        assert self.precision_weight >= 0 and self.precision_scale > 0

    @classmethod
    def from_config(cls, task_cfg, env_cfg=None):
        """From the `env.task` block of a Hydra config (missing keys keep their default)."""
        known = {f.name for f in fields(cls)}
        values = {k: v for k, v in dict(task_cfg or {}).items() if k in known}
        unknown = set(dict(task_cfg or {})) - known
        if unknown:
            raise ValueError(f"unknown env.task options: {sorted(unknown)}")
        for key in ("mass_range", "motor_range", "rate_max", "motor_tau_range", "torque_scale_range"):
            if key in values and values[key] is not None:
                values[key] = tuple(float(x) for x in values[key])
        if env_cfg is not None:
            for key in ("metric_target", "random_starts"):
                if env_cfg.get(key) is not None and key not in values:
                    values[key] = bool(env_cfg.get(key))
        return cls(**values)

    @property
    def obs_size(self):
        return BASE_OBS_SIZE * self.history_len

    def nominal(self):
        """The same observation and reward, but nominal physics and no lag (for tests)."""
        return TaskOptions(metric_target=self.metric_target, random_starts=self.random_starts,
                           history_len=self.history_len, smooth_weight=self.smooth_weight,
                           obs_command=self.obs_command, control=self.control,
                           rate_max=self.rate_max, motor_tau=self.motor_tau,
                           precision_weight=self.precision_weight, precision_scale=self.precision_scale,
                           target_acc_obs=self.target_acc_obs, target_lead=self.target_lead)

    def sample_dynamics(self, rng, n):
        """Per-flight physics for n flights (numpy Generator) -> dict of arrays."""
        speed = rng.uniform(0.0, self.wind_max, n) if self.wind_max > 0 else np.zeros(n)
        heading = rng.uniform(0.0, 2 * np.pi, n)
        out = {
            "mass": rng.uniform(*self.mass_range, n).astype(np.float32),
            "motor": rng.uniform(*self.motor_range, n).astype(np.float32),
            "wind": np.stack([speed * np.cos(heading), speed * np.sin(heading), np.zeros(n)],
                             axis=1).astype(np.float32),
            "lag": rng.integers(self.lag_min, self.lag_max + 1, n).astype(np.int32),
            # Rate mode only (ignored with control='torque'). Nothing is drawn
            # unless a range is set, so earlier runs keep the same random stream.
            "motor_tau": (rng.uniform(*self.motor_tau_range, n) if self.motor_tau_range is not None
                          else np.full(n, self.motor_tau)).astype(np.float32),
            "torque_scale": (rng.uniform(*self.torque_scale_range, n)
                             if self.torque_scale_range[0] < self.torque_scale_range[1]
                             else np.full(n, self.torque_scale_range[0])).astype(np.float32),
        }
        if self.target_speed_max > 0:
            out.update(sample_target_paths(rng, n, self.target_speed_max, self.target_still_frac,
                                           self.target_amp_xy, self.target_amp_z, self.target_paths))
        return out


def nominal_dynamics(n, lag=0, mass=1.0, motor=1.0, wind=(0.0, 0.0, 0.0), motor_tau=0.02, torque_scale=1.0):
    return {"mass": np.full(n, mass, np.float32), "motor": np.full(n, motor, np.float32),
            "wind": np.tile(np.asarray(wind, np.float32), (n, 1)), "lag": np.full(n, lag, np.int32),
            "motor_tau": np.full(n, motor_tau, np.float32), "torque_scale": np.full(n, torque_scale, np.float32)}


TARGET_WAVES = 2   # sines per axis in a moving-target path


def sample_target_paths(rng, n, speed_max, still_frac, amp_xy, amp_z, kind="waves"):
    """Per-flight moving-target paths: target(t) = T0 + sum_k A_k (sin(w_k t + p_k) - sin p_k).

    Frequencies 0.05-0.5 Hz, random phases and direction weights (vertical weight x0.3). The
    amplitudes are scaled so the peak speed bound sqrt(sum_axis (sum_k A w)^2) equals the flight's
    speed (uniform 0.1..speed_max), then each axis is capped at amp_xy / amp_z (which can only lower
    the speed). A share still_frac of flights get A = 0 (a still target).
    """
    omega = 2 * np.pi * rng.uniform(0.05, 0.5, (n, TARGET_WAVES, 3))
    phase = rng.uniform(0.0, 2 * np.pi, (n, TARGET_WAVES, 3))
    weight = rng.uniform(0.0, 1.0, (n, TARGET_WAVES, 3)) * np.array([1.0, 1.0, 0.3])
    speed = rng.uniform(0.1, max(speed_max, 0.1), n) * (rng.random(n) >= still_frac)
    bound = np.sqrt(np.sum(np.sum(weight * omega, axis=1) ** 2, axis=1))          # (n,)
    amp = weight * (speed / np.maximum(bound, 1e-9))[:, None, None]
    cap = np.array([amp_xy, amp_xy, amp_z])
    axis_sum = amp.sum(axis=1)                                                       # (n, 3)
    amp = amp * np.minimum(1.0, cap / np.maximum(axis_sum, 1e-9))[:, None, :]
    if kind == "mix":
        # Same draws as above (so "waves" flights are unchanged), then a family per flight.
        family = rng.integers(0, 3, n)                       # 0 waves, 1 circle, 2 line
        size = rng.uniform(0.3, 0.8, n)                      # circle radius / line amplitude (m)
        start = rng.uniform(0.0, 2 * np.pi, n)               # where on the circle / line it starts
        turn = np.where(rng.random(n) < 0.5, 1.0, -1.0)      # circle direction
        heading = rng.uniform(0.0, 2 * np.pi, n)             # line direction
        w = speed / size                                     # rad/s; speed = size * w exactly
        for i in np.where(family > 0)[0]:
            amp[i], omega[i], phase[i] = 0.0, 1.0, 0.0
            if speed[i] == 0:
                continue
            if family[i] == 1:                               # x = r cos(wt+s), y = +-r sin(wt+s)
                amp[i, 0, 0], omega[i, 0, 0], phase[i, 0, 0] = size[i], w[i], start[i] + np.pi / 2
                amp[i, 0, 1], omega[i, 0, 1], phase[i, 0, 1] = turn[i] * size[i], w[i], start[i]
            else:                                            # along (cos h, sin h)
                for ax, c in ((0, np.cos(heading[i])), (1, np.sin(heading[i]))):
                    amp[i, 0, ax], omega[i, 0, ax], phase[i, 0, ax] = c * size[i], w[i], start[i]
    return {"tgt_amp": amp.astype(np.float32), "tgt_omega": omega.astype(np.float32),
            "tgt_phase": phase.astype(np.float32)}


def target_at(info, t):
    """Moving-target position and velocity at time t (s) from the path in info."""
    amp, omega, phase = info["tgt_amp"], info["tgt_omega"], info["tgt_phase"]
    pos = jnp.asarray(TARGET_POS) + jnp.sum(amp * (jnp.sin(omega * t + phase) - jnp.sin(phase)), axis=0)
    vel = jnp.sum(amp * omega * jnp.cos(omega * t + phase), axis=0)
    return pos, vel


def target_acc_at(info, t):
    """Moving-target acceleration at time t (s)."""
    amp, omega, phase = info["tgt_amp"], info["tgt_omega"], info["tgt_phase"]
    return jnp.sum(-amp * omega ** 2 * jnp.sin(omega * t + phase), axis=0)


def relative_obs(obs, target, target_vel, target_acc=None):
    """Hover-style observation for a moving target: positions as if the target sat at TARGET_POS,
    velocities minus the target's. The target-offset term (18:21) is already relative. With
    target_acc, the target's acceleration in body axes fills obs[24:27] (0 for a single drone)."""
    rot = obs[9:18].reshape(3, 3)                       # body -> world rotation (row-major), noisy
    obs = obs.at[0:3].add(-(target - jnp.asarray(TARGET_POS)))
    obs = obs.at[3:6].add(-target_vel)
    obs = obs.at[21:24].add(-(rot.T @ target_vel))      # linear velocity in body axes
    if target_acc is not None:
        obs = obs.at[24:27].set(rot.T @ target_acc)
    return obs


def to_drone_units(action):
    """Agent action in [-1, 1] -> drone command (same mapping as Gymnasium's RescaleAction)."""
    return jnp.clip(_LOW + (action + 1.0) * 0.5 * (_HIGH - _LOW), _LOW, _HIGH)


def to_agent_units(command):
    return 2.0 * (command - _LOW) / (_HIGH - _LOW) - 1.0


class HoverTask:
    """Pure functions for ONE flight; vmap them for many."""

    EXTRA_KEYS = ("lag", "queue", "prev_sent", "has_prev", "history")

    def __init__(self, options: TaskOptions):
        self.options = options
        if options.control == "rate":
            self.drone = RateDrone(metric_target=options.metric_target, rate_max=options.rate_max)
        else:
            self.drone = WindyDrone(metric_target=options.metric_target)

    def init(self, key, start, target, dyn):
        o = self.options
        state = self.drone.reset(key, random_reset=False, target=target)
        state = place_drone(self.drone, state, start, target)
        info = dict(state.info)
        info["body_mass"] = info["body_mass"] * dyn["mass"]
        info["body_inertia"] = info["body_inertia"] * dyn["mass"]
        info["actuator_gainprm"] = info["actuator_gainprm"] * dyn["motor"]
        info["wind"] = jnp.asarray(dyn["wind"], jnp.float32)
        info["lag"] = jnp.asarray(dyn["lag"], jnp.int32)
        info["queue"] = jnp.tile(jnp.asarray(HOVER_COMMAND), (QUEUE, 1))
        info["prev_sent"] = jnp.zeros(4, jnp.float32)
        info["has_prev"] = jnp.zeros((), bool)
        obs0 = state.obs
        if o.target_speed_max > 0:
            for key in ("tgt_amp", "tgt_omega", "tgt_phase"):
                info[key] = jnp.asarray(dyn[key], jnp.float32)
            info["tgt_step"] = jnp.zeros((), jnp.int32)
            tgt, tgt_vel = target_at(info, 0.0)
            if o.target_lead:
                tgt = tgt + o.target_lead * tgt_vel
            obs0 = relative_obs(obs0, tgt, tgt_vel, target_acc_at(info, 0.0) if o.target_acc_obs else None)
        info["history"] = jnp.tile(obs0, (o.history_len, 1))
        if o.control == "rate":
            # Firmware PIDs reset, motors already at the nominal hover force.
            info["motor_tau"] = jnp.asarray(dyn["motor_tau"], jnp.float32)
            info["torque_scale"] = jnp.asarray(dyn["torque_scale"], jnp.float32)
            info["rate_ctl"] = rate_control.initial_state(rate_control.yaw_deg_of(state.data.qpos),
                                                          BASE_HOVER_THRUST / 4.0)
        return state.replace(info=info, obs=info["history"].reshape(-1))

    def step(self, state, command):
        """command: drone units (thrust N, three moment commands), already clipped."""
        o = self.options
        info = state.info
        lag = info["lag"]
        queue = info["queue"]   # the last QUEUE commands sent, oldest first
        received = jnp.where(lag == 0, command, queue[QUEUE - jnp.maximum(lag, 1)])
        if o.target_speed_max > 0:
            # The target moves first: reward, termination and observation all use where it is now.
            step_no = info["tgt_step"] + 1
            tgt, tgt_vel = target_at(info, step_no.astype(jnp.float32) * CONTROL_DT)
            tgt_acc = target_acc_at(info, step_no.astype(jnp.float32) * CONTROL_DT) if o.target_acc_obs else None
            moved = dict(info, tgt_step=step_no, target_pos=jnp.reshape(tgt, jnp.shape(info["target_pos"])))
            state = state.replace(info=moved)
            info = moved
        new = self.drone.step(state, received)

        obs = new.obs
        if o.target_speed_max > 0:
            shown = tgt + o.target_lead * tgt_vel if o.target_lead else tgt
            obs = relative_obs(obs, shown, tgt_vel, tgt_acc)
        if o.obs_command == "sent":
            obs = obs.at[-4:].set(info["prev_sent"])   # same timing as the lab: a_(t-1)
        elif o.obs_command == "latest":
            obs = obs.at[-4:].set(command)             # the command just sent: a_t
        history = jnp.concatenate([obs[None], info["history"][:-1]], axis=0)

        reward = new.reward
        if o.smooth_weight > 0:
            change = to_agent_units(command) - to_agent_units(info["prev_sent"])
            reward = reward - o.smooth_weight * jnp.sum(change ** 2) * info["has_prev"]
        if o.precision_weight > 0:
            d = jnp.linalg.norm(new.data.qpos[:3] - jnp.reshape(new.info["target_pos"], (-1,))[:3])
            reward = reward + o.precision_weight * jnp.exp(-d / o.precision_scale)

        new_info = dict(new.info)
        new_info["queue"] = jnp.concatenate([queue[1:], command[None]], axis=0)
        new_info["prev_sent"] = command
        new_info["has_prev"] = jnp.ones((), bool)
        new_info["history"] = history
        return new.replace(obs=history.reshape(-1), reward=reward, info=new_info)


def _tree_where(mask, a, b):
    """Per-flight select between two batched pytrees (mask: (n,) bool)."""
    def pick(x, y):
        m = mask.reshape(mask.shape + (1,) * (x.ndim - 1))
        return jnp.where(m, x, y)
    return jax.tree.map(pick, a, b)


class HoverVectorEnv(gym.vector.VectorEnv):
    """num_envs drones simulated together, as a Gymnasium vector environment.

    Takes actions in [-1, 1] (what TD-MPC2 outputs; no RescaleAction needed),
    resets finished flights on the NEXT call to step ("next-step" autoreset,
    like gym.wrappers.Autoreset in Batch 2: that call returns the new flight's
    first observation with reward 0, and train.py masks it out of the replay
    buffer), and reports info['episode'] = {'r', 'l'} like
    RecordEpisodeStatistics.
    """

    metadata = {"render_modes": [], "autoreset_mode": gym.vector.AutoresetMode.NEXT_STEP}

    def __init__(self, num_envs=1, options: TaskOptions = TaskOptions(), episode_length=500):
        self.num_envs = int(num_envs)
        self.options = options
        self.task = HoverTask(options)
        self.episode_length = int(episode_length)
        self.single_observation_space = gym.spaces.Box(-np.inf, np.inf, (options.obs_size,), np.float32)
        self.single_action_space = gym.spaces.Box(-1.0, 1.0, (4,), np.float32)
        self.observation_space = gym.vector.utils.batch_space(self.single_observation_space, self.num_envs)
        self.action_space = gym.vector.utils.batch_space(self.single_action_space, self.num_envs)
        self._init = jax.jit(jax.vmap(self.task.init))
        self._step = jax.jit(jax.vmap(self.task.step))
        self._merge = jax.jit(_tree_where)
        self._state = None
        self._np_random = np.random.default_rng()
        self.last_dynamics = None

    def _fresh(self, n):
        """n new flights: keys, starts, targets, physics (numpy draws, then one GPU call)."""
        rng = self._np_random
        keys = jax.random.split(jax.random.PRNGKey(int(rng.integers(0, 2**31 - 1))), n)
        if self.options.random_starts:
            starts = np.stack([sample_training_start(rng) for _ in range(n)]).astype(np.float32)
        else:
            starts = np.tile(np.array([0.0, 0.0, 0.2], np.float32), (n, 1))
        targets = np.tile(np.asarray(TARGET_POS, np.float32), (n, 1))
        dyn = self.options.sample_dynamics(rng, n)
        return self._init(keys, starts, targets, dyn), dyn

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._np_random = np.random.default_rng(seed)
            self.action_space.seed(seed)
        self._state, self.last_dynamics = self._fresh(self.num_envs)
        self._steps = np.zeros(self.num_envs, int)
        self._returns = np.zeros(self.num_envs)
        self._needs_reset = np.zeros(self.num_envs, bool)
        return np.asarray(jax.device_get(self._state.obs), np.float32), {}

    def step(self, actions):
        actions = np.clip(np.asarray(actions, np.float32), -1.0, 1.0)
        command = to_drone_units(jnp.asarray(actions))
        state = self._step(self._state, command)
        reset_now = self._needs_reset.copy()
        if reset_now.any():
            fresh, dyn = self._fresh(self.num_envs)
            state = self._merge(jnp.asarray(reset_now), fresh, state)
            for k in dyn:
                self.last_dynamics[k][reset_now] = dyn[k][reset_now]
        self._state = state

        obs, reward, done = jax.device_get((state.obs, state.reward, state.done))
        obs = np.asarray(obs, np.float32)
        reward = np.asarray(reward, np.float64)
        terminated = np.asarray(done, bool) > 0
        reward[reset_now] = 0.0
        terminated[reset_now] = False
        self._steps[reset_now] = 0
        self._returns[reset_now] = 0.0
        self._steps[~reset_now] += 1
        self._returns[~reset_now] += reward[~reset_now]
        truncated = (self._steps >= self.episode_length) & ~terminated & ~reset_now

        finished = terminated | truncated
        info = {}
        if finished.any():
            info["episode"] = {"r": np.where(finished, self._returns, 0.0),
                               "l": np.where(finished, self._steps, 0)}
            info["_episode"] = finished
        self._needs_reset = finished
        return obs, reward, terminated, truncated, info

    def close(self, **kwargs):
        self._state = None
