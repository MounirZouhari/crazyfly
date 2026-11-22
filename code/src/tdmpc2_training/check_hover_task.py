"""Checks of hover_task.py before any Batch 3 training. Nothing is trained.

From the repository root (CPU is enough, about 2-4 minutes):

    .venv/bin/python code/src/tdmpc2_training/check_hover_task.py

1. Defaults reproduce the Batch 2 environment (HoverDrone + place_drone)
   (rewards and ends bit for bit, observations to 1e-7) over 150 steps of random commands.
2. A lag of L steps equals sending [hover]*L + the same commands without lag.
3. Memory: the stacked observation is [o_t, o_t-1, ...] of the plain run.
4. Mass, motor strength and wind act in the expected direction.
5. Smoothness penalty: reward difference = w * |a_t - a_t-1|^2 (0 on step 1).
6. Sampled physics are centred and inside their ranges; lags cover 0..lag_max.
7. HoverVectorEnv: distinct valid starts, next-step autoreset, episode
   statistics, truncation at 500 steps, same results for the same seed.
8. TaskFlightTester flies an untrained agent with memory 5 (shapes, no NaN),
   and its recorded reward is the lab's reward even with a smoothness penalty.
0. The replay buffer stores several drones correctly when some are masked out.
Exits with status 1 if any check fails.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "gpu_training"))

import jax
import jax.numpy as jnp
import numpy as np

from constants import TARGET_POS
from crazyflie_hover import (HELD_OUT_XY_HIGH, HELD_OUT_XY_LOW, START_AREA_HIGH, START_AREA_LOW,
                             HoverDrone, in_held_out_block, place_drone)
from hover_task import (HOVER_COMMAND, HoverTask, HoverVectorEnv, TaskOptions, nominal_dynamics,
                        to_drone_units)

failures = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        failures.append(name)


def single(dyn_n):
    return {k: v[0] for k, v in dyn_n.items()}


# 0. Replay buffer with several drones, some masked out (fixed upstream bug)
from tdmpc2_jax.data import SequentialReplayBuffer
buf = SequentialReplayBuffer(capacity=30, num_envs=3, vectorized=True, seed=0,
                             dummy_input={"x": np.zeros((3, 2), np.float32)})
buf.insert({"x": np.full((3, 2), 1.0, np.float32)})
buf.insert({"x": np.array([[2, 2], [9, 9], [3, 3]], np.float32)}, mask=np.array([True, False, True]))
buf.insert({"x": np.full((3, 2), 4.0, np.float32)})
ok = (buf.size.tolist() == [3, 2, 3] and buf.data["x"][:3, 0, 0].tolist() == [1, 2, 4]
      and buf.data["x"][:2, 1, 0].tolist() == [1, 4] and buf.data["x"][:3, 2, 0].tolist() == [1, 3, 4])
check("replay buffer: masked insert writes each drone at its own position", ok)


KEY = jax.random.PRNGKey(7)
START = jnp.array([0.4, -0.3, 0.6])
TARGET = jnp.asarray(TARGET_POS)
rng = np.random.default_rng(0)
COMMANDS = np.array(to_drone_units(jnp.asarray(rng.uniform(-0.3, 0.3, (150, 4)), jnp.float32)))
COMMANDS[:, 0] = np.clip(HOVER_COMMAND[0] + rng.normal(0, 0.01, 150), 0, 0.35)


def rollout(task, commands, dyn=None):
    dyn = dyn or single(nominal_dynamics(1))
    state = jax.jit(task.init)(KEY, START, TARGET, dyn)
    step = jax.jit(task.step)
    out = {"obs": [state.obs], "reward": [], "done": [], "pos": []}
    for c in commands:
        state = step(state, jnp.asarray(c))
        out["obs"].append(state.obs)
        out["reward"].append(state.reward)
        out["done"].append(state.done)
        out["pos"].append(state.data.qpos[:3])
    return {k: np.asarray(v) for k, v in out.items()}


# 1. Defaults == Batch 2 environment
drone = HoverDrone(metric_target=True)
s = place_drone(drone, drone.reset(KEY, random_reset=False, target=TARGET), START, TARGET)
step_b2 = jax.jit(drone.step)
ref = {"obs": [s.obs], "reward": [], "done": [], "pos": []}
for c in COMMANDS:
    s = step_b2(s, jnp.asarray(c))
    ref["obs"].append(s.obs); ref["reward"].append(s.reward); ref["done"].append(s.done); ref["pos"].append(s.data.qpos[:3])
ref = {k: np.asarray(v) for k, v in ref.items()}
plain = rollout(HoverTask(TaskOptions()), COMMANDS)
check("defaults reproduce Batch 2 observations (to 1e-7; float rounding only)",
      np.allclose(plain["obs"], ref["obs"], atol=1e-7, rtol=0),
      f"max diff {np.abs(plain['obs'] - ref['obs']).max():.2e}")
check("defaults reproduce Batch 2 rewards and ends",
      np.array_equal(plain["reward"], ref["reward"]) and np.array_equal(plain["done"], ref["done"]))

# 2. Lag
for lag in (1, 2):
    lagged = rollout(HoverTask(TaskOptions(lag_max=lag)), COMMANDS, single(nominal_dynamics(1, lag=lag)))
    shifted = np.concatenate([np.tile(HOVER_COMMAND, (lag, 1)), COMMANDS[:-lag]])
    applied = rollout(HoverTask(TaskOptions()), shifted)
    check(f"lag {lag}: same flight as commands shifted by {lag}",
          np.allclose(lagged["pos"], applied["pos"], atol=1e-6),
          f"max position diff {np.abs(lagged['pos'] - applied['pos']).max():.2e}")
    # Lab timing: the observation after command t carries command t-1.
    check(f"lag {lag}: observation shows the command sent (one step earlier, as in the lab)",
          np.allclose(lagged["obs"][2:, -4:], COMMANDS[:-1]) and np.allclose(lagged["obs"][1, -4:], 0))

# 2b. 'latest': the observation after command t carries command t
latest = rollout(HoverTask(TaskOptions(obs_command="latest", lag_max=1)), COMMANDS, single(nominal_dynamics(1, lag=1)))
check("obs_command 'latest': observation shows the command just sent", np.allclose(latest["obs"][1:, -4:], COMMANDS))
same = rollout(HoverTask(TaskOptions(obs_command="latest")), COMMANDS)
check("obs_command 'latest': physics and reward unchanged", np.array_equal(same["pos"], plain["pos"])
      and np.array_equal(same["reward"], plain["reward"]))

# 3. Memory
hist = rollout(HoverTask(TaskOptions(history_len=3)), COMMANDS)
o = plain["obs"]
ok = np.allclose(hist["obs"][0], np.concatenate([o[0]] * 3))
ok &= all(np.allclose(hist["obs"][t], np.concatenate([o[t], o[t - 1], o[t - 2]])) for t in range(2, 30))
check("memory 3 stacks [o_t, o_t-1, o_t-2], first frame repeated at the start", ok)

# 4. Physics direction (plain hover command)
hover = np.tile(HOVER_COMMAND, (60, 1))


def z_after(**kw):
    return rollout(HoverTask(TaskOptions()), hover, single(nominal_dynamics(1, **kw)))["pos"][-1]


z0 = z_after()[2]
check("heavier drone sinks", z_after(mass=1.05)[2] < z0 - 1e-3, f"z {z_after(mass=1.05)[2]:.3f} vs {z0:.3f}")
check("stronger motors climb", z_after(motor=1.05)[2] > z0 + 1e-3)
check("wind +x pushes +x", z_after(wind=(2.0, 0.0, 0.0))[0] > 1e-3, f"x {z_after(wind=(2.0, 0.0, 0.0))[0]:.4f}")

# 5. Smoothness penalty
w = 0.01
smooth = rollout(HoverTask(TaskOptions(smooth_weight=w)), COMMANDS)
a = 2 * (COMMANDS - np.array([0, -1, -1, -1])) / np.array([0.35, 2, 2, 2]) - 1
expected = np.concatenate([[0.0], w * np.sum(np.diff(a, axis=0) ** 2, axis=1)])
check("smoothness penalty is w*|a_t - a_t-1|^2", np.allclose(plain["reward"] - smooth["reward"], expected, atol=1e-6),
      f"max diff {np.abs(plain['reward'] - smooth['reward'] - expected).max():.2e}")

# 5b. Precision bonus (off by default): reward + w * exp(-d / scale), d from the recorded position
pw, ps = 0.01, 0.03
prec = rollout(HoverTask(TaskOptions(precision_weight=pw, precision_scale=ps)), COMMANDS)
d = np.linalg.norm(plain["pos"] - np.asarray(TARGET).reshape(-1)[:3], axis=1)
check("precision bonus is w*exp(-d/scale), physics unchanged",
      np.allclose(prec["reward"] - plain["reward"], pw * np.exp(-d / ps), atol=1e-6) and np.array_equal(prec["pos"], plain["pos"]),
      f"max diff {np.abs(prec['reward'] - plain['reward'] - pw * np.exp(-d / ps)).max():.2e}")

# 6. Sampled physics
opt = TaskOptions(lag_max=1, mass_range=(0.95, 1.05), motor_range=(0.95, 1.05), wind_max=1.0)
d = opt.sample_dynamics(np.random.default_rng(1), 20000)
speed = np.linalg.norm(d["wind"], axis=1)
check("mass and motor centred on 1 within +-5%",
      abs(d["mass"].mean() - 1) < 0.002 and abs(d["motor"].mean() - 1) < 0.002
      and d["mass"].min() >= 0.95 and d["mass"].max() <= 1.05 and d["motor"].min() >= 0.95 and d["motor"].max() <= 1.05,
      f"mean mass {d['mass'].mean():.4f}, motor {d['motor'].mean():.4f}")
check("wind 0-1 m/s, horizontal, all directions",
      speed.max() <= 1.0 + 1e-6 and np.all(d["wind"][:, 2] == 0) and abs(np.mean(d["wind"][:, 0])) < 0.02)
check("lag takes values 0 and 1 about equally", set(np.unique(d["lag"])) == {0, 1} and abs(d["lag"].mean() - 0.5) < 0.02)

# 7. Vector environment
env = HoverVectorEnv(num_envs=8, options=opt)
obs, _ = env.reset(seed=3)
starts = np.asarray(env._state.data.qpos[:, :3])
check("vector env: 8 distinct starts in the training area, none in the held-out block",
      len(np.unique(starts.round(6), axis=0)) == 8
      and np.all(starts >= START_AREA_LOW - 1e-6) and np.all(starts <= START_AREA_HIGH + 1e-6)
      and not any(in_held_out_block(p) for p in starts)
      and np.all(np.linalg.norm(starts - np.asarray(TARGET_POS), axis=1) >= 0.3 - 1e-6))
check("vector env: observation shape", obs.shape == (8, 31))
fall = np.tile([-1.0, 0.0, 0.0, 0.0], (8, 1)).astype(np.float32)   # zero thrust: every drone falls
episodes, reset_ok, t_end = 0, True, None
for t in range(200):
    obs, r, term, trunc, info = env.step(fall)
    if t_end is not None and t == t_end + 1:
        reset_ok &= bool(np.all(r[ended] == 0)) and not np.any(term[ended])
        z = np.asarray(env._state.data.qpos[ended, 2])
        v = np.abs(np.asarray(env._state.data.qvel[ended, :3])).max()
        hist = np.asarray(env._state.info["history"])[ended]
        # A fresh start is inside the training area (z >= 0.2, not on the ground), nearly at
        # rest after one step, and its memory frames are all its own first frame.
        reset_ok &= bool(np.all(z >= 0.19)) and v < 0.2 and bool(np.allclose(hist, hist[:, :1]))
    if term.any() and t_end is None:
        t_end, ended = t, term.copy()
        episodes += int(info["_episode"].sum())
        reset_ok &= bool(np.all(info["episode"]["l"][ended] == t + 1))
check("vector env: falling drones end, report their episode, reset on the next step",
      t_end is not None and episodes > 0 and reset_ok, f"first end at step {t_end}")
env2 = HoverVectorEnv(num_envs=2, options=TaskOptions())
env2.reset(seed=5)
hov = np.tile(np.asarray(2 * HOVER_COMMAND / np.array([0.35, 2, 2, 2]) - np.array([1, 0, 0, 0])), (2, 1)).astype(np.float32)
hov[:, 1:] = 0.0
truncs = []
for t in range(501):
    _, r, term, trunc, info = env2.step(hov)
    if trunc.any():
        truncs.append(t)
check("vector env: flights are truncated after 500 steps", truncs[:1] == [499] or (len(truncs) == 0 and False),
      f"truncated at {truncs[:2]}")
a1 = HoverVectorEnv(num_envs=3, options=opt); a2 = HoverVectorEnv(num_envs=3, options=opt)
o1, _ = a1.reset(seed=11); o2, _ = a2.reset(seed=11)
same = np.array_equal(o1, o2)
for _ in range(20):
    act = np.zeros((3, 4), np.float32)
    same &= np.array_equal(a1.step(act)[0], a2.step(act)[0])
check("vector env: same seed, same flights", same)

# 8. Tester with an untrained agent with memory 5
from omegaconf import OmegaConf
from hydra import compose, initialize_config_dir
from tdmpc2_jax.build import build_agent
from task_eval import TaskFlightTester
from hover_eval import TEST_SETS

with initialize_config_dir(config_dir=str(HERE / "tdmpc2_jax"), version_base=None):
    cfg = compose(config_name="config_hover")
mem = TaskOptions(history_len=5, smooth_weight=0.01)
agent = build_agent(cfg, observation=np.zeros((1, mem.obs_size), np.float32), action_dim=4,
                    model_key=jax.random.PRNGKey(0), encoder_key=jax.random.PRNGKey(1))
tester = TaskFlightTester(mem, flight_steps=40, mpc=True)
flights = tester.fly(agent, TEST_SETS["train_area"][:3], seed=1, lag=1)
check("tester: memory-5 agent flies (no NaN)", all(np.all(np.isfinite(f.position)) for f in flights),
      f"steps flown {[f.steps_flown for f in flights]}")
# Recorded reward == lab reward for the same commands: replay flight 0 with
# the tester's own key on a task without the penalty.
f = flights[0]
reset_key, _ = jax.random.split(jax.random.PRNGKey(1))
key0 = jax.random.split(reset_key, 3)[0]
task = HoverTask(TaskOptions(history_len=5, lag_max=1))
state = task.init(key0, jnp.asarray(f.start), TARGET, single(nominal_dynamics(1, lag=1)))
lab_rewards = []
for c in f.command[:f.steps_flown]:
    state = task.step(state, jnp.asarray(c))
    lab_rewards.append(float(state.reward))
check("tester: recorded reward is the lab's (penalty added back)",
      np.allclose(lab_rewards, f.reward[:f.steps_flown], atol=1e-6),
      f"max diff {np.abs(np.asarray(lab_rewards) - f.reward[:f.steps_flown]).max():.2e}")

print(f"\n{len(failures)} check(s) failed: {failures}" if failures else "\nAll checks passed.")
sys.exit(1 if failures else 0)
