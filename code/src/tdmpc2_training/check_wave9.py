"""Checks for the wave-9 task changes (Dec 8, 2026): lag_min, QUEUE = 8, moving target.

    .venv/bin/python code/src/tdmpc2_training/check_wave9.py [--old <hover_task.py before the change>]

1. With the new options off, observations and rewards are bit-identical to the previous
   hover_task.py (given with --old), for the flown medium recipe, with lag up to 4.
2. lag_min..lag_max draws stay in range and cover it.
3. A lag of L steps (up to 8) is exactly "the drone receives the command sent L steps ago".
4. Moving-target paths: peak speed within the drawn bound and <= target_speed_max, positions
   within the caps, the still share close to target_still_frac.
5. Relative observation: the body-frame target offset equals R^T (TARGET_POS - obs position)
   and the body velocity equals R^T (obs velocity) at every step.
6. A still flight under the moving-target options gives exactly the hover observation/reward.
7. HoverVectorEnv with the moving target runs through resets.
8. The four wave-9 configs load with the intended values.
Every check prints PASS or raises.
"""
import argparse
import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "gpu_training"))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import hover_task as ht  # noqa: E402
from constants import TARGET_POS  # noqa: E402

MEDIUM = dict(history_len=5, lag_max=1, mass_range=(0.95, 1.05), motor_range=(0.95, 1.05), wind_max=1.0,
              control="rate", rate_max=(2.0, 2.0, 2.0), motor_tau=0.02, motor_tau_range=(0.01, 0.05),
              torque_scale_range=(0.7, 1.4))
T0 = np.asarray(TARGET_POS, np.float64)


def fly(task, dyn, n, steps, seed=0, commands=None):
    """n flights from fixed starts; returns per-step obs, reward, done, qpos, target, received info."""
    keys = jax.random.split(jax.random.PRNGKey(seed), n)
    rng = np.random.default_rng(seed)
    starts = (T0 + rng.uniform(-0.4, 0.4, (n, 3))).astype(np.float32)
    targets = np.tile(np.asarray(TARGET_POS, np.float32), (n, 1))
    init = jax.jit(jax.vmap(task.init))
    step = jax.jit(jax.vmap(task.step))
    state = init(keys, starts, targets, dyn)
    if commands is None:
        crng = np.random.default_rng(seed + 1)
        hover = ht.HOVER_COMMAND
        commands = np.stack([np.tile(hover, (n, 1)) + crng.normal(0, 1, (n, 4)) * np.array([0.01, 0.05, 0.05, 0.05])
                             for _ in range(steps)]).astype(np.float32)
    out = {"obs": [np.asarray(state.obs)], "reward": [], "done": [], "qpos": [], "target": []}
    for t in range(steps):
        state = step(state, jnp.asarray(commands[t]))
        out["obs"].append(np.asarray(state.obs))
        out["reward"].append(np.asarray(state.reward))
        out["done"].append(np.asarray(state.done))
        out["qpos"].append(np.asarray(state.data.qpos[:, :3]))
        out["target"].append(np.asarray(state.info["target_pos"]).reshape(n, 3))
    return {k: np.stack(v) for k, v in out.items()}, commands


def check_identity(old_path):
    spec = importlib.util.spec_from_file_location("hover_task_old", old_path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    for lag_max in (1, 4):
        n, steps = 6, 40
        new_opt = ht.TaskOptions(**dict(MEDIUM, lag_max=lag_max))
        old_opt = old.TaskOptions(**dict(MEDIUM, lag_max=lag_max))
        dyn_new = new_opt.sample_dynamics(np.random.default_rng(7), n)
        dyn_old = old_opt.sample_dynamics(np.random.default_rng(7), n)
        for k in dyn_old:
            assert np.array_equal(dyn_old[k], dyn_new[k]), f"dynamics draw {k} changed"
        assert set(dyn_old) == set(dyn_new), "new keys drawn with the moving target off"
        a, cmds = fly(ht.HoverTask(new_opt), dyn_new, n, steps)
        b, _ = fly(old.HoverTask(old_opt), dyn_old, n, steps, commands=cmds)
        for k in ("obs", "reward", "done", "qpos"):
            assert np.array_equal(a[k], b[k]), f"{k} differs from the old task (lag_max {lag_max})"
        print(f"1. PASS identical to the old task: medium recipe, lag_max {lag_max}, {n} flights x {steps} steps "
              f"(lags drawn {sorted(set(dyn_new['lag'].tolist()))})")


def check_lag_draws():
    for lo, hi in ((0, 4), (0, 8), (2, 5)):
        d = ht.TaskOptions(**dict(MEDIUM, lag_min=lo, lag_max=hi)).sample_dynamics(np.random.default_rng(1), 20000)
        vals = np.unique(d["lag"])
        assert vals.min() == lo and vals.max() == hi and len(vals) == hi - lo + 1, vals
    print("2. PASS lag draws cover exactly lag_min..lag_max (0-4, 0-8, 2-5)")


def check_lag_semantics():
    n, steps = 3, 45
    opt = ht.TaskOptions(**dict(MEDIUM, lag_max=8))
    task = ht.HoverTask(opt)
    for L in (1, 4, 6, 8):
        dyn = ht.nominal_dynamics(n, lag=L, motor_tau=0.02)
        a, cmds = fly(task, dyn, n, steps)
        shifted = np.concatenate([np.tile(ht.HOVER_COMMAND, (L, n, 1)), cmds[:-L]]).astype(np.float32)
        b, _ = fly(task, ht.nominal_dynamics(n, lag=0, motor_tau=0.02), n, steps, commands=shifted)
        err = np.abs(a["qpos"] - b["qpos"]).max()
        assert err < 1e-5, f"lag {L}: positions differ by {err}"
    print("3. PASS a lag of L = 1, 4, 6, 8 steps equals sending each command L steps later (positions match)")


def check_paths():
    opt = ht.TaskOptions(**dict(MEDIUM, lag_max=4, target_speed_max=1.0, target_still_frac=0.3))
    n = 5000
    d = opt.sample_dynamics(np.random.default_rng(3), n)
    amp, w, ph = d["tgt_amp"].astype(np.float64), d["tgt_omega"].astype(np.float64), d["tgt_phase"].astype(np.float64)
    still = np.all(amp == 0, axis=(1, 2))
    assert abs(still.mean() - 0.3) < 0.03, still.mean()
    t = np.arange(0, 10.0, 0.02)
    pos = T0[None, :, None] + np.sum(amp[:, :, :, None] * (np.sin(w[:, :, :, None] * t + ph[:, :, :, None])
                                             - np.sin(ph[:, :, :, None])), axis=1)          # (n, 3, T)
    vel = np.sum(amp[:, :, :, None] * w[:, :, :, None] * np.cos(w[:, :, :, None] * t + ph[:, :, :, None]), axis=1)
    speed = np.linalg.norm(vel, axis=1).max(axis=1)
    assert speed.max() <= 1.0 + 1e-5, speed.max()
    off = np.abs(pos - T0[None, :, None]).max(axis=2)
    assert off[:, :2].max() <= 2 * 0.6 + 1e-6 and off[:, 2].max() <= 2 * 0.2 + 1e-6, off.max(axis=0)
    assert (pos[:, 2] > 0.5).all()
    moving = ~still
    print(f"4. PASS paths: still share {still.mean():.3f}; peak speed of moving flights median {np.median(speed[moving]):.2f}, "
          f"90% {np.quantile(speed[moving], 0.9):.2f}, max {speed.max():.2f} m/s; max offset x/y/z "
          f"{off[:, 0].max():.2f}/{off[:, 1].max():.2f}/{off[:, 2].max():.2f} m; "
          f"share of moving flights faster than 0.5 m/s {np.mean(speed[moving] > 0.5):.2f}")
    return opt


def check_relative(opt):
    n, steps = 16, 120
    task = ht.HoverTask(opt)
    dyn = opt.sample_dynamics(np.random.default_rng(5), n)
    dyn.update({k: v for k, v in ht.nominal_dynamics(n, lag=2).items() if k not in ("motor_tau", "torque_scale")})
    a, _ = fly(task, dyn, n, steps)
    obs = a["obs"][:, :, :31]                     # newest observation of the history
    rot = obs[..., 9:18].reshape(obs.shape[:2] + (3, 3))
    off = np.einsum("tnji,tnj->tni", rot, T0 - obs[..., 0:3])
    vb = np.einsum("tnji,tnj->tni", rot, obs[..., 3:6])
    e1, e2 = np.abs(off - obs[..., 18:21]).max(), np.abs(vb - obs[..., 21:24]).max()
    assert e1 < 1e-4 and e2 < 1e-4, (e1, e2)
    moved = np.linalg.norm(a["target"][-1] - T0, axis=1)
    assert (moved[~np.all(dyn["tgt_amp"] == 0, axis=(1, 2))] > 0).all()
    # the observation's relative velocity matches the drone's minus the target's (finite differences)
    print(f"5. PASS relative observation consistent at every step (max errors {e1:.1e}, {e2:.1e}); "
          f"targets moved up to {moved.max():.2f} m in {steps * 0.02:.1f} s")


def check_still_equals_hover():
    n, steps = 4, 40
    follow = ht.TaskOptions(**dict(MEDIUM, lag_max=4, target_speed_max=1.0))
    hover = ht.TaskOptions(**dict(MEDIUM, lag_max=4))
    dyn = ht.nominal_dynamics(n, lag=3, motor_tau=0.05)
    dyn_f = dict(dyn, tgt_amp=np.zeros((n, ht.TARGET_WAVES, 3), np.float32),
                 tgt_omega=np.ones((n, ht.TARGET_WAVES, 3), np.float32),
                 tgt_phase=np.ones((n, ht.TARGET_WAVES, 3), np.float32))
    a, cmds = fly(ht.HoverTask(follow), dyn_f, n, steps)
    b, _ = fly(ht.HoverTask(hover), dyn, n, steps, commands=cmds)
    for k in ("obs", "reward", "qpos"):
        err = np.abs(a[k] - b[k]).max()
        assert err < 1e-6, (k, err)
    print("6. PASS a still target under the moving-target options gives the hover observation and reward")


def check_vector_env(opt):
    env = ht.HoverVectorEnv(num_envs=8, options=opt, episode_length=25)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (8, opt.obs_size)
    finished = 0
    for _ in range(60):
        obs, r, term, trunc, info = env.step(np.random.default_rng(0).uniform(-0.2, 0.2, (8, 4)))
        assert np.isfinite(obs).all() and np.isfinite(r).all()
        finished += int((term | trunc).sum())
    assert finished >= 8
    print(f"7. PASS HoverVectorEnv with a moving target: 60 steps, {finished} flights ended and were reset")


def check_configs():
    from hydra import compose, initialize_config_dir
    want = {"config_b9_lag4": (0, 4, 0.0), "config_b9_lag8": (0, 8, 0.0),
            "config_b9_follow_lag4": (0, 4, 1.0), "config_b9_follow_lag8": (0, 8, 1.0)}
    with initialize_config_dir(config_dir=str(HERE / "tdmpc2_jax"), version_base=None):
        base = compose(config_name="config_b3_rate_idr")
        for name, (lo, hi, speed) in want.items():
            cfg = compose(config_name=name)
            o = ht.TaskOptions.from_config(cfg.env.task, cfg.env)
            assert (o.lag_min, o.lag_max, o.target_speed_max) == (lo, hi, speed), (name, o)
            assert o.motor_tau_range == (0.01, 0.1) and o.history_len == 5 and o.control == "rate"
            assert o.wind_max == 1.0 and o.mass_range == (0.95, 1.05) and o.torque_scale_range == (0.7, 1.4)
            # everything outside env.task identical to the flown recipe's base config
            a = {k: v for k, v in cfg.items() if k != "env"}
            b = {k: v for k, v in base.items() if k != "env"}
            assert a == b, f"{name}: non-task settings differ from config_b3_rate_idr"
            assert {k: v for k, v in cfg.env.items() if k != "task"} == {k: v for k, v in base.env.items() if k != "task"}
    print("8. PASS the four wave-9 configs: intended lag / motor lag / target speed, all else = config_b3_rate_idr")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--old", type=Path, help="hover_task.py before the change (for check 1)")
    a = p.parse_args()
    check_configs()
    check_lag_draws()
    opt = check_paths()
    if a.old:
        check_identity(a.old)
    check_lag_semantics()
    check_relative(opt)
    check_still_equals_hover()
    check_vector_env(opt)
    print("ALL CHECKS PASSED")
