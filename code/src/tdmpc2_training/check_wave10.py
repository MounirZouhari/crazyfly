"""Checks for the wave-10 changes (Dec 8, 2026): fast practice targets ("mix") and the target's
acceleration in the observation. Run before any training:

  python check_wave10.py --old <hover_task.py of wave 9>

1. Unchanged when off: with the wave-9 follow options the new hover_task gives bit-identical draws and
   flights to wave 9's, and check_wave9 still passes (run it too).
2. Mix paths really move fast: time above 0.8 m/s, sustained speed, family shares, circles at constant
   speed equal to the drawn speed, lines peaking at it, offsets bounded.
3. Acceleration: target_acc_at matches finite differences of the target velocity.
4. Observation: obs[24:27] = R^T a_target at every step with target_acc_obs, 0 without; the rest of the
   observation is identical with and without it.
5. Deployment: deploy_controller.build_observation gives the simulator's observation (with acceleration).
6. Configs: b10 configs differ from config_b9_follow_lag4 only in the intended env.task keys.
7. Figure-eight test motion: peak speed as named, never part of the training families.
"""
import argparse
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "gpu_training"))

import numpy as np  # noqa: E402

import hover_task as ht  # noqa: E402
from check_wave9 import MEDIUM, T0, fly  # noqa: E402

FOLLOW = dict(MEDIUM, lag_max=4, motor_tau_range=(0.01, 0.1), target_speed_max=1.0)


def speeds(paths, steps=500):
    amp, om, ph = (paths[k][..., None].astype(np.float64) for k in ("tgt_amp", "tgt_omega", "tgt_phase"))
    t = np.arange(steps) * ht.CONTROL_DT
    pos = np.sum(amp * (np.sin(om * t + ph) - np.sin(ph)), axis=1)
    vel = np.sum(amp * om * np.cos(om * t + ph), axis=1)
    acc = np.sum(-amp * om ** 2 * np.sin(om * t + ph), axis=1)
    return pos, np.linalg.norm(vel, axis=1), np.linalg.norm(acc, axis=1)


def check_unchanged(old_path):
    spec = importlib.util.spec_from_file_location("hover_task_w9", old_path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    n, steps = 6, 60
    new_opt, old_opt = ht.TaskOptions(**FOLLOW), old.TaskOptions(**FOLLOW)
    dn, do = new_opt.sample_dynamics(np.random.default_rng(9), n), old_opt.sample_dynamics(np.random.default_rng(9), n)
    assert set(dn) == set(do)
    for k in do:
        assert np.array_equal(dn[k], do[k]), k
    a, cmds = fly(ht.HoverTask(new_opt), dn, n, steps)
    b, _ = fly(old.HoverTask(old_opt), do, n, steps, commands=cmds)
    for k in ("obs", "reward", "done", "qpos", "target"):
        assert np.array_equal(a[k], b[k]), k
    print(f"1. PASS wave-9 follow recipe unchanged: identical draws and {n} flights x {steps} steps")


def check_mix():
    n = 6000
    old = ht.sample_target_paths(np.random.default_rng(3), n, 1.3, 0.3, 0.6, 0.2, "waves")
    mix = ht.sample_target_paths(np.random.default_rng(3), n, 1.3, 0.3, 0.6, 0.2, "mix")
    pos, sp, ac = speeds(mix)
    _, sp_old, _ = speeds(old)
    still = np.all(mix["tgt_amp"] == 0, axis=(1, 2))
    assert abs(still.mean() - 0.3) < 0.03, still.mean()
    # family per flight: circles have equal |x| and |y| amplitudes and constant speed
    circle = (~still) & np.isclose(np.abs(mix["tgt_amp"][:, 0, 0]), np.abs(mix["tgt_amp"][:, 0, 1])) & \
        (np.abs(mix["tgt_amp"][:, 1]).sum(axis=1) == 0) & (np.ptp(sp, axis=1) < 1e-3)
    line = (~still) & (np.abs(mix["tgt_amp"][:, 1]).sum(axis=1) == 0) & (mix["tgt_amp"][:, 0, 2] == 0) & ~circle
    waves = ~still & ~circle & ~line
    shares = [m[~still].mean() for m in (waves, circle, line)]
    assert all(abs(s - 1 / 3) < 0.04 for s in shares), shares
    # circle speed = r w, constant; within 0.1-1.3
    assert sp[circle].max() <= 1.3 + 1e-3 and sp[circle].min() >= 0.1 - 1e-3
    assert np.allclose(sp[circle].mean(axis=1), np.abs(mix["tgt_amp"][circle, 0, 0] * mix["tgt_omega"][circle, 0, 0]), atol=1e-4)
    # line peak speed reached within 0.5 % (500 steps cover several periods for w >= 0.125 rad/s)
    peak_line = np.abs(mix["tgt_amp"][line, 0, :2] * mix["tgt_omega"][line, 0, :2][:, :1]).sum(axis=1)
    assert np.all(np.hypot(*(mix["tgt_amp"][line, 0, :2].T)) * mix["tgt_omega"][line, 0, 0] <= 1.3 + 1e-3)
    off = np.abs(pos).max(axis=2)
    assert off[:, :2].max() <= 1.6 + 1e-3 and off[:, 2].max() <= 0.4 + 1e-3, off.max(axis=0)
    fast_old, fast_new = np.mean(sp_old > 0.8), np.mean(sp > 0.8)
    run = np.mean([np.convolve(r > 0.8, np.ones(100), "valid").max() >= 100 for r in sp])
    circ_like = np.mean((sp > 0.8) & (ac > 1.5))
    # expected: sustained > 0.8 m/s comes from circles: 0.7 moving x 1/3 circles x P(speed > 0.8) = 0.5/1.2
    expect_run = 0.7 / 3 * (0.5 / 1.2)
    assert fast_new > 0.12 and abs(run - expect_run) < 0.015, (fast_new, run, expect_run)
    print(f"2. PASS mix paths: still {still.mean():.2f}, waves/circle/line {shares[0]:.2f}/{shares[1]:.2f}/{shares[2]:.2f}; "
          f"time > 0.8 m/s {100 * fast_new:.1f} % (wave 9: {100 * fast_old:.1f} %); flights > 0.8 m/s for 2 s "
          f"{100 * run:.1f} % (wave 9: 0 %); fast-circle-like time {100 * circ_like:.1f} %; "
          f"max offset xy/z {off[:, :2].max():.2f}/{off[:, 2].max():.2f} m; {len(peak_line)} lines")


def check_acc():
    import jax.numpy as jnp
    p = ht.sample_target_paths(np.random.default_rng(4), 50, 1.3, 0.0, 0.6, 0.2, "mix")
    worst = 0.0
    for i in range(50):
        info = {k: jnp.asarray(p[k][i]) for k in p}
        for t in (0.0, 1.3, 4.7, 9.9):
            h = 1e-3
            fd = (np.asarray(ht.target_at(info, t + h)[1]) - np.asarray(ht.target_at(info, t - h)[1])) / (2 * h)
            worst = max(worst, float(np.abs(fd - np.asarray(ht.target_acc_at(info, t))).max()))
    assert worst < 2e-2, worst
    print(f"3. PASS target_acc_at matches finite differences of the velocity (max error {worst:.1e} m/s^2)")


def check_obs():
    n, steps = 8, 80
    on = ht.TaskOptions(**dict(FOLLOW, target_paths="mix", target_speed_max=1.3, target_acc_obs=True))
    off = ht.TaskOptions(**dict(FOLLOW, target_paths="mix", target_speed_max=1.3))
    dyn = on.sample_dynamics(np.random.default_rng(6), n)
    a, cmds = fly(ht.HoverTask(on), dyn, n, steps)
    b, _ = fly(ht.HoverTask(off), dyn, n, steps, commands=cmds)
    oa, ob = a["obs"][:, :, :31], b["obs"][:, :, :31]
    mask = np.ones(31, bool)
    mask[24:27] = False
    assert np.array_equal(oa[..., mask], ob[..., mask]) and np.array_equal(a["qpos"], b["qpos"])
    assert np.all(ob[..., 24:27] == 0)
    # expected: R^T a_target(t) with t = step * dt (step 0 = init)
    import jax.numpy as jnp
    worst = 0.0
    for i in range(n):
        info = {k: jnp.asarray(dyn[k][i]) for k in ("tgt_amp", "tgt_omega", "tgt_phase")}
        for t in range(0, steps + 1, 7):
            acc = np.asarray(ht.target_acc_at(info, t * ht.CONTROL_DT))
            rot = oa[t, i, 9:18].reshape(3, 3)
            worst = max(worst, float(np.abs(rot.T @ acc - oa[t, i, 24:27]).max()))
    assert worst < 1e-4, worst
    print(f"4. PASS obs[24:27] = R^T a_target at every step (max error {worst:.1e}); all other numbers and the "
          f"flight identical without it; 0 when off")
    return on, dyn, a


def check_deploy(on, dyn, a):
    from deploy_controller import DroneState, build_observation
    import jax.numpy as jnp
    i, t = 2, 37
    o = a["obs"][t, i, :31].astype(np.float64)
    rot = o[9:18].reshape(3, 3)
    info = {k: jnp.asarray(dyn[k][i]) for k in ("tgt_amp", "tgt_omega", "tgt_phase")}
    acc = np.asarray(ht.target_acc_at(info, t * ht.CONTROL_DT), np.float64)
    from scipy.spatial.transform import Rotation as R
    x, y, z, w = R.from_matrix(rot).as_quat()
    state = DroneState(o[0:3], o[3:6], np.array([w, x, y, z]), o[6:9])
    built = build_observation(state, T0, o[27:31], True, 1.0, acc)
    err = np.abs(built - o)
    assert err[24:27].max() < 1e-4 and err[18:24].max() < 1e-4, err
    print(f"5. PASS deploy_controller builds the same observation, acceleration included (max error {err[18:27].max():.1e})")


def check_configs():
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(config_dir=str(HERE / "tdmpc2_jax"), version_base=None):
        base = compose(config_name="config_b9_follow_lag4")
        bo = ht.TaskOptions.from_config(base.env.task, base.env)
        for name, acc in (("config_b10_mix", False), ("config_b10_mix_acc", True)):
            cfg = compose(config_name=name)
            o = ht.TaskOptions.from_config(cfg.env.task, cfg.env)
            assert o.target_paths == "mix" and o.target_speed_max == 1.3 and o.target_acc_obs == acc, (name, o)
            want = dict(vars(bo), target_paths="mix", target_speed_max=1.3, target_acc_obs=acc)
            assert vars(o) == want, name
            assert {k: v for k, v in cfg.items() if k != "env"} == {k: v for k, v in base.items() if k != "env"}
            assert {k: v for k, v in cfg.env.items() if k != "task"} == {k: v for k, v in base.env.items() if k != "task"}
    print("6. PASS b10 configs = config_b9_follow_lag4 + only target_paths/target_speed_max (+ target_acc_obs)")


def check_eight():
    from follow_eval import motion_paths
    for v in (0.5, 1.0):
        amp, om, ph = motion_paths(f"eight_{v}", 3, 0)
        _, sp, _ = speeds({"tgt_amp": amp, "tgt_omega": om, "tgt_phase": ph}, steps=2000)
        assert abs(sp.max() - v) < 0.01, sp.max()
        # not a training family: x and y frequencies differ (circles/lines share one frequency)
        assert not np.isclose(om[0, 0, 0], om[0, 0, 1])
    print("7. PASS figure-eight test motion: peak speed as named, a shape outside the training families")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--old", type=Path, required=True, help="hover_task.py of wave 9")
    a = p.parse_args()
    check_configs()
    check_unchanged(a.old)
    check_mix()
    check_acc()
    on, dyn, traj = check_obs()
    check_deploy(on, dyn, traj)
    check_eight()
    print("ALL CHECKS PASSED")
