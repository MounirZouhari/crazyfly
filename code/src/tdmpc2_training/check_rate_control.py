"""Checks of the rate-command mode (rate_control.py, hover_task control='rate'). Nothing is trained.

From the repository root (CPU is enough, a few minutes):

    .venv/bin/python code/src/tdmpc2_training/check_rate_control.py

 1. Conversions: PWM <-> force round trip; hover thrust -> cflib percentage;
    cflib arguments carry the body rates with the same signs; the firmware
    decode of cflib's packet gives back the rate command in the firmware frame.
 2. The simulator's body rate (free-joint qvel[3:6]) is the gyro (body frame).
 3. Hover command from rest: stays level and still (5 s).
 4. Step responses on each axis (nominal motor lag): the measured body rate
    follows the command with the right sign, settles within 5 %, little
    cross-coupling; rise times reported for the motor lags and loop strengths
    that the tests use, all of which must stay stable.
 5. Physics follow: + roll rate -> drifts to -y, + pitch rate -> drifts to +x,
    + yaw rate -> yaw angle grows.
 6. Motor PWMs stay in [0, 65535] under extreme commands; total thrust equals
    the command when nothing saturates; weaker motors (motor 0.9) -> 10 % less
    force; torque_scale scales only the moments.
 7. A lag of L steps equals sending [hover]*L + the same commands (rate mode).
 8. control='torque' is untouched: run check_hover_task.py for that (it
    compares with the Batch 2 environment bit for bit).
 9. HoverVectorEnv in rate mode: 16 drones, 1200 steps of random commands with
    domain randomisation and resets -> no NaN, controller state reset on every
    new flight, sampled motor lag / loop strength inside their ranges.
10. from_config reads the new options; nominal() keeps them.
11. The cascaded PID baseline hovers (proves the task is solvable with these
    command limits) - reported, must reach >= 90 % on train_area.
Exits with status 1 if any check fails.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "gpu_training"))

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

import rate_control as rc
from constants import BASE_HOVER_THRUST
from hover_task import HOVER_COMMAND, HoverTask, HoverVectorEnv, TaskOptions, nominal_dynamics

failures = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        failures.append(name)


def single(d):
    return {k: v[0] for k, v in d.items()}


# 1. Conversions
pwm = np.linspace(0, 65535, 50)
back = np.asarray(rc.force_to_pwm(jnp.asarray(rc.pwm_to_force(pwm))))
check("PWM -> force -> PWM round trip", np.max(np.abs(back - pwm)) < 1.0, f"(max error {np.max(np.abs(back - pwm)):.2g} PWM)")
f_max = float(rc.pwm_to_force(65535.0))
hover_pwm = float(rc.force_to_pwm(BASE_HOVER_THRUST / 4))
check("force curve: ~0.16 N per motor at full PWM, hover of 27 g at 50-60 % PWM",
      0.14 < f_max < 0.18 and 0.5 < hover_pwm / 65535 < 0.6, f"({f_max:.3f} N, hover PWM {hover_pwm:.0f})")
cmd = np.array([BASE_HOVER_THRUST, 0.5, -0.25, 0.1])
roll, pitch, yaw, pct = rc.cflib_manual_args(cmd)
check("cflib args: body rates in deg/s with the same signs",
      np.allclose([roll, pitch, yaw], np.degrees([1.0, -0.5, 0.2]), atol=1e-4), f"({roll:.1f}, {pitch:.1f}, {yaw:.1f})")
check("cflib args: hover thrust percentage", 45 < pct < 60, f"({pct:.1f} %)")
desired, base = rc.to_firmware_setpoint(jnp.float32(roll), jnp.float32(pitch), jnp.float32(yaw), jnp.float32(pct))
check("firmware decode: roll as sent, pitch negated (legacy frame), yaw as sent; thrust PWM back to hover",
      np.allclose(np.asarray(desired), [roll, -pitch, yaw], atol=1e-3) and abs(float(base) - hover_pwm) < 2,
      f"(desired {np.round(np.asarray(desired), 1)}, base {float(base):.0f})")
_, _, _, p0 = rc.cflib_manual_args(np.array([0.0, 0, 0, 0]))
_, _, _, p1 = rc.cflib_manual_args(np.array([0.35, 0, 0, 0]))
check("thrust 0 and 0.35 N map inside 0..100 %", p0 == 0.0 and 0 < p1 < 100, f"({p0:.1f} %, {p1:.1f} %)")

# 2. qvel[3:6] is the body-frame gyro
task = HoverTask(TaskOptions(control="rate"))
key = jax.random.PRNGKey(0)
mjm = task.drone.mj_model
d = mujoco.MjData(mjm)
d.qpos[:] = [0, 0, 1, *np.array([np.cos(0.4), np.sin(0.4) * 0.6, np.sin(0.4) * 0.8, 0.0])]
d.qvel[:] = [0.1, 0.2, 0.3, 1.0, -2.0, 0.5]
mujoco.mj_forward(mjm, d)
gyro = d.sensordata[:3]
check("free-joint angular velocity is the body-frame gyro", np.allclose(gyro, d.qvel[3:6], atol=1e-9), f"(gyro {np.round(gyro, 3)})")


def run(commands, dyn=None, start=(0.0, 0.0, 1.0), options=None):
    t = HoverTask(options or TaskOptions(control="rate"))
    dyn = dyn or single(nominal_dynamics(1))
    s = jax.jit(t.init)(key, jnp.asarray(start), jnp.asarray([0.0, 0.0, 1.0]), dyn)
    step = jax.jit(t.step)
    out = {"w": [], "pos": [], "vel": [], "quat": [], "obs": [], "reward": [], "ctl": []}
    for c in commands:
        s = step(s, jnp.asarray(c, jnp.float32))
        out["w"].append(s.data.qvel[3:6]); out["pos"].append(s.data.qpos[:3]); out["vel"].append(s.data.qvel[:3])
        out["quat"].append(s.data.qpos[3:7]); out["obs"].append(s.obs); out["reward"].append(s.reward)
        out["ctl"].append(s.info["rate_ctl"]["force"])
    return {k: np.asarray(v) for k, v in out.items()}


def hover(n):
    return np.tile(HOVER_COMMAND, (n, 1))


# 3. Hover from rest
h = run(hover(250))
tilt = np.degrees(np.arccos(np.clip(1 - 2 * (h["quat"][:, 1] ** 2 + h["quat"][:, 2] ** 2), -1, 1)))
check("hover command: level and still for 5 s", tilt.max() < 1.0 and np.abs(h["w"]).max() < 0.05,
      f"(max tilt {tilt.max():.3f} deg, max rate {np.abs(h['w']).max():.4f} rad/s, height {h['pos'][0, 2]:.3f} -> {h['pos'][-1, 2]:.3f} m)")
check("hover command: thrust within 1 % of weight (height change < 0.3 m in 5 s)",
      abs(h["pos"][-1, 2] - 1.0) < 0.3, f"(motor forces at end {np.round(h['ctl'][-1], 4)} N)")


# 4. Step responses
def step_response(axis, motor_tau=0.02, torque_scale=1.0, amp=0.5, on=20):
    c = hover(on + 65)   # 1.2 s after the command ends: a stable loop has died out by then
    c[5:5 + on, 1 + axis] = amp
    r = run(c, single(nominal_dynamics(1, motor_tau=motor_tau, torque_scale=torque_scale)))
    target = amp * rc.DEFAULT_RATE_MAX[axis]
    w = r["w"][:, axis]
    above = np.nonzero(w[5:5 + on] >= 0.9 * target)[0]
    rise = (above[0] + 1) * 0.02 if len(above) else np.inf
    settled = abs(w[4 + on] - target) / target
    overshoot = max(w[5:5 + on].max() / target - 1, 0)
    cross = np.abs(np.delete(r["w"][5:5 + on], axis, axis=1)).max() / target
    stable = np.all(np.isfinite(r["w"])) and np.abs(r["w"]).max() < 3 * target and np.abs(r["w"][-5:]).max() < 0.02 * target
    return rise, settled, overshoot, cross, stable


for axis, name in enumerate(["roll (x)", "pitch (y)"]):
    rise, settled, over, cross, stable = step_response(axis)
    check(f"step response {name}: follows +{rc.DEFAULT_RATE_MAX[axis] * 0.5:.0f} rad/s, settles < 5 % in 0.4 s, cross-coupling < 10 %",
          stable and settled < 0.05 and cross < 0.10 and rise < 0.2,
          f"(90 % rise {rise * 1000:.0f} ms, overshoot {over:.0%}, error at 0.4 s {settled:.1%}, cross {cross:.1%})")
# Yaw is slower by design: in the firmware's "rate" mode the yaw rate is
# integrated into a yaw ANGLE setpoint tracked by the yaw angle PID (KP 6),
# and the yaw moment comes from rotor drag (THRUST2TORQUE ~6 mm), so a ramp
# is followed with a lag of a few hundred ms. Checked over 1.2 s.
rise, settled, over, cross, stable = step_response(2, on=60)
check("step response yaw (z): follows +1 rad/s (firmware yaw-angle loop: slower), within 5 % after 1.2 s, cross-coupling < 10 %",
      stable and settled < 0.05 and cross < 0.10 and rise < 0.8,
      f"(90 % rise {rise * 1000:.0f} ms, overshoot {over:.0%}, error at 1.2 s {settled:.1%}, cross {cross:.1%})")

print("  roll-rate step, 90 % rise (ms) / overshoot, by motor lag (rows) and loop strength (columns 0.5, 0.7, 1, 1.5, 2):")
all_stable = True
for tau in (0.01, 0.02, 0.05, 0.1):
    cells = []
    for ts in (0.5, 0.7, 1.0, 1.5, 2.0):
        rise, settled, over, cross, stable = step_response(0, tau, ts)
        all_stable &= bool(stable)
        cells.append(f"{rise * 1000:4.0f}/{over:4.0%}{'' if stable else ' UNSTABLE'}")
    print(f"    motor lag {tau * 1000:3.0f} ms: " + "  ".join(cells))
check("rate loop stable (dies out within 1.2 s) for every motor lag 10-100 ms x loop strength 0.5-2", all_stable)

# 5. Physics follow the commands
for axis, sign_axis, sign, label in [(0, 1, -1, "+roll rate -> moves to -y"), (1, 0, 1, "+pitch rate -> moves to +x")]:
    c = hover(50)
    c[0:8, 1 + axis] = 0.3
    r = run(c)
    check(f"physics: {label}", sign * r["vel"][-1, sign_axis] > 0.05, f"(velocity {r['vel'][-1, sign_axis]:+.2f} m/s)")
c = hover(50)
c[:, 3] = 0.25
r = run(c)
yaw = np.degrees(np.arctan2(2 * (r["quat"][:, 0] * r["quat"][:, 3]), 1 - 2 * r["quat"][:, 3] ** 2))
check("physics: +yaw rate 0.5 rad/s for 1 s -> yaw ~ +28.6 deg", 20 < yaw[-1] < 35, f"(yaw {yaw[-1]:.1f} deg)")

# 6. Saturation, motor strength, torque scale (controller_step directly)
ctl = rc.initial_state(0.0, BASE_HOVER_THRUST / 4)
qpos = jnp.array([0, 0, 1, 1, 0, 0, 0.0])
worst = []
for wx in (-20.0, 0.0, 20.0):
    for thrust_pwm in (10001.0, 36000.0, 60000.0):
        for des in ([2000, 0, 0], [0, -2000, 0], [0, 0, 2000]):
            c = ctl
            for _ in range(10):
                fm, c, info = rc.controller_step(c, qpos, jnp.array([0, 0, 0, wx, 0, 0.0]), jnp.array(des, jnp.float32),
                                                 jnp.float32(thrust_pwm), 0.0, 1.0)
                worst.append(np.asarray(info["pwm"]))
worst = np.array(worst)
check("extreme commands: motor PWMs stay within [0, 65535]", worst.min() >= 0 and worst.max() <= 65535,
      f"(min {worst.min():.0f}, max {worst.max():.0f})")
fm, _, _ = rc.controller_step(ctl, qpos, jnp.zeros(6), jnp.zeros(3), jnp.float32(36000.0), 0.0, 1.0)
check("no rate error: total force = 4 f(PWM), no moments",
      abs(float(fm[0]) - 4 * float(rc.pwm_to_force(36000.0))) < 1e-6 and np.abs(np.asarray(fm[1:])).max() < 1e-9,
      f"({float(fm[0]):.4f} N)")
fm1, _, _ = rc.controller_step(ctl, qpos, jnp.array([0, 0, 0, 0.3, 0, 0.0]), jnp.zeros(3), jnp.float32(36000.0), 0.0, 1.0)
fm2, _, _ = rc.controller_step(ctl, qpos, jnp.array([0, 0, 0, 0.3, 0, 0.0]), jnp.zeros(3), jnp.float32(36000.0), 0.0, 2.0)
check("torque_scale doubles the moments, not the thrust",
      np.allclose(np.asarray(fm2[1:]), 2 * np.asarray(fm1[1:]), rtol=1e-5) and abs(float(fm2[0] - fm1[0])) < 1e-7,
      f"(Mx {float(fm1[1]):.2e} -> {float(fm2[1]):.2e} N m; roll rate +0.3 -> Mx < 0: {float(fm1[1]) < 0})")
weak = run(hover(25), single(nominal_dynamics(1, motor=0.9)))
check("motor 0.9: the drone sinks (10 % less force)", weak["pos"][-1, 2] < h["pos"][24, 2] - 0.05,
      f"(height after 0.5 s {weak['pos'][-1, 2]:.3f} vs {h['pos'][24, 2]:.3f} m)")

# 7. Lag equivalence in rate mode
rng = np.random.default_rng(1)
cmds = hover(80)
cmds[:, 0] += rng.normal(0, 0.01, 80)
cmds[:, 1:] = rng.uniform(-0.3, 0.3, (80, 3))
for lag in (1, 2):
    lagged = run(cmds, single(nominal_dynamics(1, lag=lag)), start=(0.3, -0.2, 0.7), options=TaskOptions(control="rate", lag_max=lag))
    shifted = np.concatenate([hover(lag), cmds[:-lag]])
    plain = run(shifted, start=(0.3, -0.2, 0.7))
    check(f"rate mode: lag {lag} == [hover]*{lag} + same commands", np.allclose(lagged["pos"], plain["pos"], atol=1e-6)
          and np.array_equal(lagged["reward"], plain["reward"]), f"(max position difference {np.abs(lagged['pos'] - plain['pos']).max():.1e} m)")

# 9. Vector env with randomisation
opt = TaskOptions(control="rate", history_len=5, obs_command="latest", lag_max=1, mass_range=(0.95, 1.05),
                  motor_range=(0.95, 1.05), wind_max=1.0, motor_tau_range=(0.01, 0.05), torque_scale_range=(0.7, 1.4))
env = HoverVectorEnv(num_envs=16, options=opt)
obs, _ = env.reset(seed=3)
dyn = env.last_dynamics
check("sampled motor lag and loop strength inside their ranges",
      dyn["motor_tau"].min() >= 0.01 and dyn["motor_tau"].max() <= 0.05 and dyn["torque_scale"].min() >= 0.7
      and dyn["torque_scale"].max() <= 1.4 and np.allclose(np.asarray(env._state.info["torque_scale"]), dyn["torque_scale"]))
finite, resets, reset_ok, ends = True, 0, True, 0
for t in range(1200):
    a = rng.uniform(-1, 1, (16, 4)).astype(np.float32) * 0.3
    a[:, 0] = 0.48 + rng.normal(0, 0.05, 16)       # near hover thrust in [-1, 1] units
    needs = env._needs_reset.copy()
    obs, r, term, trunc, info = env.step(a)
    finite &= bool(np.all(np.isfinite(obs)) and np.all(np.isfinite(r)))
    if needs.any():
        resets += int(needs.sum())
        # Restarted flights hold the fresh state (the step ran before the merge).
        ctl_now = env._state.info["rate_ctl"]
        reset_ok &= bool(np.all(np.asarray(ctl_now["integ"])[needs] == 0)
                         and np.allclose(np.asarray(ctl_now["force"])[needs], BASE_HOVER_THRUST / 4))
        reset_ok &= bool(np.allclose(np.asarray(env._state.info["motor_tau"])[needs], env.last_dynamics["motor_tau"][needs]))
    ends += int((term | trunc).sum())
check("16 drones x 1200 steps with randomisation: no NaN, flights end and restart", finite and resets > 16 and ends > 16,
      f"({ends} flights ended, {resets} restarts)")
check("new flights restart the firmware state and draw their own motor lag", reset_ok)

# 10. Config
from omegaconf import OmegaConf
cfg = OmegaConf.create({"control": "rate", "rate_max": [1.0, 1.0, 2.0], "motor_tau": 0.03,
                        "motor_tau_range": [0.01, 0.05], "torque_scale_range": [0.7, 1.4], "history_len": 5})
o = TaskOptions.from_config(cfg)
n = o.nominal()
check("from_config reads the rate options; nominal() keeps the mode and drops the ranges",
      o.control == "rate" and o.rate_max == (1.0, 1.0, 2.0) and o.motor_tau_range == (0.01, 0.05)
      and n.control == "rate" and n.rate_max == (1.0, 1.0, 2.0) and n.motor_tau == 0.03
      and n.motor_tau_range is None and n.torque_scale_range == (1.0, 1.0))
r1, r2 = np.random.default_rng(9), np.random.default_rng(9)
TaskOptions().sample_dynamics(r1, 4)
TaskOptions(control="rate").sample_dynamics(r2, 4)
check("default rate options consume the same random stream as torque mode", r1.random() == r2.random())

# 11. PID baseline
from hover_eval import TEST_SETS
from pid_baseline import CascadePID
from task_eval import TaskFlightTester
tester = TaskFlightTester(TaskOptions(control="rate", history_len=5, obs_command="latest"), mpc=True)
flights = tester.fly(CascadePID(), TEST_SETS["train_area"], seed=2000)
ok = [(not f.summary()["crashed"]) and f.summary()["late_error_m"] < 0.10 for f in flights]
err = np.median([f.summary()["late_error_m"] for f in flights])
check("cascaded PID hovers with rate commands (train_area >= 90 %)", np.mean(ok) >= 0.9,
      f"({np.mean(ok):.0%}, median late error {err * 100:.1f} cm)")

print(f"\n{'All checks passed' if not failures else f'{len(failures)} checks failed: {failures}'}")
sys.exit(1 if failures else 0)
