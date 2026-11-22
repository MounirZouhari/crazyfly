"""Simulated Crazyflie rate mode: the agent sends thrust and body rates, as on the real drone.

The lab's simulator (cf2.xml) takes a total thrust in newtons and three body
moments. The real Crazyflie takes neither: over the radio it accepts a thrust
and three body RATES (cflib Commander.send_setpoint_manual(..., rate=True),
what the lab's previous hardware script used), and its firmware turns them
into the four motor PWMs with its own rate controller at 500 Hz. This module
simulates that firmware path inside every 2 ms physics step, so an agent
trained here outputs commands the real drone accepts.

Agent command (drone units, same box as before, crazyflie_hover.ACTION_LOW/HIGH):
  [0] total thrust in N, 0..0.35
  [1:4] body rates as a fraction of rate_max (rad/s), -1..1, about the body
        x (forward), y (left) and z (up) axes, right-handed (MuJoCo's body frame).

Chain simulated per 2 ms physics step (all from crazyflie-firmware master and
crazyflie-lib-python master, read on 2026-11-20; files named below):
  1. cflib send_setpoint_manual(roll, pitch, yawrate, thrust_percentage, rate=True)
     (cflib/crazyflie/commander.py): packs (roll, -pitch, yawrate) in deg/s and
     thrust 10001 + 0.01 * pct * (60000 - 10001) PWM. cflib_manual_args() below
     gives these four arguments for an agent command; to_firmware_setpoint()
     decodes them like crtp_commander_generic.c (manualDecoder: roll and pitch
     rates as sent, yaw rate not negated).
  2. controller_pid.c: yaw in "rate" mode is an integrated yaw setpoint tracked
     by the yaw ANGLE PID (KP 6, KI 1, KD 0.35, I limit 360), whose output is
     the yaw rate setpoint. Roll and pitch rate setpoints are used directly.
     attitudeControllerCorrectRatePID(gyro.x, -gyro.y, gyro.z, ...) and
     control->yaw = -control->yaw.
  3. Rate PIDs (platform_defaults_cf2.h; utils/src/pid.c): roll/pitch KP 250,
     KI 500, KD 2.5, I limit 33.3; yaw KP 120, KI 16.7, KD 0, I limit 166.7.
     error = desired - measured, integral += error*dt clipped to the limit,
     derivative on the measurement (no D filter by default), output clipped to
     int16. dt = 2 ms (ATTITUDE_RATE 500 Hz).
  4. Legacy mixer (power_distribution_quadrotor.c): r = roll/2, p = pitch/2,
     m1 = T - r + p + y, m2 = T - r - p - y, m3 = T + r - p + y, m4 = T + r + p - y;
     if any motor exceeds 65535 all are shifted down by the excess, then
     floored at 0 (powerDistributionCap). Battery compensation is not modelled.
  5. Motors: force per motor from its PWM (FORCE_POLY, the Crazyflie 2.0
     identification of Forster, ETH 2015, as commonly cited: about 0.16 N at
     full PWM, hover of the 27 g model at PWM ~36 000), then a first-order lag
     with time constant motor_tau (s). motor_tau is NOT known for the lab's
     drone: 0.02 s is between the 0.0125 s up / 0.025 s down of the RotorS /
     CrazyS Crazyflie model, and the tests vary it (0 to 0.1 s).
  6. Geometry: motors at (+-d, +-d) with d = 0.046/sqrt(2) m; M1 front right,
     M2 back right, M3 back left, M4 front left; M1 and M3 spin counter-clockwise
     seen from above (reaction torque -z), M2 and M4 clockwise. These are the
     positions and spins for which the firmware's signs in 2-4 give NEGATIVE
     feedback on every axis (rate_control_check.py verifies the closed loop);
     yaw moment = THRUST2TORQUE (0.005964552 m, platform_defaults.h) times force.
  The total force and the three moments are applied through the model's
  actuators with unit gear (the original moment actuators are scaled by 1e-5,
  about 1000 times weaker than the real drone's motors could produce).

The per-flight motor-strength randomisation of the task (actuator gains)
scales every motor force, so thrust and moments together, as before.
torque_scale multiplies only the three moments: it stands for everything
that changes how strongly the rate loop acts (inertia, arm length, the slope
of the real PWM-to-force curve, battery voltage); the simulated drone's
inertia (cf2.xml, 2.4e-5 kg m^2 about x) is ~45% higher than Forster's 1.66e-5.
"""
import jax
import jax.numpy as jnp
import numpy as np

DT = 0.002                                   # firmware rate loop and physics step (s)
RATE_KP = jnp.array([250.0, 250.0, 120.0])   # roll, pitch, yaw rate PIDs (platform_defaults_cf2.h)
RATE_KI = jnp.array([500.0, 500.0, 16.7])
RATE_KD = jnp.array([2.5, 2.5, 0.0])
RATE_ILIM = jnp.array([33.3, 33.3, 166.7])
YAW_KP, YAW_KI, YAW_KD, YAW_ILIM = 6.0, 1.0, 0.35, 360.0
INT16_MAX = 32767.0
PWM_MAX = 65535.0
CFLIB_PWM_LOW, CFLIB_PWM_HIGH = 10001.0, 60000.0   # cflib send_setpoint_manual thrust range
FORCE_POLY = (2.130295e-11, 1.032633e-6, 5.484560e-4)   # N per motor = a pwm^2 + b pwm + c
ARM = 0.046 / np.sqrt(2.0)
THRUST2TORQUE = 0.005964552
# Motor layout (x forward, y left), M1..M4, and the sign of each motor's yaw reaction.
MOTOR_XY = jnp.array([[ARM, -ARM], [-ARM, -ARM], [-ARM, ARM], [ARM, ARM]])
MOTOR_YAW = jnp.array([-1.0, 1.0, -1.0, 1.0])
DEFAULT_RATE_MAX = (2.0, 2.0, 2.0)           # rad/s at command +-1


def pwm_to_force(pwm):
    a, b, c = FORCE_POLY
    return a * pwm ** 2 + b * pwm + c


def force_to_pwm(force):
    """Inverse of pwm_to_force (per motor, N -> PWM); below the curve's offset gives 0."""
    a, b, c = FORCE_POLY
    disc = jnp.maximum(b * b - 4.0 * a * (c - force), b * b)
    return (-b + jnp.sqrt(disc)) / (2.0 * a)


def cflib_manual_args(command, rate_max=DEFAULT_RATE_MAX, xp=np):
    """Agent command in drone units -> the four numbers for cflib send_setpoint_manual(..., rate=True).

    Returns (roll deg/s, pitch deg/s, yawrate deg/s, thrust_percentage 0..100);
    the body rate about x, y and z map to roll, pitch and yawrate with the SAME
    sign (cflib negates pitch on the wire and the firmware's pitch axis is
    inverted, so the two cancel; see to_firmware_setpoint). xp: np (laptop) or
    jnp (simulator). Last axis of command = 4.
    """
    rates = command[..., 1:4] * xp.asarray(rate_max) * (180.0 / np.pi)
    a, b, c = FORCE_POLY
    force = command[..., 0] / 4.0
    pwm = (-b + xp.sqrt(xp.maximum(b * b - 4.0 * a * (c - force), b * b))) / (2.0 * a)
    pct = xp.clip((pwm - CFLIB_PWM_LOW) / (CFLIB_PWM_HIGH - CFLIB_PWM_LOW) * 100.0, 0.0, 100.0)
    return rates[..., 0], rates[..., 1], rates[..., 2], pct


def to_firmware_setpoint(roll, pitch, yawrate, thrust_percentage):
    """What the firmware's controller receives from send_setpoint_manual(rate=True).

    cflib sends (roll, -pitch, yawrate) and thrust 10001 + pct% of 49999;
    crtp_commander_generic.c manualDecoder stores them unchanged as the roll
    and pitch rate setpoints and the yaw rate. The firmware's pitch axis is the
    legacy inverted one (measured pitch rate = -gyro.y), so this is the body
    rate command of the agent in the firmware's frame.
    Returns (desired [roll, pitch, yaw] deg/s in the firmware frame, base thrust PWM).
    """
    thrust = CFLIB_PWM_LOW + 0.01 * thrust_percentage * (CFLIB_PWM_HIGH - CFLIB_PWM_LOW)
    # cflib: struct.pack('<BfffHB', TYPE_MANUAL, roll, -pitch, yawrate, int(thrust), rate)
    wire_roll, wire_pitch, wire_yaw = roll, -pitch, yawrate
    # firmware manualDecoder: attitudeRate.roll/pitch = wire values, attitudeRate.yaw = wire yawrate
    # controller_pid.c compares them with (gyro.x, -gyro.y, gyro.z)
    return jnp.stack([wire_roll, wire_pitch, wire_yaw]), jnp.floor(thrust)


def initial_state(yaw_deg, motor_force):
    """Controller and motor state at the start of a flight (PIDs reset, motors at motor_force N each)."""
    return {
        "integ": jnp.zeros(3),                      # rate PID integrals (deg)
        "prev_meas": jnp.zeros(3),                  # last measured rates, firmware frame (deg/s)
        "yaw_sp": jnp.asarray(yaw_deg, jnp.float32),  # yaw setpoint (deg)
        "yaw_integ": jnp.zeros(()),
        "yaw_prev": jnp.asarray(yaw_deg, jnp.float32),
        "force": jnp.full(4, motor_force, jnp.float32),  # motor forces (N)
    }


def yaw_deg_of(qpos):
    w, x, y, z = qpos[3], qpos[4], qpos[5], qpos[6]
    return jnp.degrees(jnp.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def controller_step(ctl, qpos, qvel, desired, thrust_pwm, motor_tau, torque_scale):
    """One 2 ms firmware rate-loop tick and motor update.

    desired: firmware-frame [roll rate, pitch rate, yaw rate] deg/s (to_firmware_setpoint).
    Returns (force_and_moments: [total N, Mx, My, Mz] in the body frame, new ctl, info).
    """
    gyro = jnp.degrees(qvel[3:6])                       # body rates (MuJoCo free joint: local frame)
    meas = jnp.stack([gyro[0], -gyro[1], gyro[2]])      # controller_pid.c signs

    # Yaw: integrate the commanded rate into a yaw setpoint, then the yaw angle PID.
    yaw = yaw_deg_of(qpos)
    yaw_sp = wrap180(ctl["yaw_sp"] + desired[2] * DT)
    yaw_err = wrap180(yaw_sp - yaw)
    yaw_integ = jnp.clip(ctl["yaw_integ"] + yaw_err * DT, -YAW_ILIM, YAW_ILIM)
    yaw_rate_sp = YAW_KP * yaw_err + YAW_KI * yaw_integ + YAW_KD * (-wrap180(yaw - ctl["yaw_prev"]) / DT)

    rate_sp = jnp.stack([desired[0], desired[1], yaw_rate_sp])
    err = rate_sp - meas
    integ = jnp.clip(ctl["integ"] + err * DT, -RATE_ILIM, RATE_ILIM)
    out = RATE_KP * err + RATE_KI * integ + RATE_KD * (-(meas - ctl["prev_meas"]) / DT)
    out = jnp.clip(out, -INT16_MAX, INT16_MAX)
    roll, pitch, yaw_out = out[0], out[1], -out[2]       # control->yaw = -control->yaw

    r, p = roll / 2.0, pitch / 2.0
    pwm = jnp.stack([thrust_pwm - r + p + yaw_out,
                     thrust_pwm - r - p - yaw_out,
                     thrust_pwm + r - p + yaw_out,
                     thrust_pwm + r + p - yaw_out])
    pwm = pwm - jnp.maximum(jnp.max(pwm) - PWM_MAX, 0.0)   # powerDistributionCap: shift down
    pwm = jnp.maximum(pwm, 0.0)

    target = pwm_to_force(pwm)
    alpha = jnp.where(motor_tau > 0, 1.0 - jnp.exp(-DT / jnp.maximum(motor_tau, 1e-6)), 1.0)
    force = ctl["force"] + alpha * (target - ctl["force"])

    total = jnp.sum(force)
    mx = jnp.sum(MOTOR_XY[:, 1] * force)                 # y_i F_i
    my = -jnp.sum(MOTOR_XY[:, 0] * force)                # -x_i F_i
    mz = THRUST2TORQUE * jnp.sum(MOTOR_YAW * force)
    moments = jnp.stack([mx, my, mz]) * torque_scale
    new = {"integ": integ, "prev_meas": meas, "yaw_sp": yaw_sp, "yaw_integ": yaw_integ,
           "yaw_prev": yaw, "force": force}
    return jnp.concatenate([total[None], moments]), new, {"pwm": pwm, "rate_sp": rate_sp, "meas": meas}


def rate_model(mjx_model):
    """The drone model with unit-gear actuators: ctrl = [total force N, Mx, My, Mz N m] in the body frame."""
    gear = jnp.zeros_like(mjx_model.actuator_gear)
    gear = gear.at[0, 2].set(1.0).at[1, 3].set(1.0).at[2, 4].set(1.0).at[3, 5].set(1.0)
    ctrlrange = jnp.array([[0.0, 1.0], [-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0]], mjx_model.actuator_ctrlrange.dtype)
    return mjx_model.replace(actuator_gear=gear, actuator_ctrlrange=ctrlrange)


def make_rate_stepper(command, ctl, rate_max, motor_tau, torque_scale, record=None):
    """A replacement for mujoco_playground's mjx_env.step that runs the firmware every physics step.

    command: drone units [thrust N, 3 rates in -1..1]. The returned stepper has
    mjx_env.step's signature; after it runs, record['ctl'] holds the new
    controller state (and record['trace'] the per-step pwm etc.).
    """
    from mujoco import mjx

    # Exactly what the laptop would send, decoded as the firmware does.
    desired, thrust_pwm = to_firmware_setpoint(*cflib_manual_args(command, rate_max, xp=jnp))
    record = {} if record is None else record

    def stepper(model, data, action, n_substeps=1):
        def single(carry, _):
            data, ctl = carry
            ctrl, ctl, info = controller_step(ctl, data.qpos, data.qvel, desired, thrust_pwm, motor_tau, torque_scale)
            data = mjx.step(model, data.replace(ctrl=ctrl))
            return (data, ctl), info
        (data, new_ctl), trace = jax.lax.scan(single, (data, ctl), (), n_substeps)
        record["ctl"], record["trace"] = new_ctl, trace
        return data

    return stepper, record
