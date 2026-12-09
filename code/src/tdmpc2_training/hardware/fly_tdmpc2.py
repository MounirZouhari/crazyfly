"""Fly a trained TD-MPC2 hover model on a real Crazyflie, with OptiTrack for position.

The model runs on this laptop. Every 20 ms it reads the drone's pose from OptiTrack
(Motive -> NatNet over the TP-Link Wi-Fi) and its gyro over the Crazyradio, builds the
same 31-number observation as in training (deploy_controller.py), and sends a thrust +
body-rate command with cflib send_setpoint_manual(..., rate=True), the command the
model was trained with (rate_control.py).

The model always believes it hovers at (0, 0, 1). The hover point on the real drone is
(lock x, lock y, --hold-height): the drone's own x, y when the script starts, and a
height above the floor. Positions are shifted so that point becomes (0, 0, 1).

Steps, in order (see FLIGHT_DAY.md next to this file):

  1. Simulation test, no hardware at all:
       python fly_tdmpc2.py --sim-test
  2. Bench test: OptiTrack + radio on, props on, motors never started. Move the drone
     by hand and watch the commands:
       python fly_tdmpc2.py --mocap-rb-id <ID> --mocap-sdk-dir ~/NatNetSDK/Samples/PythonClient --dry-run
  3. First flight (medium model, small planner, 8 s):
       python fly_tdmpc2.py --mocap-rb-id <ID> --mocap-sdk-dir ~/NatNetSDK/Samples/PythonClient

Safety (motors stop at once): Ctrl+C, tilt over --max-tilt, more than --bound from the
hover point sideways, higher than --max-height, OptiTrack pose frozen or missing, radio
gyro missing, battery too low before take-off, or too many late decisions in a row.
At the end of --duration the hover point glides down to the table, then motors stop.
"""
import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "gpu_training"))

import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation as R  # noqa: E402

from motive_frame import motive_to_policy_position, motive_to_policy_quaternion  # noqa: E402

MODELS = {   # the two models picked in the laptop test pack (reports/LAPTOP_PACK.md)
    "medium": REPO / "outputs/flight_pack/models/medium_w256_seed04",
    "small": REPO / "outputs/flight_pack/models/small_w128_seed03",
    # Wave 9 (Dec 8, 2026; reports/wave9): the medium recipe retrained with the real drone's delay
    "delay4": REPO / "outputs/flight_pack/models/delay4_w256_seed03",    # delays 0-4 steps
    "delay8": REPO / "outputs/flight_pack/models/delay8_w256_seed09",    # delays 0-8 steps
    "follow4": REPO / "outputs/flight_pack/models/follow4_w256_seed04",  # delays 0-4 + moving targets
    "mix10": REPO / "outputs/flight_pack/models/mix10_w256_seed08",       # wave 10: follow4 + fast circle/line practice
    "mixacc10": REPO / "outputs/flight_pack/models/mixacc10_w256_seed03", # wave 10: mix10 + target acceleration input
}
MODES = {    # name -> (use planner, planner size)
    "small_planner": (True, "64x2"),
    "full_planner": (True, None),
    "no_planner": (False, None),
}
SIM_HOVER_PCT = 52.69   # cflib thrust % at which the simulated drone hovers (rate_control.FORCE_POLY)
MODEL_TARGET = np.array([0.0, 0.0, 1.0])   # constants.TARGET_POS: where every model was trained to hover
DT = 0.02               # 50 Hz, as in training


# ----------------------------------------------------------------------------------------------------------
# Inputs: OptiTrack pose and radio gyro
# ----------------------------------------------------------------------------------------------------------
def side_off(pos, goal, seg_from=None):
    """Sideways distance (m) from the target point, or in jump mode from the straight segment it jumped along."""
    p, b = np.asarray(pos[:2], float), np.asarray(goal[:2], float)
    if seg_from is None:
        return float(np.linalg.norm(p - b))
    a_ = np.asarray(seg_from[:2], float)
    ab = b - a_
    u = 0.0 if ab @ ab < 1e-12 else float(np.clip((p - a_) @ ab / (ab @ ab), 0.0, 1.0))
    return float(np.linalg.norm(p - (a_ + u * ab)))


class Mocap:
    """Latest OptiTrack pose in the Z-up frame (metres, floor = 0), with a velocity estimate."""

    def __init__(self, stream, rb_id):
        self.stream, self.rb_id = stream, rb_id
        self.history = []          # (laptop time, position) of the last new packets
        self.last_raw = None
        self.last_change = None    # laptop time the pose last changed
        self.level = None          # rotation removing the tilt measured on the table (--level-at-start)
        self.body_fix = None       # --nose-flip: the rigid body's +X is the drone's back
        self.q_history = []        # (packet time, attitude) for the OptiTrack angular velocity

    def read(self):
        """(position, quaternion x y z w, velocity, seconds since the pose last changed) or None."""
        packed = self.stream.get_raw_pose(self.rb_id)
        if packed is None:
            return None
        xyz, quat, _valid, stamp = packed
        raw = np.concatenate([xyz, quat])
        now = time.time()
        if self.last_raw is None or not np.array_equal(raw, self.last_raw):
            # Motive 4 keeps streaming the last pose of a lost body, so "changed" = "tracked".
            self.last_raw, self.last_change = raw, now
            self.history.append((stamp, motive_to_policy_position(xyz).astype(np.float64)))
            self.history = self.history[-12:]
            fresh = True
        else:
            fresh = False      # repeat of a lost body's last pose: no new rotation information
        pos = self.history[-1][1]
        q = motive_to_policy_quaternion(quat).astype(np.float64)
        if self.body_fix is not None:
            q = (R.from_quat(q) * self.body_fix).as_quat()
        if self.level is not None:
            q = (R.from_quat(q) * self.level).as_quat()
        if fresh:
            self.q_history = (self.q_history + [(stamp, q)])[-12:]
        return pos, q, self.velocity(), now - self.last_change

    def angular_velocity_deg(self):
        """Body rotation rate seen by OptiTrack (deg/s, same axes as the gyro), over ~40 ms."""
        if len(self.q_history) < 2:
            return np.zeros(3)
        t1, q1 = self.q_history[-1]
        for t0, q0 in reversed(self.q_history[:-1]):
            if t1 - t0 >= 0.04:
                break
        return np.degrees((R.from_quat(q0).inv() * R.from_quat(q1)).as_rotvec() / max(t1 - t0, 1e-3))

    def touch(self):
        """Start the freeze clock now (call just before take-off)."""
        self.last_change = time.time()

    def velocity(self):
        """Change of position over the last ~40 ms of packets (one-step differences are too noisy)."""
        if len(self.history) < 2:
            return np.zeros(3)
        t1, p1 = self.history[-1]
        for t0, p0 in reversed(self.history[:-1]):
            if t1 - t0 >= 0.04:
                break
        return (p1 - p0) / max(t1 - t0, 1e-3)


class Radio:
    """Crazyflie link: gyro + battery logs in, rate commands out."""

    def __init__(self, uri):
        import cflib.crtp
        from cflib.crazyflie import Crazyflie
        from cflib.crazyflie.log import LogConfig
        from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
        cflib.crtp.init_drivers()
        print(f"Connecting to {uri} ...")
        self.scf = SyncCrazyflie(uri, cf=Crazyflie(rw_cache=str(HERE / "cache")))
        self.scf.open_link()
        self.cf = self.scf.cf
        self.gyro_deg = np.zeros(3)
        self.gyro_time = None
        self.vbat = float("nan")
        gyro = LogConfig(name="gyro", period_in_ms=10)
        for axis in "xyz":
            gyro.add_variable(f"gyro.{axis}", "float")
        battery = LogConfig(name="battery", period_in_ms=200)
        battery.add_variable("pm.vbat", "float")
        for conf in (gyro, battery):
            self.cf.log.add_config(conf)
            conf.data_received_cb.add_callback(self._on_log)
            conf.start()
        self.logs = (gyro, battery)
        print("Radio connected")

    def _on_log(self, _timestamp, data, _conf):
        if "gyro.x" in data:
            self.gyro_deg = np.array([data["gyro.x"], data["gyro.y"], data["gyro.z"]], dtype=np.float64)
            self.gyro_time = time.time()
        if "pm.vbat" in data:
            self.vbat = float(data["pm.vbat"])

    def gyro(self):
        """(body rates in deg/s, seconds since the last gyro packet)."""
        age = np.inf if self.gyro_time is None else time.time() - self.gyro_time
        return self.gyro_deg.copy(), age

    def unlock(self):
        """The firmware ignores thrust until it has seen a zero setpoint (thrust lock)."""
        if hasattr(self.cf.platform, "send_arming_request"):
            try:
                self.cf.platform.send_arming_request(True)
            except Exception as error:   # older firmware: no arming, nothing to do
                print(f"(arming request not supported: {error})")
        for _ in range(5):
            self.cf.commander.send_setpoint(0, 0, 0, 0)
            time.sleep(0.02)

    def send(self, roll, pitch, yawrate, pct):
        self.cf.commander.send_setpoint_manual(roll, pitch, yawrate, pct, rate=True)

    def stop(self):
        for _ in range(3):
            self.cf.commander.send_stop_setpoint()
            time.sleep(0.01)

    def close(self):
        try:
            self.stop()
            for conf in self.logs:
                conf.stop()
        finally:
            self.scf.close_link()


# ----------------------------------------------------------------------------------------------------------
# Simulation stand-ins (--sim-test): same loop, the simulator plays the drone, Motive and the radio
# ----------------------------------------------------------------------------------------------------------
class SimWorld:
    """The rate-command simulator behind a fake Motive stream and a fake radio.

    The simulated drone sits at Motive position LOCK (Y-up), 3 cm above a 0.72 m table, with a
    real-drone hover thrust of `hover_pct` %: the thrust % the script sends is mapped back to the
    simulator with the same gain, so the whole chain (axes, offsets, units, gain) is exercised.
    """
    LOCK = np.array([0.40, 0.75, -0.30])   # Motive x, y (up), z

    def __init__(self, controller, hover_pct, hold_height, lag=0, motor_tau=None,
                 follow_id=None, follow_motion="circle", follow_speed=0.5, follow_offset=(0.0, 0.0, 0.5)):
        import jax
        import jax.numpy as jnp
        from hover_task import HoverTask, nominal_dynamics
        import rate_control
        self.jnp, self.rc = jnp, rate_control
        opt = controller.options.nominal()
        self.rate_max = np.asarray(opt.rate_max, dtype=np.float64)
        task = HoverTask(opt)
        dyn = {k: v[0] for k, v in nominal_dynamics(1, lag=lag, motor_tau=opt.motor_tau if motor_tau is None else motor_tau).items()}
        self.gain = hover_pct / SIM_HOVER_PCT
        floor_to_sim = 1.0 - hold_height               # simulator z = floor z + this
        start = motive_to_policy_position(self.LOCK).astype(np.float64)
        self.offset = np.array([start[0], start[1], -floor_to_sim])   # floor frame = sim frame + offset
        sim_start = jnp.asarray([0.0, 0.0, start[2] - self.offset[2]], jnp.float32)
        self.sim = jax.jit(lambda key: task.init(key, sim_start, jnp.asarray(MODEL_TARGET, jnp.float32), dyn))(
            jax.random.PRNGKey(0))
        self.step_fn = jax.jit(task.step)
        print("Compiling the simulator (first step is slow on a CPU) ...")
        self.step_fn(self.sim, jnp.zeros(4, jnp.float32))
        self.stamp = 0.0           # simulator time: the velocity estimate must see 20 ms per step
        # Simulated followed object: starts below the hover point, so following starts with no jump.
        self.follow_id, self.follow_motion, self.follow_speed = follow_id, follow_motion, follow_speed
        self.object_home = np.array([start[0], start[1], hold_height]) - np.asarray(follow_offset)
        self.object_t0 = None
        self.vbat = 4.1
        self.sent = 0

    def object_floor(self, t):
        """Floor-frame position of the simulated followed object, t seconds after it starts moving."""
        v, home = self.follow_speed, self.object_home
        if self.follow_motion == "still" or t <= 0:
            return home.copy()
        if self.follow_motion == "line":       # back and forth along x, 0.6 m each way
            amp = 0.6
            return home + np.array([amp * np.sin(v / amp * t), 0.0, 0.0])
        if self.follow_motion == "circle":     # radius 0.5 m, starting at home
            r = 0.5
            return home + np.array([r * np.sin(v / r * t), r * (1.0 - np.cos(v / r * t)), 0.0])
        # random: two sines per axis (like training), peak speed <= v
        rng = np.random.default_rng(7)
        omega = 2 * np.pi * rng.uniform(0.05, 0.5, (2, 3))
        amp = rng.uniform(0.2, 1.0, (2, 3)) * np.array([1.0, 1.0, 0.3])
        amp *= v / np.max(np.sum(amp * omega, axis=0))
        phase = rng.uniform(0, 2 * np.pi, (2, 3))
        return home + np.sum(amp * (np.sin(omega * t + phase) - np.sin(phase)), axis=0)

    # fake NatNet stream
    def get_raw_pose(self, rb_id):
        if self.follow_id is not None and rb_id == self.follow_id:
            if self.object_t0 is None:
                self.object_t0 = self.stamp
            floor = self.object_floor(self.stamp - self.object_t0 - 3.0)   # still for the first 3 s it is read
            return np.array([floor[0], floor[2], -floor[1]]), np.array([0.0, 0.0, 0.0, 1.0]), True, self.stamp
        qpos = np.asarray(self.sim.data.qpos, dtype=np.float64)
        floor = qpos[:3] + self.offset               # Z-up floor frame
        motive = np.array([floor[0], floor[2], -floor[1]])   # inverse of motive_to_policy_position
        w, x, y, z = qpos[3:7]
        rot_policy = R.from_quat([x, y, z, w]).as_matrix()
        to_policy = np.diag([1.0, -1.0, 1.0]) @ np.array([[1.0, 0, 0], [0, 0, 1.0], [0, 1.0, 0]])   # F @ P
        rot_motive = to_policy.T @ rot_policy @ to_policy      # inverse of motive_to_policy_quaternion
        return motive, R.from_matrix(rot_motive).as_quat(), True, self.stamp

    def wait_for_pose(self, rb_id, timeout_s=8.0):
        return self.get_raw_pose(rb_id)

    def shutdown(self):
        pass

    # fake radio
    def gyro(self):
        return np.degrees(np.asarray(self.sim.data.qvel[3:6], dtype=np.float64)), 0.0

    def unlock(self):
        pass

    def send(self, roll, pitch, yawrate, pct):
        """Undo cflib_manual_args (and the real-drone gain) and advance the simulator by one 20 ms step."""
        rates = np.radians([roll, pitch, yawrate]) / self.rate_max
        pwm = self.rc.CFLIB_PWM_LOW + (pct / self.gain) / 100.0 * (self.rc.CFLIB_PWM_HIGH - self.rc.CFLIB_PWM_LOW)
        thrust = 4.0 * float(self.rc.pwm_to_force(pwm))
        command = self.jnp.asarray([thrust, *rates], self.jnp.float32)
        self.sim = self.step_fn(self.sim, command)
        self.stamp += DT
        self.sent += 1

    def stop(self):
        pass

    def close(self):
        pass


# ----------------------------------------------------------------------------------------------------------
# Flight
# ----------------------------------------------------------------------------------------------------------
def on_battery():
    """True when this Linux laptop runs on battery (planner decisions get 3-5x slower)."""
    on_ac = [Path(f).read_text().strip() for f in Path("/sys/class/power_supply").glob("A*/online")]
    return bool(on_ac) and "1" not in on_ac


def tilt_deg(q_xyzw):
    return float(np.degrees(np.arccos(np.clip(R.from_quat(q_xyzw).as_matrix()[2, 2], -1.0, 1.0))))


def yaw_deg(q_xyzw):
    m = R.from_quat(q_xyzw).as_matrix()
    return float(np.degrees(np.arctan2(m[1, 0], m[0, 0])))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=sorted(MODELS), default="medium",
                   help="medium = width 256 (first choice), small = width 128 (faster, backup)")
    p.add_argument("--mode", choices=sorted(MODES), default="small_planner",
                   help="small_planner (64 plans x 2, recommended), no_planner (fastest), full_planner (too slow here)")
    p.add_argument("--command", choices=["averaged", "best"], default="averaged",
                   help="planner modes: act on the averaged plan (smooth) or the best candidate (as trained, jumpy)")
    p.add_argument("--run-dir", help="fly another trained run folder instead of --model")
    p.add_argument("--uri", default="radio://0/80/2M/E7E7E7E703", help="Crazyflie radio address")
    p.add_argument("--mocap-server", default="192.168.50.160", help="Motive PC on TP-Link")
    p.add_argument("--mocap-client", default="192.168.50.161", help="this laptop on TP-Link")
    p.add_argument("--mocap-rb-id", type=int, help="drone's Streaming ID in Motive")
    p.add_argument("--mocap-sdk-dir", default=str(Path.home() / "NatNetSDK/Samples/PythonClient"))
    p.add_argument("--nose-flip", action="store_true",
                   help="the rigid body was made with the drone's BACK along +X: turn its attitude by 180 deg")
    p.add_argument("--level-at-start", action="store_true", help="remove a small tilt measured on the table")
    p.add_argument("--hold-height", type=float, default=1.0, help="hover height above the floor (m)")
    p.add_argument("--climb-speed", type=float, default=0.3,
                   help="after lift-off the hover point rises from the lift-off height at this speed (m/s), "
                        "so the model starts on its target instead of far below it")
    p.add_argument("--sim-motor-tau", type=float, default=None,
                   help="--sim-test only: motor time constant in s (default: the model's training value)")
    p.add_argument("--sim-lag", type=int, default=0,
                   help="--sim-test only: delay the simulated drone's commands by this many 20 ms steps (0-8)")
    p.add_argument("--table-height", type=float, default=0.72, help="take-off table height above the floor (m)")
    p.add_argument("--duration", type=float, default=8.0, help="seconds of hover before landing")
    p.add_argument("--hover-pct", type=float, default=60.0,
                   help="cflib thrust %% at which THIS drone hovers (lab: ~64 on a fresh battery). "
                        "Too low = does not lift; too high = climbs. Change by 2 at a time.")
    p.add_argument("--max-pct", type=float, default=85.0, help="never send more thrust %% than this")
    p.add_argument("--max-tilt", type=float, default=50.0, help="stop motors above this tilt (deg)")
    p.add_argument("--bound", type=float, default=0.8,
                   help="stop motors this far sideways from the target point (m); 0 = off (lagging behind is allowed)")
    p.add_argument("--fence", type=float, default=2.0,
                   help="stop motors if the drone gets this far sideways from the take-off spot (m); 0 = off")
    p.add_argument("--max-height", type=float, default=1.8, help="stop motors above this height (m)")
    p.add_argument("--takeoff-height", type=float, default=0.08,
                   help="a simple level take-off lifts the drone this far off the table before the model takes over (m)")
    p.add_argument("--takeoff-time", type=float, default=2.5,
                   help="stop the motors if the drone has not lifted off after this many seconds")
    p.add_argument("--no-takeoff", action="store_true", help="let the model take off from the table itself")
    p.add_argument("--land-speed", type=float, default=0.25, help="hover point descent speed at the end (m/s)")
    p.add_argument("--min-vbat", type=float, default=3.75, help="warn (do not refuse) below this battery voltage")
    p.add_argument("--dry-run", action="store_true", help="run everything but never start the motors")
    p.add_argument("--sim-test", action="store_true", help="no hardware: the simulator plays drone and Motive")
    p.add_argument("--sim-true-hover-pct", type=float,
                   help="sim test: the simulated drone really hovers at this %% (tests a wrong --hover-pct guess)")
    p.add_argument("--allow-battery", action="store_true",
                   help="fly with the laptop unplugged (the planner gets 3-5x slower on battery)")
    p.add_argument("--yes", action="store_true", help="do not ask for confirmation before take-off")
    p.add_argument("--follow-rb-id", type=int,
                   help="follow this OptiTrack rigid body (e.g. 90) after the hover; needs a follow-trained model")
    p.add_argument("--follow-offset", type=float, nargs=3, default=[0.0, 0.0, 0.5], metavar=("DX", "DY", "DZ"),
                   help="where to fly relative to the followed object, floor frame (m); default 0.5 m above it")
    p.add_argument("--follow-speed", type=float, default=0.8,
                   help="the target point never moves faster than this (m/s); models trained up to 1.0")
    p.add_argument("--follow-radius", type=float, default=1.0,
                   help="the target point stays within this distance (x, y) of the take-off spot (m)")
    p.add_argument("--follow-after", type=float, default=2.0,
                   help="seconds of plain hover at the hover point before following starts")
    p.add_argument("--follow-lead", type=float, default=0.0,
                   help="show the model the target point this many seconds ahead along its velocity, to make "
                        "up for the radio and motor delay (e.g. 0.1); 0 = off")
    p.add_argument("--follow-min-z", type=float, default=0.6, help="lowest target height above the floor (m)")
    p.add_argument("--sim-follow", default="circle", choices=["still", "line", "circle", "random"],
                   help="--sim-test with --follow-rb-id: how the simulated object moves")
    p.add_argument("--sim-follow-speed", type=float, default=0.5, help="--sim-test: object speed (m/s)")
    p.add_argument("--waypoints", type=str, default=None,
                   help='fly a path after the climb: offsets from the hover point in metres, floor frame '
                        '(x y z, z up), e.g. "0.5,0,0  0.5,0.5,0.3  0,0,0". The target point glides to each at '
                        '--waypoint-speed, holds --waypoint-hold s, then goes on; after the last one it returns '
                        'over the take-off spot and lands. Within --follow-radius (x, y) and --follow-min-z.')
    p.add_argument("--waypoint-speed", type=float, default=0.3,
                   help="glide speed of the target point between waypoints (m/s); 0 = jump: the target point "
                        "moves to the next waypoint at once and the model chooses how fast to fly there")
    p.add_argument("--waypoint-hold", type=float, default=3.0, help="seconds to hold at each waypoint")
    p.add_argument("--ui", action="store_true", help="also print '@UI {json}' progress lines (for flight_ui.py)")
    return p.parse_args()


def main():
    a = parse_args()

    def ui(**fields):
        """One machine-readable line for the browser interface (flight_ui.py)."""
        if a.ui:
            def clean(v):   # JSON has no NaN: send null
                if isinstance(v, dict):
                    return {k: clean(x) for k, x in v.items()}
                if isinstance(v, (list, tuple)):
                    return [clean(x) for x in v]
                if isinstance(v, float) and not np.isfinite(v):
                    return None
                return v
            print("@UI " + json.dumps(clean(fields)), flush=True)

    run_dir = Path(a.run_dir) if a.run_dir else MODELS[a.model]
    use_planner, plan = MODES[a.mode]
    gain = a.hover_pct / SIM_HOVER_PCT

    print(f"Loading {run_dir.name} ({a.mode}) ...")
    from deploy_controller import DroneState, TDMPC2Controller
    controller = TDMPC2Controller(run_dir, use_planner=use_planner, plan=plan)
    controller.mean_weight = 1.0 if (use_planner and a.command == "averaged") else 0.0
    if controller.options.control != "rate":
        sys.exit("This run was trained with torque commands; only rate-command runs can fly.")
    compile_ms = controller.warm_up()
    for _ in range(30):   # time a few decisions after compiling
        controller.decide(DroneState(np.array([0.1, 0.0, 0.8]), np.zeros(3), np.array([1.0, 0, 0, 0]), np.zeros(3)))
    typical = float(np.median(controller.latencies_ms))
    if on_battery():
        print("WARNING: the laptop is ON BATTERY. The planner is 3-5x slower on battery: plug it in.")
        if use_planner and not (a.dry_run or a.sim_test or a.allow_battery):
            sys.exit("Laptop on battery: plug the charger in (or add --mode no_planner, or --allow-battery).")
    print(f"Model ready: compiled in {compile_ms / 1000:.1f} s, {typical:.1f} ms per decision (limit 20 ms)")
    if typical > 16:
        print("WARNING: decisions are slow. Plug the laptop in, close other programs, or use --mode no_planner.")

    # Inputs
    if a.sim_test:
        world = SimWorld(controller, a.sim_true_hover_pct or a.hover_pct, a.hold_height, lag=a.sim_lag,
                         motor_tau=a.sim_motor_tau, follow_id=a.follow_rb_id, follow_motion=a.sim_follow,
                         follow_speed=a.sim_follow_speed, follow_offset=a.follow_offset)
        stream, radio = world, world
        rb_id = 0
    else:
        if a.mocap_rb_id is None:
            sys.exit("Pass --mocap-rb-id (the drone's Streaming ID in Motive).")
        from mocap_stream import NatNetPoseStream
        stream = NatNetPoseStream(a.mocap_server, a.mocap_client, sdk_dir=a.mocap_sdk_dir)
        stream.start()
        rb_id = a.mocap_rb_id
        radio = Radio(a.uri)
    mocap = Mocap(stream, rb_id)
    follow = Mocap(stream, a.follow_rb_id) if a.follow_rb_id is not None else None
    if follow is not None and a.follow_rb_id == rb_id:
        sys.exit("--follow-rb-id is the drone itself.")
    if follow is not None and not getattr(controller.options, "target_speed_max", 0.0):
        print("WARNING: this model was trained on a still target only; following a moving object is "
              "outside its training. Use a w9_follow model for --follow-rb-id.")
    if a.nose_flip:
        mocap.body_fix = R.from_euler("z", 180, degrees=True)
    if a.follow_radius <= 0:   # 0 = no circle: the dot may go anywhere inside the fence (0.3 m margin)
        a.follow_radius = (a.fence - 0.3) if a.fence > 0.3 else float("inf")
        print(f"No 'stay within' circle: the target point stays within "
              f"{a.follow_radius:.1f} m of the take-off spot (fence {a.fence} m)" if a.fence > 0.3 else
              "No 'stay within' circle and no fence: the target point may go anywhere")
    waypoints = []
    if a.waypoints:
        if follow is not None:
            sys.exit("Use either --follow-rb-id or --waypoints, not both.")
        try:
            waypoints = [np.array([float(v) for v in w.split(",")]) for w in a.waypoints.replace(";", " ").split()]
            assert waypoints and all(w.shape == (3,) for w in waypoints)
        except (ValueError, AssertionError):
            sys.exit(f'--waypoints "{a.waypoints}": write x,y,z offsets separated by spaces, e.g. "0.5,0,0 0,0,0".')
        for w in waypoints:
            if np.hypot(w[0], w[1]) > a.follow_radius:
                sys.exit(f"Waypoint {w.tolist()} is more than --follow-radius {a.follow_radius} m sideways.")
            if not (a.follow_min_z <= a.hold_height + w[2] <= a.max_height - 0.3):
                sys.exit(f"Waypoint {w.tolist()} puts the drone at {a.hold_height + w[2]:.2f} m: keep it between "
                         f"{a.follow_min_z} and {a.max_height - 0.3:.1f} m above the floor.")
        print(f"Path: {len(waypoints)} waypoints at {a.waypoint_speed} m/s, {a.waypoint_hold} s at each: "
              + "  ".join(",".join(f"{v:+.2f}" for v in w) for w in waypoints))

    flight_dir = REPO / "outputs/flights"
    flight_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    while any(flight_dir.glob(f"{stamp}_*")):          # another run started this same second
        time.sleep(1.0)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = "sim" if a.sim_test else ("dry" if a.dry_run else "flight")
    log_path = flight_dir / f"{stamp}_{tag}_{run_dir.name}_{a.mode}_{a.command}.csv"
    (flight_dir / f"{stamp}_{tag}_settings.json").write_text(json.dumps(
        {**vars(a), "run_dir": str(run_dir), "gain": gain, "compile_ms": compile_ms, "decision_ms": typical}, indent=2))

    motors_on = False
    log_file = None
    stop_reason = None
    try:
        # Pre-flight checks -----------------------------------------------------------------------------
        stream.wait_for_pose(rb_id)
        time.sleep(0.3)
        pose = mocap.read()
        if pose is None:
            sys.exit("No OptiTrack pose.")
        pos, q, _, _ = pose
        tilt, yaw = tilt_deg(q), yaw_deg(q)
        print(f"Drone at x={pos[0]:.3f} y={pos[1]:.3f} z={pos[2]:.3f} m (floor = 0), yaw {yaw:.0f} deg, tilt {tilt:.1f} deg")
        ui(pose={"x": float(pos[0]), "y": float(pos[1]), "z": float(pos[2]), "yaw": yaw, "tilt": tilt})
        if tilt > 20:
            sys.exit(f"Tilt {tilt:.0f} deg: the drone must sit flat and still on the table (over 150 deg = "
                     "upside down, or the rigid body was made upside down: rebuild it in Motive).")
        if abs(yaw) > 15:
            sys.exit(f"Yaw {yaw:.0f} deg: turn the drone so its nose points along Motive's red +X arrow "
                     "(yaw must be within 15 deg of 0).")
        if a.level_at_start:
            mocap.level = R.from_quat(q).inv() * R.from_euler("z", yaw, degrees=True)
            print(f"Levelled: removed {tilt:.1f} deg of table tilt")
        if not a.sim_test and abs(pos[2] - a.table_height) > 0.15:
            print(f"NOTE: drone height {pos[2]:.2f} m is not near --table-height {a.table_height} m.")
        time.sleep(0.5)
        gyro_deg, age = radio.gyro()
        if age > 0.5:
            sys.exit("No gyro data from the radio.")
        vbat = getattr(radio, "vbat", float("nan"))
        print(f"Gyro {np.round(gyro_deg, 1)} deg/s, battery {vbat:.2f} V")
        ui(checks={"vbat": float(vbat), "gyro": [float(g) for g in gyro_deg]})
        if not a.sim_test and vbat < a.min_vbat:
            print(f"WARNING: battery {vbat:.2f} V is below {a.min_vbat} V. Flying anyway; the drone may lift "
                  "weakly, so raise --hover-pct if it does not leave the table.")

        if follow is not None:
            try:
                stream.wait_for_pose(a.follow_rb_id, timeout_s=3.0)
            except TimeoutError:
                sys.exit(f"Followed object {a.follow_rb_id} is not streamed: tick it in Motive's Assets and "
                         "check its Streaming ID.")
            obj = follow.read()
            print(f"Following object {a.follow_rb_id} at x={obj[0][0]:.2f} y={obj[0][1]:.2f} z={obj[0][2]:.2f} m, "
                  f"offset {a.follow_offset} m, at most {a.follow_speed} m/s, within {a.follow_radius} m "
                  f"of the take-off spot")
            ui(follow={"id": a.follow_rb_id, "x": float(obj[0][0]), "y": float(obj[0][1]), "z": float(obj[0][2])})
        rest_z = float(pos[2])                                 # marker height on the table: landing goes back here
        hover = np.array([pos[0], pos[1], a.hold_height])     # hover point, floor frame
        shift = MODEL_TARGET - hover                           # floor frame -> model frame
        print(f"Hover point x={hover[0]:.3f} y={hover[1]:.3f} z={hover[2]:.2f}; "
              f"thrust gain {gain:.3f} (hover {a.hover_pct:.0f}%), max {a.max_pct:.0f}%")
        print(f"Will hover {a.duration:.0f} s, then glide down to the table at {a.land_speed} m/s.")
        if not (a.dry_run or a.sim_test or a.yes):
            ui(ask="fly")
            if input('Area clear, spotter ready? Type "fly" to start: ').strip().lower() != "fly":
                sys.exit("Not flying.")

        controller.reset(start_position=pos + shift)
        if not a.dry_run:
            radio.unlock()
            motors_on = True
        print("DRY RUN: nothing is sent to the motors." if a.dry_run else "Motors on. Ctrl+C stops them at once.")
        ui(started={"hover_x": float(hover[0]), "hover_y": float(hover[1]), "hold": a.hold_height,
                    "rest_z": rest_z, "bound": a.bound, "duration": a.duration})
        last_ui = -1.0

        # Control loop ----------------------------------------------------------------------------------
        fields = ["t", "phase", "x", "y", "z", "vx", "vy", "vz", "qx", "qy", "qz", "qw", "gx", "gy", "gz",
                  "target_z", "err_m", "tilt_deg", "thrust_N", "rate_x", "rate_y", "rate_z",
                  "roll_dps", "pitch_dps", "yaw_dps", "pct", "decide_ms", "loop_ms", "vbat",
                  "target_x", "target_y", "target_vx", "target_vy", "target_vz"]
        log_file = open(log_path, "w", newline="")
        log = csv.writer(log_file)
        log.writerow(fields)
        mocap.touch()
        vbat_rest = float(getattr(radio, "vbat", float("nan")))
        start = time.perf_counter()
        next_tick = start
        late_in_row, land_start, stop_reason, step_count = 0, None, None, 0
        # The models never practised leaving a table: on the ground their tilt commands wind up the
        # firmware's rate controller, and the drone flips as it lifts. So a simple level take-off
        # (thrust ramp, tilt held at zero) lifts it --takeoff-height first, then the model flies.
        phase = "hover" if (a.dry_run or a.no_takeoff) else "takeoff"
        hover_start = 0.0
        climb_from = a.hold_height
        # Follow mode: the target point chases (followed object + offset), clamped to the safe box and
        # moved at most --follow-speed; its velocity goes to the model as in training (relative velocity).
        goal = np.array([hover[0], hover[1], a.hold_height])   # the point the model flies to (floor frame)
        goal_vel = np.zeros(3)
        goal_acc = np.zeros(3)                                 # for models trained with target_acc_obs
        follow_start, return_start, lost_warned = None, None, False
        wp_index, wp_reached = 0, None      # waypoint mode: current waypoint, time the point reached it
        jump = bool(waypoints) and a.waypoint_speed <= 0
        seg_from = None                     # jump mode: where the target point jumped from (safety corridor)
        rest_attitude = R.from_quat(q)   # take-off holds this attitude (the table may tilt ~2 deg)
        agree = np.zeros((3, 3))   # per axis: sum gyro*mocap, sum gyro^2, sum mocap^2 (steps with rotation)
        agree_n = np.zeros(3, dtype=int)
        last_agree_print = -1.0
        last_print = last_warning = -1.0
        while True:
            now = time.perf_counter()
            t = radio.stamp if a.sim_test else now - start   # sim test: simulated time (compiles pause the wall clock)
            pose = mocap.read()
            gyro_deg, gyro_age = radio.gyro()
            pos, q, vel, frozen = pose
            tilt = tilt_deg(q)
            w_mocap = mocap.angular_velocity_deg()
            # Only in the air: rocking on the table legs makes the two disagree falsely.
            for k in range(3):
                # and only on a freshly tracked pose: across a tracking gap OptiTrack's rotation is garbage.
                if (pos[2] > rest_z + 0.03 and frozen < 0.03
                        and abs(gyro_deg[k]) > 20 and abs(w_mocap[k]) > 20):
                    agree[k] += (gyro_deg[k] * w_mocap[k], gyro_deg[k] ** 2, w_mocap[k] ** 2)
                    agree_n[k] += 1
            corr = agree[:, 0] / np.sqrt(agree[:, 1] * agree[:, 2] + 1e-9)

            # Take-off, then the hover point: fixed, then gliding down to the table after --duration.
            if phase == "takeoff" and pos[2] > rest_z + a.takeoff_height:
                phase, hover_start = "hover", t
                climb_from = float(pos[2])
                controller.reset(start_position=pos + MODEL_TARGET - np.array([hover[0], hover[1], climb_from]))
                print(f"t={t:5.2f}s lifted off: the model takes over")
            if (follow is not None and phase == "hover" and t - hover_start >= a.follow_after
                    and climb_from + a.climb_speed * (t - hover_start) >= a.hold_height):
                phase, follow_start = "follow", t
                print(f"t={t:5.2f}s following object {a.follow_rb_id}")
            if (waypoints and phase == "hover" and t - hover_start >= a.follow_after
                    and climb_from + a.climb_speed * (t - hover_start) >= a.hold_height):
                phase, follow_start = "path", t
                print(f"t={t:5.2f}s path: waypoint 1 of {len(waypoints)}")
            if phase in ("hover", "follow") and t - hover_start >= a.duration:
                if phase == "follow":
                    phase, return_start = "return", t
                    print(f"t={t:5.2f}s time is up: back over the take-off spot, then landing")
                else:
                    phase, land_start = "land", t
            if phase == "return" and np.linalg.norm((pos if jump else goal) - np.array([hover[0], hover[1], a.hold_height])) < (0.05 if jump else 0.01):
                phase, land_start = "land", t
            target_z = a.hold_height
            if phase == "hover":
                target_z = min(a.hold_height, climb_from + a.climb_speed * (t - hover_start))
            if phase == "land":
                target_z = max(rest_z, a.hold_height - a.land_speed * (t - land_start))
            if phase in ("follow", "return", "path"):
                if phase == "path":
                    want = np.array([hover[0], hover[1], a.hold_height]) + waypoints[wp_index]
                    if (np.linalg.norm(pos - want) < 0.05) if jump else (np.linalg.norm(goal - want) < 0.005):
                        wp_reached = t if wp_reached is None else wp_reached
                        if t - wp_reached >= a.waypoint_hold:
                            wp_index, wp_reached = wp_index + 1, None
                            if wp_index == len(waypoints):
                                phase, return_start = "return", t
                                want = np.array([hover[0], hover[1], a.hold_height])
                                print(f"t={t:5.2f}s path done: back over the take-off spot, then landing")
                            else:
                                want = np.array([hover[0], hover[1], a.hold_height]) + waypoints[wp_index]
                                print(f"t={t:5.2f}s path: waypoint {wp_index + 1} of {len(waypoints)}")
                elif phase == "follow":
                    obj_pos, _, _, obj_frozen = follow.read()
                    if obj_frozen > 0.5 and not a.sim_test:   # lost (or perfectly still): hold the point
                        want = goal.copy()
                        if not lost_warned:
                            print(f"t={t:5.2f}s object {a.follow_rb_id} not tracked: holding the last point")
                            lost_warned = True
                    else:
                        want, lost_warned = obj_pos + np.asarray(a.follow_offset), False
                    away = want[:2] - hover[:2]       # safe box around the take-off spot
                    if np.linalg.norm(away) > a.follow_radius:
                        want[:2] = hover[:2] + away * a.follow_radius / np.linalg.norm(away)
                    want[2] = np.clip(want[2], a.follow_min_z, a.max_height - 0.3)
                else:
                    want = np.array([hover[0], hover[1], a.hold_height])
                if jump and np.linalg.norm(want - goal) > 1e-9:
                    seg_from = goal.copy()       # the target point jumps; the model picks its own speed
                    goal = want.copy()
                step_vec = want - goal
                max_step = (a.waypoint_speed if waypoints else a.follow_speed) * DT
                if np.linalg.norm(step_vec) > max_step:
                    step_vec *= max_step / np.linalg.norm(step_vec)
                goal = goal + step_vec
                new_vel = 0.7 * goal_vel + 0.3 * step_vec / DT   # smooth, like the training paths
                goal_acc = 0.7 * goal_acc + 0.3 * (new_vel - goal_vel) / DT
                goal_vel = new_vel
                target_z = goal[2]
            else:
                goal = np.array([hover[0], hover[1], target_z])
                goal_vel = np.zeros(3)
                goal_acc = np.zeros(3)
            shift = MODEL_TARGET - goal
            if a.follow_lead:                 # aim where the point will be once the command lands
                shift = shift - a.follow_lead * goal_vel
            err = float(np.linalg.norm(pos - goal))

            # Safety: any of these stops the motors at once.
            airborne = pos[2] > rest_z + 0.04
            if frozen > 0.25 and t > 0.5:   # a drone resting on the table may stream an identical pose
                stop_reason = f"OptiTrack pose frozen for {frozen:.2f} s (drone not tracked)"
            elif gyro_age > 0.25:
                stop_reason = f"no gyro from the radio for {gyro_age:.2f} s"
            elif any(agree_n[k] >= 6 and corr[k] < -0.5 for k in range(3)):
                bad = ", ".join("xyz"[k] for k in range(3) if agree_n[k] >= 6 and corr[k] < -0.5)
                stop_reason = (f"OptiTrack and the drone's gyro turn opposite ways about {bad}: the rigid body "
                               f"is turned relative to the drone ({'remove' if a.nose_flip else 'add'} --nose-flip "
                               "if x and y are both opposite)")
            elif tilt > a.max_tilt:
                stop_reason = f"tilt {tilt:.0f} deg"
            elif a.fence > 0 and np.linalg.norm(pos[:2] - hover[:2]) > a.fence:
                stop_reason = f"left the fence: {np.linalg.norm(pos[:2] - hover[:2]):.2f} m from the take-off spot (fence {a.fence} m)"
            elif a.bound > 0 and side_off(pos, goal, seg_from if jump else None) > a.bound:
                stop_reason = f"{side_off(pos, goal, seg_from if jump else None):.2f} m sideways from the target point"
                if jump:
                    stop_reason += " (or from the straight line it jumped along)"
            elif pos[2] > a.max_height:
                stop_reason = f"height {pos[2]:.2f} m"
            elif use_planner and not a.allow_battery and not a.sim_test and step_count % 25 == 0 and on_battery():
                stop_reason = "laptop charger unplugged during the flight"
            elif (phase == "takeoff" and not a.sim_test and t > 1.0 and pos[2] < rest_z + 0.01
                  and np.isfinite(vbat_rest) and radio.vbat > vbat_rest - 0.1):
                # Spinning motors always pull the battery down by 0.4 V or more; no sag = motors not running.
                stop_reason = ("motors are not spinning (battery voltage did not drop): the drone has locked "
                               "itself, usually after a crash. Switch it off and on, flat and still, then retry")
            elif phase == "takeoff" and t > a.takeoff_time:
                stop_reason = (f"did not lift off in {a.takeoff_time:.1f} s: raise --hover-pct by 2-4 "
                               "(or charge the battery)")
            elif late_in_row >= 10:
                stop_reason = "10 late decisions in a row (laptop too slow)"
            elif phase == "land" and (target_z <= rest_z and (not airborne or t - land_start > 4.0)):
                stop_reason = "landed"
            if a.dry_run:
                if stop_reason and stop_reason != "landed" and t - last_warning > 1.0:
                    print(f"   (dry run) would stop the motors: {stop_reason}")
                    last_warning = t
                stop_reason = None
                phase = phase if phase in ("follow", "path", "return") else "hover"
                if t >= a.duration:
                    stop_reason = "dry run finished"
                    break
            if stop_reason:
                break

            if phase == "takeoff":
                # Level take-off: tilt rate = -6/s x tilt (body axes), yaw rate 0, thrust from 0.9x to 1.3x
                # hover over the first second.
                # On the table: zero rates (anything else winds up the firmware's rate controller,
                # since the legs stop the drone turning). Off the table: hold the resting attitude.
                if pos[2] > rest_z + 0.015:
                    tilt_vec = np.degrees((rest_attitude.inv() * R.from_quat(q)).as_rotvec())
                    rates = np.clip(-6.0 * tilt_vec[:2], -60.0, 60.0)
                else:
                    rates = np.zeros(2)
                pct = float(np.clip(a.hover_pct * (0.85 + 0.3 * min(1.0, t / 1.0)), 0.0, a.max_pct))
                command = np.full(4, np.nan)
                args = {"roll": float(rates[0]), "pitch": float(rates[1]), "yawrate": 0.0}
                decide_ms = 0.0
            else:
                controller.target_acc = goal_acc
                state = DroneState(pos + shift, vel - goal_vel, np.array([q[3], q[0], q[1], q[2]]),
                                   np.radians(gyro_deg))
                t0 = time.perf_counter()
                command = controller.decide(state)                # thrust N + rates in -1..1 (model units)
                decide_ms = 1000 * (time.perf_counter() - t0)
                args = controller.to_crazyflie_command(command)  # deg/s and thrust % for the simulated drone
                pct = float(np.clip(args["thrust_percentage"] * gain, 0.0, a.max_pct))
            if not a.dry_run:
                radio.send(args["roll"], args["pitch"], args["yawrate"], pct)
            step_count += 1

            loop_ms = 1000 * (time.perf_counter() - now)
            late_in_row = late_in_row + 1 if (loop_ms > 40 and not a.sim_test) else 0
            log.writerow([f"{t:.4f}", phase, *np.round(pos, 4), *np.round(vel, 4), *np.round(q, 5),
                          *np.round(gyro_deg, 2), f"{target_z:.3f}", f"{err:.4f}", f"{tilt:.2f}",
                          *np.round(command, 4), f"{args['roll']:.1f}", f"{args['pitch']:.1f}",
                          f"{args['yawrate']:.1f}", f"{pct:.2f}", f"{decide_ms:.2f}", f"{loop_ms:.2f}",
                          f"{getattr(radio, 'vbat', float('nan')):.2f}",
                          f"{goal[0]:.4f}", f"{goal[1]:.4f}", *np.round(goal_vel, 4)])
            if a.dry_run and agree_n.max() >= 4 and t - last_agree_print >= 2.0:
                last_agree_print = t
                print("   axis check (gyro vs OptiTrack): " + "  ".join(
                    f"{'xyz'[k]}: " + ("not tilted yet" if agree_n[k] < 4 else ("AGREE" if corr[k] > 0.5 else
                    ("OPPOSITE" if corr[k] < -0.5 else "unclear"))) for k in range(3)))
            if a.ui and t - last_ui >= 0.05:
                last_ui = t
                ui(tel={"t": round(t, 3), "phase": phase, "x": round(float(pos[0]), 4), "y": round(float(pos[1]), 4),
                        "z": round(float(pos[2]), 4), "target_z": round(float(target_z), 4), "err": round(err, 4),
                        "tx": round(float(goal[0]), 4), "ty": round(float(goal[1]), 4),
                        "tilt": round(tilt, 2), "pct": round(pct, 2), "ms": round(decide_ms, 2),
                        "vbat": round(float(getattr(radio, "vbat", float("nan"))), 3),
                        "rates": [round(float(args[k]), 1) for k in ("roll", "pitch", "yawrate")]})
            if t - last_print >= 0.25:
                last_print = t
                print(f"t={t:5.2f}s {phase:7s} z={pos[2]:.3f} m  off by {100 * err:5.1f} cm  tilt {tilt:4.1f} deg  "
                      f"thrust {pct:4.1f}%  rates {args['roll']:6.1f} {args['pitch']:6.1f} {args['yawrate']:6.1f} deg/s  "
                      f"{decide_ms:4.1f} ms")

            if a.sim_test:
                continue                      # the simulator advances one 20 ms step per command
            next_tick += DT
            pause = next_tick - time.perf_counter()
            if pause > 0:
                time.sleep(pause)
            else:
                next_tick = time.perf_counter()   # late: do not try to catch up
    except KeyboardInterrupt:
        stop_reason = "Ctrl+C"
    finally:
        if motors_on:
            radio.stop()
        if log_file is not None:
            log_file.close()
        print(f"\nMotors stopped: {stop_reason}")
        ui(end={"reason": stop_reason, "log": str(log_path), "flew": motors_on})
        (flight_dir / f"{stamp}_{tag}_result.json").write_text(json.dumps(
            {"stop_reason": stop_reason, "motors_started": motors_on}, indent=2))
        try:
            radio.close()
        finally:
            stream.shutdown()
        print(f"Flight log: {log_path}")

    if a.sim_test:
        import pandas as pd
        d = pd.read_csv(log_path)
        hover_rows = d[d.phase == "hover"]
        hover_part = hover_rows[hover_rows.t > hover_rows.t.max() - 3]
        takeoff = d[d.phase == "takeoff"]
        if len(takeoff):
            print(f"  take-off: {takeoff.t.max():.2f} s, max tilt {takeoff.tilt_deg.max():.1f} deg")
        print(f"\nSIM TEST: {len(d)} commands, stop reason: {stop_reason}")
        print(f"  hover, last 3 s: off by {100 * hover_part.err_m.mean():.1f} cm on average, "
              f"height {hover_part.z.mean():.3f} m (asked {a.hold_height}), max tilt {d.tilt_deg.max():.0f} deg")
        rates = hover_part[["rate_x", "rate_y", "rate_z"]].to_numpy()
        print(f"  commands at their limit in hover: rates {100 * np.mean(np.abs(rates) > 0.99):.0f}%, "
              f"thrust {100 * np.mean((hover_part.thrust_N < 0.001) | (hover_part.thrust_N > 0.349)):.0f}%; "
              f"thrust change per step {hover_part.pct.diff().abs().mean():.1f} points")
        print(f"  thrust in hover {hover_part.pct.mean():.1f}% (asked hover {a.hover_pct:.0f}%), "
              f"final height {d.z.iloc[-1]:.3f} m (table {a.table_height})")
        ok = stop_reason == "landed" and hover_part.err_m.mean() < 0.05
        fol = d[d.phase == "follow"]
        if a.follow_rb_id is not None:
            late = fol[fol.t > fol.t.min() + 2.0] if len(fol) else fol
            speed = np.hypot(np.hypot(late.target_vx, late.target_vy), late.target_vz) if len(late) else np.zeros(1)
            print(f"  follow ({a.sim_follow}, {a.sim_follow_speed} m/s): {len(fol) * DT:.1f} s; after its first "
                  f"2 s off the moving point by {100 * late.err_m.median():.1f} cm median, "
                  f"{100 * late.err_m.quantile(0.9):.1f} cm 90th pct; target speed up to {speed.max():.2f} m/s")
            # the plain hover before following is too short for the 5 cm hover check: judge the following
            ok = stop_reason == "landed" and len(late) > 50 and late.err_m.median() < 0.10
        if waypoints:
            # per waypoint: the held part (target point still at the waypoint), skipping its first second
            path = d[d.phase == "path"].copy()
            still = np.hypot(np.hypot(path.target_vx, path.target_vy), path.target_vz) < 0.01
            holds, glide = [], path[~still]
            for k, w in enumerate(waypoints):
                at = np.array([d.target_x.iloc[0], d.target_y.iloc[0], a.hold_height]) + w
                near = path[still & (np.hypot(path.target_x - at[0], path.target_y - at[1]) < 0.005)
                            & ((path.target_z - at[2]).abs() < 0.005)]
                if jump and len(near):   # the drone flies there on its own: judge the hold (last part) only
                    print(f"  waypoint {k + 1}: reached in {near.t.max() - near.t.min() - a.waypoint_hold:.2f} s, "
                          f"peak speed {np.hypot(np.hypot(near.vx, near.vy), near.vz).max():.2f} m/s, "
                          f"max tilt {near.tilt_deg.max():.0f} deg")
                    near = near[near.t > near.t.max() - a.waypoint_hold + 0.5]
                else:
                    near = near[near.t > near.t.min() + 1.0] if len(near) else near
                holds.append(100 * near.err_m.median() if len(near) else float("nan"))
                print(f"  waypoint {k + 1} {w.tolist()}: off by {holds[-1]:.1f} cm median while holding")
            if len(glide):
                print(f"  while gliding: off the moving point by {100 * glide.err_m.median():.1f} cm median, "
                      f"{100 * glide.err_m.max():.1f} cm max")
            ok = stop_reason == "landed" and all(h < 5 for h in holds)
        print("  PASS" if ok else "  FAIL")


if __name__ == "__main__":
    import os
    try:
        main()
    except SystemExit as stop:   # show why it stopped: os._exit below would swallow the message
        if stop.code not in (None, 0):
            print(f"\nSTOPPED BEFORE TAKE-OFF: {stop.code}")
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)   # the NatNet SDK leaves non-daemon socket threads that would keep Python alive
