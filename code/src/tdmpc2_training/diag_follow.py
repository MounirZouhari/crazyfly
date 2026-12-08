"""Why do fast moving targets fail? (Dec 8, 2026, after wave 9.)

A. Training distribution: how much of the practice time has the target fast AND turning, like the
   1 m/s circle (speed 1 m/s, acceleration 2 m/s^2) or the 1 m/s line (up to 1.7 m/s^2)?
B. Error anatomy on fast targets: along-track lag (behind the target along its velocity),
   cross-track (cutting inside a curve), drone speed vs target speed, command saturation.
C. Planner horizon: TD-MPC2 plans 3 steps (60 ms), shorter than the real delay (3-4 steps).
   Re-plan with longer horizons at test time (same trained models).

  python diag_follow.py <run_dir> [<run_dir> ...] --starts 12
"""
import argparse
import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "gpu_training"))

import numpy as np  # noqa: E402

from hover_task import CONTROL_DT, sample_target_paths  # noqa: E402


def part_a():
    rng = np.random.default_rng(0)
    p = sample_target_paths(rng, 4000, 1.0, 0.3, 0.6, 0.2)
    amp, om, ph = p["tgt_amp"][..., None], p["tgt_omega"][..., None], p["tgt_phase"][..., None]
    t = np.arange(500) * CONTROL_DT
    vel = np.sum(amp * om * np.cos(om * t + ph), axis=1)            # (n, 3, T)
    acc = np.sum(-amp * om ** 2 * np.sin(om * t + ph), axis=1)
    speed, accel = np.linalg.norm(vel, axis=1), np.linalg.norm(acc, axis=1)
    print("A. Practice targets (4000 flights x 10 s, incl. the 30 % still ones)")
    for s in (0.3, 0.5, 0.8, 0.95):
        print(f"   time with target speed > {s:.2f} m/s: {100 * np.mean(speed > s):5.1f} %")
    for a in (0.5, 1.0, 1.5, 2.0):
        print(f"   time with target acceleration > {a:.1f} m/s^2: {100 * np.mean(accel > a):5.1f} %")
    both = np.mean((speed > 0.8) & (accel > 1.5))
    print(f"   time like the fast circle (speed > 0.8 AND acceleration > 1.5): {100 * both:5.2f} %")
    peak = speed.max(axis=1)
    print(f"   flights whose speed stays > 0.8 m/s for 2 s in a row: "
          f"{100 * np.mean([longest(row > 0.8) >= 100 for row in speed]):.2f} %  (peak > 0.8: {100 * np.mean(peak > 0.8):.1f} %)")


def longest(mask):
    best = run = 0
    for m in mask:
        run = run + 1 if m else 0
        best = max(best, run)
    return best


def anatomy(traj, motion):
    """Along-track / cross-track error and speeds over the late window, all flights."""
    from follow_eval import LATE_FROM
    pos, tgt = np.asarray(traj["position"]), np.asarray(traj["target"])
    alive = np.asarray(traj["alive"])
    tv = np.gradient(tgt, CONTROL_DT, axis=0)
    dv = np.gradient(pos, CONTROL_DT, axis=0)
    out = {"along": [], "cross_in": [], "vert": [], "err": [], "tspeed": [], "dspeed": [], "sat": []}
    cmd = np.asarray(traj["command"])
    for i in range(pos.shape[1]):
        if not alive[:, i].all():
            continue
        sl = slice(LATE_FROM, None)
        e = pos[sl, i] - tgt[sl, i]
        v = tv[sl, i]
        vh = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
        along = -np.sum(e * vh, axis=1)                    # > 0: behind the target
        centre = tgt[sl, i] - np.mean(tgt[sl, i], axis=0)   # circle: outward direction from the centre
        rh = centre / np.maximum(np.linalg.norm(centre, axis=1, keepdims=True), 1e-6)
        cross_in = -np.sum(e[:, :2] * rh[:, :2], axis=1)   # > 0: inside the curve
        out["along"].append(np.mean(along))
        out["cross_in"].append(np.mean(cross_in) if motion.startswith("circle") else np.nan)
        out["vert"].append(np.mean(np.abs(e[:, 2])))
        out["err"].append(np.median(np.linalg.norm(e, axis=1)))
        out["tspeed"].append(np.mean(np.linalg.norm(v, axis=1)))
        out["dspeed"].append(np.mean(np.linalg.norm(dv[sl, i], axis=1)))
        from hover_task import to_agent_units  # noqa: F401
        out["sat"].append(np.mean(np.abs(cmd[sl, i, 1:]) > 0.98 * np.max(np.abs(cmd[:, :, 1:]))))
    return {k: (100 * np.nanmean(v) if k in ("along", "cross_in", "vert", "err") else np.nanmean(v))
            for k, v in out.items()}, int(np.sum(alive[-1]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="*", type=Path)
    p.add_argument("--starts", type=int, default=12)
    p.add_argument("--motions", default="circle_1.0,line_1.0,circle_0.5")
    p.add_argument("--envs", default="nominal,real_est")
    p.add_argument("--horizons", default="3,6,9")
    a = p.parse_args()
    part_a()
    if not a.runs:
        return
    import jax  # noqa: F401
    from follow_eval import ENVS, FollowTester
    from hover_eval import TEST_SETS
    from task_eval import load_agent, run_options
    starts = TEST_SETS["train_area"][:a.starts]
    print("\nB/C. Error anatomy on moving targets (cm; along > 0 = behind; inside > 0 = cutting the curve)")
    for run in a.runs:
        agent, step, cfg = load_agent(run)
        small = agent.replace(population_size=64, mppi_iterations=2, num_elites=8,
                              policy_prior_samples=min(agent.policy_prior_samples, 16))
        tester = FollowTester(run_options(cfg).nominal(), mpc=True)
        policy_tester = FollowTester(run_options(cfg).nominal(), mpc=False)
        print(f"\n{run.name}")
        for env in a.envs.split(","):
            for motion in a.motions.split(","):
                cases = [("policy only", agent, policy_tester)] + [
                    (f"plan 64x2 h{h}", small.replace(horizon=int(h)), tester) for h in a.horizons.split(",")]
                for label, ag, t in cases:
                    traj = t.fly(ag, starts, cfg.seed + 6000, motion, ENVS[env])
                    r, alive = anatomy(traj, motion)
                    print(f"  {env:8s} {motion:11s} {label:14s} err {r['err']:5.1f}  behind {r['along']:5.1f}  "
                          f"inside {r['cross_in']:5.1f}  height {r['vert']:4.1f}  speed {r['dspeed']:.2f}/{r['tspeed']:.2f} m/s  "
                          f"rates at limit {100 * r['sat']:3.0f}%  alive {alive}/{len(starts)}", flush=True)


if __name__ == "__main__":
    main()
