"""Laptop test pack: wind demonstrations, flight recordings and laptop timing. Simulation only, no drone.

The candidates are the trained models fast enough to run on a laptop CPU (20 ms per command at most),
each in the mode it would run in on the laptop. From the repository root:

    .venv/bin/python code/src/tdmpc2_training/wind_demo.py fly                 # every candidate, every scenario
    .venv/bin/python code/src/tdmpc2_training/wind_demo.py fly --models small128_plan64x2 --scenarios gust
    .venv/bin/python code/src/tdmpc2_training/wind_demo.py bench               # time per command on this computer
    .venv/bin/python code/src/tdmpc2_training/wind_demo.py plot                # figures from the recorded flights
    .venv/bin/python code/src/tdmpc2_training/wind_demo.py animate --models medium256_policy --scenarios gusty

Every flight starts at rest on the target (0, 0, 1 m) with nominal physics, so what happens is the
wind's doing. Wind is applied through MuJoCo's own air model, as in every test. Results go to
outputs/laptop_pack/: flights/<model>__<scenario>.npz, summary.csv, bench.csv, figures/, videos/.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "gpu_training"))

import jax
import jax.numpy as jnp
import numpy as np

REPO = HERE.parents[2]
RUNS = REPO / "outputs" / "batch3"
OUT = REPO / "outputs" / "laptop_pack"
DT = 0.02
STEPS = 500
TARGET = np.array([0.0, 0.0, 1.0])

# name: (folder, seed, planner?, planner size, label). Seeds: the best run of each model in its laptop mode
# on the normal and hard tests already flown (outputs/batch3/<folder>/seed_*/{evaluation,stress}_*).
CANDIDATES = {
    "small128_policy": ("w4_rate_idr_w128", "seed_03", False, None, "Small (width 128), no planner"),
    "small128_plan64x2": ("w4_rate_idr_w128", "seed_03", True, "64x2", "Small (width 128), small planner"),
    "small128_planner": ("w4_rate_idr_w128", "seed_03", True, None, "Small (width 128), full planner"),
    "medium256_policy": ("w4_rate_idr_nofix", "seed_04", False, None, "Medium (width 256), no planner"),
    "medium256_plan64x2": ("w4_rate_idr_nofix", "seed_04", True, "64x2", "Medium (width 256), small planner"),
    "medium256_planner": ("w4_rate_idr_nofix", "seed_04", True, None, "Medium (width 256), full planner"),
}

# Timing only (bench --all-modes): the width-512 models, left out because they are too slow with any planner.
TIMING_ONLY = {
    "final512_policy": ("w6_combo_nofix", "seed_04", False, None, "Final (width 512), no planner"),
    "final512_plan64x2": ("w6_combo_nofix", "seed_04", True, "64x2", "Final (width 512), small planner"),
    "final512_planner": ("w6_combo_nofix", "seed_04", True, None, "Final (width 512), full planner"),
}

SCENARIOS = {
    "wind_on_off": "steady 3 m/s wind from 2 s to 6 s, then calm",
    "strong_wind": "steady 5 m/s wind from 2 s to 6 s (stronger than any practice)",
    "gust": "8 m/s gust for 1 s at 3 s",
    "turning_wind": "2.5 m/s wind turning a full circle every 8 s, from 1 s",
    "gusty": "2 m/s wind with random gusts in every direction, from 1 s",
    "delay40_wind": "commands arrive 40 ms late, 3 m/s wind from 2 s to 6 s",
    "delay60_wind": "commands arrive 60 ms late, 3 m/s wind from 2 s to 6 s",
    "heavy_weak_wind": "15% heavier drone, 10% weaker motors, 2 m/s wind from 2 s to 6 s",
    "everything": "40 ms delay, 10% heavier, 10% weaker motors and gusty 2 m/s wind, all at once",
    "fly_in": "starts 1 m away from the target and flies to it, calm air",
    "fly_in_wind": "starts 1 m away and flies to the target in a 2 m/s side wind",
    "fly_in_wind_delay": "starts 1 m away, 2 m/s side wind, commands 40 ms late",
    "fly_in_everything": "starts 1 m away: gusty 2 m/s wind, commands 40 ms late, 10% heavier, 10% weaker motors",
}

# Where a scenario starts (default: at rest on the target). (-0.6, 0.5, 0.6) is inside the practice area, 0.94 m away.
AWAY = (-0.6, 0.5, 0.6)
START = {s: AWAY for s in ("fly_in", "fly_in_wind", "fly_in_wind_delay", "fly_in_everything",
                           "wind_ramp_away", "delay_ladder_away", "weight_ladder_away")}

# "Push it until it breaks" scenarios (command `limits`): longer flights or several flights back to back.
LIMITS = {
    "wind_ramp": "calm for 2 s, then the wind grows by 0.25 m/s every second, up to 7 m/s at 30 s",
    "delay_ladder": "3 m/s wind; commands 0, 20, 40, 60, then 80 ms late (6 s each)",
    "weight_ladder": "2 m/s wind; the drone 0, 10, 20, 30, then 40% heavier (6 s each)",
    "wind_ramp_away": "starts 1 m away; calm for 2 s, then the wind grows by 0.25 m/s every second, up to 7 m/s",
    "delay_ladder_away": "each step starts 1 m away; 3 m/s wind; commands 0, 20, 40, 60, then 80 ms late (8 s each)",
    "weight_ladder_away": "each step starts 1 m away; 2 m/s wind; the drone 0, 10, 20, 30, then 40% heavier (8 s each)",
}
LADDERS = {   # physics of each 6 s segment, its label, and the wind speed (from 1 s into the segment)
    # hover_task.QUEUE = 4: the simulator can delay commands by 80 ms at most (a larger lag wraps around).
    "delay_ladder": ([{"lag": i} for i in range(5)], [f"commands {20 * i} ms late" for i in range(5)], 3.0),
    "weight_ladder": ([{"mass": 1.0 + 0.1 * i} for i in range(5)], [f"{10 * i}% heavier" for i in range(5)], 2.0),
}
LADDERS["delay_ladder_away"] = LADDERS["delay_ladder"]
LADDERS["weight_ladder_away"] = LADDERS["weight_ladder"]
SEGMENT = 300
RAMP_STEPS = 1500

DESCRIPTIONS = {}  # filled below

# Physics changes of a scenario (lag = command delay in 20 ms control steps; mass and motor are factors).
PHYSICS = {
    "delay40_wind": {"lag": 2}, "delay60_wind": {"lag": 3},
    "heavy_weak_wind": {"mass": 1.15, "motor": 0.9},
    "everything": {"lag": 2, "mass": 1.10, "motor": 0.9},
    "fly_in_wind_delay": {"lag": 2},
    "fly_in_everything": {"lag": 2, "mass": 1.10, "motor": 0.9},
}


DESCRIPTIONS.update(SCENARIOS)
DESCRIPTIONS.update(LIMITS)


def wind_for(scenario, steps=STEPS):
    t = np.arange(steps) * DT
    w = np.zeros((steps, 3), np.float32)
    if scenario in ("wind_on_off", "delay40_wind", "delay60_wind"):
        w[(t >= 2) & (t < 6), 0] = 3.0
    elif scenario == "heavy_weak_wind":
        w[(t >= 2) & (t < 6), 0] = 2.0
    elif scenario == "strong_wind":
        w[(t >= 2) & (t < 6), 0] = 5.0
    elif scenario == "gust":
        w[(t >= 3) & (t < 4), 0] = 8.0
    elif scenario == "turning_wind":
        on = t >= 1
        angle = 2 * np.pi * (t[on] - 1) / 8.0
        w[on, 0], w[on, 1] = 2.5 * np.cos(angle), 2.5 * np.sin(angle)
    elif scenario == "fly_in":
        pass
    elif scenario in ("fly_in_wind", "fly_in_wind_delay"):
        w[:, 1] = -2.0
    elif scenario in ("gusty", "everything", "fly_in_everything"):
        rng = np.random.default_rng(0)
        noise = np.zeros(2)
        for i in range(steps):          # smooth random gusts: Ornstein-Uhlenbeck, 0.5 s memory, ~1.2 m/s spread
            noise += -noise * DT / 0.5 + 1.2 * np.sqrt(2 * DT / 0.5) * rng.standard_normal(2)
            if t[i] >= 1:
                w[i, :2] = np.array([2.0, 0.0]) + noise
    else:
        raise ValueError(scenario)
    return w


def make_recording_tester():
    from task_eval import TaskFlightTester, to_drone_units

    class RecordingTester(TaskFlightTester):
        """TaskFlightTester that also keeps the full pose and velocity of every step."""

        def _fly_batch(self, agent, keys, starts, targets, dyn, plan_key, wind):
            states = jax.vmap(self.task.init)(keys, starts, targets, dyn)
            step_all = jax.vmap(self.task.step)
            n, horizon, action_dim = len(starts), agent.horizon, agent.model.action_dim
            plan = (jnp.zeros((n, horizon, action_dim)), jnp.full((n, horizon, action_dim), agent.max_plan_std))

            def control_step(carry, inputs):
                states, plan, alive = carry
                key, wind_now = inputs
                if self.mpc:
                    action, plan = agent.act(states.obs, prev_plan=plan, deterministic=True, train=False, key=key)
                else:
                    action, _ = agent.act(states.obs, mpc=False, deterministic=True, train=False, key=key)
                command = to_drone_units(action)
                info = dict(states.info)
                info["wind"] = jnp.broadcast_to(wind_now, (n, 3))
                states = step_all(states.replace(info=info), command)
                done = states.done > 0
                record = {"position": states.data.qpos[:, :3], "quat": states.data.qpos[:, 3:7],
                          "velocity": states.data.qvel[:, :3], "gyro": states.data.qvel[:, 3:6],
                          "command": command, "reward": states.reward, "done": done, "alive": alive}
                return (states, plan, alive & ~done), record

            steps_keys = jax.random.split(plan_key, self.flight_steps)
            _, traj = jax.lax.scan(control_step, (states, plan, jnp.ones(n, bool)), (steps_keys, wind))
            return traj

    return RecordingTester


def load_candidate(name):
    """(agent, task options, mpc) for one candidate, as it would run on the laptop."""
    from task_eval import load_agent, run_options
    folder, seed, mpc, plan, _ = CANDIDATES[name]
    agent, _, cfg = load_agent(RUNS / folder / seed)
    if plan:
        plans, rounds = (int(x) for x in plan.split("x"))
        agent = agent.replace(population_size=plans, mppi_iterations=rounds, num_elites=max(1, plans // 8),
                              policy_prior_samples=min(agent.policy_prior_samples, plans // 4))
    return agent, run_options(cfg).nominal(), mpc


def tilt_deg(quat):
    """Angle between the drone's up axis and the vertical (quaternion w, x, y, z)."""
    w, x, y, z = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    up_z = 1 - 2 * (x * x + y * y)
    return np.degrees(np.arccos(np.clip(up_z, -1, 1)))


def flight_metrics(rec, wind):
    pos, alive = rec["position"], rec["alive"]
    flown = int(alive.sum())
    dist = np.linalg.norm(pos - TARGET, axis=1)
    speed = np.linalg.norm(wind, axis=1)
    windy = speed > 0.05
    end_wind = int(np.nonzero(windy)[0][-1]) + 1 if windy.any() else 0
    after = dist[end_wind:flown]
    back = np.nonzero(after < 0.10)[0]
    stays = next((int(i) for i in back if np.all(after[i:] < 0.10)), None)
    return {
        "crashed": bool(flown < STEPS or rec["done"][:flown].any()),
        "max_distance_cm": 100 * float(dist[:flown].max()),
        "mean_distance_in_wind_cm": 100 * float(dist[:flown][windy[:flown]].mean()) if windy[:flown].any() else float("nan"),
        "final_distance_cm": 100 * float(dist[max(0, flown - 100):flown].mean()),
        "max_tilt_deg": float(tilt_deg(rec["quat"][:flown]).max()),
        "time_within_10cm_pct": 100 * float(np.mean(dist[:flown] < 0.10)),
        "recovery_s": (stays * DT if stays is not None else float("nan")) if end_wind < STEPS else float("nan"),
        "reaches_10cm_s": next((k * DT for k in range(flown) if np.all(dist[k:flown] < 0.10)), float("nan")),
    }


def cmd_fly(args):
    Tester = make_recording_tester()
    (OUT / "flights").mkdir(parents=True, exist_ok=True)
    rows = []
    summary = OUT / "summary.csv"
    if summary.exists():
        with open(summary) as f:
            rows = [r for r in csv.DictReader(f)]
    for name in args.models:
        agent, options, mpc = load_candidate(name)
        tester = Tester(options, flight_steps=STEPS, mpc=mpc)
        for scenario in args.scenarios:
            wind = wind_for(scenario)
            t0 = time.time()
            traj = jax.device_get(tester._fly(agent, *fly_inputs(tester, wind, PHYSICS.get(scenario), START.get(scenario))))
            rec = {k: np.asarray(v)[:, 0] for k, v in traj.items()}
            np.savez_compressed(OUT / "flights" / f"{name}__{scenario}.npz", wind=wind, **rec)
            m = flight_metrics(rec, wind)
            print(f"{name:22s} {scenario:13s} max {m['max_distance_cm']:6.1f} cm  in wind {m['mean_distance_in_wind_cm']:6.1f} cm"
                  f"  end {m['final_distance_cm']:5.1f} cm  tilt {m['max_tilt_deg']:5.1f} deg  back in {m['recovery_s']:.2f} s"
                  f"  {'CRASHED' if m['crashed'] else ''}  ({time.time() - t0:.0f} s)", flush=True)
            rows = [r for r in rows if not (r["model"] == name and r["scenario"] == scenario)]
            rows.append({"model": name, "scenario": scenario, **{k: (round(v, 3) if isinstance(v, float) else v)
                                                                   for k, v in m.items()}})
            write_rows(summary, rows)


def failure_index(dist, alive, start=0, hold=50):
    """First step (from start) after which the drone stays outside 10 cm for 1 s, or crashes; -1 if never."""
    for k in range(start, len(dist)):
        if not alive[k]:
            return k
        if dist[k] > 0.10 and np.all(dist[k:k + hold] > 0.10) and k + hold <= len(dist):
            return k
    return -1


def cmd_limits(args):
    """Fly the 'push it until it breaks' scenarios and record them for render."""
    Tester = make_recording_tester()
    (OUT / "flights").mkdir(parents=True, exist_ok=True)
    rows = []
    for name in args.models:
        agent, options, mpc = load_candidate(name)
        testers = {}

        def tester_for(steps):
            if steps not in testers:
                testers[steps] = Tester(options, flight_steps=steps, mpc=mpc)
            return testers[steps]

        for scenario in [s for s in args.scenarios if s in LIMITS]:
            away = scenario.endswith("_away")
            seg_len = 400 if away else SEGMENT                 # 8 s steps when the drone first has to fly in
            settle = 150 if away else 50                       # judge only after 3 s (fly-in) or 1 s
            if scenario.startswith("wind_ramp"):
                tt = np.arange(RAMP_STEPS) * DT
                wind = np.zeros((RAMP_STEPS, 3), np.float32)
                wind[:, 0] = np.clip(0.25 * (tt - 2.0), 0.0, None)
                tester = tester_for(RAMP_STEPS)
                traj = jax.device_get(tester._fly(agent, *fly_inputs(tester, wind, None, START.get(scenario))))
                rec = {k: np.asarray(v)[:, 0] for k, v in traj.items()}
                labels = np.array([""] * RAMP_STEPS)
                segment = np.zeros(RAMP_STEPS, int)
            else:
                physics, names, speed = LADDERS[scenario]
                parts, labels, segment, winds = [], [], [], []
                tester = tester_for(seg_len)
                for i, (phys, label) in enumerate(zip(physics, names)):
                    w = np.zeros((seg_len, 3), np.float32)
                    w[np.arange(seg_len) * DT >= 1.0, 0] = speed
                    traj = jax.device_get(tester._fly(agent, *fly_inputs(tester, w, phys, START.get(scenario))))
                    parts.append({k: np.asarray(v)[:, 0] for k, v in traj.items()})
                    labels += [label] * seg_len
                    segment += [i] * seg_len
                    winds.append(w)
                rec = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
                wind, labels, segment = np.concatenate(winds), np.array(labels), np.array(segment)
            dist = np.linalg.norm(rec["position"] - TARGET, axis=1)
            alive = rec["alive"].astype(bool)
            fails = []
            for seg in np.unique(segment):
                idx = np.nonzero(segment == seg)[0]
                is_ramp = scenario.startswith("wind_ramp")
                k = failure_index(dist[idx], alive[idx], start=(150 if away else 0) if is_ramp else settle)
                fails.append(-1 if k < 0 else int(idx[k]))
                after = idx[(150 if away else 0) if is_ramp else settle:]
                row = {"model": name, "scenario": scenario, "segment": labels[idx[0]] or "ramp",
                       "max_distance_cm": round(100 * float(dist[after][alive[after]].max()), 1) if alive[after].any() else "",
                       "mean_distance_cm": round(100 * float(dist[after][alive[after]].mean()), 1) if alive[after].any() else "",
                       "crashed": bool((~alive[idx]).any()),
                       "fails_at": "" if k < 0 else (f"wind {wind[idx[k], 0]:.1f} m/s" if is_ramp
                                                    else f"{(k) * DT:.1f} s into the segment")}
                rows.append(row)
                print(f"{name:20s} {scenario:13s} {row['segment']:22s} max {row['max_distance_cm']} cm  "
                      f"mean {row['mean_distance_cm']} cm  {'CRASHED' if row['crashed'] else ''}  fails at: {row['fails_at'] or '-'}",
                      flush=True)
            np.savez_compressed(OUT / "flights" / f"{name}__{scenario}.npz", wind=wind, labels=labels, segment=segment,
                                fails=np.array(fails), **rec)
    old = []
    if (OUT / "limits.csv").exists():
        done = {(r["model"], r["scenario"]) for r in rows}
        old = [r for r in csv.DictReader(open(OUT / "limits.csv")) if (r["model"], r["scenario"]) not in done]
    write_rows(OUT / "limits.csv", old + rows)


def fly_inputs(tester, wind, physics=None, start=None):
    """The arguments of tester._fly for one flight starting at rest at `start` (default: on the target)."""
    from hover_task import nominal_dynamics
    starts = np.asarray([TARGET if start is None else start], np.float32)
    targets = np.asarray([TARGET], np.float32)
    dyn = nominal_dynamics(1, motor_tau=tester.task.options.motor_tau, **(physics or {}))
    reset_key, plan_key = jax.random.split(jax.random.PRNGKey(0))
    return (jax.random.split(reset_key, 1), starts, targets, dyn, plan_key, jnp.asarray(wind, jnp.float32))


def write_rows(path, rows):
    keys = []
    for r in rows:                                   # rows written by older versions may lack newer columns
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)


def cmd_bench(args):
    """Time per command through deploy_controller (the code path of a real flight), on this computer."""
    from deploy_controller import DroneState, TDMPC2Controller
    import platform
    rows = []
    table = {**CANDIDATES, **(TIMING_ONLY if args.all_modes else {})}
    names = list(args.models) + (list(TIMING_ONLY) if args.all_modes else [])
    for name in names:
        folder, seed, mpc, plan, label = table[name]
        c = TDMPC2Controller(RUNS / folder / seed, use_planner=mpc, plan=plan, target=tuple(TARGET))
        compile_ms = c.warm_up()
        replay = OUT / "flights" / f"{name if name in CANDIDATES else 'medium256_policy'}__gusty.npz"
        rec = np.load(replay) if replay.exists() else None
        c.reset(start_position=tuple(TARGET))
        for i in range(args.calls):     # replay a recorded gusty flight's states, or a still drone
            if rec is not None:
                j = i % STEPS
                state = DroneState(rec["position"][j], rec["velocity"][j], rec["quat"][j], rec["gyro"][j])
            else:
                state = DroneState(TARGET.copy(), np.zeros(3), np.array([1.0, 0, 0, 0]), np.zeros(3))
            c.decide(state)
        lat = np.array(c.latencies_ms)
        row = {"model": name, "label": label, "cpu": platform.processor() or platform.machine(),
               "first_call_s": round(compile_ms / 1000, 2), "median_ms": round(float(np.median(lat)), 2),
               "p99_ms": round(float(np.percentile(lat, 99)), 2), "worst_ms": round(float(lat.max()), 2),
               "late_pct": round(100 * float(np.mean(lat > 20.0)), 2), "calls": len(lat)}
        print(row, flush=True)
        rows.append(row)
    write_rows(OUT / "bench.csv", rows)


# ---------------------------------------------------------------- figures
COLORS = {"small128_policy": "#9ecae1", "small128_plan64x2": "#3182bd", "small128_planner": "#08306b",
          "medium256_policy": "#a1d99b", "medium256_plan64x2": "#31a354", "medium256_planner": "#00441b"}


def load_flight(name, scenario):
    p = OUT / "flights" / f"{name}__{scenario}.npz"
    return dict(np.load(p)) if p.exists() else None


def cmd_plot(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir = OUT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    t = np.arange(STEPS) * DT
    for scenario in args.scenarios:
        flights = {m: load_flight(m, scenario) for m in args.models}
        flights = {m: f for m, f in flights.items() if f is not None}
        if not flights:
            continue
        wind = next(iter(flights.values()))["wind"]
        fig = plt.figure(figsize=(13, 7.5))
        gs = fig.add_gridspec(3, 2, width_ratios=[1.05, 1.4], hspace=0.45, wspace=0.22)
        ax_top = fig.add_subplot(gs[:2, 0])
        ax_wind, ax_dist, ax_tilt = (fig.add_subplot(gs[i, 1]) for i in range(3))
        ax_side = fig.add_subplot(gs[2, 0])
        # top view: paths, target zone, wind arrows
        lim = 0.05 + max(np.abs(f["position"][:, :2]).max() for f in flights.values())
        lim = max(lim, 0.25)
        gx, gy = np.meshgrid(np.linspace(-lim, lim, 5), np.linspace(-lim, lim, 5))
        mean_w = wind[np.linalg.norm(wind, axis=1) > 0.05]
        if len(mean_w):
            mw = mean_w.mean(axis=0)
            ax_top.quiver(gx, gy, np.full_like(gx, mw[0]), np.full_like(gy, mw[1]), color="#9ec5e8", alpha=0.7,
                          scale=40, width=0.006, label="average wind direction")
        ax_top.add_patch(plt.Circle((0, 0), 0.10, color="#2f855a", alpha=0.12, label="within 10 cm"))
        for m, f in flights.items():
            alive = f["alive"].astype(bool)
            ax_top.plot(f["position"][alive, 0], f["position"][alive, 1], color=COLORS[m], lw=1.8,
                        label=CANDIDATES[m][4])
        ax_top.plot(0, 0, "r+", ms=12, mew=2)
        ax_top.set_xlim(-lim, lim), ax_top.set_ylim(-lim, lim), ax_top.set_aspect("equal")
        ax_top.set_xlabel("x (m)"), ax_top.set_ylabel("y (m)"), ax_top.set_title("Seen from above (target = red +)")
        ax_top.legend(fontsize=7.5, loc="lower left", frameon=False)
        for m, f in flights.items():
            alive = f["alive"].astype(bool)
            ax_side.plot(t[alive], f["position"][alive, 2], color=COLORS[m], lw=1.4)
        ax_side.axhline(1.0, color="r", lw=0.8, ls=":")
        ax_side.set_xlabel("time (s)"), ax_side.set_ylabel("height (m)"), ax_side.set_title("Height")
        ax_wind.plot(t, wind[:, 0], color="#1f6f8b", label="wind x")
        ax_wind.plot(t, wind[:, 1], color="#c05621", label="wind y")
        ax_wind.plot(t, np.linalg.norm(wind, axis=1), color="k", lw=1.2, label="wind speed")
        ax_wind.set_ylabel("m/s"), ax_wind.set_title(f"Wind: {SCENARIOS[scenario]}"), ax_wind.legend(fontsize=8, ncol=3, frameon=False)
        for m, f in flights.items():
            alive = f["alive"].astype(bool)
            d = np.linalg.norm(f["position"] - TARGET, axis=1)
            ax_dist.plot(t[alive], 100 * d[alive], color=COLORS[m], lw=1.4)
            ax_tilt.plot(t[alive], tilt_deg(f["quat"])[alive], color=COLORS[m], lw=1.4)
        ax_dist.axhline(10, color="#2f855a", ls="--", lw=0.9)
        ax_dist.set_ylabel("cm"), ax_dist.set_title("Distance from the target (green = 10 cm)")
        ax_tilt.set_ylabel("degrees"), ax_tilt.set_xlabel("time (s)"), ax_tilt.set_title("How much the drone leans")
        for ax in (ax_wind, ax_dist, ax_tilt):
            ax.set_xlim(0, 10)
        fig.suptitle(f"Wind test: {scenario.replace('_', ' ')}", fontsize=13, fontweight="bold")
        fig.savefig(fig_dir / f"wind_{scenario}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("wrote", fig_dir / f"wind_{scenario}.png")
    lean_figure(plt, fig_dir, args)


def horizontal_up(q):
    """Horizontal part (x, y) of the drone's up axis: the direction it leans towards (quaternion w, x, y, z)."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([2 * (x * z + w * y), 2 * (y * z - w * x)], axis=1)


def smooth(v, steps=15):
    """Moving average over `steps` control steps (0.3 s), so the fast wobbles do not hide the lean."""
    kernel = np.ones(steps) / steps
    return np.stack([np.convolve(v[:, i], kernel, mode="same") for i in range(v.shape[1])], axis=1)


def lean_figure(plt, fig_dir, args):
    """The drone leans into the wind: its up axis tips towards where the wind comes from."""
    t = np.arange(STEPS) * DT
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.2))
    # Left: steady 3 m/s wind blowing towards +x from 2 s to 6 s. Leaning into it = up axis tipped towards -x.
    for m in args.models:
        f = load_flight(m, "wind_on_off")
        if f is None:
            continue
        lean_x = np.degrees(np.arcsin(np.clip(smooth(horizontal_up(f["quat"]))[:, 0], -1, 1)))
        ax[0].plot(t, lean_x, color=COLORS[m], lw=1.6, label=CANDIDATES[m][4])
    ax[0].axvspan(2, 6, color="#9ec5e8", alpha=0.25, label="3 m/s wind blowing towards +x")
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_xlabel("time (s)"), ax[0].set_ylabel("lean along x (degrees, 0.3 s average)")
    ax[0].set_title("Wind on: every controller leans into it (negative = towards the wind)")
    ax[0].legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    # Right: wind turning a full circle every 8 s. Lean direction vs direction the wind comes from.
    name = "medium256_plan64x2" if "medium256_plan64x2" in args.models else args.models[0]
    f = load_flight(name, "turning_wind")
    if f is not None:
        wind = f["wind"]
        on = np.linalg.norm(wind, axis=1) > 0.05
        comes_from = np.degrees(np.arctan2(-wind[:, 1], -wind[:, 0])) % 360
        up = smooth(horizontal_up(f["quat"]), 25)
        leans_to = np.degrees(np.arctan2(up[:, 1], up[:, 0])) % 360
        ax[1].scatter(t[on], comes_from[on], s=6, color="#1f6f8b", label="direction the wind comes from")
        ax[1].scatter(t[on], leans_to[on], s=6, color="#c05621", label="direction the drone leans towards")
        ax[1].set_ylim(0, 360), ax[1].set_yticks([0, 90, 180, 270, 360])
        ax[1].set_xlabel("time (s)"), ax[1].set_ylabel("direction (degrees)")
        ax[1].set_title(f"Turning wind (2.5 m/s): the lean follows it\n{CANDIDATES[name][4]}", fontsize=10)
        ax[1].legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(fig_dir / "lean_into_wind.png", dpi=150)
    plt.close(fig)
    print("wrote", fig_dir / "lean_into_wind.png")


# ---------------------------------------------------------------- videos
def rotation(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def cmd_animate(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    vid_dir = OUT / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)
    scale = 4.0                                   # the drone is drawn 4x bigger than it is
    arm = 0.046 * scale
    for name in args.models:
        for scenario in args.scenarios:
            f = load_flight(name, scenario)
            if f is None:
                continue
            pos, quat, wind, alive = f["position"], f["quat"], f["wind"], f["alive"].astype(bool)
            flown = int(alive.sum())
            dist = 100 * np.linalg.norm(pos - TARGET, axis=1)
            tilt = tilt_deg(quat)
            t = np.arange(STEPS) * DT
            fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
            ax = fig.add_axes([0.0, 0.02, 0.58, 0.9], projection="3d")
            ax_w = fig.add_axes([0.64, 0.70, 0.33, 0.2])
            ax_d = fig.add_axes([0.64, 0.40, 0.33, 0.2])
            ax_t = fig.add_axes([0.64, 0.10, 0.33, 0.2])
            for a, y, lab in ((ax_w, np.linalg.norm(wind, axis=1), "wind speed (m/s)"), (ax_d, dist, "distance (cm)"),
                              (ax_t, tilt, "lean (degrees)")):
                a.plot(t[:flown], y[:flown], color="#9aa5b1", lw=1)
                a.set_xlim(0, 10), a.set_ylabel(lab, fontsize=9)
                a.spines["top"].set_visible(False), a.spines["right"].set_visible(False)
            ax_d.axhline(10, color="#2f855a", ls="--", lw=0.8)
            ax_t.set_xlabel("time (s)")
            cursors = [a.axvline(0, color="#c05621", lw=1.5) for a in (ax_w, ax_d, ax_t)]
            title = fig.suptitle("", fontsize=13, fontweight="bold")
            span = max(0.35, 1.2 * np.abs(pos[:flown] - TARGET).max())
            grid = np.array([[x, y, z] for x in np.linspace(-span, span, 3) for y in np.linspace(-span, span, 3)
                             for z in (1 - span * 0.6, 1 + span * 0.6)])
            writer = FFMpegWriter(fps=25, bitrate=2500)
            out = vid_dir / f"{name}__{scenario}.mp4"
            with writer.saving(fig, str(out), dpi=100):
                for k in range(0, flown, 2):
                    ax.cla()
                    ax.set_xlim(-span, span), ax.set_ylim(-span, span), ax.set_zlim(1 - span, 1 + span)
                    ax.set_xlabel("x (m)"), ax.set_ylabel("y (m)"), ax.set_zlabel("height (m)")
                    ax.view_init(elev=22, azim=-60)
                    wk = wind[k]
                    speed = float(np.linalg.norm(wk))
                    if speed > 0.05:
                        d = wk / speed * min(0.06 + 0.03 * speed, 0.3)
                        ax.quiver(grid[:, 0], grid[:, 1], grid[:, 2], d[0], d[1], d[2], color="#5b9bd5",
                                  alpha=0.55, arrow_length_ratio=0.35, linewidth=1.2)
                    u, v = np.mgrid[0:2 * np.pi:16j, 0:np.pi:8j]
                    ax.plot_wireframe(TARGET[0] + 0.1 * np.cos(u) * np.sin(v), TARGET[1] + 0.1 * np.sin(u) * np.sin(v),
                                      TARGET[2] + 0.1 * np.cos(v), color="#2f855a", alpha=0.15, linewidth=0.5)
                    lo = max(0, k - 150)
                    ax.plot(pos[lo:k + 1, 0], pos[lo:k + 1, 1], pos[lo:k + 1, 2], color="#1f6f8b", lw=1.5)
                    R = rotation(quat[k])
                    p = pos[k]
                    for diag in ((1, 1), (1, -1)):
                        e = R @ (np.array([diag[0], diag[1], 0.0]) / np.sqrt(2) * arm)
                        ax.plot([p[0] - e[0], p[0] + e[0]], [p[1] - e[1], p[1] + e[1]], [p[2] - e[2], p[2] + e[2]],
                                color="#17212b", lw=3)
                    upv = R @ np.array([0, 0, arm * 0.8])
                    ax.plot([p[0], p[0] + upv[0]], [p[1], p[1] + upv[1]], [p[2], p[2] + upv[2]], color="#c05621", lw=2)
                    ax.scatter(*TARGET, color="r", s=25)
                    ax.text2D(0.02, 0.95, f"t = {t[k]:4.1f} s   wind {speed:3.1f} m/s   distance {dist[k]:4.1f} cm"
                              f"   lean {tilt[k]:4.1f}°", transform=ax.transAxes, fontsize=11)
                    ax.text2D(0.02, 0.90, "blue arrows = wind   orange = drone's up axis   drone drawn 4x bigger",
                              transform=ax.transAxes, fontsize=9, color="#52606d")
                    for c in cursors:
                        c.set_xdata([t[k], t[k]])
                    title.set_text(f"{CANDIDATES[name][4]}  |  {SCENARIOS[scenario]}")
                    writer.grab_frame()
            plt.close(fig)
            print("wrote", out, flush=True)


# ---------------------------------------------------------------- MuJoCo videos
def cmd_render(args):
    """Real MuJoCo replay of recorded flights: the drone model, its path, the target and the 10 cm zone, wind
    shown as particles carried by the air (they trace loops when the wind turns) and as arrows."""
    import os
    import subprocess
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    import mujoco
    from PIL import Image, ImageDraw, ImageFont
    scene = HERE.parent / "gpu_training" / "assets_mjx" / "bitcraze_crazyflie_2" / "scene.xml"
    model = mujoco.MjModel.from_xml_path(str(scene))
    target_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "target")
    if target_geom >= 0:
        model.geom_pos[target_geom] = TARGET
    W, H = 1280, 720
    model.vis.global_.offwidth, model.vis.global_.offheight = W, H
    renderer = mujoco.Renderer(model, H, W, max_geom=20000)
    data = mujoco.MjData(model)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22)
    small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
    vid_dir = OUT / "mujoco_videos" / args.folder
    vid_dir.mkdir(parents=True, exist_ok=True)

    def add(scn, kind, size, pos, rgba, mat=None):
        if scn.ngeom >= scn.maxgeom:
            return None
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, kind, np.asarray(size, np.float64), np.asarray(pos, np.float64),
                            (np.eye(3) if mat is None else mat).flatten(), np.asarray(rgba, np.float32))
        scn.ngeom += 1
        return g

    def arrow(scn, start, end, width, rgba):
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).flatten(),
                            np.asarray(rgba, np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, width, np.asarray(start, np.float64),
                             np.asarray(end, np.float64))
        scn.ngeom += 1

    for name in args.models:
        for scenario in args.scenarios:
            f = load_flight(name, scenario)
            if f is None:
                continue
            pos, quat, wind, alive = f["position"], f["quat"], f["wind"], f["alive"].astype(bool)
            n = len(pos)
            labels = f["labels"] if "labels" in f else np.array([""] * n)
            segment = f["segment"] if "segment" in f else np.zeros(n, int)
            fails = f["fails"] if "fails" in f else np.array([-1])
            shown = np.zeros(n, int)                          # after a crash, keep showing the last pose of the segment
            for k in range(n):
                seg_start = int(np.nonzero(segment == segment[k])[0][0])
                shown[k] = k if alive[k] else (shown[k - 1] if k > seg_start else k)
            dist = 100 * np.linalg.norm(pos - TARGET, axis=1)
            tilt = tilt_deg(quat)
            rng = np.random.default_rng(1)
            box = 0.6                                         # wind particles live in a 1.2 m cube around the target
            parts = TARGET + rng.uniform(-box, box, (140, 3)) * np.array([1, 1, 0.5])
            history = [parts.copy()]
            out = vid_dir / f"{name}__{scenario}.mp4"
            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                   "-r", "50", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out)]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            cam = mujoco.MjvCamera()
            look = pos[0].copy()
            phys = PHYSICS.get(scenario, {})
            extra = []
            if phys.get("lag"):
                extra.append(f"commands {20 * phys['lag']} ms late")
            if phys.get("mass", 1) != 1:
                extra.append(f"{round(100 * (phys['mass'] - 1))}% heavier")
            if phys.get("motor", 1) != 1:
                extra.append(f"{round(100 * (1 - phys['motor']))}% weaker motors")
            for k in range(n):
                s = shown[k]
                seg_start = int(np.nonzero(segment == segment[k])[0][0])
                data.qpos[:7] = np.concatenate([pos[s], quat[s]])
                mujoco.mj_forward(model, data)
                look += 0.08 * (0.5 * (pos[s] + TARGET) - look)     # smooth follow camera
                cam.lookat[:] = look
                cam.distance, cam.azimuth, cam.elevation = 0.8, 140.0 + 0.6 * k * DT * 6, -14.0
                renderer.update_scene(data, camera=cam)
                scn = renderer.scene
                add(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.10, 0, 0], TARGET, (0.15, 0.75, 0.3, 0.12))
                for j in range(max(seg_start, s - 300), s + 1, 3):     # the drone's path (last 6 s)
                    add(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.004, 0, 0], pos[j], (0.1, 0.35, 0.85, 0.85))
                wk = wind[k]
                speed = float(np.linalg.norm(wk))
                parts = parts + wk * DT * 0.35                     # particles drift with the wind (slowed 3x to see)
                low, high = TARGET - box * np.array([1, 1, 0.5]), TARGET + box * np.array([1, 1, 0.5])
                parts = low + np.mod(parts - low, high - low)
                history = (history + [parts.copy()])[-12:]
                if speed > 0.05:
                    for h, frame in enumerate(history):
                        alpha = 0.08 + 0.55 * (h + 1) / len(history)
                        for p in frame:
                            add(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.0035, 0, 0], p, (0.35, 0.6, 1.0, alpha))
                    d = wk / speed * min(0.05 + 0.025 * speed, 0.25)
                    for ang in np.linspace(0, 2 * np.pi, 8, endpoint=False):   # a ring of arrows around the target
                        base = TARGET + np.array([0.28 * np.cos(ang), 0.28 * np.sin(ang), 0.12])
                        arrow(scn, base, base + d, 0.008, (1.0, 0.85, 0.2, 0.95))
                img = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(img)
                draw.rectangle([0, 0, W, 86], fill=(255, 255, 255))
                draw.text((16, 8), f"{CANDIDATES[name][4]}  |  {DESCRIPTIONS[scenario]}", fill=(20, 30, 40), font=font)
                status = "within 10 cm" if dist[s] < 10 else "outside 10 cm"
                if not alive[k]:
                    status = "CRASHED"
                fail_k = int(fails[min(segment[k], len(fails) - 1)])
                if labels[k]:
                    extra = [labels[k]]
                if 0 <= fail_k <= k:
                    msg = (f"LIMIT REACHED: cannot hold 10 cm from {wind[fail_k, 0]:.1f} m/s" if scenario.startswith("wind_ramp")
                           else f"LIMIT REACHED with {labels[k]}")
                    draw.rectangle([W - 620, 96, W - 12, 136], fill=(197, 48, 48))
                    draw.text((W - 608, 104), msg, fill=(255, 255, 255), font=small)
                if labels[k] and k - seg_start < 60:          # announce each new segment for 1.2 s
                    draw.rectangle([W // 2 - 260, H // 2 - 40, W // 2 + 260, H // 2 + 20], fill=(23, 59, 87))
                    draw.text((W // 2 - 240, H // 2 - 28), f"Next: {labels[k]}", fill=(255, 255, 255), font=font)
                draw.text((16, 44), f"t = {k * DT:4.1f} s    wind {speed:3.1f} m/s    distance {dist[s]:5.1f} cm "
                                    f"({status})    lean {tilt[s]:4.1f}°" + ("    " + ", ".join(extra) if extra else ""),
                          fill=(31, 111, 139) if dist[s] < 10 else (192, 86, 33), font=small)
                draw.text((16, H - 30), "blue dots = air moving with the wind (slowed down 3x)   yellow arrows = wind "
                                        "direction   green ball = 10 cm zone   dark blue = path", fill=(240, 240, 240),
                          font=small)
                proc.stdin.write(np.asarray(img).tobytes())
            proc.stdin.close()
            proc.wait()
            print("wrote", out, flush=True)
    import sys as _sys
    _sys.stdout.flush()
    os._exit(0)                                               # skip the EGL clean-up, which crashes on this laptop


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("command", choices=["fly", "bench", "plot", "animate", "render", "limits"])
    p.add_argument("--models", nargs="+", default=list(CANDIDATES))
    p.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    p.add_argument("--calls", type=int, default=1000, help="bench: decisions to time per model")
    p.add_argument("--all-modes", action="store_true", help="bench: also time the modes too slow for a laptop")
    p.add_argument("--folder", default="", help="render: subfolder of mujoco_videos/ for the videos")
    a = p.parse_args()
    {"fly": cmd_fly, "bench": cmd_bench, "plot": cmd_plot, "animate": cmd_animate, "render": cmd_render, "limits": cmd_limits}[a.command](a)


if __name__ == "__main__":
    main()
