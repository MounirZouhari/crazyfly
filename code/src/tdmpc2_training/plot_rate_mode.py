"""Pictures of the simulated rate mode (rate_control.py). Nothing is trained.

From the repository root:

    .venv/bin/python code/src/tdmpc2_training/plot_rate_mode.py

outputs/batch3/analysis/rate_mode_steps.png
    body-rate step responses through the simulated firmware: roll for several
    motor lags and rate-loop strengths, and yaw (the firmware's yaw-angle loop)
outputs/batch3/analysis/rate_mode_pid_flight.png
    one flight of the cascaded PID baseline from an outside start: position,
    the four numbers that would be passed to cflib send_setpoint_manual
    (roll / pitch / yaw rate in deg/s, thrust %) and the four motor forces
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "gpu_training"))

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import rate_control as rc
from hover_task import HOVER_COMMAND, HoverTask, TaskOptions, nominal_dynamics, to_drone_units
from pid_baseline import CascadePID

OUT = Path("outputs/batch3/analysis")
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]   # dataviz skill slots 1-4, fixed order
DT = 0.02


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(color=GRID, linewidth=0.8)


def single(d):
    return {k: v[0] for k, v in d.items()}


def fly(commands, motor_tau=0.02, torque_scale=1.0):
    task = HoverTask(TaskOptions(control="rate"))
    s = jax.jit(task.init)(jax.random.PRNGKey(0), jnp.array([0.0, 0, 1]), jnp.array([0.0, 0, 1]),
                           single(nominal_dynamics(1, motor_tau=motor_tau, torque_scale=torque_scale)))
    step = jax.jit(task.step)
    w = []
    for c in commands:
        s = step(s, jnp.asarray(c, jnp.float32))
        w.append(np.asarray(s.data.qvel[3:6]))
    return np.array(w)


def step_figure():
    on, n = 20, 45
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    t = np.arange(1, n + 1) * DT * 1000

    def cmd(axis, on, n):
        c = np.tile(HOVER_COMMAND, (n, 1))
        c[5:5 + on, 1 + axis] = 0.5
        return c

    target = np.where((np.arange(n) >= 5) & (np.arange(n) < 5 + on), 1.0, 0.0)
    for ax, title, variants, key in [
        (axes[0], "Roll rate: motor lag", [0.01, 0.02, 0.05, 0.1], "motor_tau"),
        (axes[1], "Roll rate: loop strength", [0.5, 1.0, 2.0], "torque_scale")]:
        ax.step(t, target, where="pre", color=INK, lw=1.2, ls="--", label="command")
        for i, v in enumerate(variants):
            w = fly(cmd(0, on, n), **{key: v})
            lab = f"{v * 1000:.0f} ms" if key == "motor_tau" else f"x{v:g}"
            ax.plot(t, w[:, 0], color=PALETTE[i], lw=2, label=lab)
        ax.set_title(title, loc="left", color=INK)
        ax.set_xlabel("time (ms)", color=INK2)
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        style(ax)
    axes[0].set_ylabel("body rate (rad/s)", color=INK2)
    n2, on2 = 90, 60
    t2 = np.arange(1, n2 + 1) * DT * 1000
    w = fly(cmd(2, on2, n2))
    axes[2].step(t2, np.where((np.arange(n2) >= 5) & (np.arange(n2) < 5 + on2), 1.0, 0.0), where="pre",
                 color=INK, lw=1.2, ls="--", label="command")
    axes[2].plot(t2, w[:, 2], color=PALETTE[0], lw=2, label="yaw rate")
    axes[2].set_title("Yaw rate (firmware yaw-angle loop: slower)", loc="left", color=INK)
    axes[2].set_xlabel("time (ms)", color=INK2)
    axes[2].legend(frameon=False, fontsize=8, loc="upper right")
    style(axes[2])
    fig.suptitle("Simulated Crazyflie rate controller: the drone follows the commanded rotation speed",
                 x=0.01, ha="left", color=INK, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "rate_mode_steps.png", dpi=200)
    plt.close(fig)


def pid_figure():
    opt = TaskOptions(control="rate", history_len=5, obs_command="latest")
    task, pid = HoverTask(opt), CascadePID()
    start = jnp.array([1.2, -0.9, 0.4])
    s = jax.jit(task.init)(jax.random.PRNGKey(3), start, jnp.array([0.0, 0, 1]), single(nominal_dynamics(1)))
    step, act = jax.jit(task.step), jax.jit(pid.act)
    plan = (jnp.zeros((1, 1, 4)), jnp.zeros((1, 1, 4)))
    rec = {"pos": [], "args": [], "force": []}
    for _ in range(250):
        a, plan = act(s.obs[None], prev_plan=plan)
        c = np.asarray(to_drone_units(a))[0]
        rec["args"].append(rc.cflib_manual_args(c))
        s = step(s, jnp.asarray(c))
        rec["pos"].append(np.asarray(s.data.qpos[:3]))
        rec["force"].append(np.asarray(s.info["rate_ctl"]["force"]))
    pos, args, force = np.array(rec["pos"]), np.array(rec["args"]), np.array(rec["force"])
    t = np.arange(1, 251) * DT
    fig, axes = plt.subplots(4, 1, figsize=(8, 9), sharex=True)
    for i, (lab, tgt) in enumerate(zip("xyz", (0, 0, 1))):
        axes[0].plot(t, pos[:, i], color=PALETTE[i], lw=2, label=lab)
        axes[0].axhline(tgt, color=PALETTE[i], lw=1, ls=":")
    axes[0].set_ylabel("position (m)", color=INK2)
    sx, sy, sz = (float(v) for v in start)
    axes[0].set_title(f"Cascaded PID with rate commands, start ({sx:g}, {sy:g}, {sz:g}) -> (0, 0, 1)",
                      loc="left", color=INK)
    for i, lab in enumerate(["roll rate", "pitch rate", "yaw rate"]):
        axes[1].plot(t, args[:, i], color=PALETTE[i], lw=1.6, label=lab)
    axes[1].set_ylabel("cflib argument (deg/s)", color=INK2)
    axes[1].set_title("What the laptop would send: send_setpoint_manual(roll, pitch, yawrate, ...)",
                      loc="left", color=INK)
    axes[2].plot(t, args[:, 3], color=PALETTE[0], lw=2, label="thrust")
    axes[2].axhline(float(rc.cflib_manual_args(np.asarray(HOVER_COMMAND))[3]), color=INK2, lw=1, ls="--")
    axes[2].annotate("hover", (t[-1], float(rc.cflib_manual_args(np.asarray(HOVER_COMMAND))[3])),
                     color=INK2, fontsize=8, va="bottom", ha="right")
    axes[2].set_ylabel("thrust_percentage (%)", color=INK2)
    for i in range(4):
        axes[3].plot(t, force[:, i] * 1000, color=PALETTE[i], lw=1.4, label=f"M{i + 1}")
    axes[3].set_ylabel("motor force (mN)", color=INK2)
    axes[3].set_title("Inside the simulated drone: the firmware's motor mixer", loc="left", color=INK)
    axes[3].set_xlabel("time (s)", color=INK2)
    axes[0].legend(frameon=False, fontsize=8, loc="center right", ncol=1)
    for ax in axes[1:]:
        ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=4)
    for ax in axes:
        style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "rate_mode_pid_flight.png", dpi=200)
    plt.close(fig)
    return pos[-1]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
                         "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE})
    step_figure()
    end = pid_figure()
    print(f"wrote {OUT}/rate_mode_steps.png and rate_mode_pid_flight.png (PID ends at {np.round(end, 3)})")


if __name__ == "__main__":
    main()
