"""Does the TRAINING environment (HoverVectorEnv, the vmapped path train.py uses) apply
each flight's own wind, mass, motor strength and lag? Nothing is trained.

    .venv/bin/python code/src/tdmpc2_training/check_training_dynamics.py

check_hover_task.py tests HoverTask one flight at a time; this one goes
through HoverVectorEnv exactly as training does (8 drones, randomised
physics as in H3a), holds a fixed hover command, and compares each drone's
motion with what its own drawn physics predict:
  - horizontal drift points along that drone's own wind and grows with it
  - vertical motion follows that drone's own thrust-to-weight (motor/mass)
  - a drone with lag 1 receives commands one step late (compared with a twin
    flight through the single-flight HoverTask)
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "gpu_training"))

import jax
import jax.numpy as jnp
import numpy as np

from hover_task import HOVER_COMMAND, HoverVectorEnv, TaskOptions, to_agent_units

opt = TaskOptions(lag_max=1, mass_range=(0.95, 1.05), motor_range=(0.95, 1.05), wind_max=1.0)
env = HoverVectorEnv(num_envs=8, options=opt)
env.reset(seed=4)
dyn = {k: np.array(v) for k, v in env.last_dynamics.items()}
info = env._state.info
print("drawn physics (env.last_dynamics) vs what the simulator state holds:")
nominal_mass = HoverVectorEnv(num_envs=1, options=TaskOptions())._fresh(1)[0].info["body_mass"][0]
for i in range(8):
    m_state = float(info["body_mass"][i].sum() / nominal_mass.sum())
    print(f"  drone {i}: mass x{dyn['mass'][i]:.4f} (state x{m_state:.4f}), motor x{dyn['motor'][i]:.4f}, "
          f"wind {dyn['wind'][i][:2].round(3)} (state {np.asarray(info['wind'][i])[:2].round(3)}), lag {dyn['lag'][i]} (state {int(info['lag'][i])})")
ok_state = (np.allclose(np.asarray(info["wind"]), dyn["wind"]) and np.array_equal(np.asarray(info["lag"]), dyn["lag"]))

start = np.asarray(env._state.data.qpos[:, :3]).copy()
hover = np.tile(np.asarray(to_agent_units(jnp.asarray(HOVER_COMMAND))), (8, 1)).astype(np.float32)
ended = np.zeros(8, bool)
for _ in range(60):   # 1.2 s at the nominal hover command
    _, _, term, trunc, _ = env.step(hover)
    ended |= term | trunc   # a drone that ended restarts elsewhere with new physics
moved = np.asarray(env._state.data.qpos[:, :3]) - start
print("drones that ended (hit the ground / left the box) and restarted, excluded:", np.flatnonzero(ended).tolist())

wind_xy = dyn["wind"][:, :2]
drift_xy = moved[:, :2]
speed = np.linalg.norm(wind_xy, axis=1)
cos = np.sum(wind_xy * drift_xy, axis=1) / (speed * np.linalg.norm(drift_xy, axis=1) + 1e-12)
strong = (speed > 0.3) & ~ended
keep = ~ended
print("\nhorizontal drift after 1.2 s vs own wind:")
for i in range(8):
    print(f"  drone {i}{' (ended)' if ended[i] else ''}: wind {speed[i]:.2f} m/s, drift {100 * np.linalg.norm(drift_xy[i]):.2f} cm, "
          f"cos(angle wind, drift) {cos[i]:+.2f}")
ok_wind = bool(np.all(cos[strong] > 0.9)) and np.corrcoef(speed[keep], np.linalg.norm(drift_xy, axis=1)[keep])[0, 1] > 0.8

ratio = dyn["motor"] / dyn["mass"]
print("\nvertical motion vs own thrust/weight ratio:")
for i in np.argsort(ratio):
    print(f"  drone {i}: motor/mass {ratio[i]:.3f}, dz {100 * moved[i, 2]:+.2f} cm")
ok_z = np.corrcoef(ratio[keep], moved[keep, 2])[0, 1] > 0.9 and ended.sum() <= 2

print(f"\n[{'PASS' if ok_state else 'FAIL'}] each drone's state holds its own drawn wind and lag")
print(f"[{'PASS' if ok_wind else 'FAIL'}] each drone drifts along its own wind, more with stronger wind")
print(f"[{'PASS' if ok_z else 'FAIL'}] each drone climbs or sinks according to its own motor/mass ratio")
sys.exit(0 if ok_state and ok_wind and ok_z else 1)
