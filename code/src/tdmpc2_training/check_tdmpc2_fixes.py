"""Checks of the Batch 3 TD-MPC2 fixes (tdmpc2_jax/). Nothing is trained.

    .venv/bin/python code/src/tdmpc2_training/check_tdmpc2_fixes.py            # checks
    .venv/bin/python code/src/tdmpc2_training/check_tdmpc2_fixes.py --dump F   # fingerprint only

--dump writes a fingerprint (losses, actions and parameter sums after a few
updates and decisions from fixed keys) of the agent with every fix OFF; run it
on the old commit and on the new code (see the comparison at the end of the
checks) to show the default behaviour is unchanged bit for bit.

Checks with the fixes on:
1. Q(train=False) is the same for any dropout key; Q(train=True) is not.
2. official_entropy returns the pre-tanh Gaussian log-probability x action dim.
3. policy_adam_eps reaches the policy optimizer only.
4. An update with every fix on (incl. predict_continues) runs and is finite.
5. Learning-rate decay: schedule values, update counting, refusal without a run length.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import jax
import jax.numpy as jnp
import numpy as np
from hydra import compose, initialize_config_dir

from tdmpc2_jax.build import build_agent

OBS, ACT, H, B = 31, 4, 3, 64


def make(overrides=()):
    with initialize_config_dir(config_dir=str(HERE / "tdmpc2_jax"), version_base=None):
        cfg = compose(config_name="config_hover", overrides=list(overrides))
    return build_agent(cfg, observation=np.zeros((1, OBS), np.float32), action_dim=ACT,
                       model_key=jax.random.PRNGKey(0), encoder_key=jax.random.PRNGKey(1))


def batch(seed=0):
    # Same layout as SequentialReplayBuffer.sample(batch_size, horizon): (H, B, ...).
    r = np.random.default_rng(seed)
    term = np.zeros((H, B), bool); term[2, :5] = True
    trunc = np.zeros((H, B), bool); trunc[1, 5:9] = True
    return dict(observations=r.normal(size=(H, B, OBS)).astype(np.float32),
                actions=r.uniform(-1, 1, (H, B, ACT)).astype(np.float32),
                rewards=r.normal(0, 0.01, (H, B)).astype(np.float32),
                next_observations=r.normal(size=(H, B, OBS)).astype(np.float32),
                terminated=term, truncated=trunc)


def fingerprint(agent):
    out = {}
    key = jax.random.PRNGKey(42)
    for i in range(3):
        key, k = jax.random.split(key)
        agent, info = agent.update(**batch(i), key=k)
        for name, v in info.items():
            out[f"u{i}_{name}"] = np.asarray(v, np.float64).mean()
    leaves = jax.tree_util.tree_leaves(agent.model)
    out["param_sum"] = float(sum(np.asarray(x, np.float64).sum() for x in leaves if hasattr(x, "dtype") and x.dtype.kind == "f"))
    obs = np.random.default_rng(9).normal(size=(5, OBS)).astype(np.float32)
    a, plan = agent.act(obs, prev_plan=None, deterministic=False, train=True, key=jax.random.PRNGKey(3))
    out["act_train"] = np.asarray(a)
    a2, _ = agent.act(obs, prev_plan=None, deterministic=True, train=False, key=jax.random.PRNGKey(4))
    out["act_eval"] = np.asarray(a2)
    return out


p = argparse.ArgumentParser()
p.add_argument("--dump", default=None)
p.add_argument("--compare", nargs=2, default=None, help="two fingerprint files to compare")
args = p.parse_args()

if args.dump:
    np.savez(args.dump, **fingerprint(make()))
    print("saved", args.dump)
    sys.exit(0)
if args.compare:
    a, b = np.load(args.compare[0]), np.load(args.compare[1])
    diffs = {k: float(np.abs(a[k] - b[k]).max()) for k in a.files}
    worst = max(diffs.values())
    print(f"[{'PASS' if worst == 0 else 'FAIL'}] fixes off: old and new code give identical updates and actions "
          f"({len(diffs)} quantities, max difference {worst:.2e})")
    sys.exit(0 if worst == 0 else 1)

failures = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        failures.append(name)


agent = make(["tdmpc2.q_dropout_off=True", "tdmpc2.official_entropy=True", "world_model.policy_adam_eps=1e-5"])
m = agent.model
# A new value network outputs exactly 0 (its last layer starts at zero), so
# dropout cannot change it yet: perturb every weight first.
leaves, tree = jax.tree_util.tree_flatten(m.value_model.params)
keys = jax.random.split(jax.random.PRNGKey(11), len(leaves))
vparams = jax.tree_util.tree_unflatten(tree, [x + 0.1 * jax.random.normal(k, x.shape) for x, k in zip(leaves, keys)])
m = m.replace(value_model=m.value_model.replace(params=vparams))
z = jax.random.normal(jax.random.PRNGKey(5), (32, 128))
a = jax.random.uniform(jax.random.PRNGKey(6), (32, ACT), minval=-1, maxval=1)
q_off = [np.asarray(m.Q(z, a, m.value_model.params, jax.random.PRNGKey(k), train=False)[0]) for k in (1, 2)]
q_on = [np.asarray(m.Q(z, a, m.value_model.params, jax.random.PRNGKey(k), train=True)[0]) for k in (1, 2)]
check("Q(train=False) does not depend on the dropout key", np.array_equal(q_off[0], q_off[1]))
check("Q(train=True) does (dropout active)", not np.array_equal(q_on[0], q_on[1]),
      f"max diff {np.abs(q_on[0] - q_on[1]).max():.2e}")
check("ensemble members still differ", np.abs(q_off[0][0] - q_off[0][1]).max() > 0)

key = jax.random.PRNGKey(8)
act_o, mean_o, ls_o, lp_o = m.sample_actions(z, m.policy_model.params, official_entropy=True, key=key)
act_v, mean_v, ls_v, lp_v = m.sample_actions(z, m.policy_model.params, key=key)
mu, raw = jnp.split(m.policy_model.apply_fn({"params": m.policy_model.params}, z), 2, axis=-1)
eps = jax.random.normal(key, mu.shape)
gauss = -0.5 * jnp.sum(eps ** 2 + 2 * ls_v + jnp.log(2 * jnp.pi), axis=-1)
check("official_entropy: same actions as before", np.allclose(act_o, act_v) and np.allclose(mean_o, mean_v))
check("official_entropy: log-prob = pre-tanh Gaussian log-prob x action dim",
      np.allclose(lp_o, gauss * ACT, rtol=1e-5, atol=1e-4), f"max diff {np.abs(lp_o - gauss * ACT).max():.2e}")


def adam_eps(state_tx):
    # eps lives in the closure of the optax transform; probe it numerically:
    # with zero gradient history, an update of a tiny gradient g gives g/(|g|+eps).
    params = {"w": jnp.zeros(())}
    st = state_tx.init(params)
    upd, _ = state_tx.update({"w": jnp.asarray(1e-7)}, st, params)
    return float(upd["w"])


import optax
pol = adam_eps(m.policy_model.tx)
dyn = adam_eps(m.dynamics_model.tx)
ref5 = float(optax.adamw(3e-4, eps=1e-5).update({"w": jnp.asarray(1e-7)}, optax.adamw(3e-4, eps=1e-5).init({"w": jnp.zeros(())}), {"w": jnp.zeros(())})[0]["w"])
ref8 = float(optax.adamw(3e-4).update({"w": jnp.asarray(1e-7)}, optax.adamw(3e-4).init({"w": jnp.zeros(())}), {"w": jnp.zeros(())})[0]["w"])
check("policy optimizer uses eps 1e-5, dynamics keeps 1e-8",
      np.isclose(pol, ref5, rtol=1e-3) and np.isclose(dyn, ref8, rtol=1e-3), f"policy step {pol:.3e}, dynamics {dyn:.3e}")

full = make(["tdmpc2.q_dropout_off=True", "tdmpc2.official_entropy=True", "world_model.policy_adam_eps=1e-5",
             "world_model.predict_continues=True", "tdmpc2.continue_loss_scale=1.0"])
fp = fingerprint(full)
check("every fix on (incl. crash prediction): updates and actions are finite",
      all(np.all(np.isfinite(v)) for v in fp.values()), f"continue loss {fp.get('u2_continue_loss', float('nan')):.3f}")

# 5. Learning-rate decay late in training
from tdmpc2_jax.common.schedule import learning_rate, total_updates
from omegaconf import OmegaConf
f = learning_rate(3e-4, True, 1000, 0.5, 0.1)
vals = [float(f(c)) for c in (0, 499, 500, 750, 1000, 5000)]
check("lr schedule: constant to half-way, cosine to 10% at the end, then flat",
      np.allclose(vals, [3e-4, 3e-4, 3e-4, 3e-4 * 0.55, 3e-5, 3e-5], rtol=1e-5), str(["%.2e" % v for v in vals]))
check("lr schedule off returns the plain float (old optimizer unchanged)", learning_rate(3e-4, False) == 3e-4)
c16 = OmegaConf.create({"env": {"num_envs": 16, "utd_ratio": 1.0}, "seed_steps": 512, "seed_updates": 100})
c1 = OmegaConf.create({"env": {"num_envs": 1, "utd_ratio": 1.0}, "seed_steps": 500, "seed_updates": 100})
check("update count: 16 drones utd 1 and 1 drone make the same number of updates",
      total_updates(c16, 1_000_000) == 100 + (1_000_000 - 512) // 16 * 16 and total_updates(c1, 1_000_000) == 100 + 999_500,
      f"{total_updates(c16, 1_000_000)} vs {total_updates(c1, 1_000_000)}")
dec = make(["world_model.lr_decay=True", "world_model.lr_decay_total_steps=1000", "seed_steps=100", "seed_updates=10"])
fpd = fingerprint(dec)
check("agent with lr decay builds and updates (finite)", all(np.all(np.isfinite(v)) for v in fpd.values()))
try:
    make(["world_model.lr_decay=True"])
    check("lr decay without a run length is refused", False)
except ValueError:
    check("lr decay without a run length is refused", True)

print(f"\n{len(failures)} check(s) failed: {failures}" if failures else "\nAll checks passed.")
sys.exit(1 if failures else 0)
