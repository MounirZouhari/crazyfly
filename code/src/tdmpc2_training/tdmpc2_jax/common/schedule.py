"""Batch 3: optional learning-rate decay late in training.

With decay off the plain float learning rate is returned, so optax builds
exactly the optimizer it built before (old runs are unchanged bit for bit).
With decay on: constant until start_fraction of the run's learning updates,
then a cosine glide to final_fraction of the base rate at the end of the run.
Counted in optimizer updates (one per TDMPC2.update call).
"""
import math

import jax.numpy as jnp


def total_updates(cfg, total_env_steps):
  """Learning updates a run of total_env_steps makes (train.py's loop)."""
  env = cfg['env']
  n = int(env.get('num_envs', 1))
  utd = float(env.get('utd_ratio', 1.0))
  seed_steps = int(cfg.get('seed_steps', 2500 * n * utd))
  seed_updates = int(cfg.get('seed_updates', seed_steps))
  loops = max(0, (int(total_env_steps) - seed_steps) // n)
  return seed_updates + loops * max(1, int(n * utd))


def learning_rate(base_lr, decay=False, total=None, start_fraction=0.5, final_fraction=0.1):
  if not decay:
    return base_lr
  if not total or total <= 0:
    raise ValueError('lr decay needs the total number of learning updates')
  start = start_fraction * total
  span = max(total - start, 1.0)

  def schedule(count):
    frac = jnp.clip((count - start) / span, 0.0, 1.0)
    return base_lr * (final_fraction + (1 - final_fraction) * 0.5 * (1 + jnp.cos(math.pi * frac)))
  return schedule
