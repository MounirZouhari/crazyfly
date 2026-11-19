import copy
from functools import partial
from typing import Dict, Tuple, Callable
import flax.linen as nn
from flax.training.train_state import TrainState
from flax import struct
import numpy as np
from numpy.typing import ArrayLike
from tdmpc2_jax.networks import NormedLinear
from tdmpc2_jax.common.activations import mish, simnorm
from tdmpc2_jax.common.schedule import learning_rate as lr_schedule
from jaxtyping import PRNGKeyArray
import jax
import jax.numpy as jnp
import optax
from tdmpc2_jax.networks import Ensemble
from tdmpc2_jax.common.util import symlog, two_hot_inv


class WorldModel(struct.PyTreeNode):
  # Models
  encoder: TrainState
  dynamics_model: TrainState
  reward_model: TrainState
  policy_model: TrainState
  value_model: TrainState
  target_value_model: TrainState
  continue_model: TrainState
  # Spaces
  action_dim: int = struct.field(pytree_node=False)
  # Architecture
  latent_dim: int = struct.field(pytree_node=False)
  simnorm_dim: int = struct.field(pytree_node=False)
  num_value_nets: int = struct.field(pytree_node=False)
  num_bins: int = struct.field(pytree_node=False)
  symlog_min: float
  symlog_max: float
  predict_continues: bool = struct.field(pytree_node=False)
  # Batch 3: the value ensemble's forward pass with dropout removed, applied to
  # the SAME parameters (dropout has none, so the parameter tree is identical).
  # Used by Q(train=False). Needed because Ensemble's nn.vmap drops keyword
  # arguments, so a train=False flag never reached the dropout layer.
  value_eval_apply_fn: Callable = struct.field(pytree_node=False, default=None)

  @classmethod
  def create(cls,
             # Spaces
             action_dim: int,
             # Encoder module
             encoder: TrainState,
             # World model
             latent_dim: int,
             value_dropout: float,
             num_value_nets: int,
             num_bins: int,
             symlog_min: float,
             symlog_max: float,
             simnorm_dim: int,
             predict_continues: bool,
             # Optimization
             learning_rate: float,
             max_grad_norm: float = 20,
             # Batch 3 fix (official TD-MPC2 uses Adam eps 1e-5 for the policy;
             # upstream tdmpc2-jax used optax's default 1e-8). Default keeps old runs.
             policy_adam_eps: float = 1e-8,
             # Batch 3: learning-rate decay late in training (common/schedule.py).
             # lr_decay_updates is filled in by build_agent; off by default.
             lr_decay: bool = False,
             lr_decay_total_steps: int = None,
             lr_decay_start: float = 0.5,
             lr_decay_final: float = 0.1,
             lr_decay_updates: int = None,
             # Misc
             tabulate: bool = False,
             dtype: jnp.dtype = jnp.float32,
             *,
             key: PRNGKeyArray,
             ):
    dynamics_key, reward_key, value_key, policy_key, continue_key = jax.random.split(
        key, 5)
    learning_rate = lr_schedule(learning_rate, lr_decay, lr_decay_updates,
                                lr_decay_start, lr_decay_final)

    # Latent forward dynamics model
    dynamics_module = nn.Sequential([
        NormedLinear(latent_dim, activation=mish, dtype=dtype),
        NormedLinear(latent_dim, activation=mish, dtype=dtype),
        NormedLinear(latent_dim, activation=None, dtype=dtype)
    ])
    dynamics_model = TrainState.create(
        apply_fn=dynamics_module.apply,
        params=dynamics_module.init(
            dynamics_key, jnp.zeros(latent_dim + action_dim))['params'],
        tx=optax.chain(
            optax.zero_nans(),
            optax.clip_by_global_norm(max_grad_norm),
            optax.adamw(learning_rate),
        )
    )

    # Transition reward model
    reward_module = nn.Sequential([
        NormedLinear(latent_dim, activation=mish, dtype=dtype),
        NormedLinear(latent_dim, activation=mish, dtype=dtype),
        nn.Dense(num_bins, kernel_init=nn.initializers.zeros)
    ])
    reward_model = TrainState.create(
        apply_fn=reward_module.apply,
        params=reward_module.init(
            reward_key, jnp.zeros(latent_dim + action_dim))['params'],
        tx=optax.chain(
            optax.zero_nans(),
            optax.clip_by_global_norm(max_grad_norm),
            optax.adamw(learning_rate),
        )
    )

    # Policy model
    policy_module = nn.Sequential([
        NormedLinear(latent_dim, activation=mish, dtype=dtype),
        NormedLinear(latent_dim, activation=mish, dtype=dtype),
        nn.Dense(2*action_dim,
                 kernel_init=nn.initializers.truncated_normal(0.02))
    ])
    policy_model = TrainState.create(
        apply_fn=policy_module.apply,
        params=policy_module.init(policy_key, jnp.zeros(latent_dim))['params'],
        tx=optax.chain(
            optax.zero_nans(),
            optax.clip_by_global_norm(max_grad_norm),
            optax.adamw(learning_rate, eps=policy_adam_eps),
        )
    )

    # Return/value model (ensemble)
    value_param_key, value_dropout_key = jax.random.split(value_key)
    value_base = partial(nn.Sequential, [
        NormedLinear(latent_dim, activation=mish,
                     dropout_rate=value_dropout, dtype=dtype),
        NormedLinear(latent_dim, activation=mish, dtype=dtype),
        nn.Dense(num_bins, kernel_init=nn.initializers.zeros)
    ])
    value_ensemble = Ensemble(value_base, num=num_value_nets)
    value_ensemble_eval = Ensemble(partial(nn.Sequential, [
        NormedLinear(latent_dim, activation=mish, dropout_rate=None, dtype=dtype),
        NormedLinear(latent_dim, activation=mish, dtype=dtype),
        nn.Dense(num_bins, kernel_init=nn.initializers.zeros)
    ]), num=num_value_nets)
    value_model = TrainState.create(
        apply_fn=value_ensemble.apply,
        params=value_ensemble.init(
            {'params': value_param_key, 'dropout': value_dropout_key},
            jnp.zeros(latent_dim + action_dim))['params'],
        tx=optax.chain(
            optax.zero_nans(),
            optax.clip_by_global_norm(max_grad_norm),
            optax.adamw(learning_rate),
        )
    )
    target_value_model = TrainState.create(
        apply_fn=value_ensemble.apply,
        params=copy.deepcopy(value_model.params),
        tx=optax.GradientTransformation(lambda _: None, lambda _: None))

    if predict_continues:
      continue_module = nn.Sequential([
          NormedLinear(latent_dim, activation=mish, dtype=dtype),
          NormedLinear(latent_dim, activation=mish, dtype=dtype),
          nn.Dense(1, kernel_init=nn.initializers.zeros)
      ])
      continue_model = TrainState.create(
          apply_fn=continue_module.apply,
          params=continue_module.init(
              continue_key, jnp.zeros(latent_dim))['params'],
          tx=optax.chain(
              optax.zero_nans(),
              optax.clip_by_global_norm(max_grad_norm),
              optax.adamw(learning_rate),
          )
      )
    else:
      continue_model = None

    if tabulate:
      print("Dynamics Model")
      print("--------------")
      print(
          dynamics_module.tabulate(
              jax.random.key(0),
              jnp.ones(latent_dim + action_dim),
              compute_flops=True
          )
      )

      print("Reward Model")
      print("------------")
      print(
          reward_module.tabulate(
              jax.random.key(0),
              jnp.ones(latent_dim + action_dim),
              compute_flops=True
          )
      )

      print("Policy Model")
      print("------------")
      print(
          policy_module.tabulate(
              jax.random.key(0), jnp.ones(latent_dim), compute_flops=True
          )
      )

      print("Value Model")
      print("-----------")
      value_param_key, value_dropout_key = jax.random.split(value_key)
      print(
          value_ensemble.tabulate(
              {'params': value_param_key, 'dropout': value_dropout_key},
              jnp.ones(latent_dim + action_dim),
              compute_flops=True
          )
      )

      if predict_continues:
        print("Continue Model")
        print("--------------")
        print(
            continue_module.tabulate(
                jax.random.key(0), jnp.ones(latent_dim), compute_flops=True
            )
        )

    return cls(
        # Spaces
        action_dim=action_dim,
        # Models
        encoder=encoder,
        dynamics_model=dynamics_model,
        reward_model=reward_model,
        policy_model=policy_model,
        value_model=value_model,
        target_value_model=target_value_model,
        continue_model=continue_model,
        # Architecture
        latent_dim=latent_dim,
        simnorm_dim=simnorm_dim,
        num_value_nets=num_value_nets,
        num_bins=num_bins,
        symlog_min=float(symlog_min),
        symlog_max=float(symlog_max),
        predict_continues=predict_continues,
        value_eval_apply_fn=value_ensemble_eval.apply,
    )

  @jax.jit
  def encode(self, obs: np.ndarray, params: Dict, key: PRNGKeyArray) -> jax.Array:
    z = self.encoder.apply_fn(
        {'params': params}, obs, rngs={'dropout': key}
    ).astype(jnp.float32)
    return simnorm(z, simplex_dim=self.simnorm_dim)

  @jax.jit
  def next(self, z: jax.Array, a: jax.Array, params: Dict) -> jax.Array:
    z = self.dynamics_model.apply_fn(
        {'params': params}, jnp.concatenate([z, a], axis=-1)
    ).astype(jnp.float32)
    return simnorm(z, simplex_dim=self.simnorm_dim)

  @jax.jit
  def reward(self, z: jax.Array, a: jax.Array, params: Dict
             ) -> Tuple[jax.Array, jax.Array]:
    z = jnp.concatenate([z, a], axis=-1)
    logits = self.reward_model.apply_fn(
        {'params': params}, z
    ).astype(jnp.float32)
    reward = two_hot_inv(
        logits, self.symlog_min, self.symlog_max, self.num_bins
    )
    return reward, logits

  @partial(jax.jit, static_argnames=('deterministic', 'official_entropy'))
  def sample_actions(self,
                     z: jax.Array,
                     params: Dict,
                     deterministic: bool = False,
                     min_log_std: float = -10,
                     max_log_std: float = 2,
                     official_entropy: bool = False,
                     *,
                     key: PRNGKeyArray
                     ) -> Tuple[jax.Array, ...]:
    # Chunk the policy model output to get mean and logstd
    mean, log_std = jnp.split(
        self.policy_model.apply_fn({'params': params}, z).astype(jnp.float32), 2, axis=-1
    )
    log_std = min_log_std + 0.5 * \
        (max_log_std - min_log_std) * (jnp.tanh(log_std) + 1)

    if deterministic:
      action = mean
    else:
      action = mean + jnp.exp(log_std) * jax.random.normal(key, mean.shape)
    log_probs = -0.5 * jnp.sum(
        ((action - mean) / jnp.exp(log_std)) ** 2
        + 2 * log_std + jnp.log(2 * jnp.pi), axis=-1
    )

    if official_entropy:
      # Batch 3 fix: the official TD-MPC2 policy loss uses the Gaussian
      # log-probability BEFORE the tanh squashing, times the action dimension
      # (world_model.pi, "scaled_entropy"). Returned in place of log_probs.
      mean, action = jnp.tanh(mean), jnp.tanh(action)
      return action, mean, log_std, log_probs * mean.shape[-1]

    # Squash tanh
    log_probs -= jnp.sum(
        (2 * (jnp.log(2) - action - jax.nn.softplus(-2 * action))), axis=-1
    )
    mean = jnp.tanh(mean)
    action = jnp.tanh(action)
    return action, mean, log_std, log_probs

  @partial(jax.jit, static_argnames=('train',))
  def Q(self, z: jax.Array, a: jax.Array, params: Dict, key: PRNGKeyArray,
        train: bool = True) -> Tuple[jax.Array, jax.Array]:
    # train=False switches the value networks' dropout off (Batch 3 fix: the
    # official TD-MPC2 computes TD targets and plans with dropout off).
    z = jnp.concatenate([z, a], axis=-1)
    if train:
      logits = self.value_model.apply_fn(
          {'params': params}, z, rngs={'dropout': key}
      ).astype(jnp.float32)
    else:
      logits = self.value_eval_apply_fn({'params': params}, z).astype(jnp.float32)

    Q = two_hot_inv(logits, self.symlog_min, self.symlog_max, self.num_bins)
    return Q, logits
