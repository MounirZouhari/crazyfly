"""Build an untrained TD-MPC2 agent from a Hydra config.

Training and evaluation both call this, so a checkpoint is always restored
into exactly the network shapes it was saved from.
"""
import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState

from tdmpc2_jax.common.activations import mish
from tdmpc2_jax.networks import NormedLinear
from tdmpc2_jax.tdmpc2 import TDMPC2
from tdmpc2_jax.world_model import WorldModel
from tdmpc2_jax.common.schedule import learning_rate as lr_schedule


def build_agent(cfg, observation, action_dim, model_key, encoder_key):
  encoder_config = cfg['encoder']
  model_config = dict(cfg['world_model'])
  # Batch 3: learning-rate decay late in training (off by default). The
  # schedule counts learning updates, worked out from the run's total length
  # (lr_decay_total_steps, not max_steps: a run may be split into pieces).
  if model_config.get('lr_decay'):
    from tdmpc2_jax.common.schedule import total_updates
    if not model_config.get('lr_decay_total_steps'):
      raise ValueError('world_model.lr_decay needs world_model.lr_decay_total_steps')
    model_config['lr_decay_updates'] = total_updates(cfg, model_config['lr_decay_total_steps'])
  tdmpc_config = dict(cfg['tdmpc2'])
  dtype = jnp.dtype(model_config['dtype'])

  encoder_module = nn.Sequential(
      [
          NormedLinear(
              encoder_config.encoder_dim, activation=mish, dtype=dtype
          )
          for _ in range(encoder_config.num_encoder_layers-1)
      ] + [
          NormedLinear(
              model_config['latent_dim'], activation=None, dtype=dtype
          )
      ]
  )

  if encoder_config.tabulate:
    print("Encoder")
    print("--------------")
    print(
        encoder_module.tabulate(
            jax.random.key(0), observation, compute_flops=True
        )
    )

  encoder = TrainState.create(
      apply_fn=encoder_module.apply,
      params=encoder_module.init(encoder_key, observation)['params'],
      tx=optax.chain(
          optax.zero_nans(),
          optax.clip_by_global_norm(model_config['max_grad_norm']),
          optax.adam(lr_schedule(
              encoder_config.learning_rate, bool(model_config.get('lr_decay')),
              model_config.get('lr_decay_updates'), model_config.get('lr_decay_start', 0.5),
              model_config.get('lr_decay_final', 0.1))),
      )
  )

  model = WorldModel.create(
      action_dim=int(action_dim),
      encoder=encoder,
      **model_config,
      key=model_key
  )
  if model.action_dim >= 20:
    tdmpc_config['mppi_iterations'] += 2

  return TDMPC2.create(world_model=model, **tdmpc_config)
