"""Parking-specific JAX objective, adapted from Physical Intelligence openpi (Apache 2.0).
See vendor/openpi/LICENSE and vendor/openpi/src/openpi/models/pi0.py for upstream.
"""
import dataclasses

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from openpi.models import model as base_model
from openpi.models.pi0 import Pi0, make_attn_mask
from openpi.models.pi0_config import Pi0Config
from openpi.training.config import LeRobotLiberoDataConfig
from openpi import transforms
from parking.visual_data import ParkingOutputs


@dataclasses.dataclass(frozen=True)
class ParkingDataConfig(LeRobotLiberoDataConfig):
    def create(self, assets_dirs, model_config):
        config = super().create(assets_dirs, model_config)
        return dataclasses.replace(config, data_transforms=transforms.Group(
            inputs=config.data_transforms.inputs, outputs=[ParkingOutputs()]))

@dataclasses.dataclass(frozen=True)
class ParkingConfig(Pi0Config):
    def create(self, rng):
        return ParkingPolicy(self, rngs=nnx.Rngs(rng))

class ParkingPolicy(Pi0):
    def compute_loss(self, rng, observation, actions, *, train=False):
        prep_key, noise_key, time_key = jax.random.split(rng, 3)
        observation = base_model.preprocess_observation(prep_key, observation, train=train)
        noise = jax.random.normal(noise_key, actions.shape)
        time = jax.random.beta(time_key, 1.5, 1, actions.shape[:-2]) * .999 + .001
        t = time[..., None, None]
        noisy_actions = t * noise + (1-t) * actions
        prefix, prefix_mask, prefix_ar = self.embed_prefix(observation)
        suffix, suffix_mask, suffix_ar, condition = self.embed_suffix(observation, noisy_actions, time)
        valid = jnp.concatenate((prefix_mask, suffix_mask), axis=1)
        causal = jnp.concatenate((prefix_ar, suffix_ar), axis=0)
        (_, decoded), _ = self.PaliGemma.llm(
            [prefix, suffix], mask=make_attn_mask(valid, causal),
            positions=jnp.cumsum(valid, axis=1)-1, adarms_cond=[None, condition])
        velocity = self.action_out_proj(decoded[:, -self.action_horizon:])
        # The pretrained head has 32 channels. Only steering and signed speed are labelled.
        return jnp.mean(jnp.square(velocity[..., :2] - (noise-actions)[..., :2]), axis=-1)
