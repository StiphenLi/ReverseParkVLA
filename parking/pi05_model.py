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
from openpi.policies.libero_policy import LiberoInputs, _parse_image


@dataclasses.dataclass(frozen=True)
class SurroundInputs(LiberoInputs):
    def __call__(self, data):
        inputs = super().__call__(data)
        inputs["image"]["right_wrist_0_rgb"] = _parse_image(data["observation/lateral_image"])
        inputs["image_mask"]["right_wrist_0_rgb"] = True
        return inputs


@dataclasses.dataclass(frozen=True)
class ParkingDataConfig(LeRobotLiberoDataConfig):
    def create(self, assets_dirs, model_config):
        config = super().create(assets_dirs, model_config)
        repack, = config.repack_transforms.inputs
        repack = dataclasses.replace(repack, structure={
            **repack.structure, "observation/lateral_image": "lateral_image",
        })
        return dataclasses.replace(
            config,
            repack_transforms=transforms.Group(inputs=[repack]),
            data_transforms=transforms.Group(
                inputs=[SurroundInputs(model_config.model_type)], outputs=[ParkingOutputs()]
            ),
        )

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


@dataclasses.dataclass(frozen=True)
class FrozenBaseLoader:
    """Restore the frozen base directly in the dtype used by LoRA training."""

    params_path: str

    def load(self, params):
        import numpy as np
        import itertools
        import logging
        from flax import traverse_util
        import tensorstore as ts
        from openpi.training import weight_loaders

        # A parallel Orbax restore can exceed the RAM available under WSL.
        # Read the published pi05_base OCDBT/Zarr arrays one chunk at a time.
        store = ts.KvStore.open({
            "driver": "ocdbt",
            "base": {"driver": "file", "path": self.params_path + "/"},
        }).result()
        expected = traverse_util.flatten_dict(params)
        loaded = {}
        for key in sorted(store.list().result()):
            if not key.endswith(b"/.zarray"):
                continue
            name = key.decode().removesuffix("/.zarray")
            parts = tuple(name.split("."))
            if parts[0] != "params" or parts[1:] not in expected:
                raise ValueError(f"Unexpected pi05_base array: {name}")
            path = parts[1:]
            ref = expected[path]
            array = ts.open({"driver": "zarr", "path": name, "kvstore": store.spec().to_json()}, open=True).result()
            if array.shape != ref.shape:
                raise ValueError(f"Shape mismatch for {name}: {array.shape} vs {ref.shape}")
            value = np.empty(ref.shape, dtype=ref.dtype)
            chunks = array.chunk_layout.read_chunk.shape
            starts = [range(0, n, stride) for n, stride in zip(array.shape, chunks)]
            for start in itertools.product(*starts):
                region = tuple(slice(i, min(i + stride, n)) for i, stride, n in zip(start, chunks, array.shape))
                value[region] = array[region].read().result()
            loaded[path] = value
            logging.info("Loaded %s as %s", name, value.dtype)
        return weight_loaders._merge_params(traverse_util.unflatten_dict(loaded), params, missing_regex=".*lora.*")
