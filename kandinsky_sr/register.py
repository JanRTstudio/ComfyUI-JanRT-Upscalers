"""Make Kandinsky ImageSR 2.0 a ComfyUI model type (v0.2.3), so core Load Diffusion Model reads it from
models/diffusion_models and gives a MODEL:
  * a supported-model entry and a checkpoint detector (the tensors only ImageSR has: time_embed_table, xattn_bias_table);
  * Load Diffusion Model on any of the three released shards loads all three, after the pinned SHA-256 check;
  * a one-file transformer (the shards merged) loads like any core model.
Same pattern as kandinsky_vsr/register.py, with its own wrapper marker so the two stack.
"""

from functools import wraps

import torch

import comfy.latent_formats
import comfy.model_base
import comfy.model_detection
import comfy.sd
import comfy.supported_models
import comfy.supported_models_base

from . import weights
from .model import KandinskyImageSR

IMAGE_MODEL = "kandinsky_imagesr2"
_WRAPPER_MARKER = "_janrt_kandinsky_imagesr"
# The release keeps modulation in fp32 but runs it under bf16 autocast, which rounds it to bf16 on every call.
_MODULATION = "modulation.out_layer."


class ImageSRLatent(comfy.latent_formats.LatentFormat):
    """FLUX.1 VAE latent; the upscale node applies the 0.3611 scaling itself."""
    latent_channels = 16


def _unet(image_model=None, dtype=None, device=None, operations=None, **_):
    model = KandinskyImageSR(weights.RELEASE_CONFIG, operations, device=device, dtype=dtype)
    model.dtype = dtype  # BaseModel.get_dtype() reads it, as from core's own networks
    return model


class KandinskyImageSRModel(comfy.model_base.BaseModel):
    def __init__(self, model_config, model_type=comfy.model_base.ModelType.FLOW, device=None):
        super().__init__(model_config, model_type, device=device, unet_model=_unet)


class KandinskyImageSR2(comfy.supported_models_base.BASE):
    unet_config = {"image_model": IMAGE_MODEL}
    unet_extra_config = {}
    latent_format = ImageSRLatent
    supported_inference_dtypes = [torch.bfloat16, torch.float32]
    memory_usage_factor = 1.0

    def get_model(self, state_dict, prefix="", device=None):
        return KandinskyImageSRModel(self, device=device)

    def process_unet_state_dict(self, state_dict):
        if self.unet_config.get("dtype") == torch.bfloat16:
            return {k: v.to(torch.bfloat16) if _MODULATION in k else v for k, v in state_dict.items()}
        return state_dict


def is_imagesr(model_patcher):
    return isinstance(getattr(getattr(model_patcher, "model", None), "diffusion_model", None), KandinskyImageSR)


def release_mismatch(state_dict, prefix):
    """None if the tensors are the 4B 2.0 release's, else (found, expected). v0.2.4: Kandinsky ImageSR 2.0 Flash (2B)
    carries the same marker tensors; ComfyUI core loads it, so a file that isn't the 4B release goes back to core."""
    cfg = weights.RELEASE_CONFIG

    def shape(name):
        t = state_dict.get(prefix + name)
        return tuple(t.shape) if t is not None else None

    blocks = 0
    while f"{prefix}visual_transformer_blocks.{blocks}.xattn_bias_table" in state_dict:
        blocks += 1
    found = {"blocks": blocks, "time_embed_table": shape("time_embed_table"),
             "feed_forward": shape("visual_transformer_blocks.0.feed_forward.in_layer.weight")}
    expected = {"blocks": cfg["num_visual_blocks"], "time_embed_table": (len(cfg["baked_timesteps"]), cfg["time_dim"]),
                "feed_forward": (cfg["ff_dim"], cfg["model_dim"])}
    return None if found == expected else (found, expected)


def detect(state_dict, prefix):
    mismatch = release_mismatch(state_dict, prefix)
    if mismatch is not None:
        raise ValueError("Kandinsky ImageSR checkpoint does not match the 2.0 release: {} vs {}".format(*mismatch))
    return {"image_model": IMAGE_MODEL}


def _register_model(model_class):
    # A reloaded node pack creates a new class; replace the old entry in place.
    for i, model in enumerate(comfy.supported_models.models):
        if model.__module__ == model_class.__module__ and model.__name__ == model_class.__name__:
            comfy.supported_models.models[i] = model_class
            break
    else:
        comfy.supported_models.models.append(model_class)


def _is_installed(function):
    while function is not None:
        if getattr(function, _WRAPPER_MARKER, False) is True:
            return True
        function = getattr(function, "__wrapped__", None)
    return False


def _install(module, name, make_wrapper):
    current = getattr(module, name)
    if _is_installed(current):
        return
    wrapper = wraps(current)(make_wrapper(current))
    setattr(wrapper, _WRAPPER_MARKER, True)
    setattr(module, name, wrapper)


def _detector(current):
    def detect_unet_config(state_dict, key_prefix, *args, **kwargs):
        if all(key_prefix + k in state_dict for k in weights.MARKER_KEYS) and release_mismatch(state_dict, key_prefix) is None:
            return detect(state_dict, key_prefix)
        return current(state_dict, key_prefix, *args, **kwargs)

    return detect_unet_config


def _shard_loader(current):
    """Load Diffusion Model knows one file: on a released shard, read the whole release."""

    def load_diffusion_model(unet_path, model_options={}, disable_dynamic=False, **kwargs):
        folder = weights.shard_folder_of_file(unet_path)
        if folder is None:
            return current(unet_path, model_options, disable_dynamic, **kwargs)
        weights.verify(folder, "first load")
        model = comfy.sd.load_diffusion_model_state_dict(weights.load_state_dict(folder), model_options=model_options,
                                                         disable_dynamic=disable_dynamic)
        if model is None:
            raise RuntimeError(f"Kandinsky ImageSR shards in {folder} could not be loaded")
        model.cached_patcher_init = (comfy.sd.load_diffusion_model, (unet_path, model_options))
        return model

    return load_diffusion_model


def register():
    _register_model(KandinskyImageSR2)
    _install(comfy.model_detection, "detect_unet_config", _detector)
    _install(comfy.sd, "load_diffusion_model", _shard_loader)
