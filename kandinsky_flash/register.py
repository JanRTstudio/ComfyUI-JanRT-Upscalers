"""Let core Load Diffusion Model read Kandinsky ImageSR 2.0 Flash (bf16, INT8 and W4A8 files), until ComfyUI does it itself.

Everything else in the workflow is ComfyUI's own (scheduler, sampler, VAE). ComfyUI's detector always runs first: once a
release knows Flash (pull request #18580), its answer is used and this code does nothing, so workflows keep working."""
import logging
from functools import wraps

import comfy.ldm.kandinsky5.model
import comfy.model_base
import comfy.model_detection
import comfy.supported_models

from .model import BRIDGE_BLOCK, KandinskyFlash

IMAGE_MODEL = "kandinsky_imagesr2_flash"
FLASH_KEYS = ("visual_transformer_blocks.0.self_attention.qkv.weight", "visual_transformer_blocks.0.visual_modulation_table",
              "visual_embeddings.in_layer.bias", "bridge.weight", "bridge_bias")
# What a ComfyUI without Flash answers for a Flash file: the 4B's fields, with the 4B's fixed block shape. Anything more
# (or another model name) means that ComfyUI knows Flash.
_CORE_4B_FIELDS = {"image_model", "use_text", "model_dim", "ff_dim", "num_visual_blocks"}
_MARKER = "_janrt_kandinsky_flash"
log = logging.getLogger("JanRT.KandinskyFlash")


class FlashModel(comfy.model_base.KandinskyImageSR):
    def __init__(self, model_config, model_type=comfy.model_base.ModelType.FLOW_NOISY_LATENT, device=None):
        comfy.model_base.BaseModel.__init__(self, model_config, model_type, device=device, unet_model=KandinskyFlash)


class KandinskyImageSRFlash(comfy.supported_models.KandinskyImageSR):
    unet_config = {"image_model": IMAGE_MODEL}

    def get_model(self, state_dict, prefix="", device=None):
        return FlashModel(self, device=device)


def flash_config(state_dict, prefix):
    head_dim = sum(comfy.supported_models.KandinskyImageSR.unet_extra_config["axes_dims"])
    layout = []  # Flash prunes attention heads and feed-forward channels per block
    while (block := f"{prefix}visual_transformer_blocks.{len(layout)}.") + "self_attention.qkv.weight" in state_dict:
        qkv = state_dict[block + "self_attention.qkv.weight"].shape[0]
        ff = state_dict.get(block + "feed_forward.in_layer.weight")
        if ff is None or qkv == 0 or qkv % (3 * head_dim):
            return None
        layout.append((qkv // 3, ff.shape[0]))
    if len(layout) <= BRIDGE_BLOCK:
        return None
    return {"image_model": IMAGE_MODEL, "model_dim": state_dict[prefix + "visual_embeddings.in_layer.bias"].shape[0],
            "flash_layout": layout}


def core_knows_flash(config):
    return config is not None and (config.get("image_model") != "kandinsky5" or not set(config) <= _CORE_4B_FIELDS)


def _wrap(current):
    @wraps(current)
    def detect_unet_config(state_dict, key_prefix, *args, **kwargs):
        config = current(state_dict, key_prefix, *args, **kwargs)
        if all(key_prefix + k in state_dict for k in FLASH_KEYS) and not core_knows_flash(config):
            ours = flash_config(state_dict, key_prefix)
            if ours is not None:
                log.info("Kandinsky ImageSR 2.0 Flash: loaded by ComfyUI-JanRT-Upscalers")
                return ours
        return config

    setattr(detect_unet_config, _MARKER, True)
    return detect_unet_config


def register():
    if not hasattr(comfy.supported_models, "KandinskyImageSR"):
        log.warning("Kandinsky ImageSR 2.0 Flash needs ComfyUI v0.50.0 or newer: update ComfyUI and restart.")
        return
    f = comfy.model_detection.detect_unet_config
    while f is not None:
        if getattr(f, _MARKER, False):
            return
        f = getattr(f, "__wrapped__", None)
    comfy.supported_models.models.append(KandinskyImageSRFlash)
    comfy.model_detection.detect_unet_config = _wrap(comfy.model_detection.detect_unet_config)
