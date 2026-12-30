"""JanRT Upscalers: Kandinsky ImageSR 2.0 (our own node on ComfyUI's Kandinsky 5 layers), Steppe, Kandinsky VSR 2.0 and
ReCaVSR (pinned copies). No network access, no downloads, no update checks: weights are placed by hand."""
import logging

from .kandinsky_sr.nodes import NODE_CLASS_MAPPINGS as _K, NODE_DISPLAY_NAME_MAPPINGS as _KD
from .kandinsky_sr.register import register as _register_kandinsky_sr
from .winky.nodes import NODE_CLASS_MAPPINGS as _W, NODE_DISPLAY_NAME_MAPPINGS as _WD
from .steppe.nodes import NODE_CLASS_MAPPINGS as _S, NODE_DISPLAY_NAME_MAPPINGS as _SD

_register_kandinsky_sr()  # lets core Load Diffusion Model read Kandinsky ImageSR 2.0 (any shard, or one merged file)

NODE_CLASS_MAPPINGS = {**_K, **_S, **_W}
NODE_DISPLAY_NAME_MAPPINGS = {**_KD, **_SD, **_WD}

# Kandinsky ImageSR 2.0 Flash (v0.3.0): no node of ours, core Load Diffusion Model reads the files (kandinsky_flash/)
try:
    from .kandinsky_flash.register import register as _register_kandinsky_flash

    _register_kandinsky_flash()
except (ImportError, AttributeError) as e:
    logging.warning("JanRT Upscalers: Kandinsky ImageSR 2.0 Flash not registered (%s). It needs ComfyUI v0.50.0 or newer: "
                    "update ComfyUI and restart.", e)

# The video upscalers need a few packages ComfyUI may not have (requirements.txt): if one is missing, the image nodes
# above still load and the log says what to install.
try:
    from .kandinsky_vsr.nodes import NODE_CLASS_MAPPINGS as _V, NODE_DISPLAY_NAME_MAPPINGS as _VD
    from .kandinsky_vsr.register import register as _register_kandinsky_vsr

    _register_kandinsky_vsr()  # lets core Load Diffusion Model read the Kandinsky VSR DiT (other weights pass through)
    NODE_CLASS_MAPPINGS.update(_V)
    NODE_DISPLAY_NAME_MAPPINGS.update(_VD)
except ImportError as e:
    logging.warning("JanRT Upscalers: Kandinsky VSR nodes not loaded (%s). Run: pip install -r requirements.txt", e)

try:
    from .recavsr.nodes import ReCaVSRLoader, ReCaVSRUpscale

    for _n in (ReCaVSRLoader, ReCaVSRUpscale):
        _s = _n.GET_SCHEMA()
        NODE_CLASS_MAPPINGS[_s.node_id] = _n
        NODE_DISPLAY_NAME_MAPPINGS[_s.node_id] = _s.display_name
except ImportError as e:
    # ReCaVSR needs no extra package, only a recent ComfyUI: ComfyAttention arrived in v0.38.0, comfy-kitchen's
    # window_attention (kernels: fast) in v0.46.0. An older ComfyUI shows the two nodes as missing.
    logging.warning("JanRT Upscalers: ReCaVSR nodes not loaded (%s). They need ComfyUI v0.46.0 or newer: update ComfyUI "
                    "and restart.", e)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
