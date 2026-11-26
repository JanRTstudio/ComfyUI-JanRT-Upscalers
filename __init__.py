"""JanRT Upscalers: Kandinsky ImageSR 2.0 (our own node on ComfyUI's Kandinsky 5 layers) and Steppe (pinned copy).
No network access, no downloads, no update checks: weights are placed by hand and checked against pinned SHA-256."""

from .kandinsky_sr.nodes import NODE_CLASS_MAPPINGS as _K, NODE_DISPLAY_NAME_MAPPINGS as _KD
from .steppe.nodes import NODE_CLASS_MAPPINGS as _S, NODE_DISPLAY_NAME_MAPPINGS as _SD

NODE_CLASS_MAPPINGS = {**_K, **_S}
NODE_DISPLAY_NAME_MAPPINGS = {**_KD, **_SD}
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
