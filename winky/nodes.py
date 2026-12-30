"""ComfyUI nodes for WinkyUpscaler 2 (WinkyNet) 4x image super-resolution.

WinkyNet and the fused weights come from WinkyUpscaler 2
(https://github.com/zyromay/WinkyUpscaler-2, Apache-2.0, Copyright 2026
Luca Castelli / https://getwinky.me). See NOTICE.
"""
from __future__ import annotations

import hashlib
import os

import torch
from safetensors.torch import load_file

import comfy.model_management as mm
import comfy.utils
import folder_paths

from .winkynet import WinkyNet

# JanRT: the author's files, downloaded by hand into ComfyUI/models/upscale_models (subfolders work too)
FOLDER = "upscale_models"
URL = "https://github.com/zyromay/WinkyUpscaler-2/releases/download/v2.0/"
SCALE = 4

MODEL_SPECS = {
    "Detailed": {
        "file": "WinkyUpscaler2-Detailed_x4.safetensors",
        "sha256": "fca51d75519d6b6650bdc26cc549805d29e6c6a1a63ad9909a53a052c814b231",
        "config": {"dim": 192, "blocks": 20, "detail": 64, "fine": (32, 16)},
    },
    "Fast": {
        "file": "WinkyUpscaler2-Fast_x4.safetensors",
        "sha256": "880dd0468dc697d01b96ba21b0956f4e19c5cf4b700640b698bdfc35bb89689f",
        "config": {"dim": 128, "blocks": 7, "detail": 32, "pre": 0, "post": 1, "fine": (16, 8)},
    },
}

_MODEL_CACHE: dict[str, WinkyNet] = {}


def _find(spec: dict) -> str:
    for rel in folder_paths.get_filename_list(FOLDER):
        if os.path.basename(rel.replace("\\", "/")) == spec["file"]:
            path = folder_paths.get_full_path(FOLDER, rel)
            with open(path, "rb") as f:
                if hashlib.sha256(f.read()).hexdigest() != spec["sha256"]:
                    raise ValueError(f"{path} is not the author's v2.0 file (incomplete download?). Get it again: {URL}{spec['file']}")
            return path
    raise FileNotFoundError(
        f"{spec['file']} not found. Download it from {URL}{spec['file']} into ComfyUI/models/{FOLDER}, then run again. "
        f"Folders searched: {', '.join(folder_paths.get_folder_paths(FOLDER))}"
    )


def _load_model(name: str) -> WinkyNet:
    if name in _MODEL_CACHE:
        return _MODEL_CACHE[name]
    if name not in MODEL_SPECS:
        raise ValueError(f"Unknown WinkyUpscaler 2 model {name!r}; expected one of {sorted(MODEL_SPECS)}")
    spec = MODEL_SPECS[name]
    path = _find(spec)
    with torch.no_grad():
        net = WinkyNet(**spec["config"]).fuse()
        net.load_state_dict(load_file(path), strict=True)
    net.eval()
    for param in net.parameters():
        param.requires_grad_(False)
    _MODEL_CACHE[name] = net
    return net


def _run_tile(net: WinkyNet, tile_hwc: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Run one HWC float32 tile in [0, 1]; return a CHW float32 tile in [0, 1] on CPU."""
    x = tile_hwc.permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32)
    with torch.inference_mode():
        sr = net(x)
        return sr[0].clamp(0.0, 1.0).to(device="cpu", dtype=torch.float32)


def _tile_count(height: int, width: int, tile_size: int) -> int:
    if not tile_size or tile_size <= 0:
        return 1
    return ((height + tile_size - 1) // tile_size) * ((width + tile_size - 1) // tile_size)


def _upscale_one(
    net: WinkyNet,
    image_hwc: torch.Tensor,
    tile_size: int,
    tile_pad: int,
    device: torch.device,
    pbar,
) -> torch.Tensor:
    """Upscale one HWC float32 image on CPU; return an HWC float32 image (4x) on CPU."""
    height, width = image_hwc.shape[0], image_hwc.shape[1]
    if tile_size and tile_size > 0:
        out = torch.empty((height * SCALE, width * SCALE, 3), dtype=torch.float32)
        for y in range(0, height, tile_size):
            y1 = min(y + tile_size, height)
            y0 = max(y - tile_pad, 0)
            y2 = min(y1 + tile_pad, height)
            for x in range(0, width, tile_size):
                x1 = min(x + tile_size, width)
                x0 = max(x - tile_pad, 0)
                x2 = min(x1 + tile_pad, width)
                sr = _run_tile(net, image_hwc[y0:y2, x0:x2], device)
                sr = sr[
                    :,
                    (y - y0) * SCALE:(y1 - y0) * SCALE,
                    (x - x0) * SCALE:(x1 - x0) * SCALE,
                ]
                out[y * SCALE:y1 * SCALE, x * SCALE:x1 * SCALE] = sr.permute(1, 2, 0)
                pbar.update(1)
        return out
    sr = _run_tile(net, image_hwc, device)
    pbar.update(1)
    return sr.permute(1, 2, 0).contiguous()


class WinkyUpscaler2Loader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_name": (list(MODEL_SPECS.keys()), {"default": "Detailed"}),
            },
        }

    RETURN_TYPES = ("WINKY_UPSCALER_2",)
    RETURN_NAMES = ("winky_model",)
    FUNCTION = "load"
    CATEGORY = "JanRT/upscale"

    def load(self, model_name):
        return (_load_model(model_name),)


class WinkyUpscaler2Upscale:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "winky_model": ("WINKY_UPSCALER_2",),
            },
            "optional": {
                "tile_size": ("INT", {"default": 384, "min": 0, "max": 4096, "step": 1}),
                "tile_pad": ("INT", {"default": 32, "min": 0, "max": 512, "step": 1}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "upscale"
    CATEGORY = "JanRT/upscale"

    def upscale(self, image, winky_model, tile_size=384, tile_pad=32):
        if image.shape[-1] == 4:
            rgb = image[..., :3]
            alpha = image[..., 3:4]
        elif image.shape[-1] == 3:
            rgb = image
            alpha = None
        else:
            raise ValueError(
                "WinkyUpscaler 2 expects a 3-channel RGB or 4-channel RGBA IMAGE, "
                f"got {int(image.shape[-1])} channels."
            )

        rgb = rgb.detach().to(device="cpu", dtype=torch.float32)
        height, width = int(rgb.shape[1]), int(rgb.shape[2])
        if height == 0 or width == 0:
            raise ValueError("WinkyUpscaler 2 got an empty image.")

        net = winky_model
        device = mm.get_torch_device()

        # Rough peak-VRAM estimate for one tile of the full-resolution detail branch
        # and the half-resolution context trunk, plus the model itself.
        tile_size = int(tile_size)
        tile_pad = int(tile_pad)
        if tile_size > 0:
            tile_h = min(tile_size, height) + 2 * tile_pad
            tile_w = min(tile_size, width) + 2 * tile_pad
        else:
            tile_h, tile_w = height, width
        model_bytes = sum(p.numel() * p.element_size() for p in net.parameters())
        required = tile_h * tile_w * 64 * 4 * 8 + model_bytes
        mm.free_memory(required, device)

        try:
            net.to(device)
            net.eval()
            pbar = comfy.utils.ProgressBar(int(rgb.shape[0]) * _tile_count(height, width, tile_size))
            results = [
                _upscale_one(net, rgb[i], tile_size, tile_pad, device, pbar)
                for i in range(int(rgb.shape[0]))
            ]
        finally:
            net.to("cpu")

        out = torch.stack(results, dim=0)
        out = out.to(dtype=mm.intermediate_dtype()).to(device=mm.intermediate_device())

        if alpha is not None:
            a = alpha.detach().to(device="cpu", dtype=torch.float32).movedim(-1, -3)
            a = comfy.utils.common_upscale(a.to(out.device), out.shape[2], out.shape[1], "bilinear", "disabled")
            out = torch.cat((out, a.movedim(-3, -1).to(dtype=out.dtype)), dim=-1)

        return (out,)


NODE_CLASS_MAPPINGS = {
    "JanRTWinky2Loader": WinkyUpscaler2Loader,
    "JanRTWinky2Upscale": WinkyUpscaler2Upscale,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "JanRTWinky2Loader": "WinkyUpscaler 2 Loader (JanRT)",
    "JanRTWinky2Upscale": "WinkyUpscaler 2 Upscale 4x (JanRT)",
}
