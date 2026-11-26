"""Kandinsky ImageSR 2.0 nodes: load the official release, upscale an IMAGE x2 / x4 in one model step per tile.

Per image, as the official pipeline (kandinsky_image_sr/pipeline.py): cut 1024/factor px tiles (25% overlap), bicubic
them to 1024 px, encode with the FLUX.1 VAE (latents x 0.3611, no shift), one transformer call per tile,
corrected = lq - t * v, decode, blend the tiles with boundary-aware Hanning windows.
Done in three passes (encode all, transformer all, decode all) so each model is loaded once.
"""

import logging
import os
from contextlib import nullcontext

import torch
import torch.nn.functional as F

import comfy.model_management as mm
import comfy.model_patcher
import comfy.ops
import comfy.utils
import folder_paths

from . import weights
from .model import KandinskyImageSR
from .tiling import boundary_aware_window, pad_to_min_tile, tile_positions

log = logging.getLogger("JanRT.KandinskySR")
FOLDER = "kandinsky_sr"
CATEGORY = "JanRT/upscale"
# creativity 0..8 -> one_step_t, from the official pipeline (CREATIVITY_TIMESTEPS); level 4 = the release default
CREATIVITY_T = {
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}
FLUX1_VAE_SCALING = 0.3611
FP8 = {"bf16 (as released)": None, "fp8_e4m3fn": torch.float8_e4m3fn}
FP8_WEIGHTS = ("self_attention.to_query.weight", "self_attention.to_key.weight", "self_attention.to_value.weight",
               "self_attention.out_layer.weight", "feed_forward.in_layer.weight", "feed_forward.out_layer.weight")
VAE_CHUNK = 8
ACTIVATION_BYTES_PER_TILE = 768 * 1024 ** 2


def register_folder():
    if FOLDER not in folder_paths.folder_names_and_paths:
        folder_paths.folder_names_and_paths[FOLDER] = ([os.path.join(folder_paths.models_dir, FOLDER)], set())


def release_folders():
    """Folders under models/kandinsky_sr that hold the official release (transformer/ shards + config)."""
    register_folder()
    found = {}
    for root in folder_paths.get_folder_paths(FOLDER):
        if not os.path.isdir(root):
            continue
        for name in sorted(os.listdir(root)):
            path = os.path.join(root, name)
            if os.path.isdir(path) and weights.is_release_folder(path) and name not in found:
                found[name] = path
    return found


class KandinskySR:
    def __init__(self, patcher, model):
        self.patcher = patcher
        self.model = model


def load(folder, verify_mode, weight_dtype):
    weights.verify(folder, verify_mode)
    config = weights.load_config(folder)
    sd = weights.load_state_dict(folder)
    device = mm.get_torch_device()
    bf16 = device.type == "cuda" and mm.should_use_bf16(device)
    if bf16:
        # the release keeps modulation in fp32 but runs it under bf16 autocast, which rounds it to bf16 on every call
        sd = {k: v.to(torch.bfloat16) if "modulation.out_layer." in k else v for k, v in sd.items()}
    if FP8[weight_dtype] is not None:
        sd = {k: v.to(FP8[weight_dtype]) if k.endswith(FP8_WEIGHTS) else v for k, v in sd.items()}
    model = KandinskyImageSR(config, comfy.ops.manual_cast, device="meta", dtype=torch.bfloat16)
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    missing = [k for k in missing if "comfy_attention" not in k]
    if missing or unexpected:
        raise ValueError(f"weights do not match the model: missing {missing[:5]}, unexpected {unexpected[:5]}")
    model.eval().requires_grad_(False)
    patcher = comfy.model_patcher.ModelPatcher(model, load_device=device, offload_device=mm.unet_offload_device())
    return KandinskySR(patcher, model)


@torch.no_grad()
def upscale_one(sr, vae, image, factor, t, overlap, tile_batch, bar):
    model = sr.model
    tile = model.baked_latent_size * 8
    lq_tile = tile // factor
    stride = max(1, int(lq_tile * (1.0 - overlap)))
    padded, height, width = pad_to_min_tile(image.movedim(-1, 0).unsqueeze(0).float().clamp(0, 1).cpu(), lq_tile)
    tops, lefts = tile_positions(padded.shape[-2], lq_tile, stride), tile_positions(padded.shape[-1], lq_tile, stride)
    cells = [(r, c) for r in range(len(tops)) for c in range(len(lefts))]

    lq = []  # 1. bicubic 1024 px tiles -> FLUX.1 latents
    for i in range(0, len(cells), VAE_CHUNK):
        chunk = cells[i:i + VAE_CHUNK]
        tiles = torch.cat([F.interpolate(padded[:, :, tops[r]:tops[r] + lq_tile, lefts[c]:lefts[c] + lq_tile],
                                         size=(tile, tile), mode="bicubic", align_corners=False) for r, c in chunk]).clamp(0, 1)
        lq.append(vae.encode(tiles.movedim(1, -1)).float().cpu() * FLUX1_VAE_SCALING)
        bar.update(len(chunk))
    lq = torch.cat(lq)

    mm.load_models_gpu([sr.patcher], memory_required=ACTIVATION_BYTES_PER_TILE * tile_batch)  # 2. one step per tile
    device = sr.patcher.load_device
    autocast = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    index = model.timestep_index(t)
    corrected = []
    for batch in torch.split(lq, tile_batch):
        mm.throw_exception_if_processing_interrupted()
        x = batch.to(device)
        with autocast:
            v = model(x, torch.full((x.shape[0],), index, device=device, dtype=torch.long))
        corrected.append((x - t * v).cpu())
        bar.update(x.shape[0])
    corrected = torch.cat(corrected)

    out_h, out_w = padded.shape[-2] * factor, padded.shape[-1] * factor  # 3. decode + Hanning blend
    acc, wsum = torch.zeros(1, 3, out_h, out_w), torch.zeros(1, 1, out_h, out_w)
    for i in range(0, len(cells), VAE_CHUNK):
        chunk = cells[i:i + VAE_CHUNK]
        decoded = vae.decode(corrected[i:i + VAE_CHUNK] / FLUX1_VAE_SCALING).float().cpu().movedim(-1, 1)
        for j, (r, c) in enumerate(chunk):
            win = boundary_aware_window(tile, tile, top=r == 0, bottom=r == len(tops) - 1, left=c == 0,
                                        right=c == len(lefts) - 1, device=torch.device("cpu"))[None, None]
            y, x = tops[r] * factor, lefts[c] * factor
            acc[:, :, y:y + tile, x:x + tile] += decoded[j:j + 1] * win
            wsum[:, :, y:y + tile, x:x + tile] += win
        bar.update(len(chunk))
    return (acc / wsum.clamp_min(1e-6))[0, :, :height * factor, :width * factor].movedim(0, -1)


class JanRTKandinskySRLoader:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("KANDINSKY_SR",)
    RETURN_NAMES = ("sr_model",)
    FUNCTION = "load"
    DESCRIPTION = ("Loads the official Kandinsky ImageSR 2.0 release from models/kandinsky_sr/<folder> "
                   "(the Hugging Face transformer/ shards, unchanged) and checks them against the pinned SHA-256.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "release": (list(release_folders()) or ["(put Kandinsky-ImageSR-2.0 in models/kandinsky_sr)"],),
            "verify": (["first load", "always", "never"], {"default": "first load",
                       "tooltip": "SHA-256 of the 10 GB shards: once, then trust size + date (a small .janrt_verified.json beside them)."}),
            "weight_dtype": (list(FP8), {"default": "bf16 (as released)",
                             "tooltip": "fp8 stores the attention and feed-forward weights in 8 bit: about half the memory, slightly different output."}),
        }}

    def load(self, release, verify, weight_dtype):
        folders = release_folders()
        if release not in folders:
            raise FileNotFoundError("Kandinsky ImageSR 2.0 not found: download the transformer/ folder of "
                                    "kandinskylab/Kandinsky-ImageSR-2.0 into models/kandinsky_sr/Kandinsky-ImageSR-2.0 (see README)")
        return (load(folders[release], verify, weight_dtype),)


class JanRTKandinskySRUpscale:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "upscale"
    DESCRIPTION = ("Kandinsky ImageSR 2.0: x2 or x4 in one model step per 1024 px tile. Creativity sets how far the "
                   "step may move the picture (0 = closest to the input, 4 = release default, 8 = most invented detail).")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "sr_model": ("KANDINSKY_SR",),
            "vae": ("VAE", {"tooltip": "FLUX.1 VAE (ae.safetensors)."}),
            "image": ("IMAGE",),
            "upscale_factor": (["2", "4"], {"default": "2"}),
            "creativity": ("INT", {"default": 4, "min": 0, "max": 8, "tooltip": "For real photos of people stay at 0-4: 8 can change a face."}),
            "overlap": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 0.75, "step": 0.05, "tooltip": "Tile overlap; 0.25 as released."}),
            "tile_batch_size": ("INT", {"default": 1, "min": 1, "max": 16, "tooltip": "Tiles per model call: more is a little faster and uses more VRAM."}),
        }}

    def upscale(self, sr_model, vae, image, upscale_factor, creativity, overlap, tile_batch_size):
        factor = int(upscale_factor)
        t = CREATIVITY_T[factor][creativity]
        lq_tile = sr_model.model.baked_latent_size * 8 // factor
        stride = max(1, int(lq_tile * (1.0 - overlap)))
        _, h, w, _ = image.shape
        tiles = len(tile_positions(max(h, lq_tile), lq_tile, stride)) * len(tile_positions(max(w, lq_tile), lq_tile, stride))
        bar = comfy.utils.ProgressBar(3 * tiles * image.shape[0])
        out = torch.stack([upscale_one(sr_model, vae, img[..., :3], factor, t, overlap, tile_batch_size, bar) for img in image])
        return (out.to(mm.intermediate_dtype() if hasattr(mm, "intermediate_dtype") else torch.float32),)


NODE_CLASS_MAPPINGS = {"JanRTKandinskySRLoader": JanRTKandinskySRLoader, "JanRTKandinskySRUpscale": JanRTKandinskySRUpscale}
NODE_DISPLAY_NAME_MAPPINGS = {"JanRTKandinskySRLoader": "Load Kandinsky ImageSR 2.0 (JanRT)",
                              "JanRTKandinskySRUpscale": "Kandinsky ImageSR Upscale (JanRT)"}
