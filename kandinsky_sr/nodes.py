"""Kandinsky ImageSR 2.0 nodes: load the official release, upscale an IMAGE x2 / x4 in one model step per tile.

Per image, as the official pipeline (kandinsky_image_sr/pipeline.py): cut 1024/factor px tiles (25% overlap), bicubic
them to 1024 px, encode with the FLUX.1 VAE (latents x 0.3611, no shift), one transformer call per tile,
corrected = lq - t * v, decode, blend the tiles with boundary-aware Hanning windows.
Done in three passes (encode all, transformer all, decode all) so each model is loaded once.

v0.2.3: the model is a core MODEL. Core Load Diffusion Model reads it from models/diffusion_models (pick any of the
three shards, or a one-file transformer; register.py); our loader also finds it in models/kandinsky_sr.
"""

import logging
import os
from contextlib import nullcontext

import torch
import torch.nn.functional as F

import comfy.model_management as mm
import comfy.sd
import comfy.utils
import folder_paths

from . import weights
from .register import is_imagesr
from .tiling import boundary_aware_window, pad_to_min_tile, tile_positions

log = logging.getLogger("JanRT.KandinskySR")
FOLDER = "kandinsky_sr"
SEARCH = (FOLDER, "diffusion_models")
CATEGORY = "JanRT/upscale"
# creativity 0..8 -> one_step_t, from the official pipeline (CREATIVITY_TIMESTEPS); level 4 = the release default
CREATIVITY_T = {
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}
FLUX1_VAE_SCALING = 0.3611
FP8 = {"bf16 (as released)": None, "fp8_e4m3fn": torch.float8_e4m3fn}
VAE_CHUNK = 8
ACTIVATION_BYTES_PER_TILE = 768 * 1024 ** 2
EMPTY = "(no Kandinsky ImageSR 2.0 found: see the console)"
_reported_empty = set()


def register_folder():
    if FOLDER not in folder_paths.folder_names_and_paths:
        folder_paths.folder_names_and_paths[FOLDER] = ([os.path.join(folder_paths.models_dir, FOLDER)], set())


def _roots():
    register_folder()
    roots = []
    for folder in SEARCH:
        try:
            roots += [p for p in folder_paths.get_folder_paths(folder) if p not in roots]
        except KeyError:
            continue
    return roots


def _shard_releases(root, depth=3):
    """Folders under ``root`` (root included) holding the three released shards, flat or in transformer/."""
    found, stack = [], [(root, 0)]
    while stack:
        path, level = stack.pop()
        folder = weights.shard_folder(path)
        if folder is not None:
            # name a release by the folder above transformer/, as downloaded from Hugging Face
            found.append(os.path.dirname(path) if folder == path and os.path.basename(path) == "transformer" else path)
            continue
        if level < depth:
            try:
                entries = sorted(os.listdir(path), reverse=True)
            except OSError:
                continue
            stack += [(os.path.join(path, e), level + 1) for e in entries if os.path.isdir(os.path.join(path, e))]
    return found


def sources():
    """Name in the list -> ("shards", folder) or ("file", path): the released shards and one-file transformers in
    models/kandinsky_sr and models/diffusion_models (every path ComfyUI has for them, extra_model_paths included)."""
    found = {}
    for root in _roots():
        if not os.path.isdir(root):
            continue
        for release in _shard_releases(root):
            name = os.path.relpath(release, root).replace(os.sep, "/")
            name = os.path.basename(root) if name == "." else name
            found.setdefault(name, ("shards", weights.shard_folder(release)))
    for folder in SEARCH:
        try:
            names = folder_paths.get_filename_list(folder)
        except KeyError:
            continue
        for name in names:
            path = folder_paths.get_full_path(folder, name)
            if path and weights.is_single_file(path):
                found.setdefault(name.replace(os.sep, "/"), ("file", path))
    if found:
        _reported_empty.clear()
    elif not _reported_empty:
        # An empty list is a dropdown that won't open: say where we looked, once.
        _reported_empty.add(True)
        log.warning("JanRT Upscalers: no Kandinsky ImageSR 2.0 found. Searched: %s. Put the three transformer/ files of "
                    "kandinskylab/Kandinsky-ImageSR-2.0 in models/diffusion_models (or models/kandinsky_sr), then press "
                    "R in ComfyUI.", "; ".join(_roots()))
    return found


def load(source, verify_mode, weight_dtype):
    kind, path = source
    if kind == "shards":
        weights.verify(path, verify_mode)
        sd = weights.load_state_dict(path)
    else:
        sd = comfy.utils.load_torch_file(path, safe_load=True)
    options = {} if FP8[weight_dtype] is None else {"dtype": FP8[weight_dtype]}
    model = comfy.sd.load_diffusion_model_state_dict(sd, model_options=options)
    if model is None or not is_imagesr(model):
        raise ValueError(f"{path} is not a Kandinsky ImageSR 2.0 transformer")
    return model


@torch.no_grad()
def upscale_one(patcher, vae, image, factor, t, overlap, tile_batch, bar):
    model = patcher.model.diffusion_model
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

    mm.load_models_gpu([patcher], memory_required=ACTIVATION_BYTES_PER_TILE * tile_batch)  # 2. one step per tile
    device = patcher.load_device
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
    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    DESCRIPTION = ("Loads the official Kandinsky ImageSR 2.0 release (the Hugging Face transformer/ shards, unchanged) from "
                   "models/diffusion_models or models/kandinsky_sr and checks them against the pinned SHA-256. Core Load "
                   "Diffusion Model works too: pick any of the three shards.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "release": (list(sources()) or [EMPTY],),
            "verify": (["first load", "always", "never"], {"default": "first load",
                       "tooltip": "SHA-256 of the 10 GB shards: once, then trust size + date (a small .janrt_verified.json beside them). A one-file model is not checked."}),
            "weight_dtype": (list(FP8), {"default": "bf16 (as released)",
                             "tooltip": "fp8 stores the weights in 8 bit: about half the memory, slightly different output."}),
        }}

    def load(self, release, verify, weight_dtype):
        found = sources()
        if release not in found:
            raise FileNotFoundError("Kandinsky ImageSR 2.0 not found: download the transformer/ files of "
                                    "kandinskylab/Kandinsky-ImageSR-2.0 into models/diffusion_models (see README)")
        return (load(found[release], verify, weight_dtype),)


class JanRTKandinskySRUpscale:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "upscale"
    DESCRIPTION = ("Kandinsky ImageSR 2.0: x2 or x4 in one model step per 1024 px tile. Creativity sets how far the "
                   "step may move the picture (0 = closest to the input, 4 = release default, 8 = most invented detail).")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "Kandinsky ImageSR 2.0, from Load Diffusion Model or Load Kandinsky ImageSR 2.0."}),
            "vae": ("VAE", {"tooltip": "FLUX.1 VAE (ae.safetensors)."}),
            "image": ("IMAGE",),
            "upscale_factor": (["2", "4"], {"default": "2"}),
            "creativity": ("INT", {"default": 4, "min": 0, "max": 8, "tooltip": "For real photos of people stay at 0-4: 8 can change a face."}),
            "overlap": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 0.75, "step": 0.05, "tooltip": "Tile overlap; 0.25 as released."}),
            "tile_batch_size": ("INT", {"default": 1, "min": 1, "max": 16, "tooltip": "Tiles per model call: more is a little faster and uses more VRAM."}),
        }}

    def upscale(self, model, vae, image, upscale_factor, creativity, overlap, tile_batch_size):
        if not is_imagesr(model):
            raise ValueError("This MODEL is not Kandinsky ImageSR 2.0: load it with Load Diffusion Model (any of the "
                             "three transformer shards) or Load Kandinsky ImageSR 2.0 (JanRT).")
        factor = int(upscale_factor)
        t = CREATIVITY_T[factor][creativity]
        lq_tile = model.model.diffusion_model.baked_latent_size * 8 // factor
        stride = max(1, int(lq_tile * (1.0 - overlap)))
        _, h, w, _ = image.shape
        tiles = len(tile_positions(max(h, lq_tile), lq_tile, stride)) * len(tile_positions(max(w, lq_tile), lq_tile, stride))
        bar = comfy.utils.ProgressBar(3 * tiles * image.shape[0])
        out = torch.stack([upscale_one(model, vae, img[..., :3], factor, t, overlap, tile_batch_size, bar) for img in image])
        return (out.to(mm.intermediate_dtype() if hasattr(mm, "intermediate_dtype") else torch.float32),)


NODE_CLASS_MAPPINGS = {"JanRTKandinskySRLoader": JanRTKandinskySRLoader, "JanRTKandinskySRUpscale": JanRTKandinskySRUpscale}
NODE_DISPLAY_NAME_MAPPINGS = {"JanRTKandinskySRLoader": "Load Kandinsky ImageSR 2.0 (JanRT)",
                              "JanRTKandinskySRUpscale": "Kandinsky ImageSR Upscale (JanRT)"}
