# ComfyUI-JanRT-Upscalers

Upscalers for ComfyUI, from the JanRT Studio videos on image and video upscaling.

> **Here for Kandinsky ImageSR 2.0 *Flash*?** Yes, this is the pack, until ComfyUI supports it itself. See [Flash](#kandinsky-imagesr-20-flash-comfyuimodelsdiffusion_models) below.
>
> **Here for Kandinsky ImageSR 2.0 (the 4B)? You don't need this pack anymore.** ComfyUI v0.50.0 and newer runs it with its own nodes: open the template **Image Upscale: Kandinsky ImageSR 2.0** and turn **Enable tiling** on, or use [our ready workflow](https://github.com/JanRTstudio/comfyui-workflows/tree/main/2611-upscalers).
>
> **On v0.2.3 of this pack? Update to v0.3.0.** v0.2.3 stops ComfyUI from loading the lab's current files ("checkpoint does not match the 2.0 release").

What's inside:

- **Kandinsky ImageSR 2.0 Flash** (Kandinsky Lab, MIT weights). Image x2 or x4 in one step. Not a node: with this pack installed, ComfyUI's own **Load Diffusion Model** reads the Flash files. Once ComfyUI supports Flash itself ([#18580](https://github.com/Comfy-Org/ComfyUI/pull/18580)), our code steps aside and your workflow stays the same.
- **WinkyUpscaler 2** (Luca Castelli, Apache-2.0). A small upscaler that is good at small text. A pinned copy of ussoewwin's node.
- **Steppe** (TensorForger, MIT). A 2x latent upscaler that sits between KSampler and VAE Decode, for Wan 2.1-VAE models (Krea 2, Qwen-Image, Wan) and FLUX.2-VAE models (FLUX.2, FLUX 3 Klein, MOSS-Image). A pinned copy of ComfyUI-Steppe.
- **Kandinsky VSR 2.0** (Kandinsky Lab, MIT weights). Video x2 or x4, two steps, up to 15s at 24 fps. A pinned copy of the lab's own ComfyUI node, **with the lab's memory fix ported in**, so it runs on a 16 GB card (below).
- **ReCaVSR** (USTC, Apache-2.0 weights). One-step streaming video upscaling. A pinned copy of Pedro Marinho's ComfyUI port (GPL-3.0).
- **Kandinsky ImageSR 2.0, the November files** (Kandinsky Lab, MIT). Our node from the video, kept for saved workflows that use the first release's three files.

RelayVSR and SeedVR2, the other two in the video comparison, are built into ComfyUI: no pack needed.

> **Why a separate pack?** These models were days old and had only community or lab node packs. We read every line of this code.
> - It has **no network access**: no downloads, no update checks, no telemetry.
> - The image upscalers check the official weights against pinned SHA-256 hashes (a Kandinsky file you merged yourself is not checked); the video files' hashes are listed below.
> - It is frozen: it never updates itself, so nothing new reaches your ComfyUI unless you pull a new version yourself.
>
> When ComfyUI gets its own nodes for a model, prefer them, as with Kandinsky ImageSR 2.0 above. From v0.2.4 the pack leaves the lab's newer 4B files (bf16 in one file, INT8) to ComfyUI.

## Install

**Needs ComfyUI v0.46.0 or newer, and v0.50.0 or newer for Flash.** ReCaVSR uses core attention and comfy-kitchen kernels from late 2026: on an older ComfyUI its two nodes show as missing ("Missing Node Packs") while the others load. Update ComfyUI first.

```
cd ComfyUI/custom_nodes
git clone --branch v0.3.0 https://github.com/JanRTstudio/ComfyUI-JanRT-Upscalers
pip install -r ComfyUI-JanRT-Upscalers/requirements.txt
```

No git? On this page, **Releases > v0.3.0 > Source code (zip)**, and unzip it into `ComfyUI/custom_nodes`.

`requirements.txt` is only for Kandinsky VSR (`loguru`, `omegaconf`, `pydantic`). On the Windows portable build, run it with ComfyUI's own Python, from the `ComfyUI_windows_portable` folder:

```
python_embeded\python.exe -m pip install -r ComfyUI\custom_nodes\ComfyUI-JanRT-Upscalers\requirements.txt
```

Without them, the other nodes still load and the console says what to install. Restart ComfyUI: every node is under **JanRT/upscale**.

**Updating** from an earlier version: `git fetch --tags` and `git checkout v0.3.0` in the pack's folder (or replace the folder with the new zip), run the `pip install` line above again, and restart ComfyUI. Changes per version: `CHANGELOG.md`.

## Weights: image upscalers (download by hand)

### Kandinsky ImageSR 2.0 Flash: `ComfyUI/models/diffusion_models/`

One file is enough. The W4A8 file is the one in our video.

| File | Size | SHA-256 |
|---|---|---|
| [`Kandinsky-ImageSR-2.0-Flash-W4A8-ConvRot.safetensors`](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash-W4A8-ConvRot) | 1.20 GB | `9799324f007422b46fa077ab8e7144934c10c59ac8bba3c5826724c5d96dd1b4` |
| [`Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot.safetensors`](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot) | 2.08 GB | `8f40eb1821cf3391f54a688fa955c701d06cd577b27ac5b191636b6bd85f38d9` |

It also needs the FLUX.1 VAE `ae.safetensors` in `ComfyUI/models/vae/`: [Comfy-Org/z_image_turbo split_files/vae](https://huggingface.co/Comfy-Org/z_image_turbo/tree/main/split_files/vae). For x4 on a 16 GB card, use VAE Encode/Decode (Tiled).

### WinkyUpscaler 2: `ComfyUI/models/upscale_models/`

The author's own files, from [his release page](https://github.com/zyromay/WinkyUpscaler-2/releases/tag/v2.0). Detailed is the one in our video; Fast is optional.

| File | Size | SHA-256 |
|---|---|---|
| [`WinkyUpscaler2-Detailed_x4.safetensors`](https://github.com/zyromay/WinkyUpscaler-2/releases/download/v2.0/WinkyUpscaler2-Detailed_x4.safetensors) | 39 MB | `fca51d75519d6b6650bdc26cc549805d29e6c6a1a63ad9909a53a052c814b231` |
| [`WinkyUpscaler2-Fast_x4.safetensors`](https://github.com/zyromay/WinkyUpscaler-2/releases/download/v2.0/WinkyUpscaler2-Fast_x4.safetensors) | 6 MB | `880dd0468dc697d01b96ba21b0956f4e19c5cf4b700640b698bdfc35bb89689f` |

Load it with **WinkyUpscaler 2 Loader (JanRT)**. ComfyUI's own **Load Upscale Model** lists the file too, but can't read it.

### Kandinsky ImageSR 2.0, November files: `ComfyUI/models/diffusion_models/Kandinsky-ImageSR-2.0/`

**Only for our own node.** For ComfyUI's nodes, get the lab's [INT8 file](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot) instead (4 GB).

The model page now holds one newer file, which our node does not take. The three November files are still in its history. Get the three shards from the `transformer` folder of [kandinskylab/Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0/tree/7d5b5ed7def0b45b98f398c0b295a6b1658863db/transformer) (revision `7d5b5ed`) and put them in `models/diffusion_models/Kandinsky-ImageSR-2.0/`, as they are. No `config.json` needed (the pack carries the release's):

| File | Size | SHA-256 |
|---|---|---|
| `diffusion_pytorch_model-00001-of-00003.safetensors` | 4.99 GB | `999909010bf61b311b7b1d1f71a1a5e4dd39fe1e5ae8f51bb7164d24a61e383f` |
| `diffusion_pytorch_model-00002-of-00003.safetensors` | 4.99 GB | `3976b0d0879011bb6a79940aaf00c9172ee8dae18f4ee24ed7a132e6b1cca6a6` |
| `diffusion_pytorch_model-00003-of-00003.safetensors` | 268 MB | `4b0772dc003f0dd4b5ada3bd0f830cf33cdead44bc2e806096064262bb651e12` |

Then load it with core **Load Diffusion Model**: pick the `00001` file (any of the three loads all three) and wire its `MODEL` into **Kandinsky ImageSR Upscale (JanRT)**.

- **Other places work too.** Any subfolder of `models/diffusion_models` or `models/kandinsky_sr` (the place up to v0.2.2), flat or in a `transformer/` folder. With the `hf` command below the files land in `Kandinsky-ImageSR-2.0/transformer/`; pick that `00001` file.
- **One merged file** (the three shards joined into one `.safetensors`) also loads in Load Diffusion Model. It is not hash-checked, as for any core model.
- **Load Kandinsky ImageSR 2.0 (JanRT)** is still there: it lists each release by its folder name and has the `verify` setting.
- **Empty list?** The ComfyUI console names every folder it searched. ComfyUI Desktop: your models folder is the one under the install location you picked (for example `Documents\ComfyUI\models`).

```
hf download kandinskylab/Kandinsky-ImageSR-2.0 --revision 7d5b5ed7def0b45b98f398c0b295a6b1658863db --local-dir ComfyUI/models/diffusion_models/Kandinsky-ImageSR-2.0 transformer/diffusion_pytorch_model-00001-of-00003.safetensors transformer/diffusion_pytorch_model-00002-of-00003.safetensors transformer/diffusion_pytorch_model-00003-of-00003.safetensors
```

On the first load the pack checks all three hashes, which takes about 10s. It writes a small `.janrt_verified.json` beside the files and afterwards re-checks only size and date.

It also needs the FLUX.1 VAE `ae.safetensors` in `ComfyUI/models/vae/`: [Comfy-Org/z_image_turbo split_files/vae](https://huggingface.co/Comfy-Org/z_image_turbo/tree/main/split_files/vae) or FLUX.1-schnell.

### Steppe: `ComfyUI/models/latent_upscale_models/`

| File | For | SHA-256 |
|---|---|---|
| [`steppe_wan_2_1_200M_1step.safetensors`](https://huggingface.co/TensorForger/Steppe-Wan2.1) | Wan 2.1 VAE: Krea 2, Qwen-Image, Wan 2.1, Wan 2.2 14B | `ee61db8a6b754d690bdbd0deac31633beb1e0b2c46e14779133ba5f9230c0ce0` |
| [`steppe_flux_2_200M_1step.safetensors`](https://huggingface.co/TensorForger/Steppe-Flux.2) | FLUX.2 VAE: FLUX.2, FLUX 3 Klein, MOSS-Image | `66adb14dab1db5115f3db3d9ee439ca528d630c92734ecc6542c8284b48a092a` |

The 20M lite and multi-step base models also work; their hashes are in `steppe/steppe/catalog.py`. A released model whose hash doesn't match is refused.

## Weights: video upscalers (download by hand)

### Kandinsky VSR 2.0: `ComfyUI/models/diffusion_models/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/`

The whole [Diffusers bundle](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/tree/02a370a0c968e56dfb5522c6fc9a13c5edc8059f) (revision `02a370a`, 17.5 GB), in its own folder layout. The DiT loads in core **Load Diffusion Model**; our two loaders read the VAE and the latent upscaler from the same folder.

Already have the three big files somewhere else? Since v0.2.1 each one also works on its own, under any name, without its `config.json` (the pack carries a copy of the release's configs):

| File | Also found in |
|---|---|
| `transformer/diffusion_pytorch_model.safetensors` | `models/diffusion_models/` |
| `vae/diffusion_pytorch_model.safetensors` | `models/vae/` |
| `latent_upscaler/diffusion_pytorch_model.safetensors` | `models/latent_upscale_models/` or `models/upscale_models/` |

If a loader's list is still empty, the ComfyUI console says which folders it searched.

| File | Size | SHA-256 |
|---|---|---|
| `transformer/diffusion_pytorch_model.safetensors` | 3.19 GB | `e7213abb92ce6bfb9546dd6294465eece61eabaaa8df48883ceb3631662b739c` |
| `vae/diffusion_pytorch_model.safetensors` | 6.96 GB | `079413ec24542e5c20bd98e6a49a82c0a1f3e64add1c2fc12eff3fdfe6498bf8` |
| `latent_upscaler/diffusion_pytorch_model.safetensors` | 7.31 GB | `ee43faf02cda418cf368a9c391e27f90045b440d16088ad0c3d1a04b763dcd91` |
| the `config.json` files, `model_index.json`, `scheduler/` | small | (read, not hashed) |

```
hf download kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers --revision 02a370a0c968e56dfb5522c6fc9a13c5edc8059f --local-dir ComfyUI/models/diffusion_models/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers
```

### ReCaVSR: `ComfyUI/models/recavsr/`

| File | Size | From | SHA-256 |
|---|---|---|---|
| `transformer_int8_convrot.safetensors` (or the bf16 `transformer.safetensors`, 10.6 GB) | 6.27 GB | [PedroMarinhoDev/ReCaVSR-ComfyUI](https://huggingface.co/PedroMarinhoDev/ReCaVSR-ComfyUI) (`recavsr/` folder) | `70f77ac653a29dcab8cb8d5f5300acf27d9a3a45e9baf273fa4526fa43f66c9d` |
| `prompt.safetensors` | 4.2 MB | [kopper/ReCaVSR](https://huggingface.co/kopper/ReCaVSR) | `325ee3b5ec7d8bd43bc7ab186be5272dec0877c04e7c01a46fd0893260c9c6a5` |
| `flashdecoder.safetensors` | 229 MB | [kopper/ReCaVSR](https://huggingface.co/kopper/ReCaVSR) | `f4feb3e7b0b65f98e15bb709a1ba28dfaada7c06bf7fc0ce4cdbcb58803034e8` |

```
cd ComfyUI/models
hf download kopper/ReCaVSR prompt.safetensors flashdecoder.safetensors --local-dir recavsr
hf download PedroMarinhoDev/ReCaVSR-ComfyUI recavsr/transformer_int8_convrot.safetensors --local-dir .
```

ReCaVSR's `kernels: fast` uses Triton when it is installed and falls back to PyTorch when it isn't.

## Nodes

| Node | What it does |
|---|---|
| Load Diffusion Model (ComfyUI's own) | Reads the Flash files with this pack installed. Then ComfyUI's Kandinsky ImageSR Scheduler, sampler and VAE. |
| WinkyUpscaler 2 Loader (JanRT) / WinkyUpscaler 2 Upscale 4x (JanRT) | x4 out. For small text, scale the result by 0.5 (Upscale Image By, `area`): x2 is where it reads best. On our book page at half size, Windows OCR read back 82% of the words, against 62% from the blurry input. |
| Load Kandinsky ImageSR 2.0 (JanRT) | November files only. Optional: core Load Diffusion Model does the same. Lists the releases in `models/diffusion_models` and `models/kandinsky_sr`, checks the hashes, gives a `MODEL`. `weight_dtype` fp8 saves little on 16 GB and changes the output slightly, so keep bf16. |
| Kandinsky ImageSR Upscale (JanRT) | November files only. Takes the `MODEL` from Load Diffusion Model, the FLUX.1 VAE and your picture. x2 / x4. Creativity 0 stays closest to the input, 4 is the release default, 8 invents the most. **For real photos of people, stay at 0–4: 8 can change a face.** |
| Load Steppe Upscaler (JanRT) | Lists the Steppe files you placed; checks released ones against their hash. |
| Steppe Upscale Latent (JanRT) | 2x the latent; wire it between KSampler and VAE Decode. For 4x, chain two. On illustrations, hff 0.9 on both passes adds grain to flat areas; 0.6 on the second keeps them clean. For 4x, use VAE Decode (Tiled) on 16 GB. |
| Load Kandinsky VSR VAE (JanRT) / Load Kandinsky VSR Latent Upscaler (JanRT) | Read `vae/` and `latent_upscaler/` from the Diffusers bundle. The latent upscaler's `target_scale` must match the upscale's scale (2x or 4x). |
| Kandinsky VSR 2.0 Upscale (JanRT) | Video x2 / x2.25 / x4. `decode_spatial_splits` 4, `decode_segment_frames` 4 and `staged_residency` on are the defaults: they fit a 16 GB card. Set 1 / 0 / off for the lab's original behavior on bigger cards. |
| Load ReCaVSR (JanRT) | Loads the transformer you placed, with the prompt and FlashDecoder. |
| ReCaVSR Upscale Video (JanRT) | Video in, video out, streamed block by block. **`color_fix: wavelet`** came closest to the real footage in our test; the default darkens dark clips. |

## What we changed in Kandinsky VSR

The lab's ComfyUI node decodes each tile in one piece and keeps the VAE, the latent upscaler and the DiT on the GPU together. On a 16 GB card, x4 ran out of memory and x2 spilled into shared memory. The lab's own Python library already fixed both (commit `b15e2aa`); the node never used it. We ported it in:

- **Decode in strips and short segments** (`decode_spatial_splits`, `decode_segment_frames`): x4 on a 480x192, 73-frame clip went from out of memory to 218s (11 GB peak).
- **One stage on the GPU at a time** (`staged_residency`): x2 on a 480x832, 81-frame clip went from 1585s to 431s, bit-identical output.

We also took the lab's open fix for loading beside their text-to-video pack (PR #7). Every change is in `kandinsky_vsr/CHANGES_vs_upstream_6544fab.patch`.

## Measured on an RTX 4070 Ti SUPER 16 GB, 32 GB RAM (960×1280 in)

| | 2x | 4x |
|---|---|---|
| Kandinsky ImageSR 2.0 (ComfyUI's nodes, INT8, tiling on) | 7–9s | 26–34s |
| Kandinsky ImageSR 2.0 (this pack) | 13s | 43s |
| Steppe 200M (latent in, VAE decode included) | 4s | 24s and up (the 4K VAE decode is the limit) |

Our Kandinsky output matches the official Diffusers pipeline to 54 dB PSNR at x2 and 52 dB at x4 (bf16 rounding).

### Video: a 3s clip, 270p to 1080p (x4)

| | time | peak VRAM |
|---|---|---|
| RelayVSR (core) | 9s | 7.4 GB |
| ReCaVSR (this pack, int8, wavelet) | 11s | 12.7 GB |
| SeedVR2 7B int8 (core) | 145s | 14.1 GB |
| Kandinsky VSR 2.0 (this pack) | 335s | 15.6 GB |

## Credits

Kandinsky Lab (models, reference pipelines and the VSR node), the authors of ComfyUI pull request #18580 (Flash), Luca Castelli (WinkyUpscaler 2) and ussoewwin (its ComfyUI node), TensorForger (Steppe), Pedro Marinho (ReCaVSR's ComfyUI port) and the ReCaVSR authors at USTC, ComfyUI (Kandinsky 5 layers). Details in `NOTICE.md`.
