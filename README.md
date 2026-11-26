# ComfyUI-JanRT-Upscalers

Two new one-step upscalers for ComfyUI, from the JanRT Studio video on Kandinsky ImageSR 2.0, Steppe and SeedVR2:

- **Kandinsky ImageSR 2.0** (Kandinsky Lab, MIT). Pixels in, x2 or x4 out, one model step per 1024 px tile, with a creativity dial from 0 to 8. Our own node, built on ComfyUI's own Kandinsky 5 layers.
- **Steppe** (TensorForger, MIT). A 2x latent upscaler that sits between KSampler and VAE Decode, for Wan 2.1-VAE models (Krea 2, Qwen-Image, Wan) and FLUX.2-VAE models (FLUX.2, FLUX 3 Klein, MOSS-Image). A pinned copy of ComfyUI-Steppe.

> **Why a separate pack?** Both models were days old and had only community node packs. We read every line of this code.
> - It has **no network access**: no downloads, no update checks, no telemetry.
> - It checks the official weights against pinned SHA-256 hashes.
> - It is frozen: it never updates itself, so nothing new reaches your ComfyUI unless you pull a new version yourself.
>
> Native ComfyUI support for Kandinsky ImageSR was requested in [ComfyUI #17998](https://github.com/Comfy-Org/ComfyUI/issues/17998). When it lands, prefer the core nodes. This pack is for trying it now.

## Install

```
cd ComfyUI/custom_nodes
git clone --branch v0.1.0 https://github.com/JanRTstudio/ComfyUI-JanRT-Upscalers
```

No `pip install` is needed: the pack uses only what ComfyUI already ships. Restart ComfyUI.

## Weights (download by hand)

### Kandinsky ImageSR 2.0: `ComfyUI/models/kandinsky_sr/Kandinsky-ImageSR-2.0/`

Get these files from [kandinskylab/Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0/tree/7d5b5ed7def0b45b98f398c0b295a6b1658863db) (revision `7d5b5ed`) and keep its folder layout:

| File | Size | SHA-256 |
|---|---|---|
| `transformer/config.json` | 628 B | (read, not hashed) |
| `transformer/diffusion_pytorch_model-00001-of-00003.safetensors` | 4.99 GB | `999909010bf61b311b7b1d1f71a1a5e4dd39fe1e5ae8f51bb7164d24a61e383f` |
| `transformer/diffusion_pytorch_model-00002-of-00003.safetensors` | 4.99 GB | `3976b0d0879011bb6a79940aaf00c9172ee8dae18f4ee24ed7a132e6b1cca6a6` |
| `transformer/diffusion_pytorch_model-00003-of-00003.safetensors` | 268 MB | `4b0772dc003f0dd4b5ada3bd0f830cf33cdead44bc2e806096064262bb651e12` |

```
hf download kandinskylab/Kandinsky-ImageSR-2.0 --revision 7d5b5ed7def0b45b98f398c0b295a6b1658863db --local-dir ComfyUI/models/kandinsky_sr/Kandinsky-ImageSR-2.0 transformer/config.json transformer/diffusion_pytorch_model-00001-of-00003.safetensors transformer/diffusion_pytorch_model-00002-of-00003.safetensors transformer/diffusion_pytorch_model-00003-of-00003.safetensors
```

On the first load the node checks all three hashes, which takes about 10 s. It writes a small `.janrt_verified.json` beside the files and afterwards re-checks only size and date.

It also needs the FLUX.1 VAE `ae.safetensors` in `ComfyUI/models/vae/`: [Comfy-Org/z_image_turbo split_files/vae](https://huggingface.co/Comfy-Org/z_image_turbo/tree/main/split_files/vae) or FLUX.1-schnell.

### Steppe: `ComfyUI/models/latent_upscale_models/`

| File | For | SHA-256 |
|---|---|---|
| [`steppe_wan_2_1_200M_1step.safetensors`](https://huggingface.co/TensorForger/Steppe-Wan2.1) | Wan 2.1 VAE: Krea 2, Qwen-Image, Wan 2.1, Wan 2.2 14B | `ee61db8a6b754d690bdbd0deac31633beb1e0b2c46e14779133ba5f9230c0ce0` |
| [`steppe_flux_2_200M_1step.safetensors`](https://huggingface.co/TensorForger/Steppe-Flux.2) | FLUX.2 VAE: FLUX.2, FLUX 3 Klein, MOSS-Image | `66adb14dab1db5115f3db3d9ee439ca528d630c92734ecc6542c8284b48a092a` |

The 20M lite and multi-step base models also work; their hashes are in `steppe/steppe/catalog.py`. A released model whose hash doesn't match is refused.

## Nodes

| Node | What it does |
|---|---|
| Load Kandinsky ImageSR 2.0 (JanRT) | Loads the official shards. `weight_dtype` fp8 saves little on 16 GB and changes the output slightly, so keep bf16. |
| Kandinsky ImageSR Upscale (JanRT) | x2 / x4. Creativity 0 stays closest to the input, 4 is the release default, 8 invents the most. **For real photos of people, stay at 0–4: 8 can change a face.** |
| Load Steppe Upscaler (JanRT) | Lists the Steppe files you placed; checks released ones against their hash. |
| Steppe Upscale Latent (JanRT) | 2x the latent; wire it between KSampler and VAE Decode. For 4x, chain two. On illustrations, hff 0.9 on both passes adds grain to flat areas; 0.6 on the second keeps them clean. For 4x, use VAE Decode (Tiled) on 16 GB. |

## Measured on an RTX 4070 Ti SUPER 16 GB, 32 GB RAM (960×1280 in)

| | 2x | 4x |
|---|---|---|
| Kandinsky ImageSR 2.0 (this pack) | 13 s | 43 s |
| Steppe 200M (latent in, VAE decode included) | 4 s | 24 s and up (the 4K VAE decode is the limit) |

Our Kandinsky output matches the official Diffusers pipeline to 54 dB PSNR at x2 and 52 dB at x4 (bf16 rounding).

## Credits

Kandinsky Lab (model and reference pipeline), TensorForger (Steppe), ComfyUI (Kandinsky 5 layers). Details in `NOTICE.md`.
