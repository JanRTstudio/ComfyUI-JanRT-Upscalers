# Notices

**`kandinsky_sr/`**: our own code, MIT (see `LICENSE`).
- It follows the official Kandinsky ImageSR 2.0 release: https://github.com/kandinskylab/kandinsky-image-sr (MIT, (c) 2026 kandinskylab), commit `6c24057`.
  - The model math follows its `baked_transformer.py` and the Diffusers Kandinsky 5 modules.
  - The tiling and creativity presets follow its `pipeline.py`.
- `kandinsky_sr/tiling.py` is copied from that repository unchanged.
- `kandinsky_sr/release_config.json` is the weights release's `transformer/config.json` (revision `7d5b5ed`, MIT), copied unchanged (v0.2.3).
- The layers come from ComfyUI core (`comfy/ldm/kandinsky5/model.py`, GPL-3.0); they are imported at run time, not copied.
- The-aSak/ComfyUI-KSR-Unofficial (MIT) was the first native port. We read it as a reference; no code was copied.
- Weights are not included. They are the official Kandinsky ImageSR 2.0 release (MIT), and its VAE is FLUX.1-schnell's `ae.safetensors` (Apache-2.0, Black Forest Labs).

**`kandinsky_flash/`**: adapted from ComfyUI pull request #18580 (https://github.com/Comfy-Org/ComfyUI/pull/18580, head `ade3371b6`), **GPL-3.0**, as ComfyUI. This folder is GPL-3.0.
- `model.py`: the Flash blocks (31x31 neighborhood attention, per-block widths, the bridge). Ours: it subclasses ComfyUI's own Kandinsky 5 model instead of changing it, and the pull request's memory-compiler scopes are left out (they stopped with an error on Windows in our test).
- `register.py`: our own code. ComfyUI's detector runs first; ours answers only for a Flash file that ComfyUI does not recognize.
- Weights are not included. They are the official Kandinsky ImageSR 2.0 Flash releases (MIT).

**`winky/`**: a copy of Comfy-WinkyUpscaler-2 by ussoewwin, https://github.com/ussoewwin/Comfy-WinkyUpscaler-2, commit `ebe9dd3`, Apache-2.0, which integrates WinkyUpscaler 2 by Luca Castelli (https://github.com/zyromay/WinkyUpscaler-2, Apache-2.0). Its `LICENSE` and `NOTICE` are kept in `winky/`.
- Our changes: node ids prefixed `JanRT` and the category moved, and the loader reads the weights from `models/upscale_models` and checks their SHA-256, all in `nodes.py`. `winkynet.py` is unchanged.
- The weights (Apache-2.0) are not included: the user downloads the author's files. The line about them in `winky/NOTICE` describes ussoewwin's repository.

**`steppe/`**: a copy of ComfyUI-Steppe by TensorForger (MIT), https://github.com/TensorForger/ComfyUI-Steppe, commit `df0ab4b`.
- Its own `LICENSE` and `NOTICE` are kept in `steppe/`.
- Our changes are listed in `steppe/CHANGES_vs_upstream_df0ab4b.patch`:
  - downloads and the update check removed;
  - pinned SHA-256 check of the released models;
  - node ids prefixed `JanRT`.
- Weights are not included (Steppe models are MIT; the Wan 2.1 VAE and FLUX.2 VAE are Apache-2.0).

**`kandinsky_vsr/`**: a copy of the Kandinsky Lab's ComfyUI node for Kandinsky 6.0 VSR 2.0, https://github.com/kandinskylab/kandinsky-video-sr (`comfyui/kandinsky6_vsr/`), commit `6544fab`, Apache-2.0 (its `LICENSE` is kept in `kandinsky_vsr/`; the repository root is MIT).
- Our changes are listed in `kandinsky_vsr/CHANGES_vs_upstream_6544fab.patch`:
  - three optional settings that port the lab's own Python-library fixes into the node (library commit `b15e2aa`): `decode_spatial_splits` and `decode_segment_frames` (decode in strips and short segments; on 16 GB the upstream node runs out of memory), and `staged_residency` (one stage's model on the GPU at a time). Defaults are 4 / 4 / on, which fit a 16 GB card; 1 / 0 / off is the upstream behavior;
  - the lab's open PR #7 (head `e501bca`): the SR sampling settings attach only to the SR DiT, so the lab's text-to-video `kandinsky6` pack keeps loading beside this one;
  - the model download route and button removed; Hub downloads refused (place the weights by hand);
  - node ids prefixed `JanRT`;
  - v0.2.1: the VAE and latent-upscaler loaders also find the weights on their own (`models/vae`, `models/latent_upscale_models`, `models/upscale_models`), recognized by their tensor names and read with a copy of the release's configs; the console names the folders searched when a list is empty; saved names load with either path separator.
- `kandinsky_vsr/bundle_configs/`: the four small config files of the Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers release (https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers, revision `02a370a`, MIT), unchanged.
- Weights are not included (Kandinsky 6.0 VSR 2.0, MIT).

**`recavsr/`**: a copy of ComfyUI-ReCaVSR by Pedro Marinho, https://github.com/PedroMarinhoDev/ComfyUI-ReCaVSR, commit `8317694`, GPL-3.0, with code adapted from ReCaVSR by USTC (https://github.com/kopperx/ReCaVSR, Apache-2.0). Its `LICENSE`, `LICENSE-APACHE` and `NOTICE` are kept in `recavsr/`.
- Our changes are listed in `recavsr/CHANGES_vs_upstream_8317694.patch`: node ids prefixed `JanRT`, category moved. The code is otherwise unchanged.
- Weights are not included: the prompt, FlashDecoder and bf16 transformer are kopper/ReCaVSR (Apache-2.0 on its model card, read 2026-12-02); the int8 transformer is Pedro Marinho's conversion (https://huggingface.co/PedroMarinhoDev/ReCaVSR-ComfyUI).
