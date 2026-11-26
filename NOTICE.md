# Notices

**`kandinsky_sr/`**: our own code, MIT (see `LICENSE`).
- It follows the official Kandinsky ImageSR 2.0 release: https://github.com/kandinskylab/kandinsky-image-sr (MIT, (c) 2026 kandinskylab), commit `6c24057`.
  - The model math follows its `baked_transformer.py` and the Diffusers Kandinsky 5 modules.
  - The tiling and creativity presets follow its `pipeline.py`.
- `kandinsky_sr/tiling.py` is copied from that repository unchanged.
- The layers come from ComfyUI core (`comfy/ldm/kandinsky5/model.py`, GPL-3.0); they are imported at run time, not copied.
- The-aSak/ComfyUI-KSR-Unofficial (MIT) was the first native port. We read it as a reference; no code was copied.
- Weights are not included. They are the official Kandinsky ImageSR 2.0 release (MIT), and its VAE is FLUX.1-schnell's `ae.safetensors` (Apache-2.0, Black Forest Labs).

**`steppe/`**: a copy of ComfyUI-Steppe by TensorForger (MIT), https://github.com/TensorForger/ComfyUI-Steppe, commit `df0ab4b`.
- Its own `LICENSE` and `NOTICE` are kept in `steppe/`.
- Our changes are listed in `steppe/CHANGES_vs_upstream_df0ab4b.patch`:
  - downloads and the update check removed;
  - pinned SHA-256 check of the released models;
  - node ids prefixed `JanRT`.
- Weights are not included (Steppe models are MIT; the Wan 2.1 VAE and FLUX.2 VAE are Apache-2.0).
