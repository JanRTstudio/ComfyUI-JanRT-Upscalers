# Changelog

## v0.2.3 (2026-12-09)

Kandinsky ImageSR 2.0 now loads like any other model, after a viewer's report: on ComfyUI Desktop the weights placed in `models/kandinsky_sr` never showed up, and the custom `KANDINSKY_SR` input made wiring hard.

- **Core Load Diffusion Model reads it.** Put the three released shards in `models/diffusion_models/` (any subfolder, flat or in `transformer/`), pick any of the three, and all three load, hash-checked. A one-file transformer (the shards merged) loads too. No `config.json` needed: the pack carries the release's.
- **Kandinsky ImageSR Upscale takes a `MODEL`.** Its input is now `model` (was `sr_model`, type `KANDINSKY_SR`). Workflows saved with v0.2.2 or earlier lose that one link: wire Load Diffusion Model into it, or download the workflow again (comfyui-workflows `2611-upscalers`, updated).
- **Our loader is optional now.** Load Kandinsky ImageSR 2.0 (JanRT) still works: it searches `models/diffusion_models` and `models/kandinsky_sr` (the old place), gives a `MODEL`, keeps the `verify` setting, and names every folder it searched when it finds nothing.
- Same output: on a 960x1280 x2, Load Diffusion Model (on a shard or a merged file) and our loader (on the old folder or a merged file) give identical pixels, and the same picture as v0.2.2 (49.4 dB against the lab's own pipeline for both). The video workflow's x4 matches the video's result (53.8 dB).

## v0.2.2 (2026-12-03)

ReCaVSR on an older ComfyUI, after a viewer's report: its two nodes were listed under Missing Node Packs although the pack was installed.

- **The README says what ComfyUI it needs: v0.46.0 or newer.** ReCaVSR imports core attention added in ComfyUI v0.38.0, and its `kernels: fast` setting uses a comfy-kitchen kernel that ComfyUI v0.46.0 brings in. On an older ComfyUI the other nodes load, but ReCaVSR's two don't.
- **The console says to update ComfyUI** when ReCaVSR doesn't load, instead of pointing to `requirements.txt` (ReCaVSR needs no extra package).
- No code change to any node: same output as v0.2.1.

## v0.2.1 (2026-12-03)

Kandinsky VSR loaders, after a viewer's report: the VAE and latent-upscaler boxes stayed red and their lists would not open.

- **Weights on their own now work.** The VAE is also found in `models/vae/`, the latent upscaler in `models/latent_upscale_models/` or `models/upscale_models/`, the DiT anywhere in `models/diffusion_models/`, under any file name and without `config.json`. The files are recognized by their tensor names and read with the pack's copy of the release's configs (`kandinsky_vsr/bundle_configs/`).
- **An empty list says why.** The console names every folder it searched.
- **Workflows load on any system.** A model name saved on Windows (`\`) loads on Linux and Mac (`/`) in our two loaders, and back. (Core's Load Diffusion Model still needs the model picked once on the other system.)
- Same output: x2 on a 17-frame portrait clip gives identical frames from the bundle (v0.2.0), the bundle with `/` paths, and three loose renamed files.

## v0.2.0 (2026-12-02)

Kandinsky VSR 2.0 (the lab's node, with its memory fix ported) and ReCaVSR (Pedro Marinho's port).

## v0.1.0 (2026-11-26)

Kandinsky ImageSR 2.0 (our own node) and Steppe.
