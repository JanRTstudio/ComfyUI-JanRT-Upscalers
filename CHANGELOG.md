# Changelog

## v0.3.0 (2026-12-30)

**Kandinsky ImageSR 2.0 Flash and WinkyUpscaler 2.**

- **Flash loads in ComfyUI's own Load Diffusion Model** (bf16, INT8 and W4A8 files). ComfyUI's own support is still an open pull request ([#18580](https://github.com/Comfy-Org/ComfyUI/pull/18580)); until it lands, this pack teaches the core loader to read the files. There is no node of ours in the workflow: scheduler, sampler and VAE are ComfyUI's.
- **It steps aside by itself.** ComfyUI is always asked first. Once your ComfyUI knows Flash, its code runs and ours does nothing, and the same workflow keeps working. Tested on the pull request's checkout: our code was not used, and the output did not change.
- **Same picture as the pull request's code:** 48 to 54 dB on six test pictures (x2 and x4, W4A8). On ComfyUI v0.50.0 and an RTX 4070 Ti SUPER, a 480x640 picture at x2 takes about a second, and a 960x1280 one at x4 with tiled VAE 35 to 37s (9 GB peak).
- **WinkyUpscaler 2** by Luca Castelli, for small text at x2: two new nodes, a pinned copy of ussoewwin's Comfy-WinkyUpscaler-2. Put the author's file in `models/upscale_models/` (link in the README).
- Flash needs ComfyUI v0.50.0 or newer. On an older one the console says so, and the rest of the pack still loads.
- No change to the other nodes.

## v0.2.4 (2026-12-26)

**Kandinsky ImageSR 2.0 now runs on ComfyUI's own nodes (v0.50.0 or newer), and this version stops getting in their way.** The lab has replaced the three November files on its model page with one newer file, and also offers an INT8 one. v0.2.3 claimed those in Load Diffusion Model and stopped with `checkpoint does not match the 2.0 release: ... (26, 512) vs (19, 512)`, even in the official template.

- **The lab's newer files go to ComfyUI.** Tested with the INT8 file: the official template's nodes run with this pack installed.
- **Our own ImageSR nodes stay, for the three November files only.** Same loading path, same output (65.1 dB against the November run, at x2).
- **Clear messages.** Our loader no longer lists the newer files, and our upscale node says which template to open when it gets one.

Kandinsky ImageSR 2.0 **Flash** also loads with this pack installed. Flash (the 2B model, coming to ComfyUI in [#18580](https://github.com/Comfy-Org/ComfyUI/pull/18580), still open on Dec 26) carries the same marker tensors as the 4B release, so v0.2.3 claimed Flash files in Load Diffusion Model and stopped with `checkpoint does not match the 2.0 release: blocks 47 ... vs 50`.

- **The pack only claims the 4B release now.** A file whose shapes are not the 4B release's goes back to ComfyUI core, so core loads Flash (bf16, int8 and w4a8 tested on the PR's checkout).
- **Load Kandinsky ImageSR 2.0 (JanRT) no longer lists Flash files** (it skips files with a fused `qkv` attention weight or a baked modulation table).
- No change for the 4B: same loading path, same output (64.9 dB between v0.2.3 and v0.2.4 runs, the noise between two ComfyUI sessions; runs within one session are identical).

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
