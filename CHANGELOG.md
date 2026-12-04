# Changelog

## v0.2.2 (2026-12-03)

ReCaVSR on an older ComfyUI, after a viewer's report: its two nodes were listed under Missing Node Packs although the pack was installed.

- **The README says what ComfyUI it needs: v0.46.0 or newer.** ReCaVSR imports core attention added in ComfyUI v0.38.0, and its `kernels: fast` setting uses a comfy-kitchen kernel that ComfyUI v0.46.0 brings in. On an older ComfyUI the other nodes load, but ReCaVSR's two don't.
- **The console says to update ComfyUI** when ReCaVSR doesn't load, instead of pointing to `requirements.txt` (ReCaVSR needs no extra package).
- No code change to any node: same output as v0.2.1.

## v0.2.1 (2026-12-03)

Kandinsky VSR loaders, after a viewer's report: the VAE and latent-upscaler boxes stayed red and their lists would not open.

- **Weights on their own now work.** The VAE is also found in `models/vae/`, the latent upscaler in `models/latent_upscale_models/` or `models/upscale_models/`, the DiT anywhere in `models/diffusion_models/`, under any file name and without `config.json`. The files are recognised by their tensor names and read with the pack's copy of the release's configs (`kandinsky_vsr/bundle_configs/`).
- **An empty list says why.** The console names every folder it searched.
- **Workflows load on any system.** A model name saved on Windows (`\`) loads on Linux and Mac (`/`) in our two loaders, and back. (Core's Load Diffusion Model still needs the model picked once on the other system.)
- Same output: x2 on a 17-frame portrait clip gives identical frames from the bundle (v0.2.0), the bundle with `/` paths, and three loose renamed files.

## v0.2.0 (2026-12-02)

Kandinsky VSR 2.0 (the lab's node, with its memory fix ported) and ReCaVSR (Pedro Marinho's port).

## v0.1.0 (2026-11-26)

Kandinsky ImageSR 2.0 (our own node) and Steppe.
