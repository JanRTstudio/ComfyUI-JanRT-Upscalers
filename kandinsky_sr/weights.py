"""Official Kandinsky ImageSR 2.0 weights, loaded as released (3 Diffusers shards), checked against pinned SHA-256.

Release: https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0, revision 7d5b5ed7def0b45b98f398c0b295a6b1658863db.
Hashes are the Hugging Face LFS SHA-256 of that revision.
"""

import hashlib
import json
import logging
import os

REVISION = "7d5b5ed7def0b45b98f398c0b295a6b1658863db"
SHARDS = {
    "transformer/diffusion_pytorch_model-00001-of-00003.safetensors": (4988839016, "999909010bf61b311b7b1d1f71a1a5e4dd39fe1e5ae8f51bb7164d24a61e383f"),
    "transformer/diffusion_pytorch_model-00002-of-00003.safetensors": (4993423840, "3976b0d0879011bb6a79940aaf00c9172ee8dae18f4ee24ed7a132e6b1cca6a6"),
    "transformer/diffusion_pytorch_model-00003-of-00003.safetensors": (268045424, "4b0772dc003f0dd4b5ada3bd0f830cf33cdead44bc2e806096064262bb651e12"),
}
CONFIG = "transformer/config.json"
MARKER = ".janrt_verified.json"  # written beside the shards after a full hash check: {file: [size, mtime_ns, sha256]}
log = logging.getLogger("JanRT.KandinskySR")


def is_release_folder(path):
    return os.path.isfile(os.path.join(path, CONFIG)) and all(os.path.isfile(os.path.join(path, f)) for f in SHARDS)


def _sha256(path, chunk=64 * 1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def verify(folder, mode):
    """mode: 'first load' (hash once, then trust size + mtime), 'always', 'never'. Raises on any mismatch."""
    marker_path = os.path.join(folder, MARKER)
    try:
        with open(marker_path, encoding="utf-8") as f:
            marker = json.load(f)
    except (OSError, ValueError):
        marker = {}
    fresh = {}
    for name, (size, digest) in SHARDS.items():
        path = os.path.join(folder, name)
        st = os.stat(path)
        if st.st_size != size:
            raise ValueError(f"{name}: size {st.st_size}, expected {size} (official revision {REVISION[:7]})")
        known = marker.get(name)
        if mode == "never" or (mode == "first load" and known == [size, st.st_mtime_ns, digest]):
            fresh[name] = [size, st.st_mtime_ns, digest]
            continue
        log.info("Kandinsky SR: checking SHA-256 of %s", name)
        actual = _sha256(path)
        if actual != digest:
            raise ValueError(f"{name}: SHA-256 {actual} does not match the official {digest}")
        fresh[name] = [size, st.st_mtime_ns, digest]
    if mode != "never" and fresh != marker:
        try:
            with open(marker_path, "w", encoding="utf-8") as f:
                json.dump(fresh, f, indent=1)
        except OSError:
            pass  # read-only model folder: we simply hash again next time


def load_config(folder):
    with open(os.path.join(folder, CONFIG), encoding="utf-8") as f:
        return json.load(f)


def load_state_dict(folder):
    import comfy.utils
    sd = {}
    for name in SHARDS:
        sd.update(comfy.utils.load_torch_file(os.path.join(folder, name), safe_load=True))
    return sd
