"""Official Kandinsky ImageSR 2.0 weights, loaded as released (3 Diffusers shards), checked against pinned SHA-256.

Release: https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0, revision 7d5b5ed7def0b45b98f398c0b295a6b1658863db.
Hashes are the Hugging Face LFS SHA-256 of that revision. The release's transformer/config.json is bundled beside this
file (release_config.json), so the shards work on their own, in any folder (v0.2.3).
"""

import hashlib
import json
import logging
import os
import struct

REVISION = "7d5b5ed7def0b45b98f398c0b295a6b1658863db"
SHARDS = {
    "diffusion_pytorch_model-00001-of-00003.safetensors": (4988839016, "999909010bf61b311b7b1d1f71a1a5e4dd39fe1e5ae8f51bb7164d24a61e383f"),
    "diffusion_pytorch_model-00002-of-00003.safetensors": (4993423840, "3976b0d0879011bb6a79940aaf00c9172ee8dae18f4ee24ed7a132e6b1cca6a6"),
    "diffusion_pytorch_model-00003-of-00003.safetensors": (268045424, "4b0772dc003f0dd4b5ada3bd0f830cf33cdead44bc2e806096064262bb651e12"),
}
MARKER = ".janrt_verified.json"  # written beside the shards after a full hash check: {file: [size, mtime_ns, sha256]}
MARKER_KEYS = ("time_embed_table", "visual_transformer_blocks.0.xattn_bias_table")  # tensors only ImageSR has
# v0.2.4: tensors of the files ComfyUI core loads itself, not ours: ImageSR 2.0 Flash, and the 4B as re-released in one
# file (bf16 on the model page, INT8 / W4A8 ConvRot), whose modulation is baked into a table
CORE_KEYS = ("visual_transformer_blocks.0.self_attention.qkv.weight", "visual_transformer_blocks.0.visual_modulation_table")
with open(os.path.join(os.path.dirname(__file__), "release_config.json"), encoding="utf-8") as _f:
    RELEASE_CONFIG = json.load(_f)
log = logging.getLogger("JanRT.KandinskySR")
_headers = {}


def has_shards(folder):
    """True when ``folder`` itself holds the three released shards (by name and size)."""
    for name, (size, _) in SHARDS.items():
        try:
            if os.path.getsize(os.path.join(folder, name)) != size:
                return False
        except OSError:
            return False
    return True


def shard_folder(path):
    """The folder holding the shards for a release folder (``<release>/transformer`` or the folder itself), else None."""
    for folder in (os.path.join(path, "transformer"), path):
        if has_shards(folder):
            return folder
    return None


def shard_folder_of_file(path):
    """For a file picked in a list: the folder of the whole release when it is one of the shards, else None."""
    if os.path.basename(path) not in SHARDS:
        return None
    folder = os.path.dirname(os.path.abspath(path))
    return folder if has_shards(folder) else None


def tensor_names(path):
    """Tensor names of a .safetensors file, from its header only (cached by size and date)."""
    try:
        st = os.stat(path)
    except OSError:
        return set()
    key = (path, st.st_size, st.st_mtime_ns)
    if key not in _headers:
        names = set()
        try:
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                if n < 64 * 1024 * 1024:
                    names = set(json.loads(f.read(n))) - {"__metadata__"}
        except (OSError, ValueError, struct.error):
            pass
        _headers[key] = names
    return _headers[key]


def is_single_file(path):
    """The November release merged into one file (not the lab's newer one-file release: core loads that)."""
    return path.lower().endswith(".safetensors") and os.path.basename(path) not in SHARDS \
        and all(k in tensor_names(path) for k in MARKER_KEYS) and not any(k in tensor_names(path) for k in CORE_KEYS)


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


def load_state_dict(folder):
    import comfy.utils
    sd = {}
    for name in SHARDS:
        sd.update(comfy.utils.load_torch_file(os.path.join(folder, name), safe_load=True))
    return sd
