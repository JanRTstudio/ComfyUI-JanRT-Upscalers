"""
Released Steppe models, their Hugging Face repositories and pinned SHA-256 (HF LFS hashes, read 2026-11-26:
TensorForger/Steppe-Wan2.1 @ 8dab912, TensorForger/Steppe-Flux.2 @ ed6867c).
JanRT copy: no downloads and no update checks. Models are placed in models/latent_upscale_models by hand.
"""

import logging
from dataclasses import dataclass

logger = logging.getLogger("steppe")

@dataclass(frozen=True)
class CatalogEntry:
    file_name: str
    repository: str
    latent_space: str
    kind: str
    version: str
    description: str
    sha256: str = ""


CATALOG: tuple[CatalogEntry, ...] = (
    CatalogEntry(
        file_name="steppe_wan_2_1_200M_1step.safetensors",
        repository="TensorForger/Steppe-Wan2.1",
        latent_space="wan_2_1",
        kind="single_step",
        version="1.0",
        description="Default: single step, quality of the 20 step base model.",
        sha256="ee61db8a6b754d690bdbd0deac31633beb1e0b2c46e14779133ba5f9230c0ce0",
    ),
    CatalogEntry(
        file_name="steppe_wan_2_1_200M_base.safetensors",
        repository="TensorForger/Steppe-Wan2.1",
        latent_space="wan_2_1",
        kind="flow",
        version="1.0",
        description="Multi step base model: most control (steps, CFG on hff), research; same quality as the 1-step model.",
        sha256="85503d7004174431d40aa57ebeb3bfeb4501cbb5449800905c412fd73159f55e",
    ),
    CatalogEntry(
        file_name="steppe_wan_2_1_20M_1step.safetensors",
        repository="TensorForger/Steppe-Wan2.1",
        latent_space="wan_2_1",
        kind="single_step",
        version="1.0",
        description="Lite: single step, 10x smaller; very large outputs, real time use.",
        sha256="5fc67dd2515788637010f42bf5436152295a240cc9840c86bdc746fb1e61a779",
    ),
    CatalogEntry(
        file_name="steppe_flux_2_200M_1step.safetensors",
        repository="TensorForger/Steppe-Flux.2",
        latent_space="flux_2",
        kind="single_step",
        version="1.0",
        description="FLUX.2 default: single step, quality of the 30 step base model (images).",
        sha256="66adb14dab1db5115f3db3d9ee439ca528d630c92734ecc6542c8284b48a092a",
    ),
    CatalogEntry(
        file_name="steppe_flux_2_200M_base.safetensors",
        repository="TensorForger/Steppe-Flux.2",
        latent_space="flux_2",
        kind="flow",
        version="1.0",
        description="FLUX.2 multi step base model: most control (steps, CFG on hff), research; same quality as the 1-step model.",
        sha256="971eadbcd75908b904da29c50b7258c3f08501c32812f7c7301a74fe0b11eb2d",
    ),
    CatalogEntry(
        file_name="steppe_flux_2_20M_1step.safetensors",
        repository="TensorForger/Steppe-Flux.2",
        latent_space="flux_2",
        kind="single_step",
        version="1.0",
        description="FLUX.2 lite: single step, 10x smaller; very large outputs, real time use (with a tiny decoder).",
        sha256="639ff10e85b22b31a74170af3fcbe1e81fcde63a99c19921ef2b4a0085cf63b7",
    ),
)
CATALOG_BY_FILE_NAME = {entry.file_name: entry for entry in CATALOG}
