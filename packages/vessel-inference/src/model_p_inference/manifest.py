"""The ModelP bundle: one directory holding ``manifest.json`` and three hash-bound graphs."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator
from ray_patch_inference.constants import FEATURE_CHANNELS
from ray_patch_inference.metadata import require_v6_metadata

from .context import required_context_halo

MANIFEST: Final[str] = "manifest.json"
GRAPHS: Final[tuple[str, ...]] = ("context.onnx", "rays.onnx", "decoder.onnx")

Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Positive = Annotated[int, Field(gt=0)]
PositiveTriple = tuple[Positive, Positive, Positive]


class ModelPManifest(BaseModel):
    """ModelO's export metadata keys plus ModelP's hparam-named keys.

    Literal fields admit only the variant the serving graphs implement; free strings
    record provenance. The v6 sampling and planner keys hold ``V6_METADATA``'s strings.
    The exporter verifies the dataset allow-list. ``grid_alignment_zyx`` must equal
    the cumulative strides and the halo must cover ``required_context_halo`` and be
    a multiple of the alignment, so serving's stride-aligned context tiles reproduce
    the training features.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    model_family: Literal["ModelP"]
    feature_channels: tuple[str, ...]
    refiner_kind: str
    decoder_inputs: Literal["latents"]
    mask_loss: str
    interval_support_mode: str
    ray_distribution: str
    ray_context_policy: str
    bridge_ray_context: Literal["post_moe", "none"]
    group_norm_export: str
    input_dataset_version: str
    input_recipe_sha256: Sha256
    origin_sampling_policy: str
    origin_hu_policy: str
    source_grid: str
    spatial_channels: PositiveTriple
    spatial_projection_channels: Positive
    spatial_strides: tuple[PositiveTriple, PositiveTriple]
    halo_voxels: Positive
    grid_alignment_zyx: PositiveTriple
    membership_mode: Literal["token"]
    ray_encoder_context: Literal["local"]
    ray_context_graph: Literal["none"]
    bridge_sample_support: Literal["all"]
    bridge_pooling: Literal["sum"]
    deepsets_hidden: Positive
    patch_overlap: str
    context_margin_voxels: str
    gather_margin_voxels: str
    checkpoint_sha256: Sha256
    graphs: dict[str, Sha256]

    @model_validator(mode="after")
    def _serving_contract(self) -> ModelPManifest:
        require_v6_metadata(self.model_dump(), "ModelP")
        if self.feature_channels != FEATURE_CHANNELS:
            raise ValueError(f"ModelP feature_channels must be {list(FEATURE_CHANNELS)}")
        if sorted(self.graphs) != sorted(GRAPHS):
            raise ValueError(f"ModelP graphs must hash exactly {list(GRAPHS)}")
        first, second = self.spatial_strides
        if self.grid_alignment_zyx != tuple(a * b for a, b in zip(first, second, strict=True)):
            raise ValueError("ModelP grid_alignment_zyx must equal the cumulative spatial strides")
        halo = max(required_context_halo(self.spatial_strides))
        if self.halo_voxels < halo:
            raise ValueError(f"ModelP halo_voxels must be at least {halo} for spatial_strides")
        if any(self.halo_voxels % alignment for alignment in self.grid_alignment_zyx):
            raise ValueError("ModelP halo_voxels must be a multiple of grid_alignment_zyx")
        return self


def load_manifest(directory: Path) -> ModelPManifest:
    """Validate ``manifest.json`` and the SHA-256 of every graph it names."""
    manifest = ModelPManifest.model_validate_json((directory / MANIFEST).read_bytes())
    for name, digest in manifest.graphs.items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"ModelP {name} differs from its manifest hash")
    return manifest
