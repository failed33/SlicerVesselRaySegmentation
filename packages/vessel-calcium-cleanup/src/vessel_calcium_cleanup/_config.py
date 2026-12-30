"""Supported numerical settings and reproducible reviewed-recipe loading."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FarWallRecipe:
    """Set the physical search limits for the second far-wall pass.

    Attributes
    ----------
    neighbor_mm
        Maximum length of one native-grid step from calcium to a wall candidate.
    exterior_mm
        Maximum length of the two-step search for the pre-calcium exterior.
    seed_mm
        Maximum distance to an axial edit belonging to the same vessel branch.
    """

    neighbor_mm: float = 1.2
    exterior_mm: float = 2.0
    seed_mm: float = 2.0

    def __post_init__(self) -> None:
        _positive_settings(self, excluding=set())

    def to_dict(self) -> dict[str, Any]:
        """Return the versioned numerical policy for a per-case release record."""
        return {"algorithm": "far_wall_r2", **asdict(self)}


@dataclass(frozen=True)
class LumenRecipe:
    """Set the contrast thresholds and physical limits of the lumen steps.

    Attributes
    ----------
    edge
        Peel edge voxels darker than this fraction of the brightest lumen nearby.
    peak_radius_mm
        Search radius for that brightest lumen.
    maximum_gap_mm
        Rejoin pieces of one label component across gaps up to this route length.
    plaque_seed
        Plaque starts where the contrast exceeds this value.
    plaque_growth
        Plaque grows from there through contrast above this lower value.
    blooming_mm
        Within this distance of plaque, keep only lumen about three voxels wide.
    minimum_volume_mm3
        Remove separate pieces below this volume.
    far_wall
        Limits of the far-wall passes. ``exterior_mm`` also bounds the distance between
        calcium and the vessel border for layers of any thickness.
    """

    edge: float = 0.5
    peak_radius_mm: float = 1.5
    maximum_gap_mm: float = 5.0
    plaque_seed: float = 1.5
    plaque_growth: float = 1.2
    blooming_mm: float = 1.0
    minimum_volume_mm3: float = 20.0
    far_wall: FarWallRecipe = field(default_factory=FarWallRecipe)

    def __post_init__(self) -> None:
        if not 0 < self.edge < 1 < self.plaque_growth <= self.plaque_seed:
            raise ValueError("Lumen thresholds must satisfy 0 < edge < 1 < growth <= seed")
        _positive_settings(self, excluding={"far_wall"})

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> LumenRecipe:
        """Read the ``lumen`` settings of a release recipe."""
        settings = record["lumen"]
        return cls(**settings | {"far_wall": FarWallRecipe(**settings["far_wall"])})

    def to_record(self) -> dict[str, Any]:
        """Return the JSON-compatible record that ``from_record`` reads."""
        return {"lumen": asdict(self)}


@dataclass(frozen=True)
class CastingConfig:
    """Set the physical geometry of the evidence rays.

    Attributes
    ----------
    origin_spacing_mm
        Maximum centerline distance between neighbouring ray origins.
    num_rays
        Rays per origin.
    step_mm
        Distance between the samples of a ray.
    length_mm
        Length of a ray that stays inside the volume.
    """

    origin_spacing_mm: float = 1.0
    num_rays: int = 1024
    step_mm: float = 0.25
    length_mm: float = 30.0

    @property
    def samples(self) -> int:
        """Samples of a ray that stays inside the volume."""
        return int(self.length_mm / self.step_mm)


@dataclass(frozen=True)
class SamplingConfig:
    """Set tile sizes and selection budgets for already sampled rays.

    These settings control evidence collection, not raw ray casting or its backend.

    Attributes
    ----------
    core_mm
        Positive core width in millimetres, before HU-cell alignment.
    context_mm
        Context width in millimetres; must cover the core. Alignment can enlarge
        the realised context, which includes at least one HU-cell halo.
    rays_per_owner_core
        Positive maximum number of selected rays per owner and core.
    """

    core_mm: float = 20.0
    context_mm: float = 40.0
    rays_per_owner_core: int = 128

    def __post_init__(self) -> None:
        if not np.isfinite([self.core_mm, self.context_mm]).all():
            raise ValueError("Core and context sizes must be finite millimetre lengths")
        if self.core_mm <= 0 or self.context_mm < self.core_mm:
            raise ValueError("Context must cover a positive core")
        if type(self.rays_per_owner_core) is not int or self.rays_per_owner_core < 1:
            raise ValueError("The per-owner ray budget must be positive")


@dataclass(frozen=True)
class GraphConfig:
    """Configure branch-local HU-distribution transport on the native grid.

    Attributes
    ----------
    cell_stride
        Positive HU-cell width in voxels along each ZYX axis.
    min_mad
        Positive lower bound on median absolute HU deviation.
    trim_keep
        Central histogram fraction retained for comparison, in ``(0, 1]``.
    cut_low_mad
        Retained schema-1 lower-bound multiplier; unused by cleanup.
    cut_low_floor_hu
        Retained schema-1 lower-bound HU margin; unused by cleanup.
    calcium_mad
        Positive MAD multiplier for the strong calcium threshold.
    calcium_floor_hu
        Positive minimum HU margin above the transported lumen median.
    """

    cell_stride: int = 6
    min_mad: float = 8.0
    trim_keep: float = 0.8
    cut_low_mad: float = 4.0
    cut_low_floor_hu: float = 60.0
    calcium_mad: float = 5.0
    calcium_floor_hu: float = 120.0

    def __post_init__(self) -> None:
        if type(self.cell_stride) is not int or self.cell_stride < 1:
            raise ValueError("Graph cell stride must be a positive integer")
        if not 0 < self.trim_keep <= 1:
            raise ValueError("Graph trim_keep must be in (0, 1]")
        _positive_settings(self, excluding={"cell_stride", "trim_keep"})


@dataclass(frozen=True)
class RayConfig:
    """Configure the stable-lumen prefix used to locate regional HU rises.

    Attributes
    ----------
    stable_max_deviation_fraction
        Positive allowed deviation as a fraction of the absolute reference HU.
    stable_min_tolerance_hu
        Positive minimum HU tolerance, combined with the fractional tolerance.
    stable_min_length
        Positive minimum number of consecutive stable physical samples.
    """

    stable_max_deviation_fraction: float = 0.15
    stable_min_tolerance_hu: float = 15.0
    stable_min_length: int = 3

    def __post_init__(self) -> None:
        _positive_settings(self, excluding={"stable_min_length"})
        if type(self.stable_min_length) is not int or self.stable_min_length < 1:
            raise ValueError("Stable length must be a positive integer")


@dataclass(frozen=True)
class EvidenceConfig:
    """Configure anchor, material, distribution and ray evidence.

    Attributes
    ----------
    graph
        HU-cell transport and strong calcium threshold settings.
    rays
        Stable-lumen prefix settings.
    graph_budget_hu
        Positive accumulated distribution-drift budget in HU.
    graph_anchor_voxels
        Positive number of anchor voxels required to seed an HU cell.
    minimum_bulk_voxels
        Positive minimum connected-body size for bulk qualification.
    anchor_min_depth
        Minimum relative lumen depth, in ``[0, 1]``; dimensionless.
    regional_ratio
        Optional positive HU/reference ratio required for distribution evidence.
    ray_min_origins
        Positive minimum number of distinct ray origins supporting a voxel.
    growth_calcium_mad
        Positive MAD multiplier for the weaker growth threshold.
    growth_calcium_floor_hu
        Positive minimum HU margin for the weaker growth threshold.

    Notes
    -----
    Constructor defaults are generic settings. Use ``load_recipe()`` for the
    reviewed recipe, which requires four anchor voxels per graph seed rather
    than this constructor's default of twenty.
    """

    graph: GraphConfig = field(default_factory=GraphConfig)
    rays: RayConfig = field(default_factory=RayConfig)
    graph_budget_hu: float = 60.0
    graph_anchor_voxels: int = 20
    minimum_bulk_voxels: int = 20
    anchor_min_depth: float = 0.56
    regional_ratio: float | None = None
    ray_min_origins: int = 2
    growth_calcium_mad: float = 3.0
    growth_calcium_floor_hu: float = 80.0

    def __post_init__(self) -> None:
        if not 0 <= self.anchor_min_depth <= 1:
            raise ValueError("Anchor depth must be in [0, 1]")
        self._validate_counts()
        values = [self.graph_budget_hu, self.growth_calcium_mad, self.growth_calcium_floor_hu]
        if self.regional_ratio is not None:
            values.append(self.regional_ratio)
        if not np.isfinite(values).all() or min(values) <= 0:
            raise ValueError("Evidence thresholds must be finite and positive")

    def _validate_counts(self) -> None:
        for name in ("graph_anchor_voxels", "minimum_bulk_voxels", "ray_min_origins"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class CleanupRecipe:
    """Hold a complete algorithm configuration and its sampling policy.

    Attributes
    ----------
    algorithm
        Evidence and numerical algorithm settings.
    sampling
        Physical tiling and per-owner ray-selection policy.
    schema_version
        Serialized recipe schema version. The record loaders support version 1.
    historical_ray_settings
        Retired ray fields retained by the loaders for exact record round trips.
        Preserve these loader-owned values when creating a variant.

    Notes
    -----
    Use ``load_recipe`` or ``from_record`` to validate external configuration.
    Direct construction assembles trusted value objects and does not perform
    the loaders' complete schema validation. Frozen fields do not make borrowed
    objects deeply immutable.

    Examples
    --------
    Load reviewed defaults once, then create a typed variant without changing
    the original settings or editing a JSON record:

    >>> from dataclasses import replace
    >>> from vessel_calcium_cleanup import load_recipe
    >>> reviewed = load_recipe()
    >>> variant = replace(
    ...     reviewed,
    ...     sampling=replace(reviewed.sampling, rays_per_owner_core=64),
    ... )
    >>> reviewed.sampling.rays_per_owner_core
    128
    >>> variant.sampling.rays_per_owner_core
    64
    """

    algorithm: EvidenceConfig
    sampling: SamplingConfig
    schema_version: int = 1
    historical_ray_settings: tuple[tuple[str, Any], ...] = field(default=(), repr=False)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible record with algorithm, sampling and schema.

        Retired ray settings are preserved. Changing the returned record does
        not change recipes created by the record loaders. Pass an edited,
        complete record through ``from_record`` before executing a variant.
        """
        algorithm = asdict(self.algorithm)
        algorithm["rays"].update(dict(self.historical_ray_settings))
        return {
            "schema_version": self.schema_version,
            "algorithm": algorithm,
            "sampling": asdict(self.sampling),
        }


def load_recipe(path: str | Path | None = None) -> CleanupRecipe:
    """Load and validate a complete recipe, preserving retired metadata.

    Parameters
    ----------
    path
        JSON file to read. ``None`` loads the bundled reviewed recipe.

    Raises
    ------
    ValueError
        If JSON is ambiguous, incomplete, mistyped or outside schema 1.
    OSError
        If the requested recipe cannot be read.

    Examples
    --------
    >>> from vessel_calcium_cleanup import load_recipe
    >>> recipe = load_recipe()
    >>> recipe.sampling.rays_per_owner_core
    128
    >>> recipe.algorithm.graph_anchor_voxels
    4
    """
    text = (
        Path(path).read_text()
        if path is not None
        else files("vessel_calcium_cleanup").joinpath("recipes/reviewed_v1.json").read_text()
    )
    return from_record(read_json(text))


@dataclass(frozen=True)
class LabelRecipe:
    """Hold the settings of ``clean_label``; the defaults are the approved recipe.

    Attributes
    ----------
    casting
        Geometry of the evidence rays.
    calcium
        Settings of the calcium detector, by default those of ``load_recipe()``.
    lumen
        Settings of every step around the detector.
    """

    casting: CastingConfig = field(default_factory=CastingConfig)
    calcium: CleanupRecipe = field(default_factory=load_recipe)
    lumen: LumenRecipe = field(default_factory=LumenRecipe)


_RETIRED_RAY_FIELDS = (
    "bone_outside_ratio",
    "hu_ceiling",
    "fisher_max_search",
    "fisher_min_segment",
)


def _positive_settings(settings: Any, excluding: set[str]) -> None:
    values = [value for name, value in asdict(settings).items() if name not in excluding]
    if not np.isfinite(values).all() or min(values) <= 0:
        raise ValueError("Numerical thresholds must be finite and positive")


def from_record(payload: dict[str, Any]) -> CleanupRecipe:
    """Validate a complete schema-1 record and return its frozen recipe.

    Parameters
    ----------
    payload
        JSON-compatible object containing ``schema_version``, ``algorithm`` and
        ``sampling``. All nested settings are required; no defaults or overlays
        are applied. The input mapping is not modified.

    Raises
    ------
    ValueError
        If fields are missing, unknown, mistyped, nonfinite or outside their
        allowed ranges, or the schema version is unsupported.

    Examples
    --------
    >>> from vessel_calcium_cleanup import from_record, load_recipe
    >>> record = load_recipe().to_dict()
    >>> record["sampling"]["rays_per_owner_core"] = 32
    >>> from_record(record).sampling.rays_per_owner_core
    32
    """
    _validate_structure(payload)
    _validate_numbers(payload["algorithm"], "algorithm")
    _validate_numbers(payload["sampling"], "sampling")
    options: dict[str, Any] = dict(payload["algorithm"])
    ray_values: dict[str, Any] = dict(options.pop("rays"))
    historical = tuple(
        (name, ray_values.pop(name)) for name in _RETIRED_RAY_FIELDS if name in ray_values
    )
    algorithm = EvidenceConfig(
        graph=GraphConfig(**options.pop("graph")), rays=RayConfig(**ray_values), **options
    )
    return CleanupRecipe(
        algorithm, SamplingConfig(**payload["sampling"]), historical_ray_settings=historical
    )


def _validate_structure(payload: dict) -> None:
    _require_fields(payload, {"schema_version", "algorithm", "sampling"}, "recipe")
    if type(payload["schema_version"]) is not int or payload["schema_version"] != 1:
        raise ValueError("Unsupported cleanup recipe schema; expected version 1")
    for value, model, label in (
        (payload["algorithm"], EvidenceConfig, "algorithm"),
        (payload["sampling"], SamplingConfig, "sampling"),
    ):
        _require_fields(value, {item.name for item in fields(model)}, label)
    _require_fields(
        payload["algorithm"]["graph"], {item.name for item in fields(GraphConfig)}, "graph"
    )
    _require_fields(
        payload["algorithm"]["rays"],
        {item.name for item in fields(RayConfig)},
        "rays",
        optional=set(_RETIRED_RAY_FIELDS),
    )


def _validate_numbers(values: dict, label: str) -> None:
    for name, value in values.items():
        if isinstance(value, dict):
            _validate_numbers(value, f"{label}.{name}")
        elif name == "regional_ratio" and value is None:
            continue
        elif type(value) not in (int, float) or not np.isfinite(value):
            raise ValueError(f"{label}.{name} must be a finite JSON number")


def _require_fields(
    value: Any,
    required: set[str],
    label: str,
    *,
    optional: frozenset[str] | set[str] = frozenset(),
) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")  # noqa: TRY004 -- invalid JSON schema
    missing = required - value.keys()
    unknown = value.keys() - required - optional
    if missing or unknown:
        raise ValueError(
            f"{label}: missing fields {sorted(missing)}; unknown fields {sorted(unknown)}"
        )


def read_json(text: str) -> dict[str, Any]:
    """Reject ambiguous duplicate fields and nonstandard JSON numbers."""

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate JSON field: {key}")
            result[key] = value
        return result

    def reject_constant(value: str) -> None:
        raise ValueError(f"Invalid JSON number: {value}")

    return json.loads(text, object_pairs_hook=pairs, parse_constant=reject_constant)
