"""Array contracts. All coordinates and spacing follow native Z, Y, X order."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray
from vessel_rays.geometry import FIXED_POINT_SCALE

type BoolArray = NDArray[np.bool_]
type FloatArray = NDArray[np.floating]
type IntArray = NDArray[np.integer]


def _validate_spacing(spacing: np.ndarray, message: str) -> None:
    """Require one finite positive physical length per ZYX axis."""
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError(message)


@dataclass(frozen=True)
class SourceVolume:
    """Aligned CT, original foreground and branch ownership on one native grid.

    Owners are zero-based branch IDs; negative values denote unowned voxels.
    Unowned foreground is preserved. Spacing is in millimetres, in ZYX order.
    Arrays are borrowed read-only during cleanup, without an input-volume copy.

    Attributes
    ----------
    hu
        Native CT intensities in HU, shape ``(Z, Y, X)``.
    foreground
        Boolean original segmentation with the same shape as ``hu``.
    owners
        Integer branch IDs with the same shape. Nonnegative IDs may occur only
        inside foreground; negative values mark unowned voxels.
    spacing_zyx
        Three finite positive voxel lengths in millimetres, normalized to
        a float64 array in ZYX order.

    Raises
    ------
    ValueError
        If grids, ownership, foreground dtype or spacing violate these contracts.
    """

    hu: np.ndarray
    foreground: np.ndarray
    owners: np.ndarray
    spacing_zyx: np.ndarray

    def __post_init__(self) -> None:
        self._validate_volumes()
        spacing = np.asarray(self.spacing_zyx, dtype=np.float64)
        _validate_spacing(
            spacing, "spacing_zyx must contain three finite positive millimetre lengths"
        )
        object.__setattr__(self, "spacing_zyx", spacing)

    def _validate_volumes(self) -> None:
        if self.hu.ndim != 3 or self.foreground.shape != self.hu.shape:
            raise ValueError("CT and foreground must be aligned three-dimensional arrays")
        if self.foreground.dtype != bool or self.owners.shape != self.hu.shape:
            raise ValueError("Foreground must be Boolean and owners must share the CT shape")
        if not np.issubdtype(self.owners.dtype, np.integer):
            raise ValueError("Owners must contain integer branch IDs")
        if np.any((self.owners >= 0) & ~self.foreground):
            raise ValueError("Owned voxels must belong to the original foreground")


@dataclass(frozen=True)
class RaySamples:
    """Packed physical rays with monotone, first-exit positive-prefix labels.

    A sample at index i lies at origin + (i + 1) * step. Origins and steps are
    absolute signed fixed-point voxel coordinates, using the supplied scale.
    Offsets partition the flat HU/prefix arrays. Owner IDs identify each ray's
    selected branch. The origin's raw HU is supplied separately at k=0.

    Attributes
    ----------
    origins_zyx_fixed
        Integer absolute fixed-point origins, shape ``(N, 3)``, in ZYX order.
    steps_zyx_fixed
        Integer nonzero step vectors, shape ``(N, 3)``, on the same lattice.
    offsets
        Integer packed boundaries, shape ``(N + 1,)``. Start at zero, increase
        strictly for each nonempty ray and end at the flat sample count ``M``.
    hu
        Physical HU samples, shape ``(M,)``; rays may have different lengths.
    positive_prefix
        Binary labels, shape ``(M,)``. Each ray has only its initial positive
        run; a fully positive ray is censored and an empty prefix is allowed.
    owners
        Integer zero-based branch IDs, shape ``(N,)``.
    origin_hu
        Stored HU at each physical origin, shape ``(N,)``. Missing/nonfinite
        values remain representable; they cannot establish lumen anchors.
    scale
        Positive even integer fixed-point scale. Divide coordinates by it to
        obtain voxel coordinates; the default is 65,536.

    Raises
    ------
    ValueError
        If geometry, scale, packed offsets, alignment or prefix labels are invalid.

    Notes
    -----
    Voxel rounding occurs in the absolute frame before context translation.
    Zero rays are represented by empty per-ray/sample arrays and offsets ``[0]``.
    Arrays are borrowed and must not be modified during cleanup.
    """

    origins_zyx_fixed: np.ndarray
    steps_zyx_fixed: np.ndarray
    offsets: np.ndarray
    hu: np.ndarray
    positive_prefix: np.ndarray
    owners: np.ndarray
    origin_hu: np.ndarray
    scale: int = FIXED_POINT_SCALE

    def __post_init__(self) -> None:
        self._validate_geometry()
        self._validate_samples()
        self._validate_positive_prefix()

    def _validate_geometry(self) -> None:
        count = len(self.origins_zyx_fixed)
        if self.origins_zyx_fixed.shape != (count, 3) or self.steps_zyx_fixed.shape != (
            count,
            3,
        ):
            raise ValueError("Ray origins and steps must have shape (N, 3)")
        if not all(
            np.issubdtype(array.dtype, np.integer)
            for array in (self.origins_zyx_fixed, self.steps_zyx_fixed, self.owners)
        ):
            raise ValueError("Ray geometry and owner IDs must use integer arrays")
        if np.any(~np.any(self.steps_zyx_fixed, axis=1)):
            raise ValueError("Physical ray steps must be nonzero")
        self._validate_ray_identity(count)

    def _validate_ray_identity(self, count: int) -> None:
        if self.owners.shape != (count,) or self.origin_hu.shape != (count,):
            raise ValueError("Owner IDs and origin HU must contain one value per ray")
        if not isinstance(self.scale, (int, np.integer)) or self.scale <= 0 or self.scale % 2:
            raise ValueError("The fixed-point scale must be a positive even integer")

    def _validate_offsets(self) -> None:
        count = len(self.origins_zyx_fixed)
        if self.offsets.shape != (count + 1,) or not np.issubdtype(self.offsets.dtype, np.integer):
            raise ValueError("Offsets must be an integer array of length N + 1")
        if self.offsets[0] != 0 or np.any(self.offsets[1:] <= self.offsets[:-1]):
            raise ValueError("Offsets must start at zero and describe nonempty physical rays")

    def _validate_samples(self) -> None:
        self._validate_offsets()
        if self.hu.ndim != 1 or self.hu.shape != self.positive_prefix.shape:
            raise ValueError("Flat HU and positive-prefix arrays must have the same shape")
        if self.offsets[-1] != len(self.hu):
            raise ValueError("The last offset must equal the flat sample count")

    def _validate_positive_prefix(self) -> None:
        for start in range(0, len(self.positive_prefix), 1_048_576):
            block = self.positive_prefix[start : start + 1_048_577]
            if block.dtype != np.bool_ and np.any((block != 0) & (block != 1)):
                raise ValueError("Positive-prefix labels must be binary")
            rises = np.flatnonzero(block[1:] > block[:-1]) + start + 1
            # Offsets are already strictly increasing and end at the sample
            # count. Search only the rises, never sort the full table per chunk.
            positions = np.searchsorted(self.offsets, rises)
            if not np.array_equal(self.offsets[positions], rises):
                raise ValueError("Ray labels must be monotone first-exit positive prefixes")


@dataclass(frozen=True)
class CleanupEvidence:
    """Describe one execution with a recipe snapshot and measured voxel counts.

    Attributes
    ----------
    recipe_document
        Sorted JSON snapshot of the effective recipe, retained as immutable text.
    coverage
        Read-only copy of tile, owner, ray-context and voxel-evidence counters.
        Context counts can count one physical ray in multiple contexts.
    fusion
        Read-only copy of certified/accepted component counts and voxel counts
        for seeds, growth and final removal.
    original_foreground
        Original foreground voxel count.
    removed_voxels
        Final removal voxel count.
    unowned_foreground_preserved
        Foreground voxels with negative owner IDs, all preserved.
    """

    recipe_document: str
    coverage: Mapping[str, int]
    fusion: Mapping[str, int]
    original_foreground: int
    removed_voxels: int
    unowned_foreground_preserved: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "coverage", MappingProxyType(dict(self.coverage)))
        object.__setattr__(self, "fusion", MappingProxyType(dict(self.fusion)))

    def to_record(self) -> dict[str, Any]:
        """Return an independent JSON-compatible persistence record.

        The record contains ``recipe``, ``recipe_sha256``, ``coverage``,
        ``fusion``, ``original_foreground``, ``removed_voxels`` and
        ``unowned_foreground_preserved``. The SHA-256 hashes the exact stored
        recipe JSON text, not a recipe file, source revision or environment.
        This method performs no file I/O. Mutating its result does not change
        the evidence snapshot.
        """
        return {
            "recipe": json.loads(self.recipe_document),
            "recipe_sha256": hashlib.sha256(self.recipe_document.encode()).hexdigest(),
            "coverage": dict(self.coverage),
            "fusion": dict(self.fusion),
            "original_foreground": self.original_foreground,
            "removed_voxels": self.removed_voxels,
            "unowned_foreground_preserved": self.unowned_foreground_preserved,
        }


@dataclass(frozen=True)
class CleanupResult:
    """Return caller-owned masks and their numerical evidence.

    Attributes
    ----------
    corrected
        Boolean foreground after cleanup, on the original native ZYX grid.
    removal
        Boolean removal mask on that grid. It is confined to owned original
        foreground; ``corrected`` equals original foreground minus this mask.
    evidence
        Compact execution evidence with the recipe snapshot and measured counts.

    Notes
    -----
    Output masks are independent of the borrowed input arrays.
    """

    corrected: np.ndarray
    removal: np.ndarray
    evidence: CleanupEvidence


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class PreparedRay:
    """One unpadded physical ray, projected once into its owner context.

    Physical length is len(hu); GT membership is the prefix [:gt_exit]. Spatial
    validity concerns only the context grid and is independent of that prefix.
    Only the preparation boundary constructs these trusted internal values.
    """

    hu: FloatArray
    voxels: IntArray
    inside: BoolArray
    gt_exit: int
    origin: tuple[int, ...]
    origin_inside: bool
    origin_hu: float

    @property
    def censored(self) -> bool:
        return self.gt_exit == len(self.hu)


@dataclass(frozen=True, slots=True, eq=False)
class SparseROI:
    """Trusted aligned arrays in a bounded, observed native-grid region."""

    coordinates_zyx: IntArray
    candidate: BoolArray
    hu: FloatArray
    lumen: BoolArray
    spacing_zyx: FloatArray


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class LocalEvidence:
    """Owner-local evidence on one context grid."""

    anchor: BoolArray
    component: BoolArray
    distribution: BoolArray
    distribution_weak: BoolArray
    ray: BoolArray
    ct_body_envelope: BoolArray
    graph_certified: BoolArray
    distribution_known: BoolArray
    graph_normal_support: BoolArray
    ray_covered: BoolArray
    reference_hu: FloatArray


EVIDENCE_BITS = {
    name: np.uint16(1 << index)
    for index, name in enumerate(
        (
            "anchor",
            "component",
            "distribution",
            "distribution_weak",
            "ray",
            "ct_body_envelope",
            "graph_certified",
            "distribution_known",
            "graph_normal_support",
            "ray_covered",
        )
    )
}


@dataclass(frozen=True, slots=True, eq=False)
class CleanupTile:
    lower: IntArray
    upper: IntArray
    context_lower: IntArray
    context_upper: IntArray

    @property
    def core(self) -> tuple[slice, ...]:
        return _slices(self.lower, self.upper)

    @property
    def context(self) -> tuple[slice, ...]:
        return _slices(self.context_lower, self.context_upper)


def _slices(lower: IntArray, upper: IntArray) -> tuple[slice, ...]:
    return tuple(slice(int(a), int(b)) for a, b in zip(lower, upper, strict=True))


@dataclass(frozen=True, slots=True, eq=False)
class SourceEvidence:
    flags: IntArray
    reference_hu: FloatArray
    coverage: dict[str, int]


@dataclass(frozen=True, slots=True, eq=False)
class FusionResult:
    removal: BoolArray
    counts: dict[str, int]


@dataclass(frozen=True)
class FarWallResult:
    """Return caller-owned lumen and the two ordered far-wall edit sets.

    Attributes
    ----------
    corrected
        Final Boolean lumen on the native ZYX grid.
    axial_zyx
        Integer coordinates removed during the first pass, in native ZYX order.
    additional_zyx
        Integer coordinates removed during the second pass, disjoint from axial edits.
    protected_connection_voxels
        Second-pass candidates withheld to preserve branch contacts and connectivity.
    recipe_document
        JSON snapshot of the numerical policy used for this case.
    """

    corrected: BoolArray
    axial_zyx: IntArray
    additional_zyx: IntArray
    protected_connection_voxels: int
    recipe_document: str

    def to_record(self) -> dict[str, Any]:
        """Serialize exact native edits and the recipe alongside the caller's mask hashes."""
        return {
            "recipe": json.loads(self.recipe_document),
            "axial_zyx": self.axial_zyx.tolist(),
            "additional_zyx": self.additional_zyx.tolist(),
            "protected_connection_voxels": self.protected_connection_voxels,
        }
