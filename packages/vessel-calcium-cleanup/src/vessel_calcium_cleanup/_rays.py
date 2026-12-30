"""Stable and regional HU-rise boundaries on trusted, unpadded physical rays."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._config import RayConfig
from ._types import BoolArray, PreparedRay


@dataclass(frozen=True, slots=True)
class RegionalOnset:
    """A supported physical sample interval, in the original ray frame."""

    interval: tuple[int, int]
    censored: bool


@dataclass(frozen=True, slots=True)
class RayAbstention:
    """The observed reason that no interval can be proposed."""

    reason: str
    censored: bool


def _tolerance(reference_hu: float, config: RayConfig) -> float:
    """Stable-lumen HU tolerance: a fraction of the reference with an absolute floor."""
    return max(
        config.stable_max_deviation_fraction * abs(reference_hu), config.stable_min_tolerance_hu
    )


def find_stable_segment(hu: np.ndarray, reference_hu: float, config: RayConfig) -> int:
    """First departure in either direction using the reviewed stable primitive."""
    if not len(hu):
        return 0
    tolerance = _tolerance(reference_hu, config)
    unstable = np.abs(hu - reference_hu) >= tolerance
    first_unstable = int(np.argmax(unstable))
    if not unstable[first_unstable]:
        return len(hu)
    return 0 if first_unstable < config.stable_min_length else first_unstable


def _last_supported_start(
    hu: np.ndarray,
    supported: BoolArray,
    reference_hu: float,
    material_contact: int,
    config: RayConfig,
) -> int | None:
    tolerance = _tolerance(reference_hu, config)
    stable = supported[:material_contact] & (
        np.abs(hu[:material_contact] - reference_hu) < tolerance
    )
    padded = np.zeros(len(stable) + 2, bool)
    padded[1:-1] = stable
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    runs = edges.reshape(-1, 2)
    eligible = runs[runs[:, 1] - runs[:, 0] >= config.stable_min_length]
    return int(eligible[-1, 0]) if len(eligible) else None


def _positive_rise(
    ray: PreparedRay, boundary: int, reference: float, config: RayConfig
) -> RegionalOnset | RayAbstention:
    if boundary >= ray.gt_exit:
        return RayAbstention("legacy_boundary_not_before_gt", ray.censored)
    tolerance = _tolerance(reference, config)
    if ray.hu[boundary] - reference < tolerance:
        return RayAbstention("legacy_boundary_is_not_positive_rise", ray.censored)
    returned = ray.hu[boundary : ray.gt_exit] - reference < tolerance
    first = int(returned.argmax())
    stop = boundary + first if returned[first] else ray.gt_exit
    return RegionalOnset((boundary, stop), ray.censored)


def propose_regional_onset(
    ray: PreparedRay,
    *,
    reference_hu: float | None,
    lumen: BoolArray,
    material: BoolArray,
    config: RayConfig,
) -> RegionalOnset | RayAbstention:
    """Find a positive rise after the latest observed stable lumen run.

    Length and prefix membership are inherent in PreparedRay. Censoring is the
    ordinary case gt_exit == len(hu), not an error to repair. Missing references,
    unverified origins and nonfinite observations remain explicit abstentions.
    """
    if not ray.origin_inside:
        return RayAbstention("origin_not_verified_inside", ray.censored)
    if reference_hu is None or not np.isfinite(reference_hu):
        return RayAbstention("missing_regional_reference", ray.censored)
    if not np.isfinite(ray.hu).all():
        return RayAbstention("nonfinite_physical_hu", ray.censored)
    contacts = np.flatnonzero(material[: ray.gt_exit])
    if not len(contacts):
        return RayAbstention("no_material_contact_before_gt", ray.censored)
    start = _last_supported_start(ray.hu, lumen, reference_hu, int(contacts[0]), config)
    if start is None:
        return RayAbstention("no_supported_stable_lumen_prefix", ray.censored)
    boundary = start + find_stable_segment(ray.hu[start:], reference_hu, config)
    return _positive_rise(ray, boundary, reference_hu, config)
