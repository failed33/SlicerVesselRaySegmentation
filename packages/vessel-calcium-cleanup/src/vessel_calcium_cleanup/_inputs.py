"""Adapt an in-memory ray mapping; file I/O belongs to the consumer."""

from collections.abc import Mapping
from typing import Any

from ._types import RaySamples


def read_ray_samples(archive: Mapping[str, Any]) -> RaySamples:
    """Adapt an in-memory archive mapping to validated packed ray samples.

    Parameters
    ----------
    archive
        Mapping containing ``ray_origin_zyx_fp``, ``ray_step_zyx_fp``, ``offsets``,
        ``hu_flat``, ``gt_flat``, ``ray_branch_idx``, ``ray_origin_hu`` and the
        scalar integer ``ray_lattice_scale``. These map to ``RaySamples`` fields
        in that order. Additional keys are ignored. Arrays are borrowed; this
        function does not open files or modify their contents.

    Raises
    ------
    KeyError
        If a required archive key is missing.
    ValueError
        If array shapes, geometry, offsets or positive-prefix labels are invalid.
    """
    return RaySamples(
        origins_zyx_fixed=archive["ray_origin_zyx_fp"],
        steps_zyx_fixed=archive["ray_step_zyx_fp"],
        offsets=archive["offsets"],
        hu=archive["hu_flat"],
        positive_prefix=archive["gt_flat"],
        owners=archive["ray_branch_idx"],
        origin_hu=archive["ray_origin_hu"],
        scale=int(archive["ray_lattice_scale"]),
    )
