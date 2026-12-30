"""Regional proposals preserve observations while invalid padded states disappear."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from vessel_calcium_cleanup import load_recipe, read_ray_samples
from vessel_calcium_cleanup._rays import RayAbstention, RegionalOnset, propose_regional_onset
from vessel_calcium_cleanup._sampling import SourceRays
from vessel_calcium_cleanup._types import CleanupTile, PreparedRay


def _profile() -> PreparedRay:
    return PreparedRay(
        hu=np.asarray([320.0] * 8 + [900.0] * 32),
        voxels=np.zeros((40, 3), int),
        inside=np.ones(40, bool),
        gt_exit=24,
        origin=(0, 0, 0),
        origin_inside=True,
        origin_hu=320.0,
    )


def _propose(ray: PreparedRay, reference: float | None, lumen: np.ndarray, material: np.ndarray):
    return propose_regional_onset(
        ray,
        reference_hu=reference,
        lumen=lumen,
        material=material,
        config=load_recipe().algorithm.rays,
    )


@pytest.mark.parametrize("reference", [None, float("nan")])
def test_missing_regional_reference_abstains(reference: float | None) -> None:
    index = np.arange(40)
    proposal = _propose(_profile(), reference, index < 8, (index >= 8) & (index < 24))
    assert isinstance(proposal, RayAbstention)
    assert proposal.reason == "missing_regional_reference"


def test_material_after_first_exit_does_not_create_a_proposal() -> None:
    index = np.arange(40)
    proposal = _propose(_profile(), 320.0, index < 8, index >= 24)
    assert isinstance(proposal, RayAbstention)
    assert proposal.reason == "no_material_contact_before_gt"


def test_material_without_observed_stable_lumen_abstains() -> None:
    proposal = _propose(_profile(), 320.0, np.zeros(40, bool), np.arange(40) >= 8)
    assert isinstance(proposal, RayAbstention)
    assert proposal.reason == "no_supported_stable_lumen_prefix"


def test_censored_ray_retains_its_full_physical_interval() -> None:
    index = np.arange(40)
    proposal = _propose(replace(_profile(), gt_exit=40), 320.0, index < 8, index >= 8)
    assert isinstance(proposal, RegionalOnset)
    assert proposal.interval == (8, 40)
    assert proposal.censored


@pytest.mark.parametrize("failure", ["unverified_origin", "nonfinite_hu"])
def test_observation_failures_remain_representable(failure: str) -> None:
    ray = _profile()
    if failure == "unverified_origin":
        ray = replace(ray, origin_inside=False)
        reason = "origin_not_verified_inside"
    else:
        hu = ray.hu.copy()
        hu[-1] = np.nan
        ray = replace(ray, hu=hu)
        reason = "nonfinite_physical_hu"
    proposal = _propose(ray, 320.0, np.arange(40) < 8, np.arange(40) >= 8)
    assert isinstance(proposal, RayAbstention)
    assert proposal.reason == reason


def _archive() -> dict:
    return {
        "ray_origin_zyx_fp": np.asarray([[0, 0, 0], [0, 0, 1]]) * 65536,
        "ray_step_zyx_fp": np.asarray([[0, 0, 32768], [0, 0, 32768]]),
        "offsets": np.asarray([0, 3, 8]),
        "hu_flat": np.asarray([320.123456789] * 8),
        "gt_flat": np.asarray([1, 1, 0, 1, 1, 1, 1, 1], np.uint8),
        "ray_branch_idx": np.zeros(2, int),
        "ray_origin_hu": np.full(2, 320.0),
        "ray_lattice_scale": 65536,
    }


def test_preparation_uses_actual_lengths_and_keeps_spatial_validity_separate() -> None:
    archive = _archive()
    tile = CleanupTile(np.zeros(3, int), np.ones(3, int) * 2, np.zeros(3, int), np.ones(3, int) * 2)
    rays = SourceRays(read_ray_samples(archive), np.ones(3)).capture(
        [0, 1], tile, np.zeros((2, 2, 5), int)
    )
    assert [len(ray.hu) for ray in rays] == [3, 5]
    assert [ray.gt_exit for ray in rays] == [2, 5]
    assert not rays[0].censored and rays[1].censored
    assert not rays[1].inside[-1]
    assert rays[1].gt_exit == len(rays[1].hu)
    for ray in rays:
        assert ray.hu.dtype == np.float32
        np.testing.assert_array_equal(ray.hu, np.float32(archive["hu_flat"][0]))
    np.testing.assert_array_equal(archive["hu_flat"], np.full(8, 320.123456789))


@pytest.mark.parametrize("failure", ["zero_step", "prefix_reentry"])
def test_untrusted_ray_geometry_and_prefix_fail_at_the_boundary(failure: str) -> None:
    archive = _archive()
    if failure == "zero_step":
        archive["ray_step_zyx_fp"][0] = 0
        message = "nonzero"
    else:
        archive["gt_flat"][:3] = [1, 0, 1]
        message = "monotone"
    with pytest.raises(ValueError, match=message):
        read_ray_samples(archive)
