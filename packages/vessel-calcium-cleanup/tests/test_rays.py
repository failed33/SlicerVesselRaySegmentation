"""Where rays end, which of them a tile uses and where their HU rises."""

from collections import defaultdict
from itertools import chain, zip_longest

import numpy as np
import pytest
from vessel_calcium_cleanup import RaySettings
from vessel_calcium_cleanup._rays import (
    Rays,
    _inside_branch,
    collect_samples,
    find_rise,
    select_rays,
)
from vessel_rays.geometry import FIXED_POINT_SCALE
from vessel_rays.lattice import round_fixed_to_voxel
from vessel_rays.origins import OriginRays
from vessel_rays.sampling import CpuRawProfileSampler

SETTINGS = RaySettings()


def test_rays_end_where_they_leave_their_branch() -> None:
    ct = np.full((1, 1, 40), 300, np.float32)
    ct[0, 0, 8:] = 400
    branches = np.full(ct.shape, -1)
    branches[0, 0, 2:10], branches[0, 0, 12:30] = 0, 1
    origins, owners = np.array([2, 7, 12, 11]), np.array([0, 0, 1, 1])
    lattice = np.zeros((4, 6), np.int32)
    lattice[:, 2], lattice[:, 5] = origins * FIXED_POINT_SCALE, FIXED_POINT_SCALE
    rays = OriginRays(lattice, np.full(4, 300, np.float32), np.arange(4), owners)
    sampled = CpuRawProfileSampler(ct, scale=FIXED_POINT_SCALE).sample(lattice, 12)

    kept, _, lengths, stable, hu = _inside_branch(rays, sampled, branches, SETTINGS)

    # The last ray starts outside its branch. The second one departs from its HU at once.
    np.testing.assert_array_equal(kept, lattice[:3])
    assert lengths.tolist() == [7, 2, 12]
    assert stable.tolist() == [5, 0, 0]
    np.testing.assert_array_equal(hu[:9], [300] * 5 + [400] * 4)


@pytest.mark.parametrize("budget", [0, 1, 7, 128])
def test_selection_takes_turns_between_origins(budget: int) -> None:
    rng = np.random.default_rng(221)
    for _ in range(6):
        rays = _random_rays(rng, count=64)
        lower = rng.integers(-4, 2, 3)
        upper = lower + rng.integers(1, 8, 3)

        by_origin = defaultdict(list)
        for row in range(64):
            voxels = collect_samples(rays, np.array([row])).voxels
            hits = int(np.all((voxels >= lower) & (voxels < upper), axis=1).sum())
            if hits:
                by_origin[rays.origins[row]].append((-hits, row))
        turns = zip_longest(*sorted(sorted(ranked) for ranked in by_origin.values()))
        expected = [entry[1] for entry in chain.from_iterable(turns) if entry][:budget]

        assert select_rays(rays, np.arange(64), lower, upper, budget).tolist() == expected


def _random_rays(rng: np.random.Generator, count: int) -> Rays:
    """Cast rays on half voxels, where rounding ties matter; some do not move on an axis."""
    origins = np.sort(rng.integers(0, 8, count))
    positions = rng.integers(-6, 7, (8, 3)) * (FIXED_POINT_SCALE // 2)
    steps = rng.integers(-2, 3, (count, 3)) * (FIXED_POINT_SCALE // 4)
    lengths = rng.integers(1, 24, count)
    return Rays(
        lattice=np.hstack([positions[origins], steps]).astype(np.int32),
        branches=np.zeros(count, int),
        origins=origins,
        lengths=lengths,
        stable_lengths=lengths,
        offsets=np.cumsum(lengths) - lengths,
        hu=np.arange(lengths.sum(), dtype=np.float32),
    )


def test_collected_samples_keep_their_ray_and_round_to_even_voxels() -> None:
    rays = _random_rays(np.random.default_rng(3), count=20)
    samples = collect_samples(rays, np.array([7, 2]))
    voxels, hu = [], []
    for row in (7, 2):
        length, offset = rays.lengths[row], rays.offsets[row]
        steps = np.arange(1, length + 1)[:, None] * rays.lattice[row, 3:].astype(np.int64)
        voxels.append(round_fixed_to_voxel(rays.lattice[row, :3] + steps))
        hu.append(rays.hu[offset : offset + length])
    np.testing.assert_array_equal(samples.voxels, np.concatenate(voxels))
    np.testing.assert_array_equal(samples.hu, np.concatenate(hu))
    assert samples.lengths.tolist() == rays.lengths[[7, 2]].tolist()


@pytest.mark.parametrize(
    "hu,expected",
    [
        ([320] * 8 + [900] * 16, (8, 24)),
        ([320] * 8 + [900] * 4 + [320] * 12, (8, 12)),
        ([320] * 8 + [100] * 2 + [900] * 14, (0, 0)),
        ([320, 100] * 4 + [900] * 16, (0, 0)),
    ],
    ids=["to the end", "back to lumen", "after a drop", "without stable lumen"],
)
def test_calcium_rises_from_stable_lumen(hu: list[int], expected: tuple[int, int]) -> None:
    samples = np.array(hu, np.float32)
    material = np.arange(24) >= 8
    found = find_rise(samples, ~material, material, np.full(24, 320.0), SETTINGS)
    assert (found.start, found.stop) == expected


def test_a_ray_without_calcium_has_no_rise() -> None:
    nothing = np.zeros(24, dtype=bool)
    found = find_rise(np.full(24, 320.0), ~nothing, nothing, np.full(24, 320.0), SETTINGS)
    assert found == slice(0, 0)
