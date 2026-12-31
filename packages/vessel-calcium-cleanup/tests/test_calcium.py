"""Calcium detection from given rays, and the evidence it combines."""

import numpy as np
import pytest
from vessel_calcium_cleanup import CalciumSettings, GraphSettings
from vessel_calcium_cleanup._calcium import _grow, find_calcium
from vessel_calcium_cleanup._evidence import Region, _bright_outliers, gather_evidence
from vessel_calcium_cleanup._graph import _robust_statistics, build_cell_graph, spread
from vessel_calcium_cleanup._rays import RaySamples, _inside_branch, _join
from vessel_calcium_cleanup._scan import Scan
from vessel_calcium_cleanup._surfaces import surface_support
from vessel_rays.geometry import FIXED_POINT_SCALE
from vessel_rays.origins import OriginRays
from vessel_rays.sampling import CpuRawProfileSampler

SETTINGS = CalciumSettings()


@pytest.mark.parametrize(
    "bright_box,bright_hu,slice_mm,seam,removed",
    [
        (None, 0, 1.0, False, 0),
        (np.s_[12:36, 11:16, 17:23], 900, 1.0, False, 696),
        (np.s_[18:34, 11:16, 17:23], 900, 1.0, True, 435),
        (np.s_[12:36, 11:16, 17:23], 700, 3.0, False, 696),
        (np.s_[12:36, 15:22, 24:25], 900, 1.0, False, 0),
        (np.s_[12:36, 18:19, 24:25], 900, 1.0, False, 0),
    ],
    ids=["uniform", "wall", "branch and tile seam", "thick slices", "thin sheet", "wire"],
)
def test_bright_wall_in_a_cylinder(bright_box, bright_hu, slice_mm, seam, removed) -> None:
    z, y, x = np.indices((52, 36, 36))
    vessel = np.hypot(y - 18, x - 18) <= 8
    ct = np.where(vessel, 320, 40).astype(np.float32)
    bright = np.zeros(ct.shape, dtype=bool)
    if bright_box is not None:
        ct[bright_box], bright[bright_box] = bright_hu, True
    branches = np.where(vessel & (z >= 2), 0, -1).astype(np.int16)
    if seam:
        branches[(branches == 0) & (z >= 25)] = 1
    scan = Scan(
        ct=ct,
        label=vessel,
        branches=branches,
        centerlines=[],
        spacing=np.array([slice_mm, 0.5, 0.5]),
        box=tuple(slice(0, size) for size in ct.shape),
        full_shape=ct.shape,
    )

    calcium = find_calcium(scan, branches, _cross_rays(ct, branches), SETTINGS)

    assert np.count_nonzero(calcium) == removed
    assert not (calcium & ~(bright & vessel)).any()


def _cross_rays(ct: np.ndarray, branches: np.ndarray):
    """Cast four axis-aligned rays from three points of every second slice."""
    origins = np.array(
        [(level, row, 18) for level in range(3, 50, 2) for row in (16, 18, 20)], np.float64
    ).repeat(4, axis=0)
    origins[:4, 2] = 18.5
    steps = np.tile([(0, 0.25, 0), (0, -0.25, 0), (0, 0, 0.25), (0, 0, -0.25)], (72, 1))
    lattice = np.rint(np.hstack([origins, steps]) * FIXED_POINT_SCALE).astype(np.int32)
    owners = branches[tuple(np.rint(origins).astype(int).T)]
    sampled = CpuRawProfileSampler(ct, scale=FIXED_POINT_SCALE).sample(lattice, 48)
    rays = OriginRays(lattice, np.full(288, 320, np.float32), np.arange(288) // 4, owners)
    return _join([_inside_branch(rays, sampled, branches, SETTINGS.rays)])


@pytest.mark.parametrize("level,slope", [(300.0, 0.0), (1200.0, 0.0), (200.0, 5.0)])
def test_uniform_and_slowly_fading_lumen_is_not_calcium(level: float, slope: float) -> None:
    ct = np.full((24, 9, 9), level) + slope * np.arange(24)[:, None, None]

    evidence = gather_evidence(*_tube_with_rays(ct), SETTINGS)

    assert not evidence.seed.any()
    assert evidence.normal.mean() > 0.9


def test_plaque_does_not_define_its_own_normal_hu() -> None:
    ct = np.full((24, 9, 9), 300.0)
    ct[10:15, 3:6, 3:6] = 1200
    region, samples, rows = _tube_with_rays(ct, starts=(1, 10))

    evidence = gather_evidence(region, samples, rows, SETTINGS)

    plaque = region.hu == 1200
    np.testing.assert_array_equal(evidence.seed, plaque)
    assert not evidence.normal[plaque].any()


def _tube_with_rays(
    ct: np.ndarray, starts: tuple[int, ...] = (1, 10)
) -> tuple[Region, RaySamples, np.ndarray]:
    """Put a square vessel around rays that follow its axis to the end."""
    mask = np.zeros(ct.shape, dtype=bool)
    mask[:, 1:8, 1:8] = True
    region = Region(mask, ct[mask].astype(np.float32), np.argwhere(mask), np.ones(3))
    voxels = np.array([(z, 4, 4) for start in starts for z in range(start + 1, len(ct))])
    hu = ct[tuple(voxels.T)].astype(np.float32)
    lengths = np.array([len(ct) - start - 1 for start in starts])
    origin_hu = np.repeat([ct[start, 4, 4] for start in starts], lengths)
    stable = np.abs(hu - origin_hu) < 0.15 * origin_hu
    samples = RaySamples(voxels, hu, stable, lengths, np.arange(len(starts)))
    return region, samples, region.rows_at(voxels)


@pytest.mark.parametrize(
    "values,cutoff",
    [
        (np.r_[np.full(40, 80.0), np.full(12, 300.0), np.full(5, 1000.0)], 1000),
        (np.r_[np.linspace(90, 140, 100), np.linspace(160, 320, 30), 397, 410, 441, 446], 1e9),
    ],
    ids=["separate population", "continuous tail"],
)
def test_only_a_separate_bright_population_is_an_outlier(values, cutoff) -> None:
    mask = np.ones((len(values), 1, 1), dtype=bool)
    region = Region(mask, values, np.argwhere(mask), np.ones(3))
    outliers = _bright_outliers(region, np.ones(len(values), dtype=bool), SETTINGS)
    np.testing.assert_array_equal(outliers, values >= cutoff)


def test_cell_statistics_match_numpy() -> None:
    rng = np.random.default_rng(43)
    values = rng.uniform(-250, 1300, 216).astype(np.float32)
    cells = rng.integers(0, 8, len(values))
    trusted = (rng.random(len(values)) < 0.4) & (cells != 0)

    median, deviation = _robust_statistics(values, cells, trusted, 8)

    for cell in range(8):
        members = values[(cells == cell) & (trusted | (cell == 0))]
        assert median[cell] == np.median(members)
        assert deviation[cell] == np.median(np.abs(members - median[cell]))


def test_lumen_hu_spreads_through_touching_cells_until_the_budget_is_spent() -> None:
    mask = np.ones((24, 2, 2), dtype=bool)
    mask[18:20] = False  # The last cell touches no other.
    voxels = np.argwhere(mask)
    hu = np.select([voxels[:, 0] < 6, voxels[:, 0] < 12], [300.0, 340.0], 700.0)
    graph = build_cell_graph(mask, voxels, hu, np.ones(len(hu), dtype=bool), GraphSettings())

    reference, certified = spread(graph, np.array([0]), budget=60.0)

    assert reference.tolist() == [0, 1, 1, -1]
    assert certified.tolist() == [True, True, False, False]


def test_growth_starts_only_from_solid_seeds() -> None:
    growth = np.zeros((9, 9, 9), dtype=bool)
    growth[1:6, 1:6, 1:6] = growth[7, 7, 7] = True
    seed = np.zeros_like(growth)
    seed[1:4, 1:4, 1:4] = seed[7, 7, 7] = True

    calcium = _grow(seed, growth, ~growth, np.ones(3), SETTINGS.minimum_bulk_voxels)

    growth[7, 7, 7] = False
    np.testing.assert_array_equal(calcium, growth)


def test_a_sheet_is_a_surface_and_a_wire_is_not() -> None:
    sheet, wire = np.argwhere(np.ones((1, 5, 5))), np.argwhere(np.ones((1, 1, 25)))
    assert np.count_nonzero(surface_support(sheet, np.ones(3))) >= 9
    assert not surface_support(wire, np.ones(3)).any()
