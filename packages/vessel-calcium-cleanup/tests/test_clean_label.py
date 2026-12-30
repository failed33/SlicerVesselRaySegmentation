"""Both public functions on one synthetic CT with a calcified vessel."""

from dataclasses import replace

import numpy as np
import pytest
import vessel_calcium_cleanup
from scipy import ndimage
from vessel_calcium_cleanup import (
    CastingSettings,
    LabelSettings,
    clean_label,
    detect_calcium,
)
from vessel_calcium_cleanup._calcium import find_calcium
from vessel_calcium_cleanup._rays import cast_rays
from vessel_calcium_cleanup._scan import Scan, crop_scan
from vessel_rays.branches import compute_branch_volume

SPACING = (0.5, 0.4, 0.4)
SETTINGS = LabelSettings(casting=CastingSettings(num_rays=128))


@pytest.fixture(scope="module")
def case() -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Draw two vessels one voxel too wide; calcium separates a thin layer from the first."""
    z, y, x = np.indices((48, 40, 64))
    distance = np.minimum(np.hypot(y - 20, x - 20), np.hypot(y - 20, x - 46) + 1)
    vessel = distance <= 7
    calcium = vessel & (np.abs(z - 24) <= 6) & (np.abs(y - 20) <= 4) & (np.abs(x - 24.5) <= 1.5)
    hu = np.where(calcium, 1100.0, np.where(vessel, 380.0, 40.0))
    ct = ndimage.gaussian_filter(hu, 0.3 / np.asarray(SPACING)).astype(np.float32)
    label = distance <= 8.5
    label[:3] = label[-3:] = False
    centerlines = [np.array([[4.0, 20, column], [43.0, 20, column]]) for column in (20, 46)]
    return ct, label, centerlines


def test_cleaning_removes_edge_and_calcium_and_keeps_the_lumen(case) -> None:
    ct, label, centerlines = case
    before = ct.copy(), label.copy(), [line.copy() for line in centerlines]

    cleaned = clean_label(ct, label, centerlines, SPACING, SETTINGS, backend="cpu")

    steps = ("edge", "calcium", "plaque", "far_wall", "fragments", "far_layer")
    assert tuple(cleaned.removed) == steps
    masks = np.stack([cleaned.mask, *cleaned.removed.values()])
    np.testing.assert_array_equal(masks.sum(axis=0), label)
    assert cleaned.removed["edge"].any() and cleaned.removed["calcium"].any()
    assert ct[cleaned.mask].max() < 700
    assert cleaned.mask[10:38, 20, 20].all() and cleaned.mask[10:38, 20, 46].all()
    assert not cleaned.mask[22:27, 20, 23:27].any()
    np.testing.assert_array_equal(ct, before[0])
    np.testing.assert_array_equal(label, before[1])
    for line, original in zip(centerlines, before[2], strict=True):
        np.testing.assert_array_equal(line, original)


def test_detection_finds_only_bright_voxels_of_the_label(case) -> None:
    ct, label, centerlines = case

    calcium = detect_calcium(ct, label, centerlines, SPACING, SETTINGS, backend="cpu")

    assert calcium[22:27, 20, 24:26].all()
    assert ct[calcium].min() > 440
    assert not (calcium & ~label).any()


def test_cropping_changes_neither_rays_nor_calcium(case) -> None:
    """The vessels lie off the tile and cell grid, deep inside a larger CT."""
    offset = np.array([25, 45, 63])
    inner = tuple(slice(start, start + size) for start, size in zip(offset, case[0].shape))
    ct = np.full((100, 120, 160), 40, np.float32)
    label = np.zeros(ct.shape, dtype=bool)
    ct[inner], label[inner] = case[0], case[1]
    centerlines = [line + offset for line in case[2]]
    spacing = np.array(SPACING)
    whole = Scan(
        ct,
        label,
        compute_branch_volume(label, centerlines, spacing),
        centerlines,
        spacing,
        tuple(slice(0, size) for size in ct.shape),
        ct.shape,
    )
    cropped = crop_scan(ct, label, centerlines, SPACING, SETTINGS)
    # The work depends on the size of the label, not on that of the CT.
    assert cropped.ct.size < 1.5 * case[0].size < 0.1 * ct.size

    results = []
    for scan in (whole, cropped):
        rays = cast_rays(scan, scan.branches, SETTINGS, "cpu")
        calcium = scan.restore(find_calcium(scan, scan.branches, rays, SETTINGS.calcium))
        results.append((rays.hu, rays.lengths, rays.stable_lengths, calcium))
    assert results[0][-1].any()
    for expected, actual in zip(*results, strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_unusable_input_is_rejected(case) -> None:
    ct, label, centerlines = case
    outside = [np.array([[4.0, 2, 2], [43.0, 2, 2]])]
    for arrays, message in (
        ((ct, label[1:], centerlines), "share one"),
        ((ct, label.astype(np.uint8), centerlines), "Boolean"),
        ((ct, np.zeros_like(label), centerlines), "empty"),
        ((ct, np.ones_like(label), centerlines), "no tissue"),
        ((-ct, label, centerlines), "not brighter"),
        ((ct, label, outside), "centerline"),
    ):
        with pytest.raises(ValueError, match=message):
            clean_label(*arrays, SPACING, SETTINGS, backend="cpu")


def test_settings_reach_their_step(case) -> None:
    ct, label, centerlines = case
    keep_edge = replace(SETTINGS, lumen=replace(SETTINGS.lumen, edge=0.0))

    cleaned = clean_label(ct, label, centerlines, SPACING, keep_edge, backend="cpu")

    assert not cleaned.removed["edge"].any()


def test_public_names() -> None:
    settings = {"Calcium", "Casting", "FarWall", "Graph", "Label", "Lumen", "Ray", "Sampling"}
    assert set(vessel_calcium_cleanup.__all__) == {
        "CleanedLabel",
        "clean_label",
        "detect_calcium",
        *(f"{name}Settings" for name in settings),
    }
