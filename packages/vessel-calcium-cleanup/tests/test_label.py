"""The composed cleanup and its public steps on one synthetic calcified CTA vessel."""

from dataclasses import replace

import numpy as np
import pytest
from scipy import ndimage
from vessel_calcium_cleanup import (
    CastingConfig,
    LabelRecipe,
    cast_rays,
    clean_label,
    peel_edge,
    remove_calcium,
    remove_far_layer,
    remove_far_wall,
    remove_fragments,
    remove_plaque,
    restrict_rays,
    vessel_contrast,
)
from vessel_rays.branches import compute_branch_volume

SPACING = (0.5, 0.4, 0.4)
RECIPE = LabelRecipe(casting=CastingConfig(num_rays=128))
STEPS = ("edge", "calcium", "plaque", "far_wall", "fragments", "far_layer")


@pytest.fixture(scope="module")
def scan() -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Draw two vessels one voxel too wide; calcium separates a thin layer from the first."""
    z, y, x = np.indices((48, 40, 64))
    distance = np.minimum(np.hypot(y - 20, x - 20), np.hypot(y - 20, x - 46) + 1)
    vessel = distance <= 7
    calcium = vessel & (np.abs(z - 24) <= 6) & (np.abs(y - 20) <= 4) & (np.abs(x - 24.5) <= 1.5)
    hu = np.where(calcium, 1100.0, np.where(vessel, 380.0, 40.0))
    volume = ndimage.gaussian_filter(hu, 0.3 / np.asarray(SPACING)).astype(np.float32)
    label = distance <= 8.5
    label[:3] = label[-3:] = False
    paths = [np.array([[4.0, 20, column], [43.0, 20, column]]) for column in (20, 46)]
    return volume, label, paths


def test_clean_label_equals_its_public_steps(scan) -> None:
    volume, label, paths = scan
    before = volume.copy(), label.copy()

    cleaned = clean_label(volume, label, paths, SPACING, backend="cpu", recipe=RECIPE)

    contrast = vessel_contrast(volume, label, RECIPE.lumen)
    vessel = peel_edge(label, contrast, SPACING, RECIPE.lumen)
    owners = compute_branch_volume(label, paths, SPACING)
    rays = cast_rays(volume, label, owners, paths, SPACING, RECIPE.casting, backend="cpu")
    detected = remove_calcium(volume, vessel, owners, rays, SPACING, RECIPE.calcium).removal
    opened = remove_plaque(vessel, detected, contrast, RECIPE.lumen)
    wall = remove_far_wall(opened.lumen, opened.calcium, owners, paths, SPACING, RECIPE.lumen)
    solid = remove_fragments(wall, opened.plaque, SPACING, RECIPE.lumen)
    final = remove_far_layer(solid, opened.calcium, owners, paths, SPACING, RECIPE.lumen)

    np.testing.assert_array_equal(cleaned.mask, final)
    np.testing.assert_array_equal(cleaned.removed["calcium"], detected)
    np.testing.assert_array_equal(volume, before[0])
    np.testing.assert_array_equal(label, before[1])


def test_removed_masks_partition_the_label(scan) -> None:
    volume, label, paths = scan

    cleaned = clean_label(volume, label, paths, SPACING, backend="cpu", recipe=RECIPE)

    assert tuple(cleaned.removed) == STEPS
    masks = np.stack([cleaned.mask, *cleaned.removed.values()])
    np.testing.assert_array_equal(masks.sum(axis=0), label)
    assert cleaned.removed["edge"].any() and cleaned.removed["calcium"].any()
    assert volume[cleaned.mask].max() < 700
    assert cleaned.mask[10:38, 20, 20].all() and cleaned.mask[10:38, 20, 46].all()
    assert not cleaned.mask[22:27, 20, 23:27].any()


def test_restricted_rays_end_where_the_smaller_vessel_ends(scan) -> None:
    volume, label, paths = scan
    owners = compute_branch_volume(label, paths, SPACING)
    casting = replace(RECIPE.casting, num_rays=16)
    rays = cast_rays(volume, label, owners, paths, SPACING, casting, backend="cpu")
    smaller = np.where(ndimage.binary_erosion(label, iterations=2), owners, -1)

    restricted = restrict_rays(rays, smaller)
    recast = cast_rays(volume, smaller >= 0, smaller, paths, SPACING, casting, backend="cpu")

    kept = np.flatnonzero(np.isin(rays.origins_zyx_fixed[:, 0], recast.origins_zyx_fixed[:, 0]))
    samples = np.concatenate([np.arange(*rays.offsets[ray : ray + 2]) for ray in kept])
    np.testing.assert_array_equal(restricted.hu[samples], recast.hu)
    np.testing.assert_array_equal(restricted.positive_prefix[samples], recast.positive_prefix)
    assert restricted.positive_prefix.sum() == recast.positive_prefix.sum()


def test_casting_requires_a_centerline_inside_the_label(scan) -> None:
    volume, label, _ = scan
    outside = [np.array([[4.0, 2, 2], [43.0, 2, 2]])]
    with pytest.raises(ValueError, match="centerline"):
        clean_label(volume, label, outside, SPACING, backend="cpu", recipe=RECIPE)
