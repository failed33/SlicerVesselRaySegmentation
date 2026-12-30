"""Lumen construction from synthetic CTA vessels, plaque and label defects."""

import numpy as np
import pytest
from scipy import ndimage
from vessel_calcium_cleanup import (
    LumenRecipe,
    peel_edge,
    remove_far_layer,
    remove_fragments,
    remove_plaque,
    vessel_contrast,
)

FULL = np.ones((3, 3, 3), dtype=bool)
SPACING = (0.5, 0.4, 0.4)
AXIS = 16
RECIPE = LumenRecipe()


def _distance() -> np.ndarray:
    _, y, x = np.indices((40, 32, 32))
    return np.hypot(y - AXIS, x - AXIS)


def _scan(hu: np.ndarray, spacing: tuple[float, float, float] = SPACING) -> np.ndarray:
    """Blur an ideal HU map like a CTA kernel."""
    return ndimage.gaussian_filter(hu, 0.4 / np.asarray(spacing)).astype(np.float32)


def _label(radius: float) -> np.ndarray:
    """Draw the vessel one voxel too wide."""
    label = _distance() <= radius + 1.5
    label[:3] = label[-3:] = False
    return label


def _edit(volume, label, spacing=SPACING, detected=None):
    contrast = vessel_contrast(volume, label, RECIPE)
    vessel = peel_edge(label, contrast, spacing, RECIPE)
    detected = np.zeros_like(vessel) if detected is None else detected
    opened = remove_plaque(vessel, detected, contrast, RECIPE)
    return vessel, remove_fragments(opened.lumen, opened.plaque, spacing, RECIPE)


@pytest.mark.parametrize("radius", (1, 2, 5))
@pytest.mark.parametrize("spacing", (SPACING, (3.0, 0.4, 0.4)))
def test_edge_recovers_an_overdrawn_vessel_in_one_piece(radius, spacing) -> None:
    volume, label = _scan(np.where(_distance() <= radius, 400.0, 40.0), spacing), _label(radius)

    lumen, final = _edit(volume, label, spacing)

    assert not (lumen & ~label).any()
    assert lumen[label & (_distance() <= radius)].mean() >= 0.95
    assert _distance()[lumen].max() <= radius + 0.5
    assert ndimage.label(lumen, FULL)[1] == 1
    np.testing.assert_array_equal(final, lumen)


def test_edge_rejoins_a_dim_stenosis_but_not_separate_label_pieces() -> None:
    radius = np.where(np.abs(np.arange(40) - 20) <= 1, 0.5, 4)[:, None, None]
    volume, label = _scan(np.where(_distance() <= radius, 400.0, 40.0)), _label(4)
    volume[19:22][_distance()[19:22] > 0] = 60  # Only the axis stays faintly enhanced.
    volume[19:22, AXIS, AXIS] = 120

    lumen, _ = _edit(volume, label)

    assert lumen[19:22, AXIS, AXIS].all()
    assert ndimage.label(lumen, FULL)[1] == 1
    label[20] = False
    assert ndimage.label(_edit(volume, label)[0], FULL)[1] == 2


def test_circumferential_plaque_leaves_neither_shell_nor_loose_voxels() -> None:
    distance, z = _distance(), np.indices((40, 32, 32))[0]
    plaque = (distance <= 4) & (np.abs(z - 20) <= 3)
    volume = _scan(np.where(plaque, 1600.0, np.where(distance <= 4, 400.0, 40.0)))

    lumen, final = _edit(volume, _label(4))

    assert lumen[18:23].any()  # The detector missed the plaque.
    assert not final[17:24].any()
    contrast = (volume[final] - 40) / 360
    assert contrast.max() <= 1.3
    assert ndimage.label(final, FULL)[1] == 2
    assert final[5:14, AXIS, AXIS].all() and final[27:35, AXIS, AXIS].all()


def test_detected_calcium_stays_removed_inside_the_lumen_and_noise_stays() -> None:
    volume, label = _scan(np.where(_distance() <= 5, 400.0, 40.0)), _label(5)
    detected = np.zeros_like(label)
    detected[18:22, 15:18, 15:18] = True
    volume[10, AXIS, AXIS] = 650

    _, final = _edit(volume, label, detected=detected)

    assert not final[detected].any()
    assert final[10, AXIS, AXIS]


def test_only_the_layer_behind_wall_plaque_is_removed() -> None:
    z, y, x = np.indices((40, 32, 32))
    vessel = (np.abs(z - 20) < 15) & (np.abs(y - AXIS) <= 5) & (np.abs(x - AXIS) <= 7)
    segment = vessel & (np.abs(z - 20) <= 3)
    plaque, behind = segment & (x >= 19) & (x <= 20), segment & (x > 20)
    lumen, owners = vessel & ~plaque, np.where(vessel, 0, -1)
    paths = [np.array([[level, AXIS, AXIS] for level in range(6, 35)], dtype=float)]

    cleaned = remove_far_layer(lumen, plaque, owners, paths, SPACING, RECIPE)

    assert not cleaned[behind & (np.abs(y - AXIS) <= 3)].any()
    np.testing.assert_array_equal(cleaned[~behind], lumen[~behind])

    # A residual lumen stays when it is the only connection or plaque covers the centerline.
    segment_end = lumen & ~((z > 23) & (x <= 20))
    kept = remove_far_layer(segment_end, plaque, owners, paths, SPACING, RECIPE)
    assert ndimage.label(kept, FULL)[1] == ndimage.label(segment_end, FULL)[1] == 1
    stenosis = segment & (x <= 20)
    open_lumen = vessel & ~stenosis
    np.testing.assert_array_equal(
        remove_far_layer(open_lumen, stenosis, owners, paths, SPACING, RECIPE), open_lumen
    )


def test_pieces_below_the_minimum_volume_are_removed() -> None:
    volume, label = _scan(np.where(_distance() <= 3, 400.0, 40.0)), _label(3)
    volume[10:13, 4:7, 4:7] = 400
    label[10:13, 4:7, 4:7] = True

    lumen, final = _edit(volume, label)

    assert lumen[11, 5, 5] and not final[8:15, 2:9, 2:9].any()


def test_recipe_round_trips_and_rejects_inconsistent_thresholds() -> None:
    recipe = LumenRecipe(plaque_growth=1.3)
    assert LumenRecipe.from_record(recipe.to_record()) == recipe
    with pytest.raises(ValueError, match="thresholds"):
        LumenRecipe(plaque_growth=1.6)
    with pytest.raises(ValueError, match="nonempty"):
        vessel_contrast(np.zeros((4, 4, 4)), np.zeros((4, 4, 4), bool), recipe)
