"""Exact two-pass edits, topology and ownership of the native far-wall stage."""

import numpy as np
import pytest
from scipy import ndimage
from vessel_calcium_cleanup import FarWallRecipe, cleanup_far_wall
from vessel_calcium_cleanup._far_wall import _connected_removal


def test_wall_edits_at_a_branch_contact() -> None:
    foreground = np.zeros((12, 12, 12), bool)
    foreground[2:10, 2:10, 2:10] = True
    calcium = np.zeros_like(foreground)
    calcium[4:7, 4:7, 7:9] = True
    lumen = foreground & ~calcium
    owners = np.where(foreground, 0, -1)
    owners[5, 4, 9] = 1
    path = np.array([[2, 5, 5], [9, 5, 5]], float)
    protected_path = np.array([[4, 5, 9], [6, 5, 9]], float)
    result = cleanup_far_wall(
        lumen,
        calcium,
        foreground=foreground,
        owners=owners,
        spacing_zyx=np.full(3, 0.5),
        source_paths=(path, path),
        lumen_paths=(protected_path,),
        recipe=FarWallRecipe(),
    )
    assert result.axial_zyx.tolist() == [[4, 4, 9], [4, 6, 9], [5, 6, 9], [6, 4, 9], [6, 6, 9]]
    assert result.additional_zyx.tolist() == [
        [3, 4, 9],
        [3, 5, 8],
        [3, 5, 9],
        [3, 6, 9],
        [4, 7, 9],
        [5, 7, 9],
        [6, 7, 9],
        [7, 4, 9],
        [7, 5, 9],
        [7, 6, 9],
    ]
    expected = lumen.copy()
    expected[tuple(result.axial_zyx.T)] = False
    expected[tuple(result.additional_zyx.T)] = False
    np.testing.assert_array_equal(result.corrected, expected)
    assert result.protected_connection_voxels == 7
    assert result.corrected[5, 4, 9] and result.corrected[5, 5, 9]
    np.testing.assert_array_equal(lumen, foreground & ~calcium)
    assert result.to_record()["recipe"] == FarWallRecipe().to_dict()


def test_one_voxel_isthmus_preserved_within_one_owner() -> None:
    lumen = np.zeros((9, 9, 9), bool)
    lumen[4, 4, 1:8] = True
    proposed = np.zeros_like(lumen)
    proposed[4, 4, 3:6] = True
    proposed[4, 5, 4] = True
    lumen |= proposed
    removed = _connected_removal(lumen, np.where(lumen, 0, -1), proposed)
    assert removed.sum() == 1
    assert ndimage.label(lumen & ~removed, np.ones((3, 3, 3)))[1] == 1


def test_no_calcium_returns_an_independent_mask() -> None:
    lumen = np.ones((3, 3, 3), bool)
    result = cleanup_far_wall(
        lumen,
        ~lumen,
        foreground=lumen,
        owners=np.zeros(lumen.shape, int),
        spacing_zyx=np.ones(3),
        source_paths=(),
        lumen_paths=(),
        recipe=FarWallRecipe(),
    )
    assert not np.shares_memory(result.corrected, lumen)
    np.testing.assert_array_equal(result.corrected, lumen)
    assert result.axial_zyx.shape == result.additional_zyx.shape == (0, 3)


def test_detector_removals_must_be_disjoint_from_retained_lumen() -> None:
    mask = np.ones((3, 3, 3), bool)
    with pytest.raises(ValueError, match="removed from lumen"):
        cleanup_far_wall(
            mask,
            mask,
            foreground=mask,
            owners=np.zeros(mask.shape, int),
            spacing_zyx=np.ones(3),
            source_paths=(),
            lumen_paths=(),
            recipe=FarWallRecipe(),
        )
