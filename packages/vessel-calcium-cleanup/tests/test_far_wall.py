"""Exact voxels that both passes remove behind wall calcium, and what they must keep."""

import numpy as np
from scipy import ndimage
from vessel_calcium_cleanup import FarWallSettings
from vessel_calcium_cleanup._far_wall import _connected_removal, remove_far_wall


def test_wall_removal_at_a_branch_contact() -> None:
    vessel = np.zeros((12, 12, 12), bool)
    vessel[2:10, 2:10, 2:10] = True
    calcium = np.zeros_like(vessel)
    calcium[4:7, 4:7, 7:9] = True
    lumen = vessel & ~calcium
    branches = np.where(vessel, 0, -1)
    branches[5, 4, 9] = 1
    axis = np.array([[2, 5, 5], [9, 5, 5]], float)
    behind_calcium = np.array([[4, 5, 9], [6, 5, 9]], float)
    before = lumen.copy()

    cleaned = remove_far_wall(
        lumen, calcium, branches, [axis, behind_calcium], np.full(3, 0.5), FarWallSettings()
    )

    # The first pass takes the face neighbors of the calcium, the second one the ring around.
    # Voxels on a centerline and voxels that touch the other branch stay.
    face = {(4, 4, 9), (4, 6, 9), (5, 6, 9), (6, 4, 9), (6, 6, 9)}
    ring = {(3, 4, 9), (3, 5, 8), (3, 5, 9), (3, 6, 9), (4, 7, 9)}
    ring |= {(5, 7, 9), (6, 7, 9), (7, 4, 9), (7, 5, 9), (7, 6, 9)}
    assert set(map(tuple, np.argwhere(lumen & ~cleaned).tolist())) == face | ring
    assert not (cleaned & ~lumen).any()
    np.testing.assert_array_equal(lumen, before)


def test_removal_keeps_the_only_connection_of_a_branch() -> None:
    lumen = np.zeros((9, 9, 9), bool)
    lumen[4, 4, 1:8] = True
    proposed = np.zeros_like(lumen)
    proposed[4, 4, 3:6] = True
    proposed[4, 5, 4] = True
    lumen |= proposed
    removed = _connected_removal(lumen, np.where(lumen, 0, -1), proposed)
    assert removed.sum() == 1
    assert ndimage.label(lumen & ~removed, np.ones((3, 3, 3)))[1] == 1


def test_a_vessel_without_calcium_stays_unchanged() -> None:
    lumen = np.ones((3, 3, 3), bool)
    branches, line = np.zeros(lumen.shape, int), np.ones((1, 3))
    cleaned = remove_far_wall(lumen, ~lumen, branches, [line], np.ones(3), FarWallSettings())
    np.testing.assert_array_equal(cleaned, lumen)
