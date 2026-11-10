"""The patch-input reference keeps Q16 fractions, ties and full physical rays."""

from __future__ import annotations

import unittest

import numpy as np
from ray_patch_inference.constants import PATCH_SIZE, RAY_LENGTH
from ray_patch_inference.inputs import reference_patch_inputs
from vessel_rays.geometry import FIXED_POINT_SCALE


def stationary(coordinates: list[float], center: int) -> dict[str, np.ndarray]:
    z = np.arange(4096)[:, None, None]
    volume = np.broadcast_to(np.where(z % 2 == 0, 32768, -32768), (4096, 3, 3)).astype(np.float32)
    lattice = np.zeros((len(coordinates), 6), np.int32)
    lattice[:, 0] = np.rint(np.array(coordinates) * FIXED_POINT_SCALE).astype(np.int32)
    lattice[:, 1:3] = FIXED_POINT_SCALE
    hu = np.ones(len(coordinates), np.float32)
    return reference_patch_inputs(volume, lattice, hu, np.array([center, 1, 1]), 1.0)


class Q16ReferenceTest(unittest.TestCase):
    def test_interpolation_retains_one_q16_unit_at_large_coordinates(self):
        quantum = 1 / FIXED_POINT_SCALE
        for base in (300, 3072):
            outputs = stationary([base + 0.5 - quantum, base + 0.5 + quantum], base)
            np.testing.assert_array_equal(outputs["ray_hu"][:, 0], [1, -1])
            np.testing.assert_array_equal(outputs["ray_mask"], True)
            self.assertNotEqual(outputs["origin_zyx_norm"][0, 0], outputs["origin_zyx_norm"][1, 0])

    def test_negative_half_voxel_border_and_even_ties(self):
        quantum = 1 / FIXED_POINT_SCALE
        outputs = stationary([-0.5 - quantum, -0.5, -0.5 + quantum, 0.5, 1.5], 0)
        np.testing.assert_array_equal(outputs["ray_mask"][:, 0], [False, True, True, True, True])
        indices = outputs["voxel_indices"][:, 0]
        np.testing.assert_array_equal(indices[0], -1)
        # The even rounded absolute Z coordinates are 0, 0, 0 and 2.
        np.testing.assert_array_equal(
            indices[1:], [24 * 48**2 + 24 * 48 + 24] * 3 + [26 * 48**2 + 24 * 48 + 24]
        )
        np.testing.assert_array_equal(outputs["ray_hu"][0], 0)
        np.testing.assert_array_equal(outputs["ray_features"][0], 0)


class FullPhysicalReferenceTest(unittest.TestCase):
    def test_rays_continue_beyond_the_patch_with_unscattered_samples(self):
        volume = np.arange(80, dtype=np.float32)[:, None, None] * np.ones((1, 3, 3), np.float32)
        # One voxel per sample along +Z from z = 0; the patch [-14, 34) ends after 33 samples.
        lattice = np.array([[0, 65536, 65536, 65536, 0, 0]], np.int32)
        outputs = reference_patch_inputs(
            volume, lattice, np.array([-4.0], np.float32), np.array([10, 1, 1]), 2.0
        )
        mask = outputs["ray_mask"][0]
        np.testing.assert_array_equal(mask, np.arange(RAY_LENGTH) < 79)
        indices = outputs["voxel_indices"][0]
        local = np.arange(1, 34) + 14
        np.testing.assert_array_equal(indices[:33], local * 48**2 + 24 * 48 + 24)
        np.testing.assert_array_equal(indices[33:], -1)
        np.testing.assert_array_equal(outputs["ray_hu"][0, :79], np.arange(1, 80))
        np.testing.assert_array_equal(outputs["ray_hu"][0, 79:], 0)
        features = outputs["ray_features"][0]
        np.testing.assert_array_equal(features[:79, 0], np.arange(1, 80, dtype=np.float32) / 4)
        np.testing.assert_array_equal(
            features[:79, 1], np.arange(79, dtype=np.float32) / np.float32(78)
        )
        np.testing.assert_array_equal(features[79:], 0)
        np.testing.assert_array_equal(
            outputs["origin_zyx_norm"][0], np.array([14, 24, 24], np.float32) / 48
        )
        np.testing.assert_array_equal(
            outputs["direction_zyx_norm"][0], np.array([1, 0, 0], np.float32) / 48
        )
        patch = outputs["ct_patch"][0]
        np.testing.assert_array_equal(patch[14:, 24, 24], np.arange(34, dtype=np.float32) / 2)
        np.testing.assert_array_equal(patch[:14], 0)

    def test_capacity_padding_rays_stay_inert(self):
        volume = np.ones((4, 4, 4), np.float32)
        lattice = np.array([[-2 * FIXED_POINT_SCALE] * 3 + [0, 0, 0]], np.int32)
        outputs = reference_patch_inputs(
            volume, lattice, np.ones(1, np.float32), np.array([2, 2, 2]), 1.0
        )
        np.testing.assert_array_equal(outputs["ray_mask"], False)
        np.testing.assert_array_equal(outputs["voxel_indices"], -1)
        np.testing.assert_array_equal(outputs["ray_hu"], 0)
        np.testing.assert_array_equal(outputs["ray_features"], 0)
        self.assertEqual(outputs["ct_patch"].shape, (1,) + (PATCH_SIZE,) * 3)


if __name__ == "__main__":
    unittest.main()
