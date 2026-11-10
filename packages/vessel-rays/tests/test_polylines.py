"""Physical polyline origins and their HU sampling on the native voxel grid."""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest
from scipy import ndimage
from vessel_rays.geometry import FIXED_POINT_SCALE, OriginSamplingPolicy
from vessel_rays.lattice import fixed_to_float, quantize_to_fixed
from vessel_rays.polylines import sample_polyline_geometry
from vessel_rays.sampling import sample_origin_hu


@pytest.mark.parametrize(
    "path,spacing",
    [
        ([[0, 0, 0], [0, 0, 1.8]], [1, 1, 1]),
        ([[0, 0, 0], [6, 6, 6]], [2, 0.5, 0.7]),
        ([[0, 0, 0], [2, 0, 0], [2, 3, 2]], [1.7, 0.4, 0.6]),
        ([[0, 0, 0], [0, 0, 0], [0, 0, 4]], [0.5, 0.7, 2]),
    ],
)
def test_max_spacing_includes_endpoints_and_bounds_physical_gaps(
    path: list[list[float]], spacing: list[float]
) -> None:
    line, scale = np.asarray(path, dtype=np.float64), np.asarray(spacing, dtype=np.float64)
    positions, tangents = sample_polyline_geometry(
        line, 1.0, scale, origin_sampling_policy="max_spacing"
    )
    length = np.linalg.norm(np.diff(line, axis=0) * scale, axis=1).sum()
    assert len(positions) == int(np.ceil(length)) + 1
    np.testing.assert_array_equal(positions[[0, -1]], line[[0, -1]])
    np.testing.assert_allclose(np.linalg.norm(tangents, axis=1), 1, atol=1e-15)
    assert np.linalg.norm(np.diff(positions, axis=0) * scale, axis=1).max() <= 1 + 1e-14
    quantized = fixed_to_float(quantize_to_fixed(positions))
    tolerance = np.linalg.norm(scale) / FIXED_POINT_SCALE
    assert np.linalg.norm(np.diff(quantized, axis=0) * scale, axis=1).max() <= 1 + tolerance


def test_max_spacing_handles_short_degenerate_and_reversing_paths() -> None:
    spacing = np.ones(3)
    positions, tangents = sample_polyline_geometry(
        np.array([[4.0, 4, 4]]), 1.0, spacing, origin_sampling_policy="max_spacing"
    )
    np.testing.assert_array_equal(positions, [[4, 4, 4]])
    np.testing.assert_array_equal(tangents, [[1, 0, 0]])
    repeated = np.array([[4.0, 4, 4], [4, 4, 4]])
    duplicate, _ = sample_polyline_geometry(
        repeated, 1.0, spacing, origin_sampling_policy="max_spacing"
    )
    np.testing.assert_array_equal(duplicate, positions)
    short, _ = sample_polyline_geometry(
        np.array([[0.0, 0, 0], [0, 0, 0.4]]), 1.0, spacing, origin_sampling_policy="max_spacing"
    )
    np.testing.assert_array_equal(short, [[0, 0, 0], [0, 0, 0.4]])
    _, cusp = sample_polyline_geometry(
        np.array([[0.0, 0, 0], [1, 0, 0], [0, 0, 0]]),
        1,
        spacing,
        origin_sampling_policy="max_spacing",
    )
    np.testing.assert_array_equal(cusp, [[1, 0, 0], [-1, 0, 0], [-1, 0, 0]])


@pytest.mark.parametrize("spacing_mm", [0, -1, float("nan"), float("inf")])
def test_origin_spacing_must_be_finite_and_positive(spacing_mm: float) -> None:
    with pytest.raises(ValueError, match="spacing_mm"):
        sample_polyline_geometry(
            np.array([[0.0, 0, 0], [1, 0, 0]]),
            spacing_mm,
            np.ones(3),
            origin_sampling_policy="max_spacing",
        )


@pytest.mark.parametrize("spacing", [[1, 1], [1, 0, 1], [1, float("nan"), 1]])
def test_voxel_spacing_must_have_three_finite_positive_values(spacing: list[float]) -> None:
    with pytest.raises(ValueError, match="spacing_zyx"):
        sample_polyline_geometry(
            np.array([[0.0, 0, 0]]), 1, np.asarray(spacing), origin_sampling_policy="max_spacing"
        )


@pytest.mark.parametrize("path", [[], [[0, 0]], [[0, float("nan"), 0]]])
def test_nonempty_geometry_rejects_malformed_coordinates(path: list[list[float]]) -> None:
    with pytest.raises(ValueError, match="shape|finite"):
        sample_polyline_geometry(
            np.asarray(path), 1, np.ones(3), origin_sampling_policy="max_spacing"
        )


def test_unknown_origin_policy_is_rejected() -> None:
    with pytest.raises(ValueError, match="origin sampling policy"):
        sample_polyline_geometry(
            np.array([[0.0, 0, 0]]), 1, np.ones(3), cast(OriginSamplingPolicy, "unknown")
        )


@pytest.mark.parametrize("dtype", [np.int16, np.float32, np.float64])
def test_origin_hu_matches_float64_interpolation_without_casting_volume(
    dtype: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    z, y, x = np.indices((8, 8, 8))
    volume = (100 + 40 * z + 2 * y + x).astype(dtype)
    positions = np.array([[2, 3, 4], [2.5, 3.25, 4.5], [-0.25, 3, 4]], dtype=np.float64)
    expected = ndimage.map_coordinates(
        volume.astype(np.float64), positions.T, order=1, mode="nearest"
    )
    native = ndimage.map_coordinates
    seen: list[np.ndarray] = []

    def capture(source: np.ndarray, coordinates: np.ndarray, **kwargs) -> np.ndarray:
        seen.append(source)
        return native(source, coordinates, **kwargs)

    monkeypatch.setattr(ndimage, "map_coordinates", capture)
    actual = sample_origin_hu(volume, positions)
    assert seen[0] is volume
    assert actual.dtype == np.float64
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual, [190, 211, 110])
