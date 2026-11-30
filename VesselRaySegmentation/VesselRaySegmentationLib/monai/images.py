"""Captured CT snapshots, their inference requests and results, and image files."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from .contracts import ConnectionSettings, InferenceResponse, ModelDescriptor, MonaiClientError

GEOMETRY_ATOL = 1e-6
ORIGIN_ATOL = 1e-4  # NIfTI stores its physical origin as float32.
IMAGE_SUFFIXES = (".nii.gz", ".nii", ".nrrd", ".mha")


@cache
def _simpleitk() -> Any:
    """SimpleITK where it is installed, as in desktop Slicer; otherwise None."""
    try:
        import SimpleITK
    except ImportError:
        return None
    return SimpleITK


_RAS_TO_LPS = np.diag(np.asarray([-1.0, -1.0, 1.0], dtype=np.float64))


@dataclass(frozen=True)
class ImageGeometry:
    shape_zyx: tuple[int, ...]
    spacing_xyz: tuple[float, ...]
    origin_lps: tuple[float, ...]
    direction_lps: tuple[float, ...]

    @classmethod
    def from_ijk_to_ras(cls, shape: tuple[int, ...], ijk_to_ras: np.ndarray) -> ImageGeometry:
        matrix = np.array(ijk_to_ras, dtype=np.float64, copy=True)
        if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
            raise ValueError("Invalid CT geometry")
        if not np.allclose(matrix[3], [0, 0, 0, 1], atol=GEOMETRY_ATOL, rtol=0):
            raise ValueError("Invalid CT geometry")
        spacing = np.linalg.norm(matrix[:3, :3], axis=0)
        if np.any(spacing <= 0):
            raise ValueError("CT spacing must be positive")
        direction = matrix[:3, :3] / spacing
        if not np.allclose(direction.T @ direction, np.eye(3), atol=GEOMETRY_ATOL, rtol=0):
            raise ValueError("Sheared CT geometry is not supported; resample to an orthogonal grid")
        return cls(
            shape_zyx=tuple(int(value) for value in shape),
            spacing_xyz=tuple(float(value) for value in spacing),
            origin_lps=tuple(float(value) for value in _RAS_TO_LPS @ matrix[:3, 3]),
            direction_lps=tuple(float(value) for value in (_RAS_TO_LPS @ direction).flat),
        )

    def ijk_to_ras(self) -> np.ndarray:
        matrix = np.eye(4)
        matrix[:3, :3] = _RAS_TO_LPS @ np.asarray(self.direction_lps).reshape(3, 3)
        matrix[:3, :3] *= np.asarray(self.spacing_xyz)
        matrix[:3, 3] = _RAS_TO_LPS @ np.asarray(self.origin_lps)
        return matrix


@dataclass(frozen=True)
class VolumeSnapshot:
    array: np.ndarray = field(repr=False)
    geometry: ImageGeometry
    source_id: str
    source_name: str

    @classmethod
    def capture(
        cls, array: np.ndarray, ijk_to_ras: np.ndarray, source: tuple[str, str]
    ) -> VolumeSnapshot:
        """Copy scalar CT voxels and their untransformed physical grid on the UI thread."""
        if array.ndim != 3 or not all(array.shape) or array.dtype.kind not in "iuf":
            raise ValueError("Select a nonempty 3D CT volume")
        geometry = ImageGeometry.from_ijk_to_ras(array.shape, ijk_to_ras)
        copied = np.array(array, copy=True, order="C")
        copied.flags.writeable = False
        return cls(copied, geometry, *source)

    @contextmanager
    def image_file(self) -> Iterator[Path]:
        """Write the snapshot to a temporary NRRD file that exists inside the context."""
        with TemporaryDirectory(prefix="vessel-upload-") as temporary:
            path = Path(temporary) / "ct.nrrd"
            self.write_image(path)
            yield path

    def write_image(self, path: Path) -> None:
        sitk = _simpleitk()
        if sitk is not None:
            # Work on detached arrays using ITK's GIL-releasing file I/O. MRML
            # storage wrappers can retain the GIL during compression in Slicer.
            image = sitk.GetImageFromArray(self.array)
            image.SetSpacing(self.geometry.spacing_xyz)
            image.SetOrigin(self.geometry.origin_lps)
            image.SetDirection(self.geometry.direction_lps)
            sitk.WriteImage(image, str(path), True)
            return
        import slicer
        import vtk

        node = slicer.vtkMRMLScalarVolumeNode()
        matrix = vtk.vtkMatrix4x4()
        slicer.util.updateVTKMatrixFromArray(matrix, self.geometry.ijk_to_ras())
        node.SetIJKToRASMatrix(matrix)
        slicer.util.updateVolumeFromArray(node, self.array)
        storage = slicer.vtkMRMLVolumeArchetypeStorageNode()
        storage.SetFileName(str(path))
        storage.UseCompressionOn()
        if not storage.WriteData(node):
            raise ValueError("Could not serialize the submitted CT")

    def matches(self, array: np.ndarray, ijk_to_ras: np.ndarray, source: tuple[str, str]) -> bool:
        """Compare the live input without copying an unchanged volume again."""
        return (
            source == (self.source_id, self.source_name)
            and self.geometry == ImageGeometry.from_ijk_to_ras(array.shape, ijk_to_ras)
            and self.array.dtype == array.dtype
            and np.array_equal(self.array, array)
        )

    def read_mask(self, path: Path) -> np.ndarray:
        """Read labels only when their physical grid matches this submitted image."""
        mask, returned = self._read_image(path)
        if returned.shape_zyx != self.geometry.shape_zyx:
            raise ValueError("Returned segmentation dimensions do not match the submitted CT")
        for actual, expected, tolerance in (
            (returned.spacing_xyz, self.geometry.spacing_xyz, GEOMETRY_ATOL),
            (returned.origin_lps, self.geometry.origin_lps, ORIGIN_ATOL),
            (returned.direction_lps, self.geometry.direction_lps, GEOMETRY_ATOL),
        ):
            if not np.allclose(actual, expected, atol=tolerance, rtol=0):
                raise ValueError(
                    "Returned segmentation physical geometry differs from the submitted CT"
                )
        if mask.ndim != 3 or mask.dtype.kind not in "iu" or np.any(mask < 0):
            raise ValueError("Returned segmentation must contain nonnegative integer labels")
        return np.array(mask, copy=True)

    @staticmethod
    def _read_image(path: Path) -> tuple[np.ndarray, ImageGeometry]:
        sitk = _simpleitk()
        if sitk is not None:
            image = sitk.ReadImage(str(path))
            if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
                raise ValueError("Returned segmentation must contain scalar labels")
            mask = sitk.GetArrayFromImage(image)
            return mask, ImageGeometry(
                mask.shape, image.GetSpacing(), image.GetOrigin(), image.GetDirection()
            )
        import slicer
        import vtk

        node = slicer.vtkMRMLLabelMapVolumeNode()
        storage = slicer.vtkMRMLVolumeArchetypeStorageNode()
        storage.SetFileName(str(path))
        if not storage.ReadData(node):
            raise ValueError("Could not read the returned segmentation")
        image = node.GetImageData()
        if image is None or image.GetNumberOfScalarComponents() != 1:
            raise ValueError("Returned segmentation must contain scalar labels")
        mask = slicer.util.arrayFromVolume(node)
        matrix = vtk.vtkMatrix4x4()
        node.GetIJKToRASMatrix(matrix)
        returned = ImageGeometry.from_ijk_to_ras(mask.shape, slicer.util.arrayFromVTKMatrix(matrix))
        return mask, returned


_PROVENANCE_FIELDS = (
    "model",
    "model_name",
    "model_version",
    "model_artifact",
    "runtime",
    "runtime_reference",
)


@dataclass(frozen=True)
class InferenceRequest:
    snapshot: VolumeSnapshot
    connection: ConnectionSettings
    model: str
    parameters: dict[str, Any]
    input_profile: str
    output_name: str = "Segmentation"
    labels: tuple[tuple[int, str], ...] = ()

    def select_model(self, models: dict[str, ModelDescriptor]) -> ModelDescriptor:
        """Return the advertised model, refusing it when its input requirements changed."""
        model = models.get(self.model)
        if model is None or model.input_profile != self.input_profile:
            raise MonaiClientError("Model input requirements changed; initialize again.")
        return model


@dataclass(frozen=True)
class InferenceResult:
    mask: np.ndarray = field(repr=False)
    request: InferenceRequest
    metadata: dict[str, Any]

    def provenance(self) -> str:
        """Serialize submitted identity and allowed model metadata without credentials."""
        snapshot = self.request.snapshot
        values = {
            "task": self.request.model,
            "source_volume_id": snapshot.source_id,
            "source_volume_name": snapshot.source_name,
            "submitted_ijk_to_ras": snapshot.geometry.ijk_to_ras().tolist(),
            "submitted_shape_zyx": snapshot.geometry.shape_zyx,
            "server": {
                key: self.metadata[key] for key in _PROVENANCE_FIELDS if key in self.metadata
            },
        }
        return json.dumps(_redact_strings(values, self.request.connection), allow_nan=False)


def read_result(request: InferenceRequest, response: InferenceResponse) -> InferenceResult:
    """Read the returned labels, accepting them only on the submitted CT grid."""
    suffix = next((value for value in IMAGE_SUFFIXES if response.filename.endswith(value)), None)
    if suffix is None:
        raise MonaiClientError("The server returned an unsupported segmentation image format.")
    with TemporaryDirectory(prefix="vessel-result-") as temporary:
        path = Path(temporary) / f"result{suffix}"
        path.write_bytes(response.image)
        mask = request.snapshot.read_mask(path)
    return InferenceResult(mask, request, response.metadata)


def _redact_strings(value: Any, connection: ConnectionSettings) -> Any:
    if isinstance(value, str):
        return connection.redact(value)
    if isinstance(value, dict):
        return {key: _redact_strings(item, connection) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact_strings(item, connection) for item in value]
    return value
