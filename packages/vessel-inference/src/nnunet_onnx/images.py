"""Read a scalar CT in plan coordinates and write labels on its original grid."""

from pathlib import Path

import numpy as np
import SimpleITK as sitk
from numpy.typing import NDArray

from nnunet_onnx.plans import Plan
from nnunet_onnx.sliding_window import Prepared, preprocess, resample


def read_ct(
    path: Path, plan: Plan, *, resampler=resample
) -> tuple[sitk.Image, sitk.Image, Prepared]:
    """Keep the original and LPS grids alongside the preprocessed CT."""
    reference = sitk.ReadImage(str(path))
    if reference.GetDimension() != 3 or reference.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("Input must be a scalar 3D CT")
    oriented = sitk.DICOMOrient(reference, "LPS")
    data = sitk.GetArrayViewFromImage(oriented)[None]
    if not np.isfinite(data).all():
        raise ValueError("Input contains non-finite intensities")
    return (
        reference,
        oriented,
        preprocess(data, oriented.GetSpacing()[::-1], plan, resampler=resampler),
    )


def write_mask(
    labels: NDArray[np.uint8], oriented: sitk.Image, reference: sitk.Image, output: Path
) -> None:
    """Write LPS labels with the exact geometry of the submitted image."""
    mask = sitk.GetImageFromArray(labels)
    mask.CopyInformation(oriented)
    orientation = sitk.DICOMOrientImageFilter_GetOrientationFromDirectionCosines(
        reference.GetDirection()
    )
    mask = sitk.DICOMOrient(mask, orientation)
    if not mask.IsSameImageGeometryAs(reference):
        raise ValueError("Restored mask differs from the submitted grid")
    mask.CopyInformation(reference)
    sitk.WriteImage(mask, str(output), useCompression=True)
