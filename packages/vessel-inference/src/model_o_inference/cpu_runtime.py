"""ModelO on ONNX Runtime's CPU provider, fed by the patch kernel's NumPy specification."""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from functools import partial
from pathlib import Path

import numpy as np
from ray_patch_inference.constants import PATCH_SIZE
from ray_patch_inference.cpu import BACKEND, PROVIDER, HostLogits, open_cpu_session, run_dense
from ray_patch_inference.graph_contract import LOGITS
from ray_patch_inference.inputs import PackedRayCase, reference_patch_inputs, unpack_ray_geometry
from ray_patch_inference.patch_execution import PatchBackend
from ray_patch_inference.stitching import mask_from_logits

from .graph import prepare_model_o


class CpuPatchInference:
    """Own one capacity group's CPU session; a patch computes when it is submitted."""

    def __init__(self, model_path: Path, volume: np.ndarray, case: PackedRayCase) -> None:
        self._volume = volume
        self._session = open_cpu_session(prepare_model_o(str(model_path), case.n_rays), "ModelO")

    def submit(self, case: PackedRayCase) -> HostLogits:
        lattice, origin_hu = unpack_ray_geometry(case.geometry)
        inputs = reference_patch_inputs(self._volume, lattice, origin_hu, case.center, case.h0)
        (logits,) = run_dense(self._session, [LOGITS], inputs)
        return HostLogits(logits.reshape((PATCH_SIZE,) * 3))

    def collect(self, pending: HostLogits) -> np.ndarray:
        return mask_from_logits(pending.values)

    def close(self) -> None:
        # Release the session before the next capacity group opens its own.
        del self._session


def open_cpu(
    model_path: Path, volume: np.ndarray
) -> AbstractContextManager[PatchBackend[PackedRayCase]]:
    """Open ModelO on the CPU for one request on ``volume``; nothing needs release."""
    return nullcontext(
        PatchBackend(BACKEND, PROVIDER, partial(CpuPatchInference, model_path, volume))
    )
