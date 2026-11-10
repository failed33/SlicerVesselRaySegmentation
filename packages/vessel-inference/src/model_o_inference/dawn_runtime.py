"""ONNX Runtime WebGPU execution with Slang inputs on one shared Dawn device."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path

import numpy as np
import onnxruntime as ort
from dawn_ort import DawnHost, DeviceTensor
from dawn_ort.host import Buffer
from dawn_ort.platforms import platform_config
from ray_patch_inference.constants import PATCH_SIZE
from ray_patch_inference.dawn_inputs import DawnPatchInputs
from ray_patch_inference.inputs import PackedRayCase
from ray_patch_inference.patch_execution import PatchBackend
from ray_patch_inference.stitching import mask_from_logits

from .constants import OUTPUT_NAME, OUTPUT_SHAPE
from .graph import create_model_o_session

_PROVIDER = "WebGpuExecutionProvider"


class DawnPatchInference:
    """Own one capacity group's session, inputs and logits on a borrowed CT buffer."""

    def __init__(
        self, host: DawnHost, model_path: Path, case: PackedRayCase, volume: Buffer
    ) -> None:
        self.host = host
        with ExitStack() as resources:
            self.logits = host.empty(OUTPUT_SHAPE, np.float32)
            resources.callback(self.logits.close)
            self._inputs = DawnPatchInputs(host, case, ct_buffer=volume, initialize=False)
            resources.callback(self._inputs.close)
            self.session = create_model_o_session(host, str(model_path), case.n_rays)
            resources.callback(self.session.close)
            logits = DeviceTensor(self.logits, OUTPUT_SHAPE, np.float32)
            self.session.bind(self._inputs.gpu_inputs, outputs={OUTPUT_NAME: logits})
            if _PROVIDER not in self.session.native_session.get_providers():
                raise RuntimeError("ModelO session did not select a supported GPU provider")
            self._resources = resources.pop_all()

    def submit(self, case: PackedRayCase) -> Buffer:
        self._inputs.write_geometry(case.packed_geometry)
        self._inputs.generate(case.center, case.h0)
        self.session.submit()
        # Copy the logits before the next patch overwrites them.
        return self.host.stage_readback(self.logits)

    def collect(self, pending: Buffer) -> np.ndarray:
        logits = self.host.read_staging(pending).reshape((PATCH_SIZE,) * 3)
        return mask_from_logits(logits)

    def close(self) -> None:
        self._resources.close()


@contextmanager
def open_dawn(
    assets: Path, model_path: Path, volume: np.ndarray
) -> Iterator[PatchBackend[PackedRayCase]]:
    """Register the Dawn provider, open its host and keep the CT resident."""
    provider_library = assets / platform_config(sys.platform).provider_library
    with ExitStack() as resources:
        ort.register_execution_provider_library("dawn", str(provider_library.resolve()))
        resources.callback(ort.unregister_execution_provider_library, "dawn")
        host = DawnHost(assets / "webgpu.py")
        resources.callback(host.close)
        ct = host.empty(volume.shape, volume.dtype)
        resources.callback(ct.close)
        host.upload(ct, volume)
        open_pipeline = partial(DawnPatchInference, host, model_path, volume=ct)
        yield PatchBackend(host.backend, _PROVIDER, open_pipeline)
