"""ModelP on one shared Dawn device: ``GpuSession`` bindings over caller-owned buffers."""

from __future__ import annotations

import sys
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
import onnxruntime as ort
from dawn_ort import DawnHost, DeviceTensor, GpuSession
from dawn_ort.host import Buffer
from dawn_ort.platforms import platform_config
from ray_patch_inference.constants import DAWN_PROVIDER_OPTIONS
from ray_patch_inference.inputs import PackedRayCase
from ray_patch_inference.patch_execution import PatchBackend

from .bundle import ModelPBundle
from .request import ModelPRequest
from .sessions import Tensor

PROVIDER = "WebGpuExecutionProvider"


class DawnSessions:
    """Bind sessions to the host's buffers and stage logits for mapped readback."""

    def __init__(self, host: DawnHost) -> None:
        self._host = host

    def bind(
        self,
        model: bytes,
        inputs: Mapping[str, Tensor[Buffer]],
        outputs: Mapping[str, Tensor[Buffer]],
    ) -> GpuSession:
        session = GpuSession(self._host, model, provider_options=DAWN_PROVIDER_OPTIONS)
        try:
            if PROVIDER not in session.native_session.get_providers():
                raise RuntimeError("ModelP session did not select the WebGPU provider")
            session.bind(_device_tensors(inputs), outputs=_device_tensors(outputs))
        except BaseException:
            session.close()
            raise
        return session

    def stage(self, tensor: Tensor[Buffer]) -> Buffer:
        return self._host.stage_readback(tensor.buffer)

    def read(self, staged: Buffer) -> np.ndarray:
        return self._host.read_staging(staged)


def _device_tensors(tensors: Mapping[str, Tensor[Buffer]]) -> dict[str, DeviceTensor]:
    return {
        name: DeviceTensor(tensor.buffer, tensor.shape, tensor.dtype)
        for name, tensor in tensors.items()
    }


@contextmanager
def open_dawn(
    assets: Path, bundle: ModelPBundle, volume: np.ndarray
) -> Iterator[PatchBackend[PackedRayCase]]:
    """Register the Dawn provider, open its host and keep the CT resident for one request."""
    provider_library = assets / platform_config(sys.platform).provider_library
    with ExitStack() as resources:
        ort.register_execution_provider_library("dawn", str(provider_library.resolve()))
        resources.callback(ort.unregister_execution_provider_library, "dawn")
        host = DawnHost(assets / "webgpu.py")
        resources.callback(host.close)
        ct = host.empty(volume.shape, volume.dtype)
        resources.callback(ct.close)
        host.upload(ct, volume)
        request = ModelPRequest(host, DawnSessions(host), bundle, ct, volume.shape)
        resources.callback(request.close)
        yield PatchBackend(host.backend, PROVIDER, request.open_pipeline, request.prepare)
