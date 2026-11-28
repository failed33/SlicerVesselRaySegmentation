"""ModelP on one shared Dawn device: ``GpuSession`` bindings over caller-owned buffers."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
from dawn_ort import DawnHost, DeviceTensor, GpuSession, open_host
from dawn_ort.host import Buffer
from dawn_ort.session import PROVIDER
from ray_patch_inference.inputs import PackedRayCase
from ray_patch_inference.patch_execution import PatchBackend

from .bundle import ModelPBundle
from .request import ModelPRequest
from .sessions import Tensor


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
        return GpuSession(self._host, model, _device_tensors(inputs), _device_tensors(outputs))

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
    """Open the Dawn host of ``assets`` and keep the CT resident for one request."""
    with open_host(assets) as host, ExitStack() as resources:
        ct = host.empty(volume.shape, volume.dtype)
        resources.callback(ct.close)
        host.upload(ct, volume)
        request = ModelPRequest(host, DawnSessions(host), bundle, ct, volume.shape)
        resources.callback(request.close)
        yield PatchBackend(host.backend, PROVIDER, request.open_pipeline, request.prepare)
