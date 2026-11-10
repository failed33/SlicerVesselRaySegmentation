"""ModelP on ONNX Runtime CUDA: IO-bound ``OrtValue``s on the host's shared stream."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass

import numpy as np
import onnxruntime as ort
from cuda_ort import initialize_cuda
from cuda_ort.host import CudaHost
from cuda_ort.session import PROVIDER, create_cuda_session
from ray_patch_inference.inputs import PackedRayCase
from ray_patch_inference.patch_execution import PatchBackend

from .bundle import ModelPBundle
from .request import ModelPRequest
from .sessions import Tensor


class CudaSession:
    """One session and IO binding; runs queue on the host stream without synchronizing."""

    def __init__(
        self,
        host: CudaHost,
        model: bytes,
        inputs: Mapping[str, Tensor[ort.OrtValue]],
        outputs: Mapping[str, Tensor[ort.OrtValue]],
    ) -> None:
        self._session = create_cuda_session(host, model)
        self._binding = self._session.io_binding()
        for name, tensor in inputs.items():
            self._binding.bind_ortvalue_input(name, tensor.buffer)
        for name, tensor in outputs.items():
            self._binding.bind_ortvalue_output(name, tensor.buffer)
        self._options = ort.RunOptions()
        self._options.add_run_config_entry("disable_synchronize_execution_providers", "1")

    def submit(self) -> None:
        self._session.run_with_iobinding(self._binding, self._options)

    def close(self) -> None:
        # Release ORT's arena with the last references.
        del self._binding, self._session


@dataclass(frozen=True)
class _Snapshot:
    value: ort.OrtValue

    def close(self) -> None:
        """ORT frees the snapshot with its last reference."""


class CudaSessions:
    """Bind ORT-owned device tensors and snapshot logits on the shared stream."""

    def __init__(self, host: CudaHost) -> None:
        self._host = host

    def bind(
        self,
        model: bytes,
        inputs: Mapping[str, Tensor[ort.OrtValue]],
        outputs: Mapping[str, Tensor[ort.OrtValue]],
    ) -> CudaSession:
        return CudaSession(self._host, model, inputs, outputs)

    def stage(self, tensor: Tensor[ort.OrtValue]) -> _Snapshot:
        snapshot = self._host.empty(tensor.shape, tensor.dtype)
        self._host.copy(snapshot, tensor.buffer, tensor.buffer.tensor_size_in_bytes())
        return _Snapshot(snapshot)

    def read(self, staged: _Snapshot) -> np.ndarray:
        return self._host.read(staged.value, np.float32)


@contextmanager
def open_cuda(bundle: ModelPBundle, volume: np.ndarray) -> Iterator[PatchBackend[PackedRayCase]]:
    """Open the CUDA host and keep the CT resident on its stream for one request."""
    initialize_cuda()
    with closing(CudaHost()) as host:
        ct = host.empty(tuple(volume.shape), volume.dtype)
        host.upload(ct, volume)
        host.synchronize()
        request = ModelPRequest(host, CudaSessions(host), bundle, ct, volume.shape)
        with closing(request):
            yield PatchBackend("cuda", PROVIDER, request.open_pipeline, request.prepare)
