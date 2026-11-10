"""ONNX Runtime CUDA execution with Slang inputs and one shared CUDA stream."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import onnxruntime as ort
from cuda_ort import initialize_cuda
from cuda_ort.host import CudaHost
from ray_patch_inference.constants import PATCH_SIZE
from ray_patch_inference.cuda_inputs import CudaPatchInputs
from ray_patch_inference.inputs import PackedRayCase
from ray_patch_inference.patch_execution import PatchBackend
from ray_patch_inference.stitching import mask_from_logits

from .constants import OUTPUT_NAME, OUTPUT_SHAPE
from .graph import prepare_model_o

_PROVIDER = "CUDAExecutionProvider"


@dataclass(frozen=True)
class _PendingPatch:
    logits: ort.OrtValue
    # Retain pageable upload owners until the shared stream completes.
    case: PackedRayCase
    config: np.ndarray

    def close(self) -> None:
        """ORT frees the snapshot with its last reference."""


def create_cuda_session(
    host: CudaHost, model: bytes, options: ort.SessionOptions | None = None
) -> ort.InferenceSession:
    """Open ``model`` on the host's stream; ``options`` may carry extra config entries."""
    if options is None:
        options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.add_session_config_entry("session.disable_prepacking", "1")
    options.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
    session = ort.InferenceSession(
        model,
        sess_options=options,
        providers=[
            (
                _PROVIDER,
                {
                    "device_id": "0",
                    "use_tf32": "0",
                    "user_compute_stream": str(int(host.stream)),
                    "arena_extend_strategy": "kSameAsRequested",
                    "cudnn_conv_algo_search": "HEURISTIC",
                },
            )
        ],
    )
    session.disable_fallback()
    if _PROVIDER not in session.get_providers():
        raise RuntimeError("CUDA session did not initialize CUDAExecutionProvider")
    return session


class CudaPatchInference:
    """Own one capacity group's session and sampler; retain uploads until collection."""

    def __init__(
        self, host: CudaHost, model_path: Path, case: PackedRayCase, volume: ort.OrtValue
    ) -> None:
        self.host = host
        self.native_session = create_cuda_session(
            host, prepare_model_o(str(model_path), case.n_rays)
        )
        self.logits = host.empty(OUTPUT_SHAPE, np.dtype(np.float32))
        self._inputs = CudaPatchInputs(host, case, volume)
        try:
            self.binding = self.native_session.io_binding()
            for name, tensor in self._inputs.gpu_inputs.items():
                self.binding.bind_ortvalue_input(name, tensor)
            self.binding.bind_ortvalue_output(OUTPUT_NAME, self.logits)
            self.run_options = ort.RunOptions()
            self.run_options.add_run_config_entry("disable_synchronize_execution_providers", "1")
        except BaseException:
            self._inputs.close()
            raise

    def submit(self, case: PackedRayCase) -> _PendingPatch:
        config = self._inputs.generate(case)
        self.native_session.run_with_iobinding(self.binding, self.run_options)
        snapshot = self.host.empty(tuple(self.logits.shape()), np.dtype(np.float32))
        self.host.copy(snapshot, self.logits, self.logits.tensor_size_in_bytes())
        return _PendingPatch(snapshot, case, config)

    def collect(self, pending: _PendingPatch) -> np.ndarray:
        self.host.synchronize()
        return mask_from_logits(pending.logits.numpy().reshape((PATCH_SIZE,) * 3))

    def close(self) -> None:
        try:
            self._inputs.close()
        finally:
            # Release ORT's arena before the next capacity group is constructed.
            del self.binding, self.native_session, self.logits, self._inputs


@contextmanager
def open_cuda(model_path: Path, volume: np.ndarray) -> Iterator[PatchBackend[PackedRayCase]]:
    """Open the CUDA host and keep the CT resident on its stream."""
    initialize_cuda()
    with closing(CudaHost()) as host:
        ct = host.empty(tuple(volume.shape), volume.dtype)
        host.upload(ct, volume)
        host.synchronize()
        open_pipeline = partial(CudaPatchInference, host, model_path, volume=ct)
        yield PatchBackend("cuda", _PROVIDER, open_pipeline)
