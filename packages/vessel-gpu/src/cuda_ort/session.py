"""ONNX Runtime CUDA sessions on a ``CudaHost`` stream.

An ORT exception's traceback keeps its native session alive, which would then be
released after its host. Rejections and failed runs therefore raise a plain
``RuntimeError`` from a frame that holds no native object of its own; the original
exception and its session are released before it leaves, while the stream exists.
"""

from __future__ import annotations

from collections.abc import Mapping

import onnxruntime as ort

from .host import CudaHost

PROVIDER = "CUDAExecutionProvider"


def create_cuda_session(
    host: CudaHost, model: bytes, options: ort.SessionOptions | None = None
) -> ort.InferenceSession:
    """Open ``model`` on the host's stream; ``options`` may carry extra config entries.

    Every node must run on CUDA unless ``options`` states a CPU fallback policy.
    """
    try:
        return _open_session(host, model, options)
    except Exception as error:
        failure = f"{type(error).__name__}: {error}"
    raise RuntimeError(f"ONNX Runtime rejected the CUDA session: {failure}")


def _open_session(
    host: CudaHost, model: bytes, options: ort.SessionOptions | None
) -> ort.InferenceSession:
    if options is None:
        options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    try:
        options.get_session_config_entry("session.disable_cpu_ep_fallback")
    except RuntimeError:
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    options.add_session_config_entry("session.disable_prepacking", "1")
    options.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
    session = ort.InferenceSession(
        model,
        sess_options=options,
        providers=[
            (
                PROVIDER,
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
    if PROVIDER not in session.get_providers():
        raise RuntimeError("CUDA session did not initialize CUDAExecutionProvider")
    return session


class CudaSession:
    """One session bound to device tensors; runs queue on the host stream unsynchronized."""

    def __init__(
        self,
        host: CudaHost,
        model: bytes,
        inputs: Mapping[str, ort.OrtValue],
        outputs: Mapping[str, ort.OrtValue],
    ) -> None:
        self.native_session = create_cuda_session(host, model)
        self._binding = self.native_session.io_binding()
        for name, value in inputs.items():
            self._binding.bind_ortvalue_input(name, value)
        for name, value in outputs.items():
            self._binding.bind_ortvalue_output(name, value)
        self._options = ort.RunOptions()
        self._options.add_run_config_entry("disable_synchronize_execution_providers", "1")

    def submit(self) -> None:
        try:
            self.native_session.run_with_iobinding(self._binding, self._options)
        except Exception as error:
            failure = f"{type(error).__name__}: {error}"
        else:
            return
        raise RuntimeError(f"ONNX Runtime CUDA run failed: {failure}")

    def close(self) -> None:
        # Release ORT's arena with the last references.
        del self._binding, self.native_session
