"""ONNX Runtime CUDA sessions on a ``CudaHost`` stream.

An ORT exception's traceback keeps a rejected native session alive, which would
then be released after its host. Rejections therefore raise a plain
``RuntimeError`` from a frame that holds only the caller's arguments; the original
exception and its session are released before it leaves, while the stream exists.
"""

from __future__ import annotations

import onnxruntime as ort

from .host import CudaHost

PROVIDER = "CUDAExecutionProvider"


def create_cuda_session(
    host: CudaHost, model: bytes, options: ort.SessionOptions | None = None
) -> ort.InferenceSession:
    """Open ``model`` on the host's stream; ``options`` may carry extra config entries."""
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
