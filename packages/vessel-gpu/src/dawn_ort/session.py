"""ONNX Runtime WebGPU sessions bound to caller-owned Dawn buffers.

Releasing a native session after its Dawn device or provider library is gone
crashes the process, and an ORT exception's traceback keeps the failed session and
the frames' session options alive. Opening a bound session and submitting it
therefore report failures as plain ``RuntimeError``s raised from frames that hold
only the caller's arguments: the original exception and the native objects it
retains are released before the error leaves this module, while the device still
exists.

Sessions refuse CPU fallback unless the caller's options state a policy, unlike
ONNX Runtime's default. Measured on Metal with ONNX Runtime 1.30.0: a CPU
node that reads a graph input bound to a caller-owned Dawn buffer computes on zeros
(GridSample, ConvTranspose, MaxPool and IsNaN/IsInf over such inputs equal the CPU
provider on all-zero inputs), while CPU nodes reading device intermediates and CPU
outputs copied into bound buffers are correct and teardown is clean. A graph the
provider cannot run whole would therefore return wrong values silently.
"""

from __future__ import annotations

import ctypes as ct
import sys
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path

import onnxruntime as ort

from .host import DawnHost, address
from .platforms import platform_config
from .tensors import DeviceTensor

PROVIDER = "WebGpuExecutionProvider"
# Provider options of every session besides the host's device handles.
_PROVIDER_OPTIONS = {
    "preserveDevice": "0",
    "enableGraphCapture": "0",
    "validationMode": "wgpuOnly",
    "preferredLayout": "NCHW",
    "enableInt64": "1",
    # Ray intermediates exceed the bucket cache's 160 MiB limit.
    "storageBufferCacheMode": "simple",
}


@contextmanager
def open_host(assets: Path) -> Iterator[DawnHost]:
    """Register the WebGPU provider library of ``assets`` and open its Dawn host.

    The host closes before the provider library is unregistered; sessions on it
    must be closed inside this context.
    """
    library = assets / platform_config(sys.platform).provider_library
    ort.register_execution_provider_library("dawn", str(library.resolve()))
    try:
        with closing(DawnHost(assets / "webgpu.py")) as host:
            yield host
    finally:
        ort.unregister_execution_provider_library("dawn")


class GpuSession:
    """One WebGPU session bound to caller-owned buffers, with completion before release.

    Construction completes ORT's initializer uploads and prepacking before caller
    shaders can run, and retains every bound buffer until ``close``. Submissions and
    consumers use the host's ordered queue. ``options`` replaces the default session
    options; an explicit CPU fallback policy in them is kept. ORT failures raise
    ``RuntimeError``s that callers may keep past device teardown.
    """

    _session: ort.InferenceSession | None
    _binding: ort.IOBinding | None

    def __init__(
        self,
        host: DawnHost,
        model: bytes | str | Path,
        inputs: Mapping[str, DeviceTensor],
        outputs: Mapping[str, DeviceTensor],
        *,
        options: ort.SessionOptions | None = None,
    ) -> None:
        _validate(host, inputs, outputs)
        self.host = host
        self._session, self._binding, self._resources = _open(host, model, inputs, outputs, options)
        self._run_options = ort.RunOptions()
        self._run_options.add_run_config_entry("disable_synchronize_execution_providers", "1")

    @property
    def native_session(self) -> ort.InferenceSession:
        if self._session is None:
            raise RuntimeError("GPU session has been closed")
        return self._session

    def submit(self) -> None:
        if self._binding is None:
            raise RuntimeError("GPU session has been closed")
        try:
            self.native_session.run_with_iobinding(self._binding, self._run_options)
        except Exception as error:
            failure = f"{type(error).__name__}: {error}"
        else:
            return
        raise RuntimeError(f"ONNX Runtime run failed: {failure}")

    def close(self) -> None:
        if self._session is not None:
            self.host._wait_for_completion()
            self._resources.close()
            self._binding = self._session = None
            self.host.raise_errors()


def _validate(
    host: DawnHost, inputs: Mapping[str, DeviceTensor], outputs: Mapping[str, DeviceTensor]
) -> None:
    if not outputs:
        raise ValueError("Bind at least one output")
    for value in (*inputs.values(), *outputs.values()):
        value.validate(host)
    input_handles = {value.owner.address for value in inputs.values()}
    output_handles = [value.owner.address for value in outputs.values()]
    if input_handles.intersection(output_handles) or len(set(output_handles)) != len(
        output_handles
    ):
        raise ValueError("Output buffers must not alias inputs or other outputs")


def _open(
    host: DawnHost,
    model: bytes | str | Path,
    inputs: Mapping[str, DeviceTensor],
    outputs: Mapping[str, DeviceTensor],
    options: ort.SessionOptions | None,
) -> tuple[ort.InferenceSession, ort.IOBinding, ExitStack]:
    try:
        return _bind(
            _create_session(host, model, _gpu_options(options)), host.context_id, inputs, outputs
        )
    except Exception as error:
        failure = f"{type(error).__name__}: {error}"
    except BaseException as interruption:
        # An interruption keeps its type but not the frames that hold the native session.
        raise interruption.with_traceback(None)
    raise RuntimeError(f"ONNX Runtime rejected the session: {failure}")


def _create_session(
    host: DawnHost, model: bytes | str | Path, options: ort.SessionOptions
) -> ort.InferenceSession:
    host.library.dawn_ort_get_native_procs.restype = ct.c_void_p
    table = host.library.dawn_ort_get_native_procs()
    if not table:
        raise RuntimeError("Dawn returned a null procedure table")
    devices = [device for device in ort.get_ep_devices() if device.ep_name == PROVIDER]
    options.add_provider_for_devices(
        devices[:1],
        {
            "deviceId": str(host.context_id),
            "webgpuInstance": str(address(host.instance)),
            "webgpuDevice": str(address(host.device)),
            "dawnProcTable": str(table),
            **_PROVIDER_OPTIONS,
        },
    )
    session = ort.InferenceSession(
        str(model) if isinstance(model, Path) else model, sess_options=options
    )
    # ORT initialization queues initializer uploads and weight prepacking.
    # Finish this phase before exposing the shared device to caller kernels.
    host.synchronize()
    if PROVIDER not in session.get_providers():
        raise RuntimeError(f"ONNX Runtime did not select {PROVIDER}")
    return session


def _gpu_options(options: ort.SessionOptions | None) -> ort.SessionOptions:
    """Apply the GPU session policy, refusing CPU fallback unless the caller chose."""
    if options is None:
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    try:
        options.get_session_config_entry("session.disable_cpu_ep_fallback")
    except RuntimeError:
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    # The pinned native provider can return only bias after GPU weight
    # prepacking. Keep original initializers alive and use its direct path.
    options.add_session_config_entry("session.disable_prepacking", "1")
    return options


def _bind(
    session: ort.InferenceSession,
    context_id: int,
    inputs: Mapping[str, DeviceTensor],
    outputs: Mapping[str, DeviceTensor],
) -> tuple[ort.InferenceSession, ort.IOBinding, ExitStack]:
    """Bind retained references; clearing the binding precedes releasing them.

    ORT identifies the memory of a caller-owned device by its context ID.
    """
    binding = session.io_binding()
    with ExitStack() as resources:
        try:
            for method, tensors in ((binding.bind_input, inputs), (binding.bind_output, outputs)):
                for name, value in tensors.items():
                    owner = value.owner.retain()
                    resources.callback(owner.close)
                    method(name, "webgpu", context_id, value.dtype, value.shape, owner.address)
        finally:
            resources.callback(binding.clear_binding_inputs)
            resources.callback(binding.clear_binding_outputs)
        return session, binding, resources.pop_all()
