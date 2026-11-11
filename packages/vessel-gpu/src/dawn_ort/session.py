"""Named ONNX input/output bindings backed by caller-owned Dawn buffers.

Releasing a native session after its Dawn device or provider library is gone
crashes the process, and an ORT exception's traceback keeps the failed session and
the frames' session options alive. Session creation and submission therefore
report ORT failures as plain ``RuntimeError``s raised from frames that hold only
the caller's arguments: the original exception and the native objects it retains
are released before the error leaves this module, while the device still exists.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from types import MappingProxyType
from typing import Final

import onnxruntime as ort

from ._ort import create_session, run
from .host import DawnHost
from .platforms import platform_config
from .tensors import DeviceTensor

# WebGPU provider options of every session on a Dawn host.
DAWN_PROVIDER_OPTIONS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "preferredLayout": "NCHW",
        "enableInt64": "1",
        # Ray intermediates exceed the bucket cache's 160 MiB limit.
        "storageBufferCacheMode": "simple",
    }
)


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
    """One ONNX session and reusable binding, with completion before release.

    Initialization completes uploads/prepacking before caller shaders can run.
    Submissions and consumers use the host's ordered queue. ORT failures raise
    ``RuntimeError``s that callers may keep past device teardown.
    """

    def __init__(
        self,
        host: DawnHost,
        model: bytes | str | Path,
        *,
        options: ort.SessionOptions | None = None,
        provider_options: Mapping[str, str] | None = None,
    ) -> None:
        settings = dict(provider_options or {})
        managed = {
            "deviceId",
            "webgpuInstance",
            "webgpuDevice",
            "dawnProcTable",
            "preserveDevice",
            "enableGraphCapture",
            "validationMode",
        }
        if managed.intersection(settings):
            raise ValueError("Device, lifetime and queue policy are managed by the runtime")
        self.host = host
        self._session: ort.InferenceSession | None = _create(host, model, options, settings)
        # ORT initialization queues initializer uploads and weight prepacking.
        # Finish this phase before exposing the shared device to caller kernels.
        try:
            host.synchronize()
        except BaseException:
            # Release the native session while its device exists; the error retains self.
            self._session = None
            raise
        self._binding = None
        self._outputs: Mapping[str, DeviceTensor] = MappingProxyType({})
        self._resources = ExitStack()

    @property
    def native_session(self) -> ort.InferenceSession:
        if self._session is None:
            raise RuntimeError("GPU session has been closed")
        return self._session

    def bind(
        self, inputs: Mapping[str, DeviceTensor], *, outputs: Mapping[str, DeviceTensor]
    ) -> GpuSession:
        session = self.native_session
        if self._binding is not None:
            raise RuntimeError("The session is already bound")
        self._validate(inputs, outputs)
        binding, retained_outputs = session.io_binding(), {}
        with ExitStack() as resources:
            try:
                for is_output, tensors in ((False, inputs), (True, outputs)):
                    method = binding.bind_output if is_output else binding.bind_input
                    for name, value in tensors.items():
                        owner = value.owner.retain()
                        resources.callback(owner.close)
                        method(name, "webgpu", 0, value.dtype, value.shape, owner.address)
                        if is_output:
                            retained_outputs[name] = DeviceTensor(owner, value.shape, value.dtype)
            finally:
                resources.callback(binding.clear_binding_inputs)
                resources.callback(binding.clear_binding_outputs)
            self._resources = resources.pop_all()
        self._binding, self._outputs = binding, MappingProxyType(retained_outputs)
        return self

    def _validate(
        self, inputs: Mapping[str, DeviceTensor], outputs: Mapping[str, DeviceTensor]
    ) -> None:
        if not outputs:
            raise ValueError("Bind at least one output")
        for value in (*inputs.values(), *outputs.values()):
            value.validate(self.host)
        input_handles = {value.owner.address for value in inputs.values()}
        output_handles = [value.owner.address for value in outputs.values()]
        if input_handles.intersection(output_handles) or len(set(output_handles)) != len(
            output_handles
        ):
            raise ValueError("Output buffers must not alias inputs or other outputs")

    def submit(self) -> Mapping[str, DeviceTensor]:
        if self._binding is None:
            raise RuntimeError("GPU binding has been closed or has not been created")
        for output in self._outputs.values():
            output.validate(self.host)
        try:
            run(self.native_session, self._binding)
        except Exception as error:
            failure = f"{type(error).__name__}: {error}"
        else:
            return self._outputs
        raise RuntimeError(f"ONNX Runtime run failed: {failure}")

    def close(self) -> None:
        if self._session is not None:
            self.host._wait_for_completion()
            self._resources.close()
            self._binding = self._session = None
            self._outputs = MappingProxyType({})
            self.host.raise_errors()


def _create(
    host: DawnHost,
    model: bytes | str | Path,
    options: ort.SessionOptions | None,
    provider_options: dict[str, str],
) -> ort.InferenceSession:
    try:
        return create_session(
            host,
            str(model) if isinstance(model, Path) else model,
            options=_gpu_options(options),
            **provider_options,
        )
    except Exception as error:
        failure = f"{type(error).__name__}: {error}"
    raise RuntimeError(f"ONNX Runtime rejected the session: {failure}")


def _gpu_options(options: ort.SessionOptions | None) -> ort.SessionOptions:
    """Apply the GPU session policy, honoring an explicit CPU fallback choice."""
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
