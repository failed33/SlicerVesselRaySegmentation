"""Ownership and failure handling for the Dawn session seam, using fake handles.

Real queue ordering and buffer retention are checked by tests/integration/runtime/native.py.
"""

from __future__ import annotations

import ctypes as ct
import weakref
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from dawn_ort import DeviceTensor
from dawn_ort import session as backend
from dawn_ort.host import DawnHost

SPECS = {
    "left": ((2, 5), np.float32),
    "right": ((2, 5), np.float32),
    "sum": ((2, 5), np.float32),
    "difference": ((2, 5), np.float32),
}


@dataclass
class Owner:
    device: object
    handle: int
    allocated_size: int
    references: list[Owner]
    closed: bool = False

    @property
    def address(self) -> int:
        if self.closed:
            raise RuntimeError("Owner released")
        return self.handle

    def retain(self) -> Owner:
        self.address
        value = Owner(self.device, self.handle, self.allocated_size, self.references)
        self.references.append(value)
        return value

    def close(self) -> None:
        self.closed = True


def _tensors(host: object, refs: list[Owner]) -> tuple[dict, dict]:
    tensors = {}
    for number, (name, (shape, dtype)) in enumerate(SPECS.items(), start=1):
        size = int(np.prod(shape)) * np.dtype(dtype).itemsize
        tensors[name] = DeviceTensor(
            Owner(host, number, (size + 15) // 16 * 16, refs), shape, dtype
        )
    outputs = {name: tensors.pop(name) for name in ("sum", "difference")}
    return tensors, outputs


@pytest.fixture
def setup(monkeypatch):
    host = object.__new__(DawnHost)
    host.context_id = 7
    host._wait_for_completion = Mock()
    host.errors = []
    native = Mock()
    create = Mock(return_value=native)
    monkeypatch.setattr(backend, "_create_session", create)
    refs: list[Owner] = []
    inputs, outputs = _tensors(host, refs)
    return SimpleNamespace(
        host=host,
        native=native,
        create=create,
        refs=refs,
        inputs=inputs,
        outputs=outputs,
        open=lambda: backend.GpuSession(host, Path("arithmetic.onnx"), inputs, outputs),
    )


def test_session_retains_native_owners_and_queues_repeated_inference(setup):
    session = setup.open()
    binding = setup.native.io_binding.return_value
    for call in binding.bind_input.call_args_list + binding.bind_output.call_args_list:
        assert call.args[1:3] == ("webgpu", setup.host.context_id)
    for tensor in [*setup.inputs.values(), *setup.outputs.values()]:
        tensor.owner.close()
    session.submit()
    session.submit()
    assert setup.native.run_with_iobinding.call_count == 2
    setup.host._wait_for_completion.assert_not_called()
    assert len(setup.refs) == 4 and all(not owner.closed for owner in setup.refs)
    session.close()
    setup.host._wait_for_completion.assert_called_once()
    assert all(owner.closed for owner in setup.refs)
    with pytest.raises(RuntimeError, match="session has been closed"):
        session.submit()
    session.close()
    setup.host._wait_for_completion.assert_called_once()


@pytest.mark.parametrize("invalid", ["device", "alias", "closed"])
def test_invalid_native_inputs_are_rejected_before_opening(setup, invalid):
    value = setup.inputs["left"]
    if invalid == "device":
        value.owner.device = object()
    elif invalid == "alias":
        setup.outputs["sum"].owner.handle = value.owner.handle
    else:
        value.owner.close()
    expected_error: type[Exception] = RuntimeError if invalid == "closed" else ValueError
    with pytest.raises(expected_error):
        setup.open()
    assert not setup.refs
    setup.create.assert_not_called()


def test_outputs_need_independent_storage_and_a_binding(setup):
    with pytest.raises(ValueError, match="at least one output"):
        backend.GpuSession(setup.host, b"model", setup.inputs, {})
    setup.outputs["difference"].owner.handle = setup.outputs["sum"].owner.handle
    with pytest.raises(ValueError, match="must not alias"):
        setup.open()
    assert not setup.refs


def test_failed_bind_releases_only_the_new_references_with_a_plain_error(setup):
    setup.native.io_binding.return_value.bind_input.side_effect = ValueError("bind failed")
    with pytest.raises(RuntimeError, match="rejected the session: ValueError: bind failed") as info:
        setup.open()
    assert info.value.__cause__ is None and info.value.__context__ is None
    assert all(owner.closed for owner in setup.refs)
    assert all(not tensor.owner.closed for tensor in setup.inputs.values())


def test_failed_run_raises_a_plain_error(setup):
    session = setup.open()
    setup.native.run_with_iobinding.side_effect = ValueError("run failed")
    with pytest.raises(RuntimeError, match="run failed: ValueError: run failed") as info:
        session.submit()
    assert info.value.__cause__ is None and info.value.__context__ is None
    session.close()


def test_failed_completion_preserves_references_for_retry(setup):
    session = setup.open()
    session.submit()
    setup.host._wait_for_completion.side_effect = RuntimeError("queue completion failed")
    with pytest.raises(RuntimeError, match="queue completion failed"):
        session.close()
    assert all(not owner.closed for owner in setup.refs)
    setup.host._wait_for_completion.side_effect = None
    session.close()
    assert all(owner.closed for owner in setup.refs)
    with pytest.raises(RuntimeError, match="session has been closed"):
        session.submit()


def test_binding_clears_before_retained_references_are_released(setup, monkeypatch):
    events = []
    setup.host._wait_for_completion.side_effect = lambda: events.append("complete")
    binding = setup.native.io_binding.return_value
    binding.clear_binding_inputs.side_effect = lambda: events.append("inputs")
    binding.clear_binding_outputs.side_effect = lambda: events.append("outputs")
    original_close = Owner.close

    def close(owner):
        events.append("release")
        original_close(owner)

    monkeypatch.setattr(Owner, "close", close)
    setup.open().close()
    assert events[0] == "complete"
    assert set(events[1:3]) == {"inputs", "outputs"}
    assert events[3:] == ["release"] * 4


@pytest.mark.parametrize("error_during_wait", [False, True])
def test_completed_close_releases_binding_before_reporting_validation(setup, error_during_wait):
    session = setup.open()
    session.submit()
    error = "invalid shader"
    if error_during_wait:
        setup.host._wait_for_completion.side_effect = lambda: setup.host.errors.append(error)
    else:
        setup.host.errors.append(error)
    with pytest.raises(RuntimeError, match="Dawn validation: " + error):
        session.close()
    setup.host._wait_for_completion.assert_called_once()
    native_binding = setup.native.io_binding.return_value
    native_binding.clear_binding_inputs.assert_called_once()
    native_binding.clear_binding_outputs.assert_called_once()
    assert all(owner.closed for owner in setup.refs)
    assert all(not tensor.owner.closed for tensor in setup.inputs.values())
    with pytest.raises(RuntimeError, match="session has been closed"):
        session.native_session
    with pytest.raises(RuntimeError, match="session has been closed"):
        session.submit()
    assert setup.host.errors == [error]
    session.close()
    setup.host._wait_for_completion.assert_called_once()


def test_failed_completion_with_validation_error_preserves_binding_for_retry(setup):
    session = setup.open()
    session.submit()
    setup.host.errors.append("invalid shader")
    setup.host._wait_for_completion.side_effect = RuntimeError("queue completion failed")
    with pytest.raises(RuntimeError, match="queue completion failed"):
        session.close()
    native_binding = setup.native.io_binding.return_value
    native_binding.clear_binding_inputs.assert_not_called()
    native_binding.clear_binding_outputs.assert_not_called()
    assert session.native_session is setup.native
    assert all(not owner.closed for owner in setup.refs)
    setup.host._wait_for_completion.side_effect = None
    with pytest.raises(RuntimeError, match="Dawn validation: invalid shader"):
        session.close()
    assert all(owner.closed for owner in setup.refs)
    native_binding.clear_binding_inputs.assert_called_once()
    native_binding.clear_binding_outputs.assert_called_once()


@pytest.mark.parametrize("policy", [None, "0", "1"])
def test_explicit_cpu_fallback_policy_is_preserved(setup, policy):
    options = backend.ort.SessionOptions()
    if policy is not None:
        options.add_session_config_entry("session.disable_cpu_ep_fallback", policy)
    backend.GpuSession(setup.host, b"model", setup.inputs, setup.outputs, options=options)
    forwarded = setup.create.call_args.args[2]
    assert forwarded.get_session_config_entry("session.disable_cpu_ep_fallback") == (
        "1" if policy is None else policy
    )
    assert forwarded.get_session_config_entry("session.disable_prepacking") == "1"


def _native_host(events: list[str]) -> Mock:
    host = Mock()
    host.library.dawn_ort_get_native_procs.return_value = 99
    host.context_id = 3
    host.instance, host.device = ct.c_void_p(11), ct.c_void_p(12)
    host.synchronize.side_effect = lambda: events.append("complete")
    return host


def _native_runtime(monkeypatch, events: list[str], providers: list[str]) -> Mock:
    native = Mock()
    native.get_providers.return_value = providers
    native.io_binding.return_value.bind_input.side_effect = lambda *_args: events.append("bind")

    def create(model, *, sess_options):
        events.append("initialize")
        native.model = model
        return native

    devices = [SimpleNamespace(ep_name=backend.PROVIDER)]
    monkeypatch.setattr(backend.ort, "get_ep_devices", lambda: devices)
    monkeypatch.setattr(backend.ort, "InferenceSession", create)
    return native


def test_sessions_use_the_host_device_and_complete_initialization_before_binding(monkeypatch):
    events: list[str] = []
    host = _native_host(events)
    native = _native_runtime(monkeypatch, events, [backend.PROVIDER])
    inputs, outputs = _tensors(host, [])
    options = Mock()
    source = b"caller-supplied-model"
    session = backend.GpuSession(host, source, inputs, outputs, options=options)
    assert session.native_session is native and native.model is source
    assert events == ["initialize", "complete", "bind", "bind"]
    (devices, provider_options), _ = options.add_provider_for_devices.call_args
    assert [device.ep_name for device in devices] == [backend.PROVIDER]
    assert provider_options == {
        "deviceId": "3",
        "webgpuInstance": "11",
        "webgpuDevice": "12",
        "dawnProcTable": "99",
        "preserveDevice": "0",
        "enableGraphCapture": "0",
        "validationMode": "wgpuOnly",
        "preferredLayout": "NCHW",
        "enableInt64": "1",
        "storageBufferCacheMode": "simple",
    }


@pytest.mark.parametrize("stage", ["complete", "bind"])
@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt])
def test_a_kept_opening_error_does_not_keep_the_native_session(monkeypatch, stage, failure):
    # The mocks raise a new instance of the class, as ORT does: nothing else holds it.
    class Native:
        def __init__(self) -> None:
            self.binding = Mock()
            if stage == "bind":
                self.binding.bind_input.side_effect = failure

        def get_providers(self) -> list[str]:
            return [backend.PROVIDER]

        def io_binding(self) -> Mock:
            return self.binding

    sessions: list[weakref.ref[Native]] = []

    def create(_model, *, sess_options):
        native = Native()
        sessions.append(weakref.ref(native))
        return native

    host = _native_host([])
    if stage == "complete":
        host.synchronize.side_effect = failure
    monkeypatch.setattr(
        backend.ort, "get_ep_devices", lambda: [SimpleNamespace(ep_name=backend.PROVIDER)]
    )
    monkeypatch.setattr(backend.ort, "InferenceSession", create)
    refs: list[Owner] = []
    inputs, outputs = _tensors(host, refs)
    with pytest.raises(failure) as kept:
        backend.GpuSession(host, b"model", inputs, outputs, options=Mock())
    # The device closes after this point; the error the caller still holds must not
    # be what keeps the native session alive.
    (session,) = sessions
    assert session() is None
    assert kept.value.__cause__ is None and kept.value.__context__ is None
    assert all(reference.closed for reference in refs)


def test_a_session_without_the_webgpu_provider_is_rejected_before_binding(monkeypatch):
    events: list[str] = []
    host = _native_host(events)
    _native_runtime(monkeypatch, events, ["CPUExecutionProvider"])
    inputs, outputs = _tensors(host, [])
    with pytest.raises(RuntimeError, match=f"did not select {backend.PROVIDER}"):
        backend.GpuSession(host, b"model", inputs, outputs, options=Mock())
    assert events == ["initialize", "complete"]
