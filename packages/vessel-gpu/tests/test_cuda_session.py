"""The CUDA session policy and its error reporting, without a device."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import onnxruntime as ort
import pytest
from cuda_ort import session as backend
from cuda_ort.host import CudaHost

_FALLBACK = "session.disable_cpu_ep_fallback"


@pytest.mark.parametrize("policy", [None, "0", "1"])
def test_sessions_keep_ort_cpu_fallback_unless_the_caller_states_a_policy(monkeypatch, policy):
    native = Mock(get_providers=lambda: [backend.PROVIDER])
    create = Mock(return_value=native)
    monkeypatch.setattr(backend.ort, "InferenceSession", create)
    options = None
    if policy is not None:
        options = ort.SessionOptions()
        options.add_session_config_entry(_FALLBACK, policy)
    host = Mock(spec=CudaHost, stream=7)
    assert backend.create_cuda_session(host, b"model", options) is native
    forwarded = create.call_args.kwargs["sess_options"]
    if policy is None:
        with pytest.raises(RuntimeError):
            forwarded.get_session_config_entry(_FALLBACK)
    else:
        assert forwarded.get_session_config_entry(_FALLBACK) == policy


def test_a_failed_run_raises_an_error_that_retains_no_native_object(monkeypatch):
    class Failure(Exception):
        pass

    def fail(*_arguments):
        raise Failure("device lost")

    native = SimpleNamespace(io_binding=Mock, run_with_iobinding=fail)
    monkeypatch.setattr(backend, "create_cuda_session", lambda *_arguments: native)
    session = backend.CudaSession(Mock(spec=CudaHost), b"model", {}, {})
    with pytest.raises(RuntimeError, match="CUDA run failed: Failure: device lost") as raised:
        session.submit()
    assert type(raised.value) is RuntimeError
    assert raised.value.__cause__ is None and raised.value.__context__ is None
