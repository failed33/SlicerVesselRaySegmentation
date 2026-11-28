"""A rejected graph's error outlives device teardown without crashing (opt-in native).

The model holds a string operator no GPU provider implements. Dawn's default session
policy refuses CPU fallback; the CUDA case disables it explicitly, since CUDA sessions
keep ONNX Runtime's default. Each case runs in a fresh process that keeps the error
after closing the device (and unregistering the Dawn provider), then exits:
releasing a native session held by that error would crash instead (exit 139).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from cuda_ort import cuda_runtime_available

_ASSETS = os.environ.get("DAWN_ORT_NATIVE_ASSETS")

_MODEL = """
from onnx import TensorProto, helper

graph = helper.make_graph(
    [helper.make_node("StringNormalizer", ["x"], ["y"], case_change_action="UPPER")],
    "rejected",
    [helper.make_tensor_value_info("x", TensorProto.STRING, [2])],
    [helper.make_tensor_value_info("y", TensorProto.STRING, [2])],
)
opsets = [helper.make_opsetid("", 24)]
model = helper.make_model(
    graph, opset_imports=opsets, ir_version=helper.find_min_ir_version_for(opsets)
).SerializeToString()
"""

_CHECK = """
print(type(error).__name__, error, flush=True)
assert type(error) is RuntimeError and error.__cause__ is None and error.__context__ is None
"""

_DAWN = f"""
import sys
from pathlib import Path

import numpy as np
from dawn_ort import DeviceTensor, GpuSession, open_host
{_MODEL}
with open_host(Path(sys.argv[1])) as host:
    x, y = (DeviceTensor(host.empty((2,), np.float32), (2,), np.float32) for _ in range(2))
    try:
        GpuSession(host, model, {{"x": x}}, {{"y": y}})
    except Exception as rejected:
        error = rejected
{_CHECK}
"""

_CUDA = f"""
import onnxruntime as ort
from cuda_ort import initialize_cuda
from cuda_ort.host import CudaHost
from cuda_ort.session import create_cuda_session
{_MODEL}
initialize_cuda()
host = CudaHost()
options = ort.SessionOptions()
options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
try:
    create_cuda_session(host, model, options)
except Exception as rejected:
    error = rejected
host.close()
{_CHECK}
"""


def _run(script: str, *arguments: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", script, *arguments],
        cwd=cwd,
        env={**os.environ, "ORT_DISABLE_TELEMETRY": "1"},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


@pytest.mark.skipif(_ASSETS is None, reason="Set DAWN_ORT_NATIVE_ASSETS to run native GPU tests")
def test_dawn_rejection_survives_host_and_provider_teardown(tmp_path: Path) -> None:
    assert _ASSETS is not None
    process = _run(_DAWN, str(Path(_ASSETS).resolve()), cwd=tmp_path)
    assert process.returncode == 0, process.stdout + process.stderr
    assert "ONNX Runtime rejected the session" in process.stdout
    assert "fallback to CPU EP has been explicitly disabled" in process.stdout


@pytest.mark.skipif(
    not cuda_runtime_available(), reason="No CUDA device with ONNX Runtime's CUDA provider"
)
def test_cuda_rejection_survives_host_teardown(tmp_path: Path) -> None:
    process = _run(_CUDA, cwd=tmp_path)
    assert process.returncode == 0, process.stdout + process.stderr
    assert "ONNX Runtime rejected the CUDA session" in process.stdout
    assert "fallback to CPU EP has been explicitly disabled" in process.stdout
