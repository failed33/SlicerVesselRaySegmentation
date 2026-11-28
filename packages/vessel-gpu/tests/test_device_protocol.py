"""Both hosts satisfy the device interface that vessel_rays' GPU sampler consumes."""

from __future__ import annotations

import onnxruntime as ort
from cuda_ort.host import CudaHost
from dawn_ort.host import Buffer, DawnHost
from vessel_rays.gpu_sampling import GpuDevice


def _dawn(host: DawnHost) -> GpuDevice[Buffer]:
    return host


def _cuda(host: CudaHost) -> GpuDevice[ort.OrtValue]:
    return host


def test_hosts_name_the_generated_code_they_consume():
    # Pyrefly checks the structural conformance of _dawn and _cuda.
    assert (DawnHost.shader_target, CudaHost.shader_target) == ("wgsl", "cuda")
    assert callable(_dawn) and callable(_cuda)
