"""Validate CUDA kernel binding and launch on hosts without a CUDA device."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import cast

import numpy as np
import onnxruntime as ort
import pytest
from cuda_ort import host as cuda
from cuda_ort.host import CudaHost, CudaKernel, parameter_record
from vessel_rays.shaders import Shader, raw_profile_shader

_SIZES = {
    "config": 20,
    "volume_zyx": 64,
    "lattice": 2 * 24,
    "hu": 2 * 5 * 4,
    "voxel_indices": 2 * 5 * 4,
    "valid_lengths": 2 * 4,
}


def _storage() -> dict[str, tuple[int, int]]:
    return {
        name: (0x1000 + index * 0x100, size) for index, (name, size) in enumerate(_SIZES.items())
    }


def test_reflected_pointer_count_records_follow_parameter_order():
    shader = raw_profile_shader("cuda")
    storage = _storage()
    record = parameter_record(shader, dict(reversed(list(storage.items()))))
    names = [p["name"] for p in shader.metadata["parameters"]]
    assert record.dtype == np.uint64 and record.nbytes == 16 * len(names)
    assert list(record[:, 0]) == [storage[name][0] for name in names]
    counts = {"config": 1, "volume_zyx": 16, "lattice": 2, "hu": 10, "voxel_indices": 10}
    assert list(record[:, 1]) == [counts.get(name, 2) for name in names]


def test_changed_cuda_layout_is_rejected_before_launch():
    shader = raw_profile_shader("cuda")
    metadata = copy.deepcopy(shader.metadata)
    metadata["parameters"][0]["binding"]["size"] = 8
    with pytest.raises(ValueError, match="pointer/count"):
        parameter_record(Shader(shader.name, shader.code, metadata), _storage())


class _Tensor:
    def __init__(self, pointer: int, nbytes: int) -> None:
        self.pointer, self.nbytes = pointer, nbytes

    def data_ptr(self) -> int:
        return self.pointer

    def tensor_size_in_bytes(self) -> int:
        return self.nbytes


class _Driver:
    def __init__(self, global_size: int) -> None:
        self.calls: list[tuple[str, tuple[object, ...]]] = []
        self.global_size = global_size

    def __getattr__(self, name: str):
        def call(*args: object) -> tuple[object, ...]:
            self.calls.append((name, args))
            if name == "cuModuleGetGlobal":
                return 0, 0xBEEF, self.global_size
            return 0, name

        return call


@pytest.mark.parametrize("matching_size", [True, False])
def test_kernel_binds_its_own_module_launches_on_the_stream_and_unloads(monkeypatch, matching_size):
    monkeypatch.setattr(cuda, "_compile_cubin", lambda *_args: b"cubin")
    shader = raw_profile_shader("cuda")
    driver = _Driver(16 * len(_SIZES) if matching_size else 8)
    events: list[str] = []
    host = SimpleNamespace(
        driver=driver, capability="90", stream="stream", synchronize=lambda: events.append("sync")
    )
    tensors = cast(
        dict[str, ort.OrtValue],
        {name: _Tensor(pointer, size) for name, (pointer, size) in _storage().items()},
    )
    if not matching_size:
        with pytest.raises(ValueError, match="parameter size"):
            CudaKernel(cast(CudaHost, host), shader, tensors)
        assert driver.calls[-1] == ("cuModuleUnload", ("cuModuleLoadData",))
        return
    kernel = CudaKernel(cast(CudaHost, host), shader, tensors)
    kernel.dispatch(65)
    kernel.close()
    launch = next(args for name, args in driver.calls if name == "cuLaunchKernel")
    assert launch == ("cuModuleGetFunction", 2, 1, 1, 64, 1, 1, 0, "stream", 0, 0)
    assert [name for name, _ in driver.calls] == [
        "cuModuleLoadData",
        "cuModuleGetFunction",
        "cuModuleGetGlobal",
        "cuMemcpyHtoD",
        "cuLaunchKernel",
        "cuModuleUnload",
    ]
    assert events == ["sync"]
