"""Validate ModelO's CUDA resource ABI on hosts without a CUDA device."""

import numpy as np
from cuda_ort.host import parameter_record
from ray_patch_inference.shaders import patch_shader


def test_cuda_reflection_preserves_packed_onnx_buffers_and_pointer_order():
    shader = patch_shader("cuda")
    sizes = {
        "config": 32,
        "volume_zyx": 64,
        "ray_geometry": 28,
        "ray_features": 120 * 2 * 4,
        "ray_mask": 120,
        "origin_zyx_norm": 12,
        "direction_zyx_norm": 12,
        "voxel_indices": 120 * 8,
        "ray_hu": 120 * 4,
        "ct_patch": 48**3 * 4,
    }
    buffers = {
        name: (0x1000 + index * 0x100, size) for index, (name, size) in enumerate(sizes.items())
    }
    record = parameter_record(shader, dict(reversed(list(buffers.items()))))
    assert record.dtype == np.uint64
    assert record.nbytes == 160
    assert list(record[:, 1]) == [1, 16, 1, 240, 30, 1, 1, 120, 120, 48**3]
    assert list(record[:, 0]) == [buffers[p["name"]][0] for p in shader.metadata["parameters"]]
    assert shader.entry_point == "main_0"
