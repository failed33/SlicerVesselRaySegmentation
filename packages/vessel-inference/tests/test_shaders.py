"""Keep generated storage layouts and the semantic ONNX contract aligned."""

from __future__ import annotations

import numpy as np
from ray_patch_inference.shader_contract import config_record, output_specs
from ray_patch_inference.shaders import patch_shader


def test_packed_records_and_final_onnx_tensor_types():
    shader = patch_shader("wgsl")
    parameters = {p["name"]: p for p in shader.metadata["parameters"]}
    for name, words in (("ray_geometry", 7), ("origin_zyx_norm", 3), ("direction_zyx_norm", 3)):
        fields = parameters[name]["type"]["resultType"]["fields"]
        assert len(fields) == words
        assert [f["binding"]["offset"] for f in fields] == list(range(0, words * 4, 4))
        assert all(f["binding"]["size"] == 4 and f["type"]["kind"] == "scalar" for f in fields)
    record = config_record((11, 12, 13), 65, 123.5, (-24, 7, -9), ray_start=4096)
    assert record.nbytes == 36
    assert [record[name][0] for name in record.dtype.names] == [
        11,
        12,
        13,
        65,
        -24,
        7,
        -9,
        123.5,
        4096,
    ]
    specs = output_specs(65)
    assert tuple(s.name for s in specs) == (
        "ray_features",
        "ray_mask",
        "origin_zyx_norm",
        "direction_zyx_norm",
        "voxel_indices",
        "ray_hu",
        "ct_patch",
    )
    assert specs[0].shape == (65, 120, 2)
    assert specs[1].dtype == np.dtype(bool) and specs[1].nbytes == 65 * 120
    assert specs[4].dtype == np.dtype(np.int64) and specs[4].nbytes == 65 * 120 * 8
    assert shader.workgroups(65 + 48**3) == (65 + 48**3 + 63) // 64
    assert patch_shader("cuda").metadata["build"]["include_sha256"].keys() == {
        "ray_lattice.slang",
        "rays.slang",
    }
