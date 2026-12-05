"""Exercise the TA36 worker with three small ONNX graphs on an oriented grid."""

import json
from pathlib import Path

import numpy as np
import onnx
import pytest
import SimpleITK as sitk
from onnx import TensorProto, helper, numpy_helper
from ta36_inference import LABELS, MEMBERS
from ta36_inference.runtime import predict_file

from monai_service.serve import service_environment
from vessel_deployment import from_env


def test_named_probability_ensemble(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bundle = tmp_path / "models/ta36"
    bundle.mkdir(parents=True)
    (bundle / "labels.json").write_text(json.dumps(LABELS))
    (bundle / "checkpoints.json").write_text("{}")
    kwargs = {"is_seg": False, "order": 1, "order_z": 0, "force_separate_z": None}
    config = {
        "preprocessor_name": "DefaultPreprocessor",
        "patch_size": [8, 8, 8],
        "spacing": [1, 1, 1],
        "normalization_schemes": ["ZScoreNormalization"],
        "use_mask_for_norm": [False],
        "resampling_fn_data": "resample_data_or_seg_to_shape",
        "resampling_fn_probabilities": "resample_data_or_seg_to_shape",
        "resampling_fn_data_kwargs": {**kwargs, "order": 3},
        "resampling_fn_probabilities_kwargs": kwargs,
    }
    plans = {
        "image_reader_writer": "SimpleITKIO",
        "transpose_forward": [0, 1, 2],
        "transpose_backward": [0, 1, 2],
        "configurations": {"3d_fullres": config},
    }
    (bundle / "plans.json").write_text(json.dumps(plans))
    expected = np.full((8, 8, 8), 36, dtype=np.uint8)
    expected[:3] = 3
    for index, name in enumerate(MEMBERS):
        logits = np.zeros((1, len(LABELS), 8, 8, 8), dtype=np.float32)
        # Two members concur. The third would win if raw logits were averaged.
        if index < 2:
            logits[0, 3, :3] = 10
            logits[0, 36, 3:] = 10
            logits[0, 1, 5, 5, 5] = 20  # isolated label is pruned
        else:
            logits[0, 2] = 40
        graph = helper.make_graph(
            [helper.make_node("Constant", [], ["logits"], value=numpy_helper.from_array(logits))],
            name,
            [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 1, 8, 8, 8])],
            [helper.make_tensor_value_info("logits", TensorProto.FLOAT, list(logits.shape))],
        )
        onnx.save(
            helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10),
            bundle / f"{name}.onnx",
        )
    for key, value in service_environment(tmp_path).items():
        monkeypatch.setenv(key, value)
    descriptor = from_env().registrations["ta36"].workflow.descriptor
    assert descriptor.labels == LABELS
    assert descriptor.input_profile == "image"
    image = sitk.GetImageFromArray(np.ones(expected.shape, dtype=np.int16))
    image.SetOrigin((5, 17, -200))
    path = tmp_path / "image.nrrd"
    submitted = sitk.DICOMOrient(image, "SAR")
    sitk.WriteImage(submitted, str(path))
    out = tmp_path / "seg.nii.gz"
    metadata = predict_file(path, bundle, out, "cpu")
    returned = sitk.ReadImage(str(out))
    assert submitted.IsSameImageGeometryAs(returned)
    expected[5, 5, 5] = 0
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(sitk.DICOMOrient(returned, "LPS")), expected
    )
    assert set(metadata["provider_node_counts"]) == set(MEMBERS)
