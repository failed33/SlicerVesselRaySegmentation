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

from .fixture_factory import write_plans


def test_named_probability_ensemble(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bundle = tmp_path / "models/ta36"
    bundle.mkdir(parents=True)
    (bundle / "labels.json").write_text(json.dumps(LABELS))
    (bundle / "checkpoints.json").write_text("{}")
    write_plans(bundle, image_order=3)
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


def test_ta36_mode_reaches_the_process_worker(monkeypatch, tmp_path):
    from monai_service.models.ta36 import Ta36Policy, build_workflow
    from monai_service.worker_io import policy_arguments, worker_parser, worker_policy

    files = [
        arg
        for option in ("input", "output", "metadata", "model")
        for arg in ("--" + option, str(tmp_path))
    ]
    parser = worker_parser(Ta36Policy, None, optional=("mode", "assets"))
    # Older launchers supplied only the device.
    assert worker_policy(Ta36Policy, parser.parse_args([*files, "--device", "gpu"])).mode == "auto"
    monkeypatch.setenv("MONAI_SERVICE_TA36_MODE", "full-grid")
    policy = build_workflow().policy
    assert policy.mode == "full-grid"
    assert (
        worker_policy(
            Ta36Policy, parser.parse_args([*files, *policy_arguments(policy, files=("assets",))])
        ).mode
        == "full-grid"
    )


def test_native_assets_are_bound_read_only(monkeypatch, tmp_path):
    from monai_service.contracts import (
        ArtifactIdentity,
        FileArgument,
        InferenceRequest,
        ResolvedArtifact,
    )
    from monai_service.models.ta36 import build_workflow
    from monai_service.schemas.base import NoParameters

    assets = tmp_path / "assets"
    monkeypatch.setenv("MONAI_SERVICE_TA36_ASSETS", str(assets))
    monkeypatch.setenv("MONAI_SERVICE_TA36_MODE", "webgpu")
    invocation = build_workflow().prepare(
        InferenceRequest(tmp_path / "ct.nrrd", NoParameters()),
        ResolvedArtifact(ArtifactIdentity("ta36", "1", "fixture"), tmp_path / "model"),
        tmp_path,
        False,
    )
    index = invocation.arguments.index("--assets")
    assert invocation.arguments[index + 1] == FileArgument("assets")
    (binding,) = [b for b in invocation.bindings if b.name == "assets"]
    assert binding.path == assets and not binding.writable


def test_webgpu_worker_matches_cpu_on_overlapping_tiles(tmp_path):
    import os

    from monai_service.models.ta36 import Ta36Policy, predict_ta36

    assets = os.environ.get("DAWN_ORT_NATIVE_ASSETS")
    if not assets:
        pytest.skip("Set DAWN_ORT_NATIVE_ASSETS to exercise native WebGPU")
    (tmp_path / "labels.json").write_text(json.dumps(LABELS))
    write_plans(tmp_path, image_order=3)
    weights = np.zeros((len(LABELS), 1, 1, 1, 1), np.float32)
    weights[1], weights[2] = 1, -1
    graph = helper.make_graph(
        [helper.make_node("Conv", ["image", "weights"], ["logits"], kernel_shape=[1, 1, 1])],
        "signed foreground",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 1, 8, 8, 8])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, len(LABELS), 8, 8, 8])],
        [numpy_helper.from_array(weights, "weights")],
    )
    for name in MEMBERS:
        onnx.save(
            helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10),
            tmp_path / f"{name}.onnx",
        )
    volume = np.indices((10, 11, 12))[0].astype(np.int16) + 1
    image = tmp_path / "ct.nrrd"
    submitted = sitk.DICOMOrient(sitk.GetImageFromArray(volume), "SAR")
    sitk.WriteImage(submitted, str(image))
    masks = []
    for policy in [
        Ta36Policy(device="cpu"),
        Ta36Policy(assets=Path(assets), device="gpu", mode="webgpu"),
    ]:
        out = tmp_path / f"{policy.device}.nii.gz"
        metadata = predict_ta36(image, tmp_path, out, policy)
        mask = sitk.ReadImage(str(out))
        assert submitted.IsSameImageGeometryAs(mask)
        masks.append(sitk.GetArrayFromImage(mask))
    assert metadata["inference_runtime"] == "webgpu"
    assert set(np.unique(masks[0])) == {1, 2}
    np.testing.assert_array_equal(*masks)
