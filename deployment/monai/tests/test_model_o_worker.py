"""Hosted ModelO polyline contract and shared ray-preparation wiring."""

from __future__ import annotations

import json
import os
import shutil
import sys
from asyncio import CancelledError
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import SimpleITK as sitk
from model_o_inference import runtime
from model_o_inference.runtime import ModelOExecution, predict_model_o, predict_model_o_image
from pydantic import ValidationError
from ray_patch_inference import driver
from ray_patch_inference.driver import _volume_from_image
from ray_patch_inference.patch_execution import PatchBackend
from ray_patch_inference.planning import V6_PATCH_SETTINGS, PatchPlan
from ray_patch_inference.preparation import PolylineOutsideVolume
from ray_patch_inference.progress import PatchProgress
from ray_patch_inference.schemas import RayPatchParameters

from monai_service.contracts import (
    ArtifactIdentity,
    InferenceRequest,
    InvalidRequest,
    ResolvedArtifact,
)
from monai_service.models.model_o import (
    TASK,
    ModelOSettings,
    ModelOWorkflow,
)
from tests.fixtures import NativeRequestHarness


@pytest.fixture
def polyline_data() -> dict[str, object]:
    return {
        "polylines_zyx": [
            [[3.25, 6, 5], [4.25, 6, 5], [5.25, 6.5, 5]],
            [[7, 8, 9], [6.5, 8, 9]],
        ]
    }


@pytest.fixture
def ct_path(tmp_path: Path) -> Path:
    path = tmp_path / "ct.nrrd"
    sitk.WriteImage(sitk.Image([12, 12, 12], sitk.sitkFloat32), str(path))
    return path


def _host_double():
    return SimpleNamespace(
        backend="Vulkan",
        empty=lambda _shape, _dtype: SimpleNamespace(close=lambda: None),
        upload=lambda *_args: None,
        close=lambda: None,
    )


def _pipeline_double(predict, close=lambda: None):
    return SimpleNamespace(
        submit=lambda case: SimpleNamespace(mask=predict(case), close=lambda: None),
        collect=lambda pending: pending.mask,
        close=close,
    )


def _infer_patches(monkeypatch, open_pipeline, plans, volume, *, context=None, **execution):
    """Run the shared group loop on a fake backend with every capacity group."""
    backend = PatchBackend("Vulkan", "WebGpuExecutionProvider", open_pipeline)
    execution = ModelOExecution(backend="dawn", assets=Path("unused"), **execution)
    groups = driver._capacity_groups(plans)
    run = driver._PatchRun(volume, context, groups, execution.queue_depth)
    return driver._infer(run, lambda _volume: nullcontext(backend), execution.observer)


def test_polyline_schema_preserves_order_and_freezes_nested_values(
    polyline_data: dict[str, object],
) -> None:
    parameters = TASK.parse_parameters(polyline_data)
    restored = RayPatchParameters.model_validate_json(parameters.model_dump_json())
    assert restored.polylines_zyx == (
        ((3.25, 6.0, 5.0), (4.25, 6.0, 5.0), (5.25, 6.5, 5.0)),
        ((7.0, 8.0, 9.0), (6.5, 8.0, 9.0)),
    )
    with pytest.raises(ValidationError, match="frozen"):
        parameters.polylines_zyx = ()
    with pytest.raises(TypeError):
        parameters.polylines_zyx[0][0][0] = 99


@pytest.mark.parametrize("polylines", [[], [[]], [[[1, 2, 3]]]])
def test_polyline_contract_requires_a_line_with_at_least_two_points(polylines: object) -> None:
    with pytest.raises(ValidationError):
        RayPatchParameters(polylines_zyx=polylines)


@pytest.mark.parametrize(
    "coordinate",
    [
        [3, 6],
        [3, 6, 5, 1],
        [True, 6, 5],
        ["3", 6, 5],
        [float("nan"), 6, 5],
        [float("inf"), 6, 5],
        [float("-inf"), 6, 5],
        [10**400, 6, 5],
    ],
)
def test_polyline_coordinates_are_finite_numbers_in_three_dimensions(coordinate: object) -> None:
    with pytest.raises(ValidationError):
        RayPatchParameters(polylines_zyx=[[coordinate, [4, 6, 5]]])


def test_repeated_polyline_points_keep_the_sampler_contract() -> None:
    parameters = RayPatchParameters(polylines_zyx=[[[3, 6, 5], [3, 6, 5]]])
    assert parameters.polylines_zyx == (((3.0, 6.0, 5.0), (3.0, 6.0, 5.0)),)


@pytest.mark.parametrize("extra", ["tree", "ray_lattice_fp", "ray_origin_hu", "sample_hu"])
def test_request_rejects_retired_tree_and_internal_ray_metadata(
    polyline_data: dict[str, object], extra: str
) -> None:
    with pytest.raises(ValidationError) as failure:
        RayPatchParameters.model_validate({**polyline_data, extra: []})
    assert any(error["type"] == "extra_forbidden" for error in failure.value.errors())
    assert set(RayPatchParameters.model_json_schema()["properties"]) == {"polylines_zyx", "overlap"}


@pytest.mark.parametrize("overlap", [None, 0.0, 0.25, 0.5, 0.99])
def test_overlap_preserves_requested_sparse_or_dense_policy(polyline_data, overlap) -> None:
    parameters = RayPatchParameters.model_validate({**polyline_data, "overlap": overlap})
    assert parameters.overlap == overlap
    assert RayPatchParameters.model_validate_json(parameters.model_dump_json()).overlap == overlap


@pytest.mark.parametrize("overlap", [-0.1, 1.0, True, "0.5", float("nan"), float("inf")])
def test_overlap_rejects_invalid_ranges_and_types(polyline_data, overlap) -> None:
    with pytest.raises(ValidationError):
        RayPatchParameters.model_validate({**polyline_data, "overlap": overlap})


def test_overlap_defaults_to_half_and_patch_size_is_not_a_request_option(polyline_data) -> None:
    assert RayPatchParameters.model_validate(polyline_data).overlap == 0.5
    with pytest.raises(ValidationError, match="patch_size"):
        RayPatchParameters.model_validate({**polyline_data, "patch_size": 64})


def test_workflow_serializes_polylines_for_the_worker(
    polyline_data: dict[str, object], tmp_path: Path, ct_path: Path
) -> None:
    parameters = RayPatchParameters.model_validate(polyline_data)
    workflow = ModelOWorkflow(ModelOSettings(assets=tmp_path / "dawn-assets"))
    input_path = ct_path
    artifact = ResolvedArtifact(
        ArtifactIdentity("model_o", "7", "models:/model_o/7"), tmp_path / "model"
    )
    invocation = workflow.prepare(InferenceRequest(input_path, parameters), artifact, tmp_path)
    bindings = {binding.name: binding for binding in invocation.bindings}
    assert workflow.descriptor.input_profile == "polylines"
    assert json.loads(bindings["parameters"].path.read_text()) == {**polyline_data, "overlap": 0.5}
    assert bindings["image"].path == input_path
    assert bindings["model"].path == artifact.path
    assert bindings["assets"].path == workflow.settings.assets
    depth_index = invocation.arguments.index("--queue-depth")
    assert invocation.arguments[depth_index + 1] == "1"


@pytest.mark.parametrize("queue_depth", [1, 2, 4])
def test_workflow_passes_selected_queue_depth(
    polyline_data, tmp_path, ct_path, queue_depth
) -> None:
    parameters = RayPatchParameters.model_validate(polyline_data)
    workflow = ModelOWorkflow(ModelOSettings(assets=tmp_path, queue_depth=queue_depth))
    artifact = ResolvedArtifact(ArtifactIdentity("model_o", "7", "models:/model_o/7"), tmp_path)
    invocation = workflow.prepare(InferenceRequest(ct_path, parameters), artifact, tmp_path)
    depth_index = invocation.arguments.index("--queue-depth")
    assert invocation.arguments[depth_index + 1] == str(queue_depth)


@pytest.mark.parametrize("queue_depth", [0, 3, 8, "bad"])
def test_workflow_rejects_unsupported_queue_depth(queue_depth) -> None:
    with pytest.raises(ValidationError):
        ModelOSettings(assets=Path("unused"), queue_depth=queue_depth)


@pytest.mark.parametrize("queue_depth", ["1", "2", "4"])
def test_workflow_queue_depth_environment_uses_selected_integer(monkeypatch, queue_depth) -> None:
    monkeypatch.setenv("MONAI_SERVICE_MODEL_O_QUEUE_DEPTH", queue_depth)
    assert ModelOSettings(assets=Path("unused")).queue_depth == int(queue_depth)


@pytest.mark.parametrize("queue_depth", ["0", "3", "bad"])
def test_workflow_rejects_unsupported_queue_depth_environment(monkeypatch, queue_depth) -> None:
    monkeypatch.setenv("MONAI_SERVICE_MODEL_O_QUEUE_DEPTH", queue_depth)
    with pytest.raises(ValidationError):
        ModelOSettings(assets=Path("unused"))


@pytest.mark.parametrize("overlap", [None, 0.25, 0.5])
def test_worker_passes_submitted_ct_and_polylines_to_shared_preparation(
    polyline_data: dict[str, object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, overlap
) -> None:
    from ray_patch_inference import preparation
    from ray_patch_inference.constants import V6_RAY_GEOMETRY

    voxels = np.arange(12**3, dtype=np.float32).reshape((12,) * 3)
    image = sitk.GetImageFromArray(voxels)
    image.SetSpacing((0.8, 1.1, 1.4))
    input_path, output_path = tmp_path / "ct.nrrd", tmp_path / "mask.nrrd"
    sitk.WriteImage(image, str(input_path))
    parameters = RayPatchParameters.model_validate({**polyline_data, "overlap": overlap})
    prepare = preparation.prepare_ray_context
    captured = []

    class PlanningReached(Exception):
        """Stop after real preprocessing, before any GPU inference is attempted."""

    def record_preparation(*, polylines_zyx, volume, geometry, spacing_zyx):
        assert polylines_zyx == parameters.polylines_zyx
        np.testing.assert_array_equal(volume, voxels)
        assert volume.dtype == np.float32
        assert geometry == V6_RAY_GEOMETRY
        assert spacing_zyx == (1.4, 1.1, 0.8)
        context = prepare(polylines_zyx, volume, geometry, spacing_zyx)
        captured.append(context)
        return context

    def reach_planner(context, settings, *, polylines_zyx):
        assert context is captured[0]
        assert settings == replace(V6_PATCH_SETTINGS, overlap=parameters.overlap)
        assert (settings.context_margin_voxels, settings.gather_margin_voxels) == (12, 1)
        assert polylines_zyx == parameters.polylines_zyx
        assert context.n_rays > 0
        assert set(context.sample_edges) == {0, 1}
        raise PlanningReached

    monkeypatch.setattr(driver, "prepare_ray_context", record_preparation)
    monkeypatch.setattr(driver, "build_patch_plans", reach_planner)
    with pytest.raises(PlanningReached):
        predict_model_o(
            input_path,
            tmp_path / "model",
            output_path,
            parameters,
            ModelOExecution(backend="dawn", assets=tmp_path / "assets"),
        )
    assert len(captured) == 1
    assert not output_path.exists()


@pytest.mark.parametrize("kind", ["2d", "vector", "nonfinite"])
def test_worker_rejects_non_scalar_or_nonfinite_ct(kind: str, tmp_path: Path) -> None:
    if kind == "2d":
        image = sitk.Image([4, 4], sitk.sitkFloat32)
    elif kind == "vector":
        image = sitk.GetImageFromArray(np.zeros((4, 4, 4, 2), dtype=np.float32), isVector=True)
    else:
        voxels = np.zeros((4,) * 3, dtype=np.float32)
        voxels[0, 0, 0] = np.nan
        image = sitk.GetImageFromArray(voxels)
    with pytest.raises(ValueError, match="scalar 3D CT|non-finite intensities"):
        predict_model_o_image(
            image,
            tmp_path / "model",
            RayPatchParameters(polylines_zyx=[[[0, 0, 0], [1, 1, 1]]]),
            ModelOExecution(backend="dawn", assets=tmp_path),
        )


def test_sparse_selected_patch_gpu_geometry_matches_dense_reference(
    polyline_data: dict[str, object],
) -> None:
    from ray_patch_inference.planning import build_patch_plans

    image = sitk.GetImageFromArray(np.full((12,) * 3, 250, dtype=np.float32))
    image.SetSpacing((0.8, 1.1, 1.4))
    volume = _volume_from_image(image)
    parameters = RayPatchParameters.model_validate(polyline_data)
    context = driver._prepare_rays(volume, parameters)
    sparse = driver._plan_patches(context, parameters)
    dense = build_patch_plans(context, replace(V6_PATCH_SETTINGS, overlap=None))
    capacity = max(len(plan.ray_indices) for plan in dense)
    for plan in sparse:
        reference = next(
            candidate
            for candidate in dense
            if np.array_equal(candidate.center_zyx, plan.center_zyx)
            and np.array_equal(candidate.ray_indices, plan.ray_indices)
            and candidate.h0 == plan.h0
        )
        actual = driver._ray_case(volume, context, plan, capacity)
        expected = driver._ray_case(volume, context, reference, capacity)
        for field in ("packed_geometry", "center"):
            np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))
        assert actual.h0 == expected.h0


def test_gpu_patch_progress_logs_first_periodic_and_last_completion(monkeypatch, caplog) -> None:
    plans = [PatchPlan(np.array([6, 6, 6]), np.array([index]), 250.0) for index in range(4)]
    clock = [0.0]

    def predict(_case):
        clock[0] += 5
        return np.zeros((48,) * 3, dtype=bool)

    monkeypatch.setattr(driver, "_ray_case", lambda _image, _context, plan, _capacity: plan)
    monkeypatch.setattr(driver.time, "perf_counter", lambda: clock[0])
    caplog.set_level("INFO", logger=driver.__name__)
    volume = SimpleNamespace(array=np.zeros((12,) * 3, dtype=np.float32))

    inference = _infer_patches(monkeypatch, lambda _case: _pipeline_double(predict), plans, volume)
    assert inference.mask.shape == (12,) * 3
    assert inference.provider == "WebGpuExecutionProvider"
    assert inference.backend == "Vulkan"
    messages = [record.message for record in caplog.records if "Ray patches" in record.message]
    assert [message.split()[2] for message in messages] == ["1/4", "3/4", "4/4"]


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        ([1, 1], {1: 2}),
        ([1024, 1024], {1024: 2}),
        ([1024, 2048, 4096], {1024: 1, 2048: 1, 4096: 1}),
        ([17408, 56320], {32768: 1, 56320: 1}),
        ([1024, 56320, 8192, 32768, 17408, 3072], {16384: 3, 32768: 2, 56320: 1}),
    ],
)
def test_capacity_groups_bound_session_count_and_cap_at_actual_maximum(counts, expected) -> None:
    plans = [PatchPlan(np.array([32, 32, 32]), np.arange(count), 250.0) for count in counts]
    groups = driver._capacity_groups(plans)
    assert {capacity: len(group) for capacity, group in groups.items()} == expected
    assert list(groups) == sorted(expected)
    assert max(groups) == max(counts)
    assert len(groups) <= 3
    assert sorted(id(plan) for group in groups.values() for plan in group) == sorted(map(id, plans))
    assert all(
        len(plan.ray_indices) <= capacity for capacity, group in groups.items() for plan in group
    )


def test_smaller_capacity_keeps_real_ray_geometry_and_invalid_padding() -> None:
    from vessel_rays.geometry import FIXED_POINT_SCALE

    context = SimpleNamespace(
        ray_lattice_fp=np.array([[3, 6, 5, 1, 2, 3], [4, 6, 5, 2, 3, 4]]) * FIXED_POINT_SCALE,
        ray_origin_hu=np.array([250, 275], dtype=np.float32),
    )
    volume = SimpleNamespace(array=np.zeros((12,) * 3, dtype=np.float32), spacing=(1.4, 1.1, 0.8))
    plan = PatchPlan(np.array([6, 6, 6]), np.array([1, 0]), 250.0)
    small, large = (driver._ray_case(volume, context, plan, capacity) for capacity in (4, 8))
    np.testing.assert_array_equal(small.packed_geometry, large.packed_geometry[:4])
    lattice = small.packed_geometry[:, 1:].view(np.int32)
    np.testing.assert_array_equal(lattice[:2], context.ray_lattice_fp[[1, 0]])
    np.testing.assert_array_equal(lattice[2:, :3], np.full((2, 3), -2 * FIXED_POINT_SCALE))
    np.testing.assert_array_equal(lattice[2:, 3:], np.zeros((2, 3), dtype=np.int32))
    np.testing.assert_array_equal(small.packed_geometry[2:, 0].view(np.float32), np.ones(2))
    assert small.volume is large.volume is volume.array
    assert small.h0 == large.h0 == plan.h0
    np.testing.assert_array_equal(small.center, large.center)


@pytest.mark.parametrize("observed", [False, True])
@pytest.mark.parametrize("queue_depth", [1, 2, 4])
def test_grouped_inference_opens_one_group_at_a_time_and_preserves_max_union(
    monkeypatch, caplog, observed, queue_depth
) -> None:
    from ray_patch_inference.stitching import MaskMerger

    counts = [1024, 56320, 8192, 32768, 17408, 3072]
    plans = [
        PatchPlan(np.array([32, 20 + index * 2, 32]), np.arange(count), (index + 1) / 10)
        for index, count in enumerate(counts)
    ]
    context = object()
    reference = sitk.GetImageFromArray(np.zeros((64,) * 3, dtype=np.float32))
    reference.SetSpacing((0.8, 1.1, 1.4))
    reference.SetOrigin((123.5, -80.25, 9.75))
    reference.SetDirection((0, -1, 0, 1, 0, 0, 0, 0, 1))
    volume = SimpleNamespace(array=sitk.GetArrayFromImage(reference), reference=reference)
    active, closed, predicted = [], [], []
    progress_updates = []
    observer = progress_updates.append if observed else None

    def ray_case(image, ray_context, plan, capacity):
        assert image is volume and ray_context is context
        return plan, capacity

    def open_pipeline(first_case):
        assert not active
        capacity = first_case[1]
        active.append(capacity)

        def close():
            assert active.pop() == capacity
            closed.append(capacity)

        def predict(case):
            plan, case_capacity = case
            assert active == [capacity] and case_capacity == capacity
            assert len(plan.ray_indices) <= capacity
            predicted.append(plan)
            return np.full((48,) * 3, plan.h0 > 0.5, dtype=bool)

        return _pipeline_double(predict, close)

    monkeypatch.setattr(driver, "_ray_case", ray_case)
    caplog.set_level("INFO", logger=driver.__name__)
    inference = _infer_patches(
        monkeypatch,
        open_pipeline,
        plans,
        volume,
        context=context,
        queue_depth=queue_depth,
        observer=observer,
    )
    if observed:
        assert [progress.completed for progress in progress_updates] == list(range(1, 7))
        assert all(progress.total == 6 for progress in progress_updates)
        elapsed = [progress.elapsed_seconds for progress in progress_updates]
        assert elapsed == sorted(elapsed) and elapsed[0] >= 0
    expected = MaskMerger(volume.array.shape)
    for plan in plans:
        expected.aggregate(np.full((48,) * 3, plan.h0 > 0.5, dtype=bool), tuple(plan.center_zyx))
    np.testing.assert_array_equal(inference.mask, expected.finalize())
    plan_indices = {id(plan): index for index, plan in enumerate(plans)}
    assert [plan_indices[id(plan)] for plan in predicted] == [0, 2, 5, 3, 4, 1]
    assert closed == [16384, 32768, 56320] and not active
    assert inference.provider == "WebGpuExecutionProvider"
    assert any("Ray patches 6/6" in record.message for record in caplog.records)


def test_grouped_inference_releases_current_group_when_prediction_fails(monkeypatch) -> None:
    plans = [PatchPlan(np.array([6, 6, 6]), np.arange(count), 250.0) for count in (1024, 4096)]
    closed = []

    def predict(_case):
        raise RuntimeError("prediction failed")

    def open_pipeline(_case):
        return _pipeline_double(predict, lambda: closed.append(True))

    monkeypatch.setattr(driver, "_ray_case", lambda *_args: None)
    volume = SimpleNamespace(array=np.zeros((12,) * 3, dtype=np.float32))
    with pytest.raises(RuntimeError, match="prediction failed"):
        _infer_patches(monkeypatch, open_pipeline, plans, volume)
    assert closed == [True]


@pytest.mark.parametrize("queue_depth", [1, 2, 4])
@pytest.mark.parametrize("error", [RuntimeError, CancelledError])
def test_progress_observer_failure_stops_patches_and_releases_gpu_group(
    monkeypatch, queue_depth, error
) -> None:
    plans = [PatchPlan(np.array([6, 6, 6]), np.array([index]), 250.0) for index in range(3)]
    predicted, closed = [], []

    def on_progress(_progress):
        raise error("progress failed")

    def predict(case):
        predicted.append(case)
        return np.ones((48,) * 3, dtype=bool)

    def open_pipeline(_case):
        return _pipeline_double(predict, lambda: closed.append(True))

    monkeypatch.setattr(driver, "_ray_case", lambda _image, _context, plan, _capacity: plan)
    volume = SimpleNamespace(array=np.zeros((12,) * 3, dtype=np.float32))
    with pytest.raises(error, match="progress failed"):
        _infer_patches(
            monkeypatch, open_pipeline, plans, volume, queue_depth=queue_depth, observer=on_progress
        )
    assert len(predicted) == min(queue_depth, len(plans))
    assert closed == [True]


def test_runtime_reports_sparse_planning_counts_and_output_grid(
    polyline_data: dict[str, object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    import onnxruntime as ort
    from model_o_inference import dawn_runtime

    image = sitk.GetImageFromArray(np.full((12,) * 3, 250, dtype=np.float32))
    image.SetSpacing((0.8, 1.1, 1.4))
    input_path, output_path = tmp_path / "ct.nrrd", tmp_path / "mask.nrrd"
    sitk.WriteImage(image, str(input_path))
    monkeypatch.setattr(ort, "register_execution_provider_library", lambda *_args: None)
    monkeypatch.setattr(ort, "unregister_execution_provider_library", lambda *_args: None)
    monkeypatch.setattr(dawn_runtime, "DawnHost", lambda _path: _host_double())

    def pipeline(_host, _model, _case, *, volume):
        return _pipeline_double(lambda _case: np.ones((48,) * 3, dtype=bool))

    monkeypatch.setattr(dawn_runtime, "DawnPatchInference", pipeline)
    caplog.set_level("DEBUG", logger=driver.__name__)
    baseline = predict_model_o(
        input_path,
        tmp_path / "model",
        tmp_path / "baseline.nrrd",
        RayPatchParameters.model_validate(polyline_data),
        ModelOExecution(backend="dawn", assets=tmp_path / "assets"),
    )
    progress_updates = []
    observer = progress_updates.append
    metadata = predict_model_o(
        input_path,
        tmp_path / "model",
        output_path,
        RayPatchParameters.model_validate(polyline_data),
        ModelOExecution(backend="dawn", assets=tmp_path / "assets", observer=observer),
    )
    assert metadata == baseline
    assert metadata["patches"] == 2
    assert metadata["patch_size"] == 48
    assert metadata["overlap"] == 0.5
    assert metadata["sample_spacing_mm"] == 1.0
    assert metadata["rays"] == metadata["ray_samples"] * 1024
    assert metadata["gathered_ray_slots"] == metadata["rays"]
    # Four 1 mm origins on the first line and two on the 0.7 mm second line.
    assert metadata["capacity_groups"] == [
        {"capacity": 2048, "patches": 1},
        {"capacity": 4096, "patches": 1},
    ]
    assert metadata["padded_ray_slots"] == 6144
    assert metadata["padded_ray_slots"] < metadata["patches"] * metadata["encoded_rays"]
    assert metadata["queue_depth"] == 1
    assert metadata["backend"] == "Vulkan"
    assert metadata["provider"] == "WebGpuExecutionProvider"
    assert not any(key.startswith("timings") for key in metadata)
    assert any("predict_model_o took" in record.message for record in caplog.records)
    mask = sitk.ReadImage(str(output_path))
    assert mask.GetSize() == image.GetSize()
    assert mask.GetSpacing() == image.GetSpacing()
    np.testing.assert_array_equal(sitk.GetArrayFromImage(mask), np.ones((12,) * 3))
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(mask),
        sitk.GetArrayFromImage(sitk.ReadImage(str(tmp_path / "baseline.nrrd"))),
    )
    assert [(value.completed, value.total) for value in progress_updates] == [(1, 2), (2, 2)]


@pytest.mark.parametrize("backend", ["dawn", "cuda"])
def test_image_inference_preserves_input_and_grid_without_file_io(
    polyline_data, tmp_path, monkeypatch, backend
) -> None:
    voxels = np.arange(12**3, dtype=np.int16).reshape((12,) * 3)
    image = sitk.GetImageFromArray(voxels)
    image.SetSpacing((0.8, 1.1, 1.4))
    image.SetOrigin((20, -30, 40))
    image.SetDirection((0, -1, 0, 1, 0, 0, 0, 0, 1))
    expected = voxels % 2 == 0
    # Each 48-voxel patch covers the whole 12-voxel CT; crops must merge back in place.
    padded = np.pad(expected, 48)

    def predict(case):
        assert case.spacing == (1.4, 1.1, 0.8)
        corner = case.center + 48 - 24
        return padded[tuple(slice(start, start + 48) for start in corner)]

    @contextmanager
    def open_backend(*args):
        *_assets, model_path, volume = args
        np.testing.assert_array_equal(volume, voxels)
        assert volume.dtype == np.float32
        assert model_path == tmp_path / "model" / runtime.MODEL_FILE
        yield PatchBackend(backend, f"{backend} provider", lambda _case: _pipeline_double(predict))

    def unexpected_io(*_args, **_kwargs):
        raise AssertionError("Image inference must not read or write files")

    monkeypatch.setattr(f"model_o_inference.{backend}_runtime.open_{backend}", open_backend)
    monkeypatch.setattr(sitk, "ReadImage", unexpected_io)
    monkeypatch.setattr(sitk, "WriteImage", unexpected_io)
    mask, metadata = predict_model_o_image(
        image,
        tmp_path / "model",
        RayPatchParameters.model_validate(polyline_data),
        ModelOExecution(backend=backend, assets=tmp_path, queue_depth=2),
    )
    np.testing.assert_array_equal(sitk.GetArrayFromImage(mask), expected)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(image), voxels)
    assert image.GetPixelID() == sitk.sitkInt16
    assert mask.GetPixelID() == sitk.sitkUInt8
    for getter in ("GetSize", "GetSpacing", "GetOrigin", "GetDirection"):
        assert getattr(mask, getter)() == getattr(image, getter)()
    assert metadata["backend"] == backend and metadata["provider"] == f"{backend} provider"
    assert metadata["queue_depth"] == 2


def test_empty_patch_plan_fails_before_opening_a_device(polyline_data, monkeypatch) -> None:
    def unexpected_backend(*_args):
        raise AssertionError("No device may open without patches")

    monkeypatch.setattr(driver, "build_patch_plans", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(runtime, "_open_backend", unexpected_backend)
    with pytest.raises(ValueError, match="no patches"):
        predict_model_o_image(
            sitk.GetImageFromArray(np.zeros((12,) * 3, dtype=np.float32)),
            Path("unused"),
            RayPatchParameters.model_validate(polyline_data),
            ModelOExecution(backend="dawn", assets=Path("unused")),
        )


@pytest.mark.parametrize(
    ("execution", "message"),
    [
        ({"backend": "dawn"}, "requires native assets"),
        ({"backend": "rocm"}, "Unknown ModelO backend"),
        ({"backend": "cuda", "queue_depth": 3}, "queue depth"),
    ],
)
def test_execution_rejects_invalid_policy_before_inference(execution, message) -> None:
    with pytest.raises(ValueError, match=message):
        ModelOExecution(**execution)


@pytest.mark.skipif(
    not (os.environ.get("MODELO_MODEL_PATH") and os.environ.get("MODELO_NATIVE_ASSETS")),
    reason="Set MODELO_MODEL_PATH and MODELO_NATIVE_ASSETS for real native ModelO inference",
)
def test_real_native_model_o_preserves_binary_output_and_physical_geometry(tmp_path: Path) -> None:
    """Use the selected ONNX graph and native assets with the Dawn runtime available."""
    selected_model = Path(os.environ["MODELO_MODEL_PATH"])
    assets = Path(os.environ["MODELO_NATIVE_ASSETS"])
    assert selected_model.is_file(), "MODELO_MODEL_PATH must identify an ONNX file"
    assert assets.is_dir(), "MODELO_NATIVE_ASSETS must identify the native asset directory"
    model = tmp_path / "model"
    model.mkdir()
    shutil.copyfile(selected_model, model / "modelo.onnx")

    zz, yy, xx = np.indices((64,) * 3, dtype=np.float32)
    voxels = zz * 0.5 + yy * 0.25 + xx * 0.125 - 60
    voxels[(zz - 32) ** 2 + (yy - 32) ** 2 < 16] += 300
    image = sitk.GetImageFromArray(voxels)
    image.SetSpacing((0.9, 1.1, 0.7))
    image.SetOrigin((123.5, -80.25, 9.75))
    angle = np.pi / 6
    image.SetDirection((np.cos(angle), -np.sin(angle), 0, np.sin(angle), np.cos(angle), 0, 0, 0, 1))
    input_path, output_path = tmp_path / "ct.nrrd", tmp_path / "mask.nii.gz"
    sitk.WriteImage(image, str(input_path))
    parameters = RayPatchParameters(
        polylines_zyx=[
            [[32, 32, 30], [32, 32, 30.2]],
            [[32, 32, 36], [32, 32, 36.2]],
        ]
    )

    metadata = predict_model_o(
        input_path, model, output_path, parameters, ModelOExecution(backend="dawn", assets=assets)
    )
    mask = sitk.ReadImage(str(output_path))
    assert mask.GetSize() == image.GetSize()
    assert mask.GetPixelID() == sitk.sitkUInt8
    assert set(np.unique(sitk.GetArrayFromImage(mask))).issubset({0, 1})
    for getter in ("GetSpacing", "GetDirection", "GetOrigin"):
        np.testing.assert_allclose(
            getattr(mask, getter)(), getattr(image, getter)(), atol=1e-5, rtol=0
        )
    assert metadata["provider"].lower() == "webgpuexecutionprovider"
    assert metadata["patches"] == 2
    # Each short line keeps both endpoints as origins, with all rays inside the CT.
    assert metadata["rays"] == 4096
    assert metadata["encoded_rays"] == 2048
    assert metadata["input_space"] == "input-voxel-zyx"
    assert metadata["input_shape_zyx"] == [64, 64, 64]
    np.testing.assert_allclose(metadata["spacing_zyx"], [0.7, 1.1, 0.9], atol=1e-5, rtol=0)


@pytest.mark.parametrize("progress_enabled", [False, True])
def test_worker_cli_progress_is_opt_in_and_metadata_stays_in_result_file(
    progress_enabled, polyline_data, tmp_path, monkeypatch, capsys
):
    from monai_service.models import model_o

    parameters = tmp_path / "parameters.json"
    parameters.write_text(json.dumps(polyline_data))
    metadata_path = tmp_path / "metadata.json"
    metadata = {"worker": "model_o", "patches": 2}

    def predict(_image, _model, output, _parameters, execution):
        output.write_bytes(b"mask")
        if execution.observer is not None:
            execution.observer(PatchProgress(1, 2, 0.25))
            execution.observer(PatchProgress(2, 2, 0.5))
        return metadata

    monkeypatch.setattr(runtime, "predict_model_o", predict)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "model_o",
            "--input",
            str(tmp_path / "ct.nrrd"),
            "--model",
            str(tmp_path),
            "--assets",
            str(tmp_path),
            "--parameters",
            str(parameters),
            "--output",
            str(tmp_path / "mask.nrrd"),
            "--metadata",
            str(metadata_path),
            *(("--progress",) if progress_enabled else ()),
        ],
    )
    model_o.main()
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert json.loads(metadata_path.read_text()) == metadata
    if progress_enabled:
        assert records == [
            {"completed": 1, "total": 2, "elapsed_seconds": 0.25},
            {"completed": 2, "total": 2, "elapsed_seconds": 0.5},
        ]
    else:
        assert records == [metadata]


def test_direct_workflow_reports_counts_and_stops_at_cancelled_patch_boundary(
    polyline_data, tmp_path, ct_path, monkeypatch
):
    native = NativeRequestHarness()

    def predict(_image, _model, _output, _parameters, execution):
        assert execution.observer is not None
        execution.observer(PatchProgress(1, 2))
        assert native.progress.counts == [(1, 2)]
        native.cancel()
        execution.observer(PatchProgress(2, 2))
        pytest.fail("Continued after cancellation")

    monkeypatch.setattr(runtime, "predict_model_o", predict)
    workflow = ModelOWorkflow(ModelOSettings(assets=tmp_path))
    artifact = ResolvedArtifact(ArtifactIdentity("model_o", "7", "fixture:model_o"), tmp_path)
    request = InferenceRequest(ct_path, RayPatchParameters.model_validate(polyline_data))
    assert native.run(lambda: workflow.infer(request, artifact, tmp_path)) is None
    assert native.cancelled
    assert native.progress.counts == [(1, 2)]


@pytest.mark.parametrize("vertex", [[-0.6, 6, 5], [6, 12, 5], [6, 6, 11.5], [32768, 6, 5]])
def test_workflow_rejects_polylines_outside_the_ct_before_running(
    polyline_data, tmp_path, ct_path, monkeypatch, vertex
) -> None:
    lines = polyline_data["polylines_zyx"]
    assert isinstance(lines, list)
    parameters = RayPatchParameters.model_validate(
        {"polylines_zyx": [lines[0], [lines[1][0], vertex]]}
    )
    request = InferenceRequest(ct_path, parameters)
    workflow = ModelOWorkflow(ModelOSettings(assets=tmp_path))
    artifact = ResolvedArtifact(ArtifactIdentity("model_o", "7", "fixture:model_o"), tmp_path)
    monkeypatch.setattr(runtime, "predict_model_o", lambda *_args: pytest.fail("Ran inference"))
    for stage in (workflow.prepare, workflow.infer):
        with pytest.raises(InvalidRequest, match="Polyline 1 has vertices outside"):
            stage(request, artifact, tmp_path)
    with pytest.raises(PolylineOutsideVolume, match="Polyline 1"):
        predict_model_o_image(
            sitk.ReadImage(str(ct_path)),
            tmp_path / "model",
            parameters,
            ModelOExecution(backend="dawn", assets=tmp_path),
        )
