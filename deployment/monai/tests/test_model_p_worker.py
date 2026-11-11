"""Hosted ModelP task: settings, worker invocation, CLI, progress and cancellation.

The runtime is faked at ``model_p_inference.runtime.predict_model_p``, the seam the
ModelO worker tests use for ModelO.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import SimpleITK as sitk
from model_p_inference import runtime
from model_p_inference.constants import RAY_CHUNK_SIZE, TILE_CORE
from pydantic import ValidationError
from ray_patch_inference.patch_execution import CudaExecution
from ray_patch_inference.progress import PatchProgress
from ray_patch_inference.schemas import RayPatchParameters

from monai_service.adapters.execution import LocalProcessExecutor
from monai_service.application import InferenceService
from monai_service.contracts import (
    ArtifactIdentity,
    InferenceRequest,
    InvalidRequest,
    ModelDeployment,
    ResolvedArtifact,
)
from monai_service.models.model_p import TASK, ModelPSettings, ModelPWorkflow
from monai_service.schemas.execution import ProcessConfig
from tests.fixtures import FixedArtifactSource, NativeRequestHarness

POLYLINES = {"polylines_zyx": [[[3.25, 6, 5], [4.25, 6, 5]], [[7, 8, 9], [6.5, 8, 9]]]}


@pytest.fixture
def ct_path(tmp_path: Path) -> Path:
    path = tmp_path / "ct.nrrd"
    sitk.WriteImage(sitk.Image([12, 12, 12], sitk.sitkFloat32), str(path))
    return path


@pytest.fixture
def artifact(tmp_path: Path) -> ResolvedArtifact:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    return ResolvedArtifact(ArtifactIdentity("model_p", "3", "models:/model_p/3"), bundle)


def _request(ct_path: Path) -> InferenceRequest[RayPatchParameters]:
    return InferenceRequest(ct_path, TASK.parse_parameters(POLYLINES))


@pytest.mark.parametrize("queue_depth", [1, 2, 4])
def test_workflow_binds_the_bundle_directory_assets_and_polylines(
    tmp_path, ct_path, artifact, queue_depth
) -> None:
    workflow = ModelPWorkflow(ModelPSettings(assets=tmp_path / "assets", queue_depth=queue_depth))
    invocation = workflow.prepare(_request(ct_path), artifact, tmp_path)
    bindings = {binding.name: binding for binding in invocation.bindings}
    assert workflow.descriptor.input_profile == "polylines" and workflow.descriptor.cancellable
    assert json.loads(bindings["parameters"].path.read_text()) == {**POLYLINES, "overlap": 0.5}
    assert bindings["image"].path == ct_path
    assert bindings["model"].path == artifact.path
    assert bindings["assets"].path == tmp_path / "assets"
    arguments = invocation.arguments
    assert arguments[arguments.index("--queue-depth") + 1] == str(queue_depth)
    assert arguments[arguments.index("--backend") + 1] == "dawn"
    assert arguments[arguments.index("--ray-chunk-size") + 1] == str(RAY_CHUNK_SIZE)
    assert arguments[arguments.index("--tile-core") + 1] == str(TILE_CORE)
    assert "--progress" not in arguments


def test_cuda_workflow_needs_no_native_assets(tmp_path, ct_path, artifact) -> None:
    invocation = ModelPWorkflow(ModelPSettings(backend="cuda")).prepare(
        _request(ct_path), artifact, tmp_path
    )
    assert "--assets" not in invocation.arguments
    assert "assets" not in {binding.name for binding in invocation.bindings}


@pytest.mark.parametrize(
    ("environment", "valid"),
    [({"QUEUE_DEPTH": "4"}, True), ({"QUEUE_DEPTH": "3"}, False), ({"BACKEND": "rocm"}, False)],
)
def test_settings_come_from_the_task_environment(monkeypatch, environment, valid) -> None:
    for key, value in environment.items():
        monkeypatch.setenv(f"MONAI_SERVICE_MODEL_P_{key}", value)
    if valid:
        assert ModelPSettings(assets=Path("unused")).queue_depth == 4
        return
    with pytest.raises(ValidationError):
        ModelPSettings(assets=Path("unused"))


def test_dawn_settings_require_native_assets() -> None:
    with pytest.raises(ValidationError, match="requires native assets"):
        ModelPSettings()


def test_direct_inference_passes_the_settings_and_bundle(
    tmp_path, ct_path, artifact, monkeypatch
) -> None:
    calls = []

    def predict(image, model, output, parameters, execution):
        calls.append((image, model, output, parameters, execution))
        return {"worker": "model_p", "patches": 2}

    monkeypatch.setattr(runtime, "predict_model_p", predict)
    workflow = ModelPWorkflow(ModelPSettings(backend="cuda", queue_depth=2))
    result = workflow.infer(_request(ct_path), artifact, tmp_path)
    ((image, model, output, parameters, execution),) = calls
    assert (image, model, output) == (ct_path, artifact.path, tmp_path / "mask.nii.gz")
    assert parameters == TASK.parse_parameters(POLYLINES)
    assert execution == runtime.ModelPExecution(
        CudaExecution(queue_depth=2), RAY_CHUNK_SIZE, TILE_CORE
    )
    assert result.path == output and result.metadata == {
        "worker": "model_p",
        "patches": 2,
        "test_only": False,
    }


def test_direct_workflow_reports_counts_and_stops_at_cancelled_patch_boundary(
    tmp_path, ct_path, artifact, monkeypatch
) -> None:
    native = NativeRequestHarness()

    def predict(_image, _model, _output, _parameters, execution):
        observer = execution.device.observer
        assert observer is not None
        observer(PatchProgress(1, 2))
        assert native.progress.counts == [(1, 2)]
        native.cancel()
        observer(PatchProgress(2, 2))
        pytest.fail("Continued after cancellation")

    monkeypatch.setattr(runtime, "predict_model_p", predict)
    workflow = ModelPWorkflow(ModelPSettings(assets=tmp_path))
    assert native.run(lambda: workflow.infer(_request(ct_path), artifact, tmp_path)) is None
    assert native.cancelled
    assert native.progress.counts == [(1, 2)]


@pytest.mark.parametrize("vertex", [[-0.6, 6, 5], [6, 12, 5], [6, 6, 11.5]])
def test_polylines_outside_the_ct_are_rejected_before_running(
    tmp_path, ct_path, artifact, monkeypatch, vertex
) -> None:
    parameters = RayPatchParameters.model_validate(
        {"polylines_zyx": [POLYLINES["polylines_zyx"][0], [[7, 8, 9], vertex]]}
    )
    monkeypatch.setattr(runtime, "predict_model_p", lambda *_args: pytest.fail("Ran inference"))
    workflow = ModelPWorkflow(ModelPSettings(assets=tmp_path))
    for stage in (workflow.prepare, workflow.infer):
        with pytest.raises(InvalidRequest, match="Polyline 1 has vertices outside"):
            stage(InferenceRequest(ct_path, parameters), artifact, tmp_path)


@pytest.mark.parametrize("progress_enabled", [False, True])
def test_worker_cli_progress_is_opt_in_and_metadata_stays_in_result_file(
    progress_enabled, tmp_path, monkeypatch, capsys
) -> None:
    from monai_service.models import model_p

    parameters = tmp_path / "parameters.json"
    parameters.write_text(json.dumps(POLYLINES))
    metadata_path = tmp_path / "metadata.json"
    metadata = {"worker": "model_p", "patches": 2, "context_tiles": 9}

    def predict(_image, model, output, _parameters, execution):
        assert model == tmp_path / "bundle"
        assert (execution.ray_chunk_size, execution.tile_core) == (64, 8)
        device = execution.device
        assert isinstance(device, CudaExecution)
        output.write_bytes(b"mask")
        if device.observer is not None:
            device.observer(PatchProgress(1, 2, 0.25))
            device.observer(PatchProgress(2, 2, 0.5))
        return metadata

    monkeypatch.setattr(runtime, "predict_model_p", predict)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "model_p",
            *("--input", str(tmp_path / "ct.nrrd"), "--model", str(tmp_path / "bundle")),
            *("--backend", "cuda", "--parameters", str(parameters)),
            *("--ray-chunk-size", "64", "--tile-core", "8"),
            *("--output", str(tmp_path / "mask.nrrd"), "--metadata", str(metadata_path)),
            *(("--progress",) if progress_enabled else ()),
        ],
    )
    model_p.main()
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert json.loads(metadata_path.read_text()) == metadata
    if progress_enabled:
        assert records == [
            {"completed": 1, "total": 2, "elapsed_seconds": 0.25},
            {"completed": 2, "total": 2, "elapsed_seconds": 0.5},
        ]
    else:
        assert records == [metadata]


def test_process_execution_runs_the_worker_with_the_staged_request(
    tmp_path, ct_path, artifact
) -> None:
    worker = tmp_path / "worker.py"
    worker.write_text(
        "import argparse,json\nfrom pathlib import Path\nimport SimpleITK as sitk\n"
        "p=argparse.ArgumentParser()\n"
        "for key in ('input','output','model','metadata','parameters','assets','queue-depth','backend','ray-chunk-size','tile-core'): p.add_argument('--'+key)\n"
        "a=p.parse_args()\n"
        f"assert (int(a.ray_chunk_size),int(a.tile_core))==({RAY_CHUNK_SIZE},{TILE_CORE})\n"
        f"assert json.loads(Path(a.parameters).read_text())=={TASK.parse_parameters(POLYLINES).model_dump(mode='json')!r}\n"
        f"assert Path(a.model)==Path({str(artifact.path)!r}) and a.backend=='dawn'\n"
        "sitk.WriteImage(sitk.Cast(sitk.ReadImage(a.input)>0,sitk.sitkUInt8),a.output)\n"
        "Path(a.metadata).write_text(json.dumps({'worker':'model_p','queue_depth':int(a.queue_depth)}))\n"
    )
    executor = LocalProcessExecutor(
        ProcessConfig(mode="process", command=(sys.executable, str(worker)), timeout_seconds=30)
    )
    service = InferenceService(
        ModelDeployment(
            ModelPWorkflow(ModelPSettings(assets=tmp_path, queue_depth=2)),
            FixedArtifactSource(artifact),
            executor,
            TASK.parse_parameters,
        ),
        tmp_path / "requests",
    )
    result = service.infer(_request(ct_path))
    assert result.metadata["worker"] == "model_p" and result.metadata["queue_depth"] == 2
    assert result.metadata["test_only"] is False
    result.path.unlink()


def test_registration_selects_a_local_bundle_directory_and_process_worker(
    tmp_path, monkeypatch
) -> None:
    from monai_service.adapters.directory import DirectoryArtifactSource
    from monai_service.registry import from_env

    command = [sys.executable, "-m", "monai_service.models.model_p"]
    for key, value in {
        "MONAI_SERVICE_ENABLE_MODEL_P": "true",
        "MONAI_SERVICE_MODEL_P_MODEL_DIR": str(tmp_path / "bundle"),
        "MONAI_SERVICE_MODEL_P_BACKEND": "cuda",
        "MONAI_SERVICE_MODEL_P_WORKER__MODE": "process",
        "MONAI_SERVICE_MODEL_P_WORKER__COMMAND": json.dumps(command),
    }.items():
        monkeypatch.setenv(key, value)
    registration = from_env((TASK,), default_work_dir=tmp_path).registrations["model_p"]
    assert isinstance(registration.workflow, ModelPWorkflow)
    assert registration.workflow.settings.backend == "cuda"
    assert isinstance(registration.artifacts, DirectoryArtifactSource)
    assert isinstance(registration.executor, LocalProcessExecutor)
    assert registration.executor.config.command == tuple(command)
