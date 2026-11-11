"""Hosted ModelO and ModelP tasks: settings, worker invocation, CLI, progress and cancellation.

The runtimes are faked at ``predict_model_o`` and ``predict_model_p`` in their
``runtime`` modules, the seams the hosted predictors call.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import pytest
import SimpleITK as sitk
from model_o_inference import runtime as model_o_runtime
from model_p_inference import runtime as model_p_runtime
from model_p_inference.constants import RAY_CHUNK_SIZE, TILE_CORE
from pydantic import ValidationError
from ray_patch_inference import device_selection
from ray_patch_inference.patch_execution import (
    CpuExecution,
    CudaExecution,
    DawnExecution,
    Execution,
)
from ray_patch_inference.progress import PatchProgress
from ray_patch_inference.schemas import RayPatchParameters

from monai_service.adapters.directory import DirectoryArtifactSource
from monai_service.adapters.execution import LocalProcessExecutor
from monai_service.application import InferenceService
from monai_service.contracts import (
    ArtifactIdentity,
    InferenceRequest,
    InvalidRequest,
    ModelDeployment,
    ResolvedArtifact,
)
from monai_service.models import model_o, model_p
from monai_service.models.ray_patch import RayPatchSettings, RayPatchWorkflow
from monai_service.registry import from_env
from monai_service.schemas.execution import ProcessConfig
from tests.fixtures import FixedArtifactSource, NativeRequestHarness, RecordingProgress

POLYLINES = {"polylines_zyx": [[[3.25, 6, 5], [4.25, 6, 5]], [[7, 8, 9], [6.5, 8, 9]]]}


@dataclass(frozen=True)
class Model:
    """What these tests vary between the two ray-patch tasks."""

    module: ModuleType
    settings: type[RayPatchSettings]
    runtime: ModuleType
    predictor: str
    # Worker options beyond the shared policy, with their default and CLI test values.
    default_sizes: Mapping[str, int]
    cli_sizes: Mapping[str, int]
    # The library execution that settings with these sizes build for a device policy.
    execution: Callable[..., object]

    def workflow(self, **settings: object) -> RayPatchWorkflow:
        return RayPatchWorkflow(
            self.module.DESCRIPTOR, self.settings(**settings), self.module.predict
        )

    def fake_runtime(self, monkeypatch: pytest.MonkeyPatch, predict: Callable[..., object]) -> None:
        monkeypatch.setattr(self.runtime, self.predictor, predict)


def _device(execution: object) -> Execution:
    """The device policy inside the execution a library predictor receives."""
    if isinstance(execution, model_p_runtime.ModelPExecution):
        return execution.device
    assert isinstance(execution, (CudaExecution, DawnExecution, CpuExecution))
    return execution


def _options(sizes: Mapping[str, int]) -> list[str]:
    return [
        item
        for name, value in sizes.items()
        for item in ("--" + name.replace("_", "-"), str(value))
    ]


MODELS = [
    pytest.param(
        Model(
            model_o,
            model_o.ModelOSettings,
            model_o_runtime,
            "predict_model_o",
            default_sizes={},
            cli_sizes={},
            execution=lambda device: device,
        ),
        id="model_o",
    ),
    pytest.param(
        Model(
            model_p,
            model_p.ModelPSettings,
            model_p_runtime,
            "predict_model_p",
            default_sizes={"ray_chunk_size": RAY_CHUNK_SIZE, "tile_core": TILE_CORE},
            cli_sizes={"ray_chunk_size": 64, "tile_core": 8},
            execution=lambda device, ray_chunk_size=RAY_CHUNK_SIZE, tile_core=TILE_CORE: (
                model_p_runtime.ModelPExecution(device, ray_chunk_size, tile_core)
            ),
        ),
        id="model_p",
    ),
]


@pytest.fixture(params=MODELS)
def model(request: pytest.FixtureRequest) -> Model:
    return request.param


@pytest.fixture
def ct_path(tmp_path: Path) -> Path:
    path = tmp_path / "ct.nrrd"
    sitk.WriteImage(sitk.Image([12, 12, 12], sitk.sitkFloat32), str(path))
    return path


@pytest.fixture
def artifact(tmp_path: Path, model: Model) -> ResolvedArtifact:
    directory = tmp_path / "model"
    directory.mkdir()
    name = model.module.TASK.identifier
    return ResolvedArtifact(ArtifactIdentity(name, "3", f"models:/{name}/3"), directory)


def _request(ct_path: Path, polylines: object = POLYLINES) -> InferenceRequest[RayPatchParameters]:
    return InferenceRequest(ct_path, RayPatchParameters.model_validate(polylines))


@pytest.mark.parametrize("report_progress", [False, True])
@pytest.mark.parametrize("queue_depth", [1, 2, 4])
def test_workflow_binds_the_model_assets_and_polylines(
    tmp_path, ct_path, artifact, model, queue_depth, report_progress
) -> None:
    workflow = model.workflow(assets=tmp_path / "assets", queue_depth=queue_depth)
    invocation = workflow.prepare(_request(ct_path), artifact, tmp_path, report_progress)
    bindings = {binding.name: binding for binding in invocation.bindings}
    assert workflow.descriptor.input_profile == "polylines" and workflow.descriptor.cancellable
    assert json.loads(bindings["parameters"].path.read_text()) == {**POLYLINES, "overlap": 0.5}
    assert bindings["image"].path == ct_path
    assert bindings["model"].path == artifact.path
    assert bindings["assets"].path == tmp_path / "assets"
    arguments = invocation.arguments
    assert arguments[arguments.index("--queue-depth") + 1] == str(queue_depth)
    assert arguments[arguments.index("--backend") + 1] == "auto"
    for name, value in model.default_sizes.items():
        assert arguments[arguments.index("--" + name.replace("_", "-")) + 1] == str(value)
    assert ("--progress" in arguments) is report_progress


@pytest.mark.parametrize("backend", ["auto", "cuda", "cpu"])
def test_workflows_without_dawn_need_no_native_assets_and_probe_no_device(
    tmp_path, ct_path, artifact, model, monkeypatch, backend
) -> None:
    monkeypatch.setattr(device_selection, "select_execution", lambda *_a, **_k: pytest.fail())
    invocation = model.workflow(backend=backend).prepare(
        _request(ct_path), artifact, tmp_path, False
    )
    assert invocation.arguments[invocation.arguments.index("--backend") + 1] == backend
    assert "--assets" not in invocation.arguments
    assert "assets" not in {binding.name for binding in invocation.bindings}


@pytest.mark.parametrize("queue_depth", [0, 3, 8, "bad"])
def test_settings_reject_unsupported_queue_depth(model, queue_depth) -> None:
    with pytest.raises(ValidationError):
        model.settings(assets=Path("unused"), queue_depth=queue_depth)


@pytest.mark.parametrize(
    ("environment", "valid"),
    [
        ({"QUEUE_DEPTH": "1"}, True),
        ({"QUEUE_DEPTH": "2"}, True),
        ({"QUEUE_DEPTH": "4"}, True),
        ({"QUEUE_DEPTH": "0"}, False),
        ({"QUEUE_DEPTH": "3"}, False),
        ({"QUEUE_DEPTH": "bad"}, False),
        ({"BACKEND": "rocm"}, False),
    ],
)
def test_settings_come_from_the_task_environment(monkeypatch, model, environment, valid) -> None:
    for key, value in environment.items():
        monkeypatch.setenv(f"MONAI_SERVICE_{model.module.TASK.key}_{key}", value)
    if valid:
        settings = model.settings(assets=Path("unused"))
        assert settings.queue_depth == int(environment["QUEUE_DEPTH"])
        return
    with pytest.raises(ValidationError):
        model.settings(assets=Path("unused"))


def test_dawn_settings_require_native_assets(model) -> None:
    assert model.settings().backend == "auto"
    with pytest.raises(ValidationError, match="requires native assets"):
        model.settings(backend="dawn")


def test_direct_inference_passes_the_settings_and_model(
    tmp_path, ct_path, artifact, model, monkeypatch
) -> None:
    calls = []

    def predict(image, model_path, output, parameters, execution):
        calls.append((image, model_path, output, parameters, execution))
        return {"worker": "fixture", "patches": 2}

    model.fake_runtime(monkeypatch, predict)
    result = model.workflow(backend="cuda", queue_depth=2).infer(
        _request(ct_path), artifact, tmp_path, None
    )
    ((image, model_path, output, parameters, execution),) = calls
    assert (image, model_path, output) == (ct_path, artifact.path, tmp_path / "mask.nii.gz")
    assert parameters == RayPatchParameters.model_validate(POLYLINES)
    assert execution == model.execution(CudaExecution(queue_depth=2))
    assert result.path == output and result.metadata == {"worker": "fixture", "patches": 2}


def test_direct_workflow_reports_counts_and_stops_at_cancelled_patch_boundary(
    tmp_path, ct_path, artifact, model, monkeypatch
) -> None:
    native = NativeRequestHarness()
    progress = RecordingProgress()

    def predict(_image, _model, _output, _parameters, execution):
        observer = _device(execution).observer
        assert observer is not None
        observer(PatchProgress(1, 2))
        assert progress.counts == [(1, 2)]
        native.cancel()
        observer(PatchProgress(2, 2))
        pytest.fail("Continued after cancellation")

    model.fake_runtime(monkeypatch, predict)
    workflow = model.workflow(assets=tmp_path)
    request = _request(ct_path)
    assert native.run(lambda: workflow.infer(request, artifact, tmp_path, progress.publish)) is None
    assert native.cancelled
    assert progress.counts == [(1, 2)]


@pytest.mark.parametrize("vertex", [[-0.6, 6, 5], [6, 12, 5], [6, 6, 11.5], [32768, 6, 5]])
def test_polylines_outside_the_ct_are_rejected_before_running(
    tmp_path, ct_path, artifact, model, monkeypatch, vertex
) -> None:
    polylines = {"polylines_zyx": [POLYLINES["polylines_zyx"][0], [[7, 8, 9], vertex]]}
    model.fake_runtime(monkeypatch, lambda *_args: pytest.fail("Ran inference"))
    workflow = model.workflow(assets=tmp_path)
    request = _request(ct_path, polylines)
    with pytest.raises(InvalidRequest, match="Polyline 1 has vertices outside"):
        workflow.prepare(request, artifact, tmp_path, False)
    with pytest.raises(InvalidRequest, match="Polyline 1 has vertices outside"):
        workflow.infer(request, artifact, tmp_path, None)


def _worker_argv(tmp_path: Path, model: Model) -> list[str]:
    """The options a coordinator passes, with policy values that differ from the defaults."""
    parameters = tmp_path / "parameters.json"
    parameters.write_text(json.dumps(POLYLINES))
    return [
        model.module.TASK.identifier,
        *("--input", str(tmp_path / "ct.nrrd"), "--model", str(tmp_path / "model")),
        *("--backend", "cuda", "--queue-depth", "2", "--parameters", str(parameters)),
        *_options(model.cli_sizes),
        *("--output", str(tmp_path / "mask.nrrd"), "--metadata", str(tmp_path / "metadata.json")),
    ]


@pytest.mark.parametrize("progress_enabled", [False, True])
def test_worker_cli_progress_is_opt_in_and_metadata_stays_in_result_file(
    progress_enabled, tmp_path, model, monkeypatch, capsys
) -> None:
    metadata = {"worker": "fixture", "patches": 2}

    def predict(_image, model_path, output, received, execution):
        assert model_path == tmp_path / "model"
        assert received == RayPatchParameters.model_validate(POLYLINES)
        device = _device(execution)
        assert execution == model.execution(
            CudaExecution(queue_depth=2, observer=device.observer), **model.cli_sizes
        )
        output.write_bytes(b"mask")
        if device.observer is not None:
            device.observer(PatchProgress(1, 2, 0.25))
            device.observer(PatchProgress(2, 2, 0.5))
        return metadata

    model.fake_runtime(monkeypatch, predict)
    argv = _worker_argv(tmp_path, model)
    monkeypatch.setattr(sys, "argv", [*argv, *(("--progress",) if progress_enabled else ())])
    model.module.main()
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert json.loads((tmp_path / "metadata.json").read_text()) == metadata
    if progress_enabled:
        assert records == [
            {"completed": 1, "total": 2, "elapsed_seconds": 0.25},
            {"completed": 2, "total": 2, "elapsed_seconds": 0.5},
        ]
    else:
        assert records == [metadata]


def test_worker_cli_runs_dawn_with_the_staged_assets_and_keeps_the_runtime_metadata(
    tmp_path, model, monkeypatch, capsys
) -> None:
    metadata = {"provider": "WebGpuExecutionProvider", "patches": 2, "context_tiles": 9}

    def predict(_image, _model_path, output, _received, execution):
        assert execution == model.execution(
            DawnExecution(assets=tmp_path / "assets", queue_depth=4), **model.cli_sizes
        )
        output.write_bytes(b"mask")
        return metadata

    model.fake_runtime(monkeypatch, predict)
    argv = _worker_argv(tmp_path, model)
    for option, value in (("--backend", "dawn"), ("--queue-depth", "4")):
        argv[argv.index(option) + 1] = value
    monkeypatch.setattr(sys, "argv", [*argv, "--assets", str(tmp_path / "assets")])
    model.module.main()
    assert json.loads((tmp_path / "metadata.json").read_text()) == metadata
    assert json.loads(capsys.readouterr().out) == metadata


@pytest.mark.parametrize("backend", ["auto", "cpu"])
def test_worker_cli_resolves_the_device_in_the_worker(tmp_path, model, monkeypatch, backend):
    selections = []

    def select(assets, *, queue_depth, observer):
        selections.append((assets, queue_depth, observer))
        return CpuExecution(queue_depth=queue_depth, observer=observer)

    def predict(_image, _model_path, output, _received, execution):
        assert execution == model.execution(CpuExecution(queue_depth=2), **model.cli_sizes)
        output.write_bytes(b"mask")
        return {"backend": "CPU"}

    monkeypatch.setattr(device_selection, "select_execution", select)
    model.fake_runtime(monkeypatch, predict)
    argv = _worker_argv(tmp_path, model)
    argv[argv.index("--backend") + 1] = backend
    monkeypatch.setattr(sys, "argv", argv)
    model.module.main()
    assert selections == ([(None, 2, None)] if backend == "auto" else [])
    assert json.loads((tmp_path / "metadata.json").read_text()) == {"backend": "CPU"}


def test_worker_requires_every_option_the_coordinator_passes(tmp_path, model, monkeypatch) -> None:
    model.fake_runtime(monkeypatch, lambda *_args: pytest.fail("Ran inference"))
    argv = _worker_argv(tmp_path, model)
    for index in range(1, len(argv), 2):
        monkeypatch.setattr(sys, "argv", [*argv[:index], *argv[index + 2 :]])
        with pytest.raises(SystemExit) as exit_info:
            model.module.main()
        assert exit_info.value.code == 2, argv[index]


def test_process_execution_runs_the_worker_with_the_staged_request(
    tmp_path, ct_path, artifact, model
) -> None:
    worker = tmp_path / "worker.py"
    worker.write_text(
        "import json,sys\nfrom pathlib import Path\nimport SimpleITK as sitk\n"
        "options=dict(zip(sys.argv[1::2],sys.argv[2::2]))\n"
        "sitk.WriteImage(sitk.Cast(sitk.ReadImage(options['--input'])>0,sitk.sitkUInt8),options['--output'])\n"
        "parameters=json.loads(Path(options['--parameters']).read_text())\n"
        "Path(options['--metadata']).write_text(json.dumps({'options':options,'parameters':parameters}))\n"
    )
    executor = LocalProcessExecutor(
        ProcessConfig(mode="process", command=(sys.executable, str(worker)), timeout_seconds=30)
    )
    service = InferenceService(
        ModelDeployment(
            model.workflow(assets=tmp_path, queue_depth=2),
            FixedArtifactSource(artifact),
            executor,
            RayPatchParameters.model_validate,
        ),
        tmp_path / "requests",
    )
    result = service.infer(_request(ct_path), None)
    options = result.metadata["options"]
    assert isinstance(options, dict)
    assert Path(options["--model"]) == artifact.path and Path(options["--assets"]) == tmp_path
    assert (options["--backend"], options["--queue-depth"]) == ("auto", "2")
    for name, value in model.default_sizes.items():
        assert options["--" + name.replace("_", "-")] == str(value)
    assert result.metadata["parameters"] == RayPatchParameters.model_validate(POLYLINES).model_dump(
        mode="json"
    )
    result.path.unlink()


def test_registration_selects_a_local_model_directory_and_process_worker(
    tmp_path, model, monkeypatch
) -> None:
    key = model.module.TASK.key
    command = [sys.executable, "-m", model.module.__name__]
    for name, value in {
        f"MONAI_SERVICE_ENABLE_{key}": "true",
        f"MONAI_SERVICE_{key}_MODEL_DIR": str(tmp_path / "model"),
        f"MONAI_SERVICE_{key}_BACKEND": "cuda",
        f"MONAI_SERVICE_{key}_WORKER__MODE": "process",
        f"MONAI_SERVICE_{key}_WORKER__COMMAND": json.dumps(command),
    }.items():
        monkeypatch.setenv(name, value)
    task = model.module.TASK
    registration = from_env((task,), default_work_dir=tmp_path).registrations[task.identifier]
    assert isinstance(registration.workflow, RayPatchWorkflow)
    assert registration.workflow.descriptor == model.module.DESCRIPTOR
    assert registration.workflow.settings == model.settings(backend="cuda")
    assert isinstance(registration.artifacts, DirectoryArtifactSource)
    assert isinstance(registration.executor, LocalProcessExecutor)
    assert registration.executor.config.command == tuple(command)
