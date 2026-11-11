"""Test workflows composed through the same application ports as deployed models."""

import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import anyio
from anyio.lowlevel import EventLoopToken, current_token
from fastapi import FastAPI
from label_inference.control import current_progress

from monai_service.adapters.execution import LocalProcessExecutor
from monai_service.app import create_app
from monai_service.config import ServiceSettings
from monai_service.contracts import (
    ArtifactIdentity,
    Executor,
    InferenceRequest,
    InferenceResult,
    Invocation,
    ModelDeployment,
    ModelDescriptor,
    ResolvedArtifact,
)
from monai_service.models import model_o
from monai_service.models.ray_patch import RayPatchWorkflow
from monai_service.schemas.base import NoParameters
from monai_service.schemas.execution import ProcessConfig
from monai_service.worker_io import (
    prepare_worker_files,
    read_worker_result,
)

SMOKE_WORKER_PATH = Path(__file__).with_name("smoke_worker.py")


@dataclass(frozen=True)
class FixedArtifactSource:
    artifact: ResolvedArtifact

    def resolve(self) -> ResolvedArtifact:
        return self.artifact


@dataclass(frozen=True)
class SmokeWorkflow:
    @property
    def descriptor(self) -> ModelDescriptor:
        return ModelDescriptor(
            title="Test fixture",
            description="Test-only fixture; thresholds the input at zero.",
            labels={"background": 0, "test_foreground": 1},
            dimension=3,
            input_profile="image",
        )

    def prepare(
        self, request: InferenceRequest[NoParameters], artifact: ResolvedArtifact, workspace: Path
    ) -> Invocation:
        return prepare_worker_files(request.image, workspace)

    def read_result(
        self, request: InferenceRequest[NoParameters], workspace: Path
    ) -> InferenceResult:
        return read_worker_result(workspace)


def model_o_workflow(
    settings: model_o.ModelOSettings,
) -> RayPatchWorkflow[model_o.ModelOSettings]:
    """The ModelO workflow with explicit settings instead of the task's environment."""
    return RayPatchWorkflow(model_o.DESCRIPTOR, settings, model_o.predict)


def smoke_deployment(executor: Executor | None = None) -> ModelDeployment[NoParameters]:
    return ModelDeployment(
        SmokeWorkflow(),
        FixedArtifactSource(
            ResolvedArtifact(
                ArtifactIdentity("smoke-fixture", "1", "test-fixture:smoke"),
                Path(__file__).parent,
            )
        ),
        executor
        or LocalProcessExecutor(
            ProcessConfig(
                mode="process", command=(sys.executable, str(SMOKE_WORKER_PATH)), timeout_seconds=30
            )
        ),
        NoParameters.model_validate,
    )


@dataclass
class RecordingProgress:
    """Progress sink that records counts and calls ``on_publish`` with each one."""

    on_publish: Callable[[int, int], None] = lambda _completed, _total: None
    counts: list[tuple[int, int]] = field(default_factory=list)

    def publish(self, completed: int, total: int) -> None:
        self.counts.append((completed, total))
        self.on_publish(completed, total)


class NativeRequestHarness:
    """Run sync work as the native route does: in an AnyIO worker thread inside the
    request's cancel scope, with its request context set."""

    def __init__(self, progress: RecordingProgress | None = None) -> None:
        self.progress = progress or RecordingProgress()
        self.cancelled = False
        self._scope: anyio.CancelScope | None = None
        self._token: EventLoopToken | None = None

    def cancel(self) -> None:
        """Cancel from any thread, as the DELETE route does on the event loop."""
        assert self._scope is not None and self._token is not None
        anyio.from_thread.run_sync(self._scope.cancel, token=self._token)

    def run[T](self, work: Callable[[], T]) -> T | None:
        """Return the work's result, or None once cancellation ended it."""
        return anyio.run(self._run, work)

    async def _run[T](self, work: Callable[[], T]) -> T | None:
        self._token = current_token()
        token = current_progress.set(self.progress)
        try:
            with anyio.CancelScope() as self._scope:
                return await anyio.to_thread.run_sync(work)
            return None
        finally:
            self.cancelled = self._scope is not None and self._scope.cancelled_caught
            current_progress.reset(token)


def create_test_app(service_settings: ServiceSettings, executor: Executor | None = None) -> FastAPI:
    return create_app(
        ServiceSettings(
            service_settings.work_dir,
            {**service_settings.registrations, "smoke-test": smoke_deployment(executor)},
        )
    )
