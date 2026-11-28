"""Inference orchestration and request-file ownership."""

from __future__ import annotations

import logging
import tempfile
import time
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Generic

from label_inference.control import check_cancelled
from label_inference.files import ResultFileError, retain_result

from monai_service.contracts import (
    ExecutionError,
    ExecutionResult,
    InferenceError,
    InferenceRequest,
    InferenceResult,
    ModelDeployment,
    ModelDescriptor,
    Parameters,
    ProgressReport,
    ResolvedArtifact,
)

logger = logging.getLogger(__name__)

_DIRECT_EXECUTION = ExecutionResult("direct", "python")


def _with_provenance(
    result: InferenceResult, artifact: ResolvedArtifact, execution: ExecutionResult
) -> InferenceResult:
    metadata = {
        **result.metadata,
        "model": artifact.identity.name,
        "model_version": artifact.identity.version,
        "model_artifact": artifact.identity.uri,
        "runtime": execution.runtime,
        "runtime_reference": execution.reference,
    }
    return InferenceResult(result.path, metadata)


@contextmanager
def _request_workspace(work_dir: Path) -> Generator[Path]:
    """Yield a private directory that is removed when the request ends."""
    work_dir.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.TemporaryDirectory(prefix="inference-", dir=work_dir)
    try:
        yield Path(temporary.name).resolve()
    finally:
        temporary.cleanup()


class InferenceService(Generic[Parameters]):
    def __init__(self, deployment: ModelDeployment[Parameters], work_dir: Path) -> None:
        self.deployment = deployment
        self.work_dir = work_dir

    @property
    def descriptor(self) -> ModelDescriptor:
        descriptor = self.deployment.workflow.descriptor
        executor = self.deployment.executor
        if executor is None:
            return descriptor
        return replace(
            descriptor,
            progress=descriptor.progress and executor.supports_progress,
            cancellable=executor.supports_cancellation,
        )

    def infer(
        self, request: InferenceRequest[Parameters], progress: ProgressReport | None
    ) -> InferenceResult:
        """Return one validated file whose deletion belongs to the caller.

        Workflows and executors that count patches report them to ``progress``.
        """
        with ExitStack() as rollback:
            with _request_workspace(self.work_dir) as workspace:
                started = time.monotonic()
                logger.info("Request %s: inference accepted", workspace.name)
                artifact = self.deployment.artifacts.resolve()
                result = self._run_workflow(request, artifact, workspace, progress)
                output = self._transfer_result(result.path, workspace)
                rollback.callback(output.unlink, missing_ok=True)
            check_cancelled()  # A cancellation that races completion discards the result.
            rollback.pop_all()

        elapsed = time.monotonic() - started
        logger.info("Request %s: result ready in %.1f s", workspace.name, elapsed)
        return InferenceResult(output, result.metadata)

    def _run_workflow(
        self,
        request: InferenceRequest[Parameters],
        artifact: ResolvedArtifact,
        workspace: Path,
        progress: ProgressReport | None,
    ) -> InferenceResult:
        workflow = self.deployment.workflow
        executor = self.deployment.executor
        if executor is None:
            result = self._infer_direct(request, artifact, workspace, progress)
            return _with_provenance(result, artifact, _DIRECT_EXECUTION)

        invocation = workflow.prepare(request, artifact, workspace, progress is not None)
        logger.info("Request %s: starting inference worker", workspace.name)
        execution = executor.run(invocation, progress)
        logger.info("Request %s: worker finished; reading result", workspace.name)
        result = workflow.read_result(workspace)
        return _with_provenance(result, artifact, execution)

    def _infer_direct(
        self,
        request: InferenceRequest[Parameters],
        artifact: ResolvedArtifact,
        workspace: Path,
        progress: ProgressReport | None,
    ) -> InferenceResult:
        try:
            return self.deployment.workflow.infer(request, artifact, workspace, progress)
        except InferenceError:
            raise
        except (ValueError, RuntimeError, OSError) as error:
            raise ExecutionError(str(error)) from error

    def _transfer_result(self, source: Path, workspace: Path) -> Path:
        try:
            return retain_result(source, workspace, self.work_dir)
        except ResultFileError as error:
            raise ExecutionError(str(error)) from error
