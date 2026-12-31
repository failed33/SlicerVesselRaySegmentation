"""Application contracts, independent of model libraries and hosting frameworks."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Generic, Literal, Protocol, TypeVar

Parameters = TypeVar("Parameters")

# The inputs a task needs besides the CT, advertised to clients by these names.
type InputProfile = Literal["image", "polylines"]
# Publishes completed and total patch counts of the running request, from any thread.
type ProgressReport = Callable[[int, int], None]


class InferenceError(RuntimeError):
    """An inference operation could not complete."""


class InvalidRequest(InferenceError):
    """The submitted inputs do not satisfy the selected workflow."""


class ArtifactUnavailable(InferenceError):
    """The configured model artifact could not be resolved or downloaded."""


class ExecutionError(InferenceError):
    """Execution failed or produced an unusable result."""


class ExecutionTimeout(ExecutionError):
    """Execution exceeded the configured deadline."""


@dataclass(frozen=True)
class ModelDescriptor:
    title: str
    description: str
    labels: Mapping[str, int]
    dimension: int
    input_profile: InputProfile
    task_type: str = "segmentation"
    progress: bool = False
    cancellable: bool = False


@dataclass(frozen=True)
class InferenceRequest(Generic[Parameters]):
    """Inputs already parsed by the selected deployment's parameter schema."""

    image: Path
    parameters: Parameters


@dataclass(frozen=True)
class ArtifactIdentity:
    name: str
    version: str
    uri: str


@dataclass(frozen=True)
class ResolvedArtifact:
    identity: ArtifactIdentity
    path: Path


@dataclass(frozen=True)
class FileBinding:
    """A request-local file or directory exchanged with a workload."""

    name: str
    path: Path
    writable: bool = False

    def __post_init__(self) -> None:
        if not self.name.isidentifier():
            raise ValueError("File binding names must be identifiers")


@dataclass(frozen=True)
class FileArgument:
    """A CLI argument referring to a binding, optionally to a file within it."""

    binding: str
    relative_path: PurePosixPath = PurePosixPath(".")

    def __post_init__(self) -> None:
        if self.relative_path.is_absolute() or ".." in self.relative_path.parts:
            raise ValueError("File arguments must remain within their binding")


@dataclass(frozen=True)
class Invocation:
    """Runtime-neutral arguments and file access required by one operation."""

    arguments: tuple[str | FileArgument, ...]
    bindings: tuple[FileBinding, ...]

    def __post_init__(self) -> None:
        names = [binding.name for binding in self.bindings]
        if len(names) != len(set(names)):
            raise ValueError("File binding names must be unique")
        for argument in self.arguments:
            if isinstance(argument, FileArgument) and argument.binding not in names:
                raise ValueError(f"Unknown file binding: {argument.binding}")


@dataclass(frozen=True)
class ExecutionResult:
    runtime: str
    reference: str


@dataclass(frozen=True)
class InferenceResult:
    path: Path
    metadata: Mapping[str, object] = field(default_factory=dict)


class ArtifactSource(Protocol):
    def resolve(self) -> ResolvedArtifact:
        """Capture one immutable version and return its complete local directory."""
        ...


class Executor(Protocol):
    @property
    def supports_progress(self) -> bool: ...

    @property
    def supports_cancellation(self) -> bool: ...

    def run(self, invocation: Invocation, progress: ProgressReport | None) -> ExecutionResult:
        """Execute, retrieve writable outputs, and finish execution cleanup.

        Executors that support progress forward the worker's counts to ``progress``.
        """
        ...


class InferenceWorkflow(Protocol[Parameters]):
    @property
    def descriptor(self) -> ModelDescriptor: ...

    def infer(
        self,
        request: InferenceRequest[Parameters],
        artifact: ResolvedArtifact,
        workspace: Path,
        progress: ProgressReport | None,
    ) -> InferenceResult:
        """Run inference directly in the Label environment, reporting to ``progress``."""
        ...

    def prepare(
        self,
        request: InferenceRequest[Parameters],
        artifact: ResolvedArtifact,
        workspace: Path,
        report_progress: bool,
    ) -> Invocation:
        """Stage inputs and describe the complete operation.

        ``report_progress`` asks a worker that counts its progress to report it.
        """
        ...

    def read_result(self, workspace: Path) -> InferenceResult:
        """Validate and interpret the outputs the prepared operation left in the workspace."""
        ...


@dataclass(frozen=True)
class ModelDeployment(Generic[Parameters]):
    """Pair parsing with its workflow; no executor means direct Label inference."""

    workflow: InferenceWorkflow[Parameters]
    artifacts: ArtifactSource
    executor: Executor | None
    parse_parameters: Callable[[object], Parameters]


@dataclass(frozen=True)
class TaskDefinition(Generic[Parameters]):
    """A task's registration data and factory, owned by its implementation module."""

    identifier: str
    key: str
    module: str
    workflow_factory: Callable[[], InferenceWorkflow[Parameters]]
    parse_parameters: Callable[[object], Parameters]
