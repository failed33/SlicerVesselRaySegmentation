"""File arguments and JSON results shared by the image-worker CLIs."""

from pathlib import Path, PurePosixPath

from pydantic import (
    JsonValue,
    TypeAdapter,
    ValidationError,
)

from monai_service.contracts import (
    ExecutionError,
    FileArgument,
    FileBinding,
    InferenceResult,
    Invocation,
)

_metadata_object = TypeAdapter(dict[str, JsonValue])


def prepare_worker_files(image: Path, workspace: Path) -> Invocation:
    """Bind Label's existing input and prepare the worker's output directory."""
    output = workspace / "output"
    output.mkdir()
    return Invocation(
        arguments=(
            "--input",
            FileArgument("image"),
            "--output",
            FileArgument("output", PurePosixPath("mask.nii.gz")),
            "--metadata",
            FileArgument("output", PurePosixPath("metadata.json")),
        ),
        bindings=(FileBinding("image", image), FileBinding("output", output, writable=True)),
    )


def read_worker_result(workspace: Path) -> InferenceResult:
    """Read the worker's JSON metadata; the application transfers its result file."""
    output = workspace / "output"
    try:
        metadata = _metadata_object.validate_json((output / "metadata.json").read_bytes())
    except (OSError, ValidationError) as error:
        raise ExecutionError("Inference result metadata must be a readable JSON object") from error
    return InferenceResult(output / "mask.nii.gz", metadata)
