"""File arguments and JSON results shared by the image-worker CLIs."""

import logging
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import BinaryIO

from model_o_inference.preview import PatchProgress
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
_progress = TypeAdapter(PatchProgress)
logger = logging.getLogger(__name__)


def read_worker_progress(stream: BinaryIO, report: Callable[[int, int], None]) -> None:
    """Read typed count records and drain output even if observation is unavailable."""
    reporting = True
    for line in stream:
        try:
            progress = _progress.validate_json(line, strict=True)
        except ValidationError:
            continue  # Skip lines that are not count records.
        if reporting:
            try:
                report(progress.completed, progress.total)
            except Exception:
                logger.warning("Inference progress updates unavailable", exc_info=True)
                reporting = False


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
