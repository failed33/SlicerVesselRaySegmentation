"""Both sides of the image-worker CLI: file options, policy options and JSON results.

The service stages ``--input``, ``--output`` and ``--metadata`` and passes every
field of a task's policy model as a required option; the worker parses the same
options back into that model, so policy defaults exist only in the model.
"""

import argparse
import json
from collections.abc import Collection, Mapping
from pathlib import Path, PurePosixPath

from pydantic import BaseModel, JsonValue, TypeAdapter, ValidationError

from monai_service.contracts import (
    ExecutionError,
    FileArgument,
    FileBinding,
    InferenceResult,
    Invocation,
)

_metadata_object = TypeAdapter(dict[str, JsonValue])


def _option(field: str) -> str:
    return "--" + field.replace("_", "-")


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


def prepare_model_worker(
    image: Path, model: Path, workspace: Path, policy: BaseModel, *, files: Collection[str] = ()
) -> Invocation:
    """Bind the image, output directory and model bundle for an image worker."""
    invocation = prepare_worker_files(image, workspace)
    paths = {name: path for name in files if (path := getattr(policy, name)) is not None}
    return Invocation(
        arguments=(
            *invocation.arguments,
            "--model",
            FileArgument("model"),
            *policy_arguments(policy, files=files),
            *(arg for name in paths for arg in (_option(name), FileArgument(name))),
        ),
        bindings=(
            *invocation.bindings,
            FileBinding("model", model),
            *(FileBinding(name, path) for name, path in paths.items()),
        ),
    )


def policy_arguments(policy: BaseModel, *, files: Collection[str] = ()) -> tuple[str, ...]:
    """Pass each policy field as an option; ``files`` fields travel as file bindings."""
    values = policy.model_dump(mode="json").items()
    return tuple(
        item for name, value in values if name not in files for item in (_option(name), str(value))
    )


def worker_parser(
    policy: type[BaseModel],
    description: str | None,
    *,
    files: Collection[str] = (),
    optional: Collection[str] = (),
) -> argparse.ArgumentParser:
    """Require the file options and every policy field the service passes."""
    parser = argparse.ArgumentParser(description=description)
    for name in ("input", "output", "metadata", "model"):
        parser.add_argument(_option(name), required=True, type=Path)
    for name in _fields(policy):
        if name not in files:
            parser.add_argument(
                _option(name),
                required=name not in optional,
                default=policy.model_fields[name].default,
            )
    return parser


def worker_policy[P: BaseModel](policy: type[P], arguments: argparse.Namespace) -> P:
    """Validate the parsed policy options only; model defaults and environment do not apply."""
    return policy.model_validate({name: getattr(arguments, name) for name in _fields(policy)})


def _fields(policy: type[BaseModel]) -> Collection[str]:
    return policy.model_fields.keys()


def write_worker_metadata(path: Path, metadata: Mapping[str, object], *, echo: bool) -> None:
    """Write the result metadata; ``echo`` also prints it when stdout carries nothing else."""
    serialized = json.dumps(metadata, allow_nan=False)
    path.write_text(serialized)
    if echo:
        print(serialized)


def read_worker_result(workspace: Path) -> InferenceResult:
    """Read the worker's JSON metadata; the application transfers its result file."""
    output = workspace / "output"
    try:
        metadata = _metadata_object.validate_json((output / "metadata.json").read_bytes())
    except (OSError, ValidationError) as error:
        raise ExecutionError("Inference result metadata must be a readable JSON object") from error
    return InferenceResult(output / "mask.nii.gz", metadata)
