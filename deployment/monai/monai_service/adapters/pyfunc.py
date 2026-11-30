"""MLflow's in-process adapter for the existing file-based inference workflows."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

from monai_service.contracts import (
    ArtifactIdentity,
    InferenceRequest,
    ResolvedArtifact,
    TaskDefinition,
)

if TYPE_CHECKING:
    import pandas as pd


def _is_missing(value: object) -> bool:
    """MLflow fills an optional column that a case omits with None or NaN."""
    return value is None or (isinstance(value, float) and math.isnan(value))


@dataclass(frozen=True)
class ServingModel:
    """One task's workflow on its serving bundle, called with a row for each case.

    A row holds the CT as NIfTI bytes in ``image`` and the task's parameters in its other
    columns; the result holds each case's mask as NIfTI bytes.
    """

    task: TaskDefinition
    bundle: Path

    def predict(self, data: pd.DataFrame) -> pd.DataFrame:
        import pandas as pd

        workflow = self.task.workflow_factory()
        artifact = ResolvedArtifact(
            ArtifactIdentity(self.task.identifier, "", self.bundle.as_uri()), self.bundle
        )
        masks = []
        for case in data.to_dict(orient="records"):
            with TemporaryDirectory(prefix="vessel-pyfunc-") as directory:
                workspace = Path(directory)
                image = workspace / "image.nii.gz"
                image.write_bytes(case.pop("image"))
                parameters = {name: value for name, value in case.items() if not _is_missing(value)}
                request = InferenceRequest(image, self.task.parse_parameters(parameters))
                result = workflow.infer(request, artifact, workspace, None)
                masks.append(result.path.read_bytes())
        return pd.DataFrame({"mask": masks}, index=data.index)


def _load_pyfunc(data_path: str, model_config: dict[str, Any]) -> ServingModel:
    """MLflow's loader entry point; ``task`` is the name a release was published under."""
    from monai_service.models import arg, model_o, model_p

    tasks = {"arg": arg.TASK, "model_o": model_o.TASK, "model_p": model_p.TASK}
    return ServingModel(tasks[model_config["task"]], Path(data_path).resolve())
