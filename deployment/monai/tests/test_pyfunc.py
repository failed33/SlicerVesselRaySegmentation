"""MLflow PyFunc runs the catalogue's workflows on rows of NIfTI bytes."""

from pathlib import Path

import model_artifacts
import pandas as pd
import pytest

import vessel_deployment
from monai_service.adapters import pyfunc
from monai_service.contracts import InferenceResult, TaskDefinition


class RecordingWorkflow:
    """Returns each case's image reversed and records what it was asked to infer."""

    def __init__(self) -> None:
        self.calls = []

    def infer(self, request, artifact, workspace, progress):
        self.calls.append((request.parameters, artifact))
        assert request.image.parent == workspace and progress is None
        mask = workspace / "mask.nii.gz"
        mask.write_bytes(request.image.read_bytes()[::-1])
        return InferenceResult(mask)


def test_each_row_is_one_case_and_omitted_optional_columns_are_not_parameters(tmp_path):
    workflow = RecordingWorkflow()
    task = TaskDefinition("fixture", "FIXTURE", "fixture.worker", lambda: workflow, dict)
    cases = pd.DataFrame(
        {
            "image": [b"first", b"second"],
            "polylines_zyx": [[[[1.0, 2.0, 3.0]]], [[[4.0, 5.0, 6.0]]]],
            "overlap": [float("nan"), 0.5],
        },
        index=["a", "b"],
    )
    masks = pyfunc.ServingModel(task, tmp_path).predict(cases)
    assert masks.to_dict() == {"mask": {"a": b"tsrif", "b": b"dnoces"}}
    assert [parameters for parameters, _ in workflow.calls] == [
        {"polylines_zyx": [[[1.0, 2.0, 3.0]]]},
        {"polylines_zyx": [[[4.0, 5.0, 6.0]]], "overlap": 0.5},
    ]
    artifact = workflow.calls[0][1]
    assert artifact.path == tmp_path and artifact.identity.name == "fixture"


def test_published_task_names_load_the_hosted_catalogue(tmp_path):
    models = [
        pyfunc._load_pyfunc(str(tmp_path), {"task": name})
        for name in ("arg", "ta36", "model_o", "model_p")
    ]
    assert [model.task for model in models] == list(vessel_deployment.TASKS)
    assert {model.bundle for model in models} == {Path(tmp_path).resolve()}
    with pytest.raises(KeyError):
        pyfunc._load_pyfunc(str(tmp_path), {"task": "unknown"})


def test_downloads_recognize_this_loader():
    assert model_artifacts.SERVING_LOADER_MODULE == pyfunc.__name__
