"""The installed service entry point owns paths and process-worker configuration."""

import json
import os
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import uvicorn
from model_p_inference.manifest import MANIFEST

from monai_service.serve import logging_config, main, service_environment


def test_service_uses_deployment_root_and_its_own_python(tmp_path: Path) -> None:
    environment = service_environment(tmp_path)
    assert environment["MONAI_SERVICE_ARG_MODEL_DIR"] == str(tmp_path / "models/arg")
    assert environment["MONAI_SERVICE_MODEL_O_MODEL_DIR"] == str(tmp_path / "models/model_o")
    assert environment["MONAI_SERVICE_WORK_DIR"] == str(tmp_path / "runtime")
    assert environment["MONAI_SERVICE_MODEL_O_BACKEND"] == "cuda"
    assert json.loads(environment["MONAI_SERVICE_MODEL_O_WORKER__COMMAND"]) == [
        sys.executable,
        "-m",
        "monai_service.models.model_o",
    ]


@pytest.mark.parametrize("with_model_o", [True, False])
def test_installed_model_p_is_served_without_a_flag(tmp_path: Path, with_model_o: bool) -> None:
    bundle = tmp_path / "models/model_p"
    bundle.mkdir(parents=True)
    assert not any("MODEL_P" in key for key in service_environment(tmp_path))
    (bundle / MANIFEST).touch()
    if with_model_o:
        (tmp_path / "models/model_o").mkdir()
    environment = service_environment(tmp_path)
    assert environment["MONAI_SERVICE_ENABLE_MODEL_P"] == "true"
    assert environment["MONAI_SERVICE_MODEL_P_MODEL_DIR"] == str(bundle)
    assert environment["MONAI_SERVICE_MODEL_P_BACKEND"] == "cuda"
    assert json.loads(environment["MONAI_SERVICE_MODEL_P_WORKER__COMMAND"]) == [
        sys.executable,
        "-m",
        "monai_service.models.model_p",
    ]
    assert environment["MONAI_SERVICE_ENABLE_MODEL_O"] == str(with_model_o).lower()


def test_entry_point_configures_service_before_starting_uvicorn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(os, "environ", os.environ.copy())
    default_bundle = tmp_path / "models/model_p"
    default_bundle.mkdir(parents=True)
    (default_bundle / MANIFEST).touch()
    bundle = tmp_path / "alternate-bundle"
    monkeypatch.setattr(
        sys,
        "argv",
        ["slicerray-serve", "--root", str(tmp_path), "--port", "9000", "--model-p", str(bundle)],
    )
    run = Mock()
    monkeypatch.setattr(uvicorn, "run", run)
    main()
    run.assert_called_once_with(
        "asgi:app", host="127.0.0.1", port=9000, log_config=logging_config()
    )
    assert os.environ["MONAI_SERVICE_ARG_MODEL_DIR"] == str(tmp_path / "models/arg")
    assert os.environ["MONAI_SERVICE_MODEL_P_MODEL_DIR"] == str(bundle)
