"""The installed service entry point owns paths and process-worker configuration."""

import json
import os
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import uvicorn

from monai_service.serve import logging_config, main, service_environment


def _link(root: Path, *modules: str) -> None:
    for module in modules:
        (root / "models" / module).mkdir(parents=True)


def test_service_serves_the_linked_models_with_its_own_python(tmp_path: Path) -> None:
    _link(tmp_path, "arg", "model_p")
    environment = service_environment(tmp_path)
    assert environment["MONAI_SERVICE_ARG_MODEL_DIR"] == str(tmp_path / "models/arg")
    assert environment["MONAI_SERVICE_MODEL_P_MODEL_DIR"] == str(tmp_path / "models/model_p")
    assert environment["MONAI_SERVICE_WORK_DIR"] == str(tmp_path / "runtime")
    assert json.loads(environment["MONAI_SERVICE_MODEL_P_WORKER__COMMAND"]) == [
        sys.executable,
        "-m",
        "monai_service.models.model_p",
    ]
    # An unlinked task stays off, and no task pins a device: each selects its own.
    assert not any("MODEL_O" in key for key in environment)
    assert not any(key.endswith(("_BACKEND", "_DEVICE")) for key in environment)


def test_service_requires_a_linked_model(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="arg, model_o, model_p"):
        service_environment(tmp_path)


def test_entry_point_configures_service_before_starting_uvicorn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _link(tmp_path, "arg")
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setattr(
        sys,
        "argv",
        ["slicerray-serve", "--root", str(tmp_path), "--host", "0.0.0.0", "--port", "9000"],
    )
    run = Mock()
    monkeypatch.setattr(uvicorn, "run", run)
    main()
    run.assert_called_once_with("asgi:app", host="0.0.0.0", port=9000, log_config=logging_config())
    assert os.environ["MONAI_SERVICE_ARG_MODEL_DIR"] == str(tmp_path / "models/arg")
