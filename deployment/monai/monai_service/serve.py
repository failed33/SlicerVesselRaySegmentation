"""Start a local CUDA inference service from its deployment directory."""

from __future__ import annotations

import argparse
import json
import os
import sys
from copy import deepcopy
from pathlib import Path

from model_p_inference.manifest import MANIFEST


def logging_config() -> dict:
    """Use Uvicorn's native handlers with concise application lifecycle records."""
    from uvicorn.config import LOGGING_CONFIG

    config = deepcopy(LOGGING_CONFIG)
    config["root"] = {"handlers": ["default"], "level": "WARNING"}
    config["loggers"]["monai_service"] = {
        "handlers": ["default"],
        "level": "INFO",
        "propagate": False,
    }
    return config


def service_environment(root: Path, *, model_p: Path | None = None) -> dict[str, str]:
    """Run each installed task in a process with its own bundle and timeout."""
    models = root / "models"
    default_p = models / "model_p"
    if model_p is None and (default_p / MANIFEST).is_file():
        model_p = default_p
    workers = {"arg": models / "arg"}
    if (models / "ta36/checkpoints.json").is_file():
        workers["ta36"] = models / "ta36"
    if model_p is None or (models / "model_o").is_dir():
        workers["model_o"] = models / "model_o"
    if model_p is not None:
        workers["model_p"] = model_p
    environment = {
        "MONAI_SERVICE_WORK_DIR": str(root / "runtime"),
        "MONAI_SERVICE_ARG_DEVICE": "gpu",
        "MONAI_SERVICE_ENABLE_MODEL_O": "false",
        "ORT_DISABLE_TELEMETRY": "1",
        "MONAI_LABEL_AUTH_ENABLE": "false",
        "MONAI_LABEL_DATASTORE_AUTO_RELOAD": "false",
        "MONAI_LABEL_SESSION_EXPIRY": "3600",
    }
    for task, bundle in workers.items():
        key = task.upper()
        prefix = f"MONAI_SERVICE_{key}"
        environment[f"MONAI_SERVICE_ENABLE_{key}"] = "true"
        environment[f"{prefix}_MODEL_DIR"] = str(bundle)
        if task in {"model_o", "model_p"}:
            environment[f"{prefix}_BACKEND"] = "cuda"
        environment[f"{prefix}_WORKER__MODE"] = "process"
        environment[f"{prefix}_WORKER__COMMAND"] = json.dumps(
            [sys.executable, "-m", f"monai_service.models.{task}"]
        )
        environment[f"{prefix}_WORKER__TIMEOUT_SECONDS"] = "7200" if task == "ta36" else "1200"
    return environment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Deployment directory")
    parser.add_argument("--host", default="127.0.0.1", help="Address to listen on")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model-p", type=Path, help="Override the bundle at ROOT/models/model_p")
    args = parser.parse_args()
    os.environ.update(service_environment(args.root, model_p=args.model_p))

    import uvicorn

    uvicorn.run("asgi:app", host=args.host, port=args.port, log_config=logging_config())
