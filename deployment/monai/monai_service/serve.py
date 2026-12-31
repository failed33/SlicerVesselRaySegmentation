"""Start a local inference service from its deployment directory."""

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


def service_environment(root: Path) -> dict[str, str]:
    """Run each installed task in a process with its own bundle and timeout."""
    models = root / "models"
    has_model_p = (models / "model_p" / MANIFEST).is_file()
    workers = {"arg": models / "arg"}
    if (models / "ta36/checkpoints.json").is_file():
        workers["ta36"] = models / "ta36"
    if not has_model_p or (models / "model_o").is_dir():
        workers["model_o"] = models / "model_o"
    if has_model_p:
        workers["model_p"] = models / "model_p"
    environment = {
        "MONAI_SERVICE_WORK_DIR": str(root / "runtime"),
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
    args = parser.parse_args()
    os.environ.update(service_environment(args.root))

    import uvicorn

    uvicorn.run("asgi:app", host=args.host, port=args.port, log_config=logging_config())
