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
    """Serve ARG and the installed refinement models from ``root/models``."""
    model_o = root / "models/model_o"
    default_bundle = root / "models/model_p"
    if model_p is None and (default_bundle / MANIFEST).is_file():
        model_p = default_bundle
    enable_model_o = model_p is None or model_o.is_dir()
    environment = {
        "MONAI_SERVICE_ENABLE_ARG": "true",
        "MONAI_SERVICE_ENABLE_MODEL_O": "true" if enable_model_o else "false",
        "MONAI_SERVICE_ARG_MODEL_DIR": str(root / "models/arg"),
        "MONAI_SERVICE_MODEL_O_MODEL_DIR": str(model_o),
        "MONAI_SERVICE_ARG_DEVICE": "gpu",
        "MONAI_SERVICE_MODEL_O_BACKEND": "cuda",
        "MONAI_SERVICE_WORK_DIR": str(root / "runtime"),
        "ORT_DISABLE_TELEMETRY": "1",
        "MONAI_LABEL_AUTH_ENABLE": "false",
        "MONAI_LABEL_DATASTORE_AUTO_RELOAD": "false",
        "MONAI_LABEL_SESSION_EXPIRY": "3600",
    }
    workers = [("ARG", "arg")]
    ta36 = root / "models/ta36"
    if (ta36 / "checkpoints.json").is_file():
        environment["MONAI_SERVICE_ENABLE_TA36"] = "true"
        environment["MONAI_SERVICE_TA36_MODEL_DIR"] = str(ta36)
        workers.append(("TA36", "ta36"))
    if enable_model_o:
        workers.append(("MODEL_O", "model_o"))
    if model_p is not None:
        environment["MONAI_SERVICE_ENABLE_MODEL_P"] = "true"
        environment["MONAI_SERVICE_MODEL_P_MODEL_DIR"] = str(model_p)
        environment["MONAI_SERVICE_MODEL_P_BACKEND"] = "cuda"
        workers.append(("MODEL_P", "model_p"))
    for task, module in workers:
        environment[f"MONAI_SERVICE_{task}_WORKER__MODE"] = "process"
        environment[f"MONAI_SERVICE_{task}_WORKER__COMMAND"] = json.dumps(
            [sys.executable, "-m", f"monai_service.models.{module}"]
        )
        environment[f"MONAI_SERVICE_{task}_WORKER__TIMEOUT_SECONDS"] = (
            "7200" if task == "TA36" else "1200"
        )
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
