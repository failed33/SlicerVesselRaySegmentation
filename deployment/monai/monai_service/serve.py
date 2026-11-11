"""Start a local inference service from its deployment directory."""

from __future__ import annotations

import argparse
import json
import os
import sys
from copy import deepcopy
from pathlib import Path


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


# Task environment key and the worker module and model link of the same name.
_TASKS = {"ARG": "arg", "MODEL_O": "model_o", "MODEL_P": "model_p"}


def service_environment(root: Path) -> dict[str, str]:
    """Serve every task whose model is linked beneath ``root/models``.

    Each task selects its device automatically: a GPU when one is available, else the CPU.
    """
    environment = {
        "MONAI_SERVICE_WORK_DIR": str(root / "runtime"),
        "ORT_DISABLE_TELEMETRY": "1",
        "MONAI_LABEL_AUTH_ENABLE": "false",
        "MONAI_LABEL_DATASTORE_AUTO_RELOAD": "false",
        "MONAI_LABEL_SESSION_EXPIRY": "3600",
    }
    for task, module in _TASKS.items():
        model = root / "models" / module
        if not model.exists():
            continue
        environment[f"MONAI_SERVICE_ENABLE_{task}"] = "true"
        environment[f"MONAI_SERVICE_{task}_MODEL_DIR"] = str(model)
        environment[f"MONAI_SERVICE_{task}_WORKER__MODE"] = "process"
        environment[f"MONAI_SERVICE_{task}_WORKER__COMMAND"] = json.dumps(
            [sys.executable, "-m", f"monai_service.models.{module}"]
        )
        environment[f"MONAI_SERVICE_{task}_WORKER__TIMEOUT_SECONDS"] = "1200"
    if not any(key.startswith("MONAI_SERVICE_ENABLE_") for key in environment):
        raise FileNotFoundError(
            f"No model beneath {root / 'models'}: link {', '.join(_TASKS.values())}"
        )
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
