"""One native Label adapter for model-independent inference services."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Generic

from fastapi import HTTPException
from fastapi.exceptions import RequestValidationError
from label_inference.control import current_progress
from label_inference.requests import parameter_errors, request_parameters
from monailabel.interfaces.tasks.infer_v2 import InferTask
from pydantic import ValidationError

from monai_service.application import InferenceService
from monai_service.contracts import (
    ArtifactUnavailable,
    ExecutionError,
    ExecutionTimeout,
    InferenceRequest,
    InvalidRequest,
    Parameters,
)


class LabelInferTask(InferTask, Generic[Parameters]):
    def __init__(self, service: InferenceService[Parameters]) -> None:
        descriptor = service.descriptor
        super().__init__(
            type=descriptor.task_type,
            labels=dict(descriptor.labels),
            dimension=descriptor.dimension,
            description=descriptor.description,
            config={
                "input_profile": descriptor.input_profile,
                "progress": descriptor.progress,
                "cancellable": descriptor.cancellable,
            },
        )
        self.service = service

    def is_valid(self) -> bool:
        return True

    def info(self) -> dict[str, Any]:
        return {**super().info(), "title": self.service.descriptor.title}

    def __call__(self, request: Mapping[str, Any]) -> tuple[str, dict[str, object]]:
        parameters = request_parameters(request, advertised=self.config())
        # Label passes only the request dictionary; the route sets the request's
        # progress in this worker thread's context.
        progress = current_progress.get()
        try:
            parsed_parameters = self.service.deployment.parse_parameters(parameters)
            inference = InferenceRequest(Path(request["image"]), parsed_parameters)
            result = self.service.infer(inference, progress)
        except ValidationError as error:
            raise RequestValidationError(parameter_errors(error)) from error
        except InvalidRequest as error:
            rejected = {"type": "invalid_parameters", "loc": ("body", "params"), "msg": str(error)}
            raise RequestValidationError([rejected]) from error
        except ExecutionTimeout as error:
            raise HTTPException(status_code=504, detail=str(error)) from error
        except (ArtifactUnavailable, ExecutionError) as error:
            raise HTTPException(status_code=502, detail=str(error)) from error
        return str(result.path), dict(result.metadata)
