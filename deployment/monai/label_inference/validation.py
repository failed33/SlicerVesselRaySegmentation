"""Inference request checks that upstream Label omits or performs too late."""

from pathlib import Path

from fastapi import HTTPException
from fastapi.exceptions import RequestValidationError
from monailabel.endpoints.infer import ResultType
from monailabel.endpoints.session import session_for_user
from monailabel.endpoints.user.auth import User
from monailabel.interfaces.app import MONAILabelApp

from .deferred import reject_deferred_inputs
from .requests import envelope_errors


def validate_request(
    instance: MONAILabelApp,
    *,
    model: str,
    image: str,
    session_id: str,
    params: str,
    uploaded: bool,
    label_uploaded: bool,
    output: ResultType | None,
    user: User,
) -> None:
    """Reject a request before upstream copies its upload or runs a model.

    The order is part of the API: malformed parameters, unknown model, missing
    source, then deferred features.
    """
    if errors := envelope_errors(params):
        raise RequestValidationError(errors)
    if model not in instance.info()["models"]:
        raise HTTPException(status_code=404, detail=f"Unknown inference model: {model}")
    _validate_source(instance, image, session_id, user, uploaded=uploaded)
    reject_deferred_inputs(output=output, label_uploaded=label_uploaded)


def _validate_source(
    instance: MONAILabelApp, image: str, session_id: str, user: User, *, uploaded: bool
) -> None:
    """Follow upstream's source precedence: session, upload, then datastore image."""
    if session_id:
        _validate_session(instance, session_id, user)
    elif not uploaded:
        _validate_datastore_image(instance, image)


def _validate_session(instance: MONAILabelApp, session_id: str, user: User) -> None:
    # Upstream falls back to the image when a session is missing or belongs to someone else.
    if session_for_user(instance.sessions(), session_id, user) is None:
        raise HTTPException(status_code=404, detail="Session not found")


def _validate_datastore_image(instance: MONAILabelApp, image_id: str) -> None:
    if not image_id:
        raise _invalid_image("missing", "Provide an image, file or session_id")
    # Label's app treats any existing server path as an image. The indexed lookup
    # keeps opaque and hierarchical datastore IDs.
    if not instance.datastore().get_image_uri(image_id):
        raise HTTPException(status_code=404, detail="Datastore image not found")
    if Path(image_id).exists():
        raise _invalid_image("path_collision", "Collides with a server filesystem path")


def _invalid_image(error_type: str, message: str) -> RequestValidationError:
    return RequestValidationError([{"type": error_type, "loc": ("query", "image"), "msg": message}])
