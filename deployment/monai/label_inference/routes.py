"""Compose this server's routes onto upstream Label's app.

Upstream routes, schemas and RBAC are retained. ``POST /infer/{model}`` is served
here under upstream's OpenAPI contract, with request tracking and file cleanup.
"""

from collections.abc import AsyncIterator, Callable, Coroutine
from typing import Annotated, Any, cast

import anyio
from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
)
from fastapi.routing import APIRoute
from monailabel.config import RBAC_USER
from monailabel.endpoints import infer
from monailabel.endpoints.infer import ResultType, run_inference
from monailabel.interfaces.app import MONAILabelApp
from monailabel.interfaces.utils.app import app_instance
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from .deferred import defer_unsupported_routes
from .registry import RequestCancelled
from .tracking import ClaimedRegistration, InferenceUser, configure_tracking, holding_upload
from .validation import validate_request


class InferenceFormSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MONAI_LABEL_", frozen=True, extra="forbid")

    infer_max_part_size: int = Field(default=16 * 1024 * 1024, gt=0)


class InferenceRoute(APIRoute):
    """Run what must precede FastAPI's form parsing, which happens before dependencies.

    The configured part limit applies to the upload, and the named registration is
    held meanwhile so a cancellation sent during the upload still reaches it.
    """

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def handle(request: Request) -> Response:
            settings: InferenceFormSettings = request.app.state.inference_form
            with holding_upload(request):
                # FastAPI reuses this parsed form, which closes its uploads on exit.
                async with request.form(max_part_size=settings.infer_max_part_size):
                    return await handler(request)

        return handle


async def _temporary_files() -> AsyncIterator[BackgroundTasks]:
    """Remove upstream's temporary files after every response outcome.

    Starlette runs response background tasks only after a successful send, so the
    request owns them instead.
    """
    cleanup = BackgroundTasks()
    try:
        yield cleanup
    finally:
        with anyio.CancelScope(shield=True):  # Also when the client went away.
            await cleanup()


def _label_app() -> MONAILabelApp:
    return cast(MONAILabelApp, app_instance())  # Upstream leaves its app lookup untyped.


async def serve_inference(
    model: str,
    registration: ClaimedRegistration,
    user: InferenceUser,
    temporary_files: Annotated[BackgroundTasks, Depends(_temporary_files)],
    instance: Annotated[MONAILabelApp, Depends(_label_app)],
    image: str = "",
    session_id: str = "",
    # Declared as upstream's api_run_inference, keeping its OpenAPI contract.
    params: str = Form("{}"),
    file: UploadFile = File(None),
    label: UploadFile = File(None),
    output: ResultType | None = None,
) -> Any:
    # No docstring: FastAPI would publish it, changing upstream's OpenAPI description.
    def run() -> Any:
        validate_request(
            instance,
            model=model,
            image=image,
            session_id=session_id,
            params=params,
            uploaded=file is not None,
            label_uploaded=label is not None,
            output=output,
            user=user,
        )
        return run_inference(
            temporary_files, model, image, session_id, params, file, label, output, user=user
        )

    try:
        return await registration.run_in_worker(run)
    except RequestCancelled as error:
        raise HTTPException(status_code=409, detail="Inference cancelled") from error


def _serve_inference_route() -> None:
    """Replace upstream's only inference route on its router, keeping prefix, tags and responses."""
    infer.router.routes.clear()
    # add_api_route also refreshes FastAPI's lazily included copies of the router.
    infer.router.add_api_route(
        "/{model}",
        serve_inference,
        methods=["POST"],
        response_model=None,
        name="api_run_inference",
        summary=f"{RBAC_USER}Run Inference for supported model",
        route_class_override=InferenceRoute,
    )


def configure_routes(app: FastAPI) -> None:
    """Compose this server's routes; repeating it reapplies the current settings."""
    app.state.inference_form = InferenceFormSettings()
    configure_tracking(app)
    _serve_inference_route()
    defer_unsupported_routes(app)
