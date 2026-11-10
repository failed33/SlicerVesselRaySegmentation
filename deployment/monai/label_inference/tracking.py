"""HTTP side of tracked inference requests: progress events, cancellation and claims.

A client names its request with ``X-Inference-Request-ID``, observes progress on
``/infer/requests/{id}/events`` and cancels it with ``DELETE /infer/requests/{id}``.
Cancellation is best effort and returns 202; the inference response reports the
outcome, as for long-running operations (AIP-151).
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Generator
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.routing import iter_route_contexts
from fastapi.sse import EventSourceResponse
from monailabel.config import settings
from monailabel.endpoints.user.auth import RBAC, User

from .registry import (
    PatchCounts,
    RequestAlreadyUsed,
    RequestNotFound,
    RequestRegistration,
    RequestRegistry,
)

REQUEST_ID_HEADER = "X-Inference-Request-ID"

InferenceUser = Annotated[User, Depends(RBAC(settings.MONAI_LABEL_AUTH_ROLE_USER))]
router = APIRouter(prefix="/infer/requests", tags=["Infer"])


def request_registry(request: Request) -> RequestRegistry:
    return request.app.state.inference_requests


Registry = Annotated[RequestRegistry, Depends(request_registry)]


@contextmanager
def _http_errors() -> Generator[None]:
    try:
        yield
    except RequestNotFound as error:
        raise HTTPException(status_code=404, detail="Inference request not found") from error
    except RequestAlreadyUsed as error:
        raise HTTPException(status_code=409, detail="Inference request already used") from error


def holding_upload(request: Request) -> AbstractContextManager[None]:
    """Keep the named registration alive while the request body is read.

    This runs before authentication, so it only holds an existing registration;
    the claim rejects a malformed ID once the caller is authenticated.
    """
    try:
        request_id = UUID(request.headers[REQUEST_ID_HEADER])
    except (KeyError, ValueError):
        return nullcontext()
    return request_registry(request).holding(request_id)


async def claimed_registration(
    registry: Registry,
    user: InferenceUser,
    request_id: Annotated[
        UUID | None, Header(alias=REQUEST_ID_HEADER, include_in_schema=False)
    ] = None,
) -> AsyncIterator[RequestRegistration]:
    """The caller's claimed registration for this request."""
    if request_id is None:
        # Untracked: without an ID nobody can observe or cancel the request.
        yield RequestRegistration(user.username)
        return
    with ExitStack() as claim:
        with _http_errors():
            registration = claim.enter_context(registry.claiming(request_id, user.username))
        yield registration


ClaimedRegistration = Annotated[RequestRegistration, Depends(claimed_registration)]


async def _observed_registration(
    registry: Registry, request_id: UUID, user: InferenceUser
) -> AsyncIterator[RequestRegistration]:
    with ExitStack() as observation:
        with _http_errors():
            registration = observation.enter_context(registry.observing(request_id, user.username))
        yield registration


@router.get("/{request_id}/events", response_class=EventSourceResponse)
async def events(
    registration: Annotated[RequestRegistration, Depends(_observed_registration)],
) -> AsyncIterator[PatchCounts]:
    async for counts in registration.progress.updates():
        yield counts


@router.delete("/{request_id}", status_code=202)
async def cancel(registry: Registry, request_id: UUID, user: InferenceUser) -> Response:
    with _http_errors():
        registry.find(request_id, user.username).cancel()
    return Response(status_code=202)


def configure_tracking(app: FastAPI) -> None:
    """Idempotent: Label re-runs app setup on reload, so in-flight requests stay tracked."""
    if not hasattr(app.state, "inference_requests"):
        app.state.inference_requests = RequestRegistry()
    if not any(route.endpoint is events for route in iter_route_contexts(app.routes)):
        app.include_router(router)
