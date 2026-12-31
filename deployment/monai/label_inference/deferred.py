"""Upstream Label features this server does not offer yet."""

from typing import NoReturn

from fastapi import FastAPI, HTTPException
from fastapi.routing import APIRoute, iter_route_contexts
from monailabel.endpoints import activelearning, batch_infer, scoring, train, wsi_infer
from monailabel.endpoints import model as model_endpoints
from monailabel.endpoints.infer import ResultType

_DEFERRED_MODULES = frozenset(
    module.__name__
    for module in (activelearning, batch_infer, model_endpoints, scoring, train, wsi_infer)
)


def _not_implemented() -> NoReturn:
    raise HTTPException(status_code=501, detail="Not yet implemented")


def _deferred_endpoint(**_: object) -> NoReturn:
    # Raising before the call returns serves upstream's sync and async endpoints alike.
    _not_implemented()


def reject_deferred_inputs(*, output: ResultType | None, label_uploaded: bool) -> None:
    """Reject inference inputs no served model consumes yet: DICOM SEG output and labels."""
    if output is ResultType.dicom_seg or label_uploaded:
        _not_implemented()


def defer_unsupported_routes(app: FastAPI) -> None:
    """Answer deferred routes with 501 once their own RBAC dependencies passed.

    FastAPI cannot swap an endpoint while keeping its dependencies, so this replaces
    the call of each included route's resolved dependant.
    """
    for route in iter_route_contexts(app.routes):
        if (
            isinstance(route.original_route, APIRoute)
            and route.endpoint is not None
            and route.endpoint.__module__ in _DEFERRED_MODULES
        ):
            route.dependant.call = _deferred_endpoint
