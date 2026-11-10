"""Label's inference request envelope and the caller's parameters inside it.

Upstream merges the caller's ``params`` into the request it builds around them, so
every field it sets is listed here once.
"""

from collections.abc import Mapping
from typing import Any, get_args

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError
from pydantic_core import ErrorType

_PUBLIC_ERROR_MESSAGES = frozenset(get_args(ErrorType)) - {
    "value_error",
    "assertion_error",
    "union_tag_invalid",
}
# Set by the route or by Label. ``save_label`` writes to the datastore, which needs
# the annotator role that inference does not require.
_RESERVED_FIELDS = frozenset(
    {"model", "image", "session", "session_id", "label", "description", "save_label"}
)
# Native Label options a caller may pass alongside application parameters.
_LABEL_OPTIONS = frozenset({"label_tag", "logging", "timeout"})
_PARAMETERS = TypeAdapter(dict[str, object])


def parameter_errors(error: ValidationError) -> list[dict[str, object]]:
    """Report schema locations without submitted values or validator context."""
    errors = error.errors(include_input=False, include_context=False, include_url=False)
    for detail in errors:
        detail["loc"] = ("body", "params", *detail["loc"])
        # Custom validators and tagged unions may embed the submitted value in
        # their message even when Pydantic's input/context fields are omitted.
        if detail["type"] not in _PUBLIC_ERROR_MESSAGES:
            detail["msg"] = "Invalid parameter value"
    return [dict(detail) for detail in errors]


def envelope_errors(raw_params: str) -> list[dict[str, object]]:
    """Errors of params that are not a JSON object or that set reserved fields."""
    try:
        params = _PARAMETERS.validate_json(raw_params or "{}")
    except ValidationError as error:
        return parameter_errors(error)
    return [
        {"type": "reserved_field", "loc": ("body", "params", key), "msg": "Set by the request"}
        for key in sorted(params.keys() & _RESERVED_FIELDS)
    ]


def request_parameters(request: Mapping[str, Any]) -> dict[str, Any]:
    """Remove Label's envelope fields before validating application parameters."""
    envelope = _RESERVED_FIELDS | _LABEL_OPTIONS
    return {key: value for key, value in request.items() if key not in envelope}


class NoParameters(BaseModel):
    """An inference request with no caller-selectable parameters."""

    model_config = ConfigDict(frozen=True, extra="forbid")
