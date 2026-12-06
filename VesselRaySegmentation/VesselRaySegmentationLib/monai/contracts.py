"""Native MONAI Label exchanges as transport-independent requests and response decoders.

Desktop and browser transports only send a ``WireRequest`` and return its ``WireResponse``;
routes, status semantics and error messages are defined here once.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from email import policy
from email.parser import BytesParser
from enum import StrEnum
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode, urlsplit

DEFAULT_TIMEOUT_SECONDS = 7200
CLEANUP_TIMEOUT_SECONDS = 5.0
PROGRESS_CONNECT_TIMEOUT_SECONDS = 30.0


class MonaiClientError(RuntimeError):
    """An HTTP transport or response-format failure."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class ServerUnreachableError(MonaiClientError):
    """The transport could not connect to the server."""


@dataclass(frozen=True)
class ConnectionSettings:
    endpoint: str = "http://127.0.0.1:8000"
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    bearer_token: str = field(default="", repr=False)

    def __post_init__(self) -> None:
        parsed = urlsplit(self.endpoint)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("The server URL must start with http:// or https://.")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError(
                "Enter the server URL without credentials; use the access token field."
            )
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("The timeout must be positive.")
        if "\r" in self.bearer_token or "\n" in self.bearer_token:
            raise ValueError("The access token must be a single line.")

    def for_cleanup(self) -> ConnectionSettings:
        """Bound best-effort deletes; native session expiry covers a missed one."""
        return replace(self, timeout_seconds=min(CLEANUP_TIMEOUT_SECONDS, self.timeout_seconds))

    def url(self, path: str) -> str:
        return self.endpoint.rstrip("/") + path

    def authorization(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.bearer_token}"} if self.bearer_token else {}

    def redact(self, text: str) -> str:
        return text.replace(self.bearer_token, "[redacted]") if self.bearer_token else text


class InputProfile(StrEnum):
    """What a model reads besides the CT, as its ``input_profile`` configuration names it."""

    IMAGE = "image"
    POLYLINES = "polylines"


@dataclass(frozen=True)
class ModelDescriptor:
    name: str
    title: str
    description: str
    # (value, name) of each label the server names with its value.
    labels: tuple[tuple[int, str], ...]
    input_profile: str | None
    progress: bool = False
    cancellable: bool = False

    @property
    def tracked(self) -> bool:
        """Whether requests carry an ID for progress events and cancellation."""
        return self.progress or self.cancellable

    @classmethod
    def from_info(cls, name: str, values: Any) -> ModelDescriptor:
        if not isinstance(values, dict) or not isinstance(name, str):
            raise MonaiClientError("The server returned invalid model information.")
        config = values.get("config") or {}
        if not isinstance(config, dict):
            raise MonaiClientError("The server returned an invalid model configuration.")
        if any(type(config.get(key, False)) is not bool for key in ("progress", "cancellable")):
            raise MonaiClientError("The server returned invalid model capabilities.")
        profile = config.get("input_profile")
        if profile is not None and not isinstance(profile, str):
            raise MonaiClientError("The server returned an invalid model input type.")
        labels = values.get("labels") or {}
        if not isinstance(labels, (dict, list, tuple)):
            raise MonaiClientError("The server returned invalid model labels.")
        return cls(
            name=name,
            title=str(values.get("title") or name),
            description=str(values.get("description") or ""),
            # Only a mapping states which label value a name stands for.
            labels=tuple(
                (value, str(name))
                for name, value in (labels.items() if isinstance(labels, dict) else ())
                if type(value) is int
            ),
            input_profile=profile,
            progress=config.get("progress", False),
            cancellable=config.get("cancellable", False),
        )


@dataclass(frozen=True)
class WireRequest:
    """One native Label request; a transport encodes the form fields it names.

    ``params`` becomes the JSON ``params`` field and ``upload`` the CT file in the ``files``
    field. ``tolerated`` lists error statuses that the request's decoder interprets itself.
    """

    method: str
    path: str
    params: dict[str, Any] | None = None
    upload: Path | None = None
    request_id: str | None = None
    tolerated: frozenset[int] = frozenset()

    @property
    def has_body(self) -> bool:
        return self.params is not None or self.upload is not None

    @property
    def headers(self) -> dict[str, str]:
        return {"X-Inference-Request-ID": self.request_id} if self.request_id else {}

    @property
    def params_json(self) -> str:
        return json.dumps(self.params, allow_nan=False)

    @property
    def upload_filename(self) -> str:
        """Keep the image format suffixes and drop the local, possibly identifying, name."""
        assert self.upload is not None
        return "ct" + "".join(self.upload.suffixes)


@dataclass(frozen=True)
class WireResponse:
    status: int
    content_type: str
    body: bytes = field(repr=False)


@dataclass(frozen=True)
class InferenceResponse:
    image: bytes = field(repr=False)
    filename: str
    metadata: dict[str, Any]


INFO = WireRequest("GET", "/info/")


def create_session(path: Path) -> WireRequest:
    return WireRequest("PUT", "/session/", upload=path)


def touch_session(session_id: str) -> WireRequest:
    """Look up an uploaded image and extend its native expiry."""
    return WireRequest(
        "GET", f"/session/{quote(session_id, safe='')}?update_ts=true", tolerated=frozenset({404})
    )


def delete_session(session_id: str) -> WireRequest:
    return WireRequest(
        "DELETE", f"/session/{quote(session_id, safe='')}", tolerated=frozenset({404})
    )


def infer(
    model: ModelDescriptor, session_id: str, parameters: dict[str, Any], request_id: str
) -> WireRequest:
    query = urlencode({"output": "all", "session_id": session_id})
    return WireRequest(
        "POST",
        f"/infer/{quote(model.name, safe='')}?{query}",
        params=parameters,
        request_id=request_id if model.tracked else None,
    )


def cancel_inference(request_id: str) -> WireRequest:
    return WireRequest("DELETE", f"/infer/requests/{request_id}", tolerated=frozenset({404}))


def progress_events(request_id: str) -> str:
    """Path of the server-sent events that report one tracked request's patch counts."""
    return f"/infer/requests/{request_id}/events"


def http_error(response: WireResponse, connection: ConnectionSettings) -> MonaiClientError:
    """Describe an error status with the server's detail, never echoing the access token."""
    detail = ""
    try:
        payload = json.loads(response.body[:8192])
        detail = str(payload.get("detail", "")) if isinstance(payload, dict) else ""
    except ValueError:
        pass
    status = response.status
    if status == 404:
        prefix = "The model is unavailable on the server (HTTP 404)"
    elif status in {401, 403}:
        prefix = f"The server rejected access (HTTP {status})"
    else:
        prefix = f"The server could not run the model (HTTP {status})"
    message = f"{prefix}: {detail}" if detail else prefix
    return MonaiClientError(connection.redact(message), status_code=status)


def decode_models(response: WireResponse) -> dict[str, ModelDescriptor]:
    """Read native model names and our explicit input-profile convention."""
    try:
        info = json.loads(response.body)
    except ValueError as error:
        raise MonaiClientError("The server returned an invalid model list.") from error
    if not isinstance(info, dict) or not isinstance(info.get("models"), dict):
        raise MonaiClientError("The server returned no model list.")
    return {
        name: ModelDescriptor.from_info(name, values) for name, values in info["models"].items()
    }


def decode_session(response: WireResponse) -> str:
    try:
        session_id = json.loads(response.body)["session_id"]
    except (ValueError, KeyError, TypeError) as error:
        raise MonaiClientError("The server returned invalid session information.") from error
    if not isinstance(session_id, str) or not session_id:
        raise MonaiClientError("The server returned invalid session information.")
    return session_id


def session_found(response: WireResponse) -> bool:
    return response.status != 404


def confirm_cancelled(response: WireResponse, completed: bool) -> None:
    """Accept 202, or 404 once the native response has arrived and the request is gone."""
    if response.status == 404 and completed:
        return
    if response.status != 202:
        raise MonaiClientError(
            f"The server returned HTTP {response.status} instead of 202.",
            status_code=response.status,
        )


def decode_result(response: WireResponse) -> InferenceResponse:
    """Decode the ordinary, non-streaming native Label response using MIME."""
    message = BytesParser(policy=policy.default).parsebytes(
        f"Content-Type: {response.content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("ascii")
        + response.body
    )
    if not message.is_multipart() or message.defects:
        raise MonaiClientError("The server returned no segmentation.")
    fields = {}
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if name in fields:
            raise MonaiClientError("The server returned a malformed segmentation response.")
        fields[name] = part
    if "image" not in fields or "params" not in fields:
        raise MonaiClientError("The server response lacks the segmentation image or its metadata.")
    try:
        metadata = json.loads(fields["params"].get_payload(decode=True))
    except (TypeError, ValueError) as exc:
        raise MonaiClientError("The server returned invalid segmentation metadata.") from exc
    image = fields["image"].get_payload(decode=True)
    filename = fields["image"].get_filename() or ""
    if not isinstance(metadata, dict) or not image or not filename:
        raise MonaiClientError("The server returned an incomplete segmentation.")
    return InferenceResponse(image, Path(filename).name, metadata)
