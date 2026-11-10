"""Shared MONAI Label data and wire formats, independent of transport and UI."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from email import policy
from email.parser import BytesParser
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import numpy as np

if TYPE_CHECKING:
    from .images import VolumeSnapshot


class MonaiClientError(RuntimeError):
    """An HTTP transport or response-format failure."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class InferenceResponse:
    image: bytes = field(repr=False)
    filename: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class ConnectionSettings:
    endpoint: str = "http://127.0.0.1:8000"
    timeout_seconds: float = 900.0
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


@dataclass(frozen=True)
class ModelDescriptor:
    name: str
    title: str
    description: str
    labels: tuple[str, ...]
    input_profile: str | None
    progress: bool = False
    cancellable: bool = False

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
            labels=tuple(str(label) for label in labels),
            input_profile=profile,
            progress=config.get("progress", False),
            cancellable=config.get("cancellable", False),
        )


@dataclass(frozen=True)
class SessionInput:
    session_id: str

    def __post_init__(self) -> None:
        if not self.session_id:
            raise ValueError("Provide a nonempty session_id")


@dataclass(frozen=True)
class Upload:
    """Label's upload fields, independent of desktop or browser encoding."""

    path: Path | None = None
    parameters: dict[str, Any] | None = None
    file_field: str = "file"

    @property
    def filename(self) -> str:
        return "ct" + "".join(self.path.suffixes) if self.path is not None else ""

    def parameter_json(self) -> str:
        return json.dumps(self.parameters, allow_nan=False)


_PROVENANCE_FIELDS = (
    "model",
    "model_name",
    "model_version",
    "model_artifact",
    "runtime",
    "runtime_reference",
    "test_only",
)


@dataclass(frozen=True)
class InferenceRequest:
    snapshot: VolumeSnapshot
    connection: ConnectionSettings
    model: str
    parameters: dict[str, Any]
    input_profile: str
    output_name: str = "Segmentation"


@dataclass(frozen=True)
class InferenceResult:
    mask: np.ndarray = field(repr=False)
    request: InferenceRequest
    metadata: dict[str, Any]

    def provenance(self) -> str:
        """Serialize submitted identity and allowed model metadata without credentials."""
        snapshot = self.request.snapshot
        values = {
            "task": self.request.model,
            "source_volume_id": snapshot.source_id,
            "source_volume_name": snapshot.source_name,
            "submitted_ijk_to_ras": snapshot.geometry.ijk_to_ras().tolist(),
            "submitted_shape_zyx": snapshot.geometry.shape_zyx,
            "server": {
                key: self.metadata[key] for key in _PROVENANCE_FIELDS if key in self.metadata
            },
        }
        token = self.request.connection.bearer_token
        if token:
            values = _redact_strings(values, token)
        return json.dumps(values, allow_nan=False)


def decode_result(content_type: str, body: bytes) -> InferenceResponse:
    """Decode the ordinary, non-streaming native Label response using MIME."""
    message = BytesParser(policy=policy.default).parsebytes(
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("ascii") + body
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


def decode_info(body: bytes) -> dict[str, Any]:
    try:
        info = json.loads(body)
    except ValueError as error:
        raise MonaiClientError("The server returned an invalid model list.") from error
    if not isinstance(info, dict) or not isinstance(info.get("models"), dict):
        raise MonaiClientError("The server returned no model list.")
    return info


def decode_session(body: bytes) -> str:
    try:
        session_id = json.loads(body)["session_id"]
    except (ValueError, KeyError, TypeError) as error:
        raise MonaiClientError("The server returned invalid session information.") from error
    if not isinstance(session_id, str) or not session_id:
        raise MonaiClientError("The server returned invalid session information.")
    return session_id


def _redact_strings(value: Any, token: str) -> Any:
    if isinstance(value, str):
        return value.replace(token, "[redacted]")
    if isinstance(value, dict):
        return {key: _redact_strings(item, token) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact_strings(item, token) for item in value]
    return value
