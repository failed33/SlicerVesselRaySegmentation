"""Read-only MLflow model selection and complete-directory download reuse."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow.artifacts
from filelock import FileLock
from mlflow import MlflowClient
from mlflow.models import Model

logger = logging.getLogger(__name__)
# The PyFunc loader that serving releases are published with; its data directory is the bundle.
SERVING_LOADER_MODULE = "monai_service.adapters.pyfunc"


@dataclass(frozen=True)
class ModelSource:
    """Server-controlled registry selection for one task, validated where it is configured.

    Without ``registry_uri`` the tracking server is also the model registry.
    """

    name: str
    alias: str
    tracking_uri: str
    registry_uri: str | None = None


@dataclass(frozen=True)
class SelectedModel:
    """An explicit version captured before worker startup."""

    name: str
    version: str
    tracking_uri: str
    registry_uri: str

    @property
    def artifact_uri(self) -> str:
        return f"models:/{self.name}/{self.version}"

    @property
    def cache_key(self) -> str:
        identity = (self.tracking_uri, self.registry_uri, self.name, self.version)
        return hashlib.sha256(json.dumps(identity).encode("utf-8")).hexdigest()


def select_model(source: ModelSource) -> SelectedModel:
    """Resolve the alias once. Never register, promote or modify a model."""
    registry_uri = source.tracking_uri if source.registry_uri is None else source.registry_uri
    client = MlflowClient(tracking_uri=source.tracking_uri, registry_uri=registry_uri)
    version = client.get_model_version_by_alias(source.name, source.alias)
    # SQL registries report integer versions; REST registries report strings.
    return SelectedModel(source.name, str(version.version), source.tracking_uri, registry_uri)


def download_model(model: SelectedModel, cache_root: Path) -> Path:
    """Reuse a completed version; a failed download never becomes a cache entry.

    Returns the directory the workflows read: see ``_bundle_directory``.
    """
    cache_root = cache_root.expanduser().resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    destination = cache_root / model.cache_key
    with FileLock(str(destination.with_suffix(".lock")), timeout=60):
        if not destination.is_dir():
            _download(model, destination)
    return _bundle_directory(destination)


def _download(model: SelectedModel, destination: Path) -> None:
    """Download beside ``destination`` and move a valid artifact into place."""
    with TemporaryDirectory(prefix="download-", dir=destination.parent) as temporary:
        # MLflow 3.16 resolves models:/ downloads through the global registry.
        client = MlflowClient(tracking_uri=model.tracking_uri, registry_uri=model.registry_uri)
        artifact_uri = client.get_model_version_download_uri(model.name, model.version)
        downloaded = Path(
            mlflow.artifacts.download_artifacts(
                artifact_uri=artifact_uri,
                dst_path=temporary,
                tracking_uri=model.tracking_uri,
                registry_uri=model.registry_uri,
            )
        ).resolve()
        if not downloaded.is_relative_to(Path(temporary).resolve()):
            raise ValueError("MLflow did not download the model into the requested directory")
        if not downloaded.is_dir() or not any(downloaded.iterdir()):
            raise ValueError("The model artifact must be a nonempty directory")
        _bundle_directory(downloaded)  # an invalid bundle never becomes a cache entry
        downloaded.rename(destination)


def _bundle_directory(artifact: Path) -> Path:
    """The serving bundle of an artifact: a serving PyFunc model's data, or the artifact itself.

    Artifacts registered before the PyFunc models are the bundle directory.
    """
    metadata = artifact / "MLmodel"
    if not metadata.is_file():
        return artifact
    flavor = Model.load(str(metadata)).flavors.get("python_function", {})
    if flavor.get("loader_module") != SERVING_LOADER_MODULE:
        return artifact
    bundle = (artifact / flavor["data"]).resolve()
    if not bundle.is_relative_to(artifact) or not bundle.is_dir():
        raise ValueError("Invalid serving bundle path in MLmodel")
    return bundle
