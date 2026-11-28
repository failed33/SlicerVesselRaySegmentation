"""ONNX Runtime CPU sessions and host-computed patch logits of the ray-patch CPU runtimes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, cast

import numpy as np
import onnxruntime as ort

BACKEND: Final[str] = "CPU"
PROVIDER: Final[str] = "CPUExecutionProvider"


def open_cpu_session(model: bytes, label: str) -> ort.InferenceSession:
    """Open a prepared graph on the CPU provider; a graph it cannot run fails here."""
    try:
        return ort.InferenceSession(model, providers=[PROVIDER])
    except Exception as error:
        raise RuntimeError(f"ONNX Runtime's CPU provider cannot run {label}: {error}") from error


def run_dense(
    session: ort.InferenceSession,
    outputs: Sequence[str] | None,
    inputs: Mapping[str, np.ndarray],
) -> list[np.ndarray]:
    """Run a session whose outputs are dense tensors, as every ray-patch graph's are."""
    names = None if outputs is None else list(outputs)
    return cast(list[np.ndarray], session.run(names, dict(inputs)))


@dataclass(frozen=True)
class HostLogits:
    """A patch's ``PATCH_SIZE``-cubed logits, computed when the patch was submitted."""

    values: np.ndarray

    def close(self) -> None:
        """Host arrays need no release."""
