"""The automatic ray-patch device policy with its device probes replaced."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from ray_patch_inference import device_selection
from ray_patch_inference.patch_execution import CpuExecution, CudaExecution, DawnExecution

ASSETS = Path("assets")


def _observer(_progress: object) -> None: ...


@pytest.mark.parametrize(
    ("cuda", "providers", "assets", "hardware", "expected", "skipped"),
    [
        (True, ["CUDAExecutionProvider"], ASSETS, True, CudaExecution, []),
        (True, ["CPUExecutionProvider"], ASSETS, True, DawnExecution, ["lacks"]),
        (False, ["CUDAExecutionProvider"], ASSETS, True, DawnExecution, ["no device"]),
        (False, [], ASSETS, False, CpuExecution, ["no device", "no hardware adapter"]),
        (False, [], None, True, CpuExecution, ["no device", "no native assets"]),
    ],
    ids=["cuda", "cuda-without-provider", "dawn", "software-dawn", "no-assets"],
)
def test_selection_takes_the_first_available_device_and_logs_why(
    monkeypatch, caplog, cuda, providers, assets, hardware, expected, skipped
):
    probed = []
    monkeypatch.setattr(device_selection, "cuda_device_available", lambda: cuda)
    monkeypatch.setattr(device_selection.ort, "get_available_providers", lambda: providers)

    def probe(path: Path) -> bool:
        probed.append(path)
        return hardware

    monkeypatch.setattr(device_selection, "hardware_adapter_available", probe)
    with caplog.at_level(logging.INFO, logger=device_selection.__name__):
        execution = device_selection.select_execution(assets, queue_depth=4, observer=_observer)

    assert type(execution) is expected
    assert (execution.queue_depth, execution.observer) == (4, _observer)
    if expected is DawnExecution:
        assert execution == DawnExecution(assets=ASSETS, queue_depth=4, observer=_observer)
    # Dawn is probed only after CUDA is ruled out, and only with native assets.
    assert probed == ([] if expected is CudaExecution or assets is None else [ASSETS])
    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == len(skipped) + 1
    for message, reason in zip(messages, skipped, strict=False):
        assert "skips" in message and reason in message
    assert messages[-1].startswith("Ray-patch inference selected")
