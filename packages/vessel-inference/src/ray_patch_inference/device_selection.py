"""The automatic device policy, resolved in the process that will own the device."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import onnxruntime as ort
from cuda_ort import cuda_device_available
from cuda_ort.session import PROVIDER as CUDA_PROVIDER
from dawn_ort import hardware_adapter_available

from .patch_execution import CpuExecution, CudaExecution, DawnExecution, Execution
from .progress import ProgressObserver

logger = logging.getLogger(__name__)


def select_execution(
    assets: Path | None,
    *,
    queue_depth: Literal[1, 2, 4] = 1,
    observer: ProgressObserver | None = None,
) -> Execution:
    """Return the first available of CUDA, a hardware Dawn adapter and the CPU.

    CUDA needs a device and ONNX Runtime's CUDA provider; Dawn needs native ``assets``
    whose adapter is not a software rasterizer, on which the CPU provider is faster.
    The selection and every skipped device's reason are logged at INFO. The result
    is final: a request that fails on it never reruns elsewhere.
    """
    if not cuda_device_available():
        logger.info("Ray-patch inference skips CUDA: CUDA Python found no device")
    elif CUDA_PROVIDER not in ort.get_available_providers():
        logger.info("Ray-patch inference skips CUDA: ONNX Runtime lacks %s", CUDA_PROVIDER)
    else:
        logger.info("Ray-patch inference selected CUDA")
        return CudaExecution(queue_depth=queue_depth, observer=observer)
    if assets is None:
        logger.info("Ray-patch inference skips Dawn: no native assets")
    elif hardware_adapter_available(assets):
        logger.info("Ray-patch inference selected Dawn")
        return DawnExecution(assets=assets, queue_depth=queue_depth, observer=observer)
    else:
        logger.info("Ray-patch inference skips Dawn: no hardware adapter")
    logger.info("Ray-patch inference selected the CPU")
    return CpuExecution(queue_depth=queue_depth, observer=observer)
