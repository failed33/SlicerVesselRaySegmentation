"""Initialize ONNX Runtime's CUDA provider without a training framework."""

from functools import cache
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path


def cuda_device_available() -> bool:
    """Whether NVIDIA CUDA Python is installed and its driver finds a device."""
    if find_spec("cuda") is None or find_spec("cuda.bindings") is None:
        return False
    driver = import_module("cuda.bindings.driver")
    try:
        (status,) = driver.cuInit(0)
    except RuntimeError:
        return False
    return int(status) == 0


def cuda_runtime_available() -> bool:
    """Whether CUDA sessions can run: a device and ONNX Runtime's CUDA provider.

    CUDA Python may find a device beside the CPU ONNX Runtime wheel, which cannot
    allocate on it.
    """
    if not cuda_device_available():
        return False
    import onnxruntime as ort

    return "CUDAExecutionProvider" in ort.get_available_providers()


@cache
def initialize_cuda() -> None:
    import onnxruntime as ort

    ort.preload_dlls(directory="")
    # Some 1.30 GPU wheels export the plugin ABI without the build-info flag
    # used by ORT's automatic registration hook.
    if ", cuda-plugin-ep=1" in ort.get_build_info() or any(
        ep.ep_name == "CUDAExecutionProvider" for ep in ort.get_ep_devices()
    ):
        return
    library = next((Path(ort.__file__).parent / "capi").glob("*onnxruntime_providers_cuda.*"), None)
    if library is None:
        raise RuntimeError("The bundled ONNX Runtime CUDA provider library is missing")
    ort.register_execution_provider_library("CUDAExecutionProvider", str(library))
