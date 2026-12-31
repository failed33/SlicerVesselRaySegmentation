"""Build and cache TA36 TensorRT plans on the CUDA device that will run them."""

import fcntl
import hashlib
import json
import os
import platform
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
import onnxruntime
from onnxruntime.transformers.float16 import convert_float_to_float16

from ta36_inference import MEMBERS, cuda

trt = import_module("tensorrt")
OPTIMIZATION_LEVEL = 1
WORKSPACE_BYTES = 2 << 30


def _compile(graph, logger):
    # TensorRT runs each tensor in the type the model states.
    model = convert_float_to_float16(onnx.load(graph), keep_io_types=True)
    builder = trt.Builder(logger)
    builder.max_threads = 4
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(model.SerializeToString()):
        raise RuntimeError(
            f"TensorRT could not import {graph.name}: "
            + ", ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        )
    config = builder.create_builder_config()
    config.builder_optimization_level = OPTIMIZATION_LEVEL
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, WORKSPACE_BYTES)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"TensorRT could not compile {graph.name}")
    return bytes(plan)


class Engines:
    """Hold the runtime while individual execution contexts come and go."""

    def __init__(self, bundle):
        gpu = cuda.cp.cuda.runtime
        device = gpu.getDeviceProperties(gpu.getDevice())
        self.target = {
            "gpu": device["name"].decode(),
            "compute": [device["major"], device["minor"]],
            "multiprocessors": device["multiProcessorCount"],
            "memory": device["totalGlobalMem"],
            "driver": gpu.driverGetVersion(),
            "cuda": gpu.runtimeGetVersion(),
            "architecture": platform.machine(),
            "tensorrt": trt.__version__,
            "onnxruntime": onnxruntime.__version__,
            "precision": "fp16",
            "builder_level": OPTIMIZATION_LEVEL,
            "workspace": WORKSPACE_BYTES,
        }
        root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        self.directory = root / "slicerray" / "ta36"
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.bundle = bundle
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.receipts = {}

    def open(self, name):
        graph = self.bundle / f"{name}.onnx"
        with graph.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        key = hashlib.sha256(json.dumps([digest, self.target], sort_keys=True).encode()).hexdigest()
        path = self.directory / f"{name}-{key}.plan"
        with path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            data = path.read_bytes() if path.exists() else b""
            engine = self.runtime.deserialize_cuda_engine(data) if data else None
            if engine is None:
                data = _compile(graph, self.logger)
                engine = self.runtime.deserialize_cuda_engine(data)
                if engine is None:
                    raise RuntimeError(f"TensorRT could not load freshly compiled {name}")
                with TemporaryDirectory(dir=self.directory) as tmp:
                    staged = Path(tmp) / path.name
                    staged.write_bytes(data)
                    staged.replace(path)
        self.receipts[name] = {
            "onnx_sha256": digest,
            "engine_sha256": hashlib.sha256(data).hexdigest(),
        }
        return engine


def bind_engine(engine, image, logits):
    context = engine.create_execution_context()
    if context is None:
        raise MemoryError("TensorRT could not allocate its execution context")
    for name, array in (("image", image), ("logits", logits)):
        if (
            engine.get_tensor_dtype(name) != trt.float32
            or tuple(engine.get_tensor_shape(name)) != array.shape
            or not context.set_tensor_address(name, array.data.ptr)
        ):
            raise RuntimeError(f"TensorRT binding differs from the exported {name} tensor")
    stream = cuda.cp.cuda.get_current_stream()

    def run():
        # Input, inference and blending share one ordered CUDA stream.
        if not context.execute_async_v3(stream.ptr):
            raise RuntimeError("TensorRT tile execution failed")

    return run


def main() -> None:
    """Prebuild plans on the target GPU before serving the first CT."""
    import argparse

    from cuda_ort import initialize_cuda

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    initialize_cuda()
    engines = Engines(args.bundle)
    for name in MEMBERS:
        engines.open(name)
    print(json.dumps({"target": engines.target, "engines": engines.receipts}, indent=2))


if __name__ == "__main__":
    main()
