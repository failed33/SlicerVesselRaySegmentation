"""ModelP's device pipeline on device and session doubles, through the shared driver.

The doubles validate every kernel's buffers against its reflection, record the
order of dispatches and session runs, and count what is released. Numerical
equality with the CPU reference runs on real devices in tests/integration/runtime.
"""

from __future__ import annotations

from asyncio import CancelledError
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
import pytest
import SimpleITK as sitk
from model_p_inference import runtime
from model_p_inference.bundle import ModelPBundle
from model_p_inference.manifest import ModelPManifest
from model_p_inference.request import ModelPRequest
from model_p_inference.sessions import Tensor
from numpy.typing import DTypeLike
from ray_patch_inference.constants import PATCH_SIZE
from ray_patch_inference.driver import predict_image
from ray_patch_inference.patch_execution import (
    CpuExecution,
    CudaExecution,
    DawnExecution,
    PatchBackend,
)
from ray_patch_inference.progress import PatchProgress
from ray_patch_inference.schemas import RayPatchParameters
from vessel_rays.shaders import Shader, ShaderTarget

CHUNK, CORE, HALO = 384, 8, 4
STRIDES = ((2, 2, 2), (2, 2, 2))
POLYLINES = RayPatchParameters(
    polylines_zyx=[[[3.0, 4.0, 4.0], [3.0, 4.0, 6.0]], [[12.0, 11.0, 10.0], [11.0, 11.0, 10.0]]]
)


@dataclass(eq=False)
class FakeBuffer:
    nbytes: int
    released: bool = False


class FakeKernel:
    def __init__(self, device: FakeDevice, shader: Shader, buffers: Mapping[str, FakeBuffer]):
        shader.bindings(buffers)
        self.device, self.name, self.closed = device, shader.name, False

    def dispatch(self, _elements: int) -> None:
        assert not self.closed
        self.device.events.append(self.name)

    def close(self) -> None:
        self.closed = True


@dataclass
class FakeDevice:
    buffers: list[FakeBuffer] = field(default_factory=list)
    kernels: list[FakeKernel] = field(default_factory=list)
    events: list[str] = field(default_factory=list)

    @property
    def shader_target(self) -> ShaderTarget:
        return "wgsl"

    def empty(self, shape: tuple[int, ...], dtype: DTypeLike) -> FakeBuffer:
        self.buffers.append(FakeBuffer(int(np.prod(shape)) * np.dtype(dtype).itemsize))
        return self.buffers[-1]

    def upload(self, target: FakeBuffer, values: np.ndarray) -> None:
        assert not target.released and values.nbytes == target.nbytes

    def kernel(self, shader: Shader, buffers: Mapping[str, FakeBuffer]) -> FakeKernel:
        self.kernels.append(FakeKernel(self, shader, buffers))
        return self.kernels[-1]

    def read(self, source: FakeBuffer, dtype: DTypeLike) -> np.ndarray:
        raise AssertionError("ModelP reads only staged logits")

    def release(self, buffer: FakeBuffer) -> None:
        assert not buffer.released
        buffer.released = True

    def synchronize(self) -> None:
        self.events.append("synchronize")

    def close(self) -> None: ...


@dataclass
class Staged:
    patch: int
    closed: bool = False

    def close(self) -> None:
        self.closed = True


class FakeSession:
    def __init__(self, sessions: FakeSessions, name: str) -> None:
        self.sessions, self.name, self.closed = sessions, name, False

    def submit(self) -> None:
        assert not self.closed
        self.sessions.runs[self.name] = runs = self.sessions.runs.get(self.name, 0) + 1
        self.sessions.device.events.append(self.name)
        if self.sessions.fail == (self.name, runs):
            raise RuntimeError(f"{self.name} run {runs} failed")

    def close(self) -> None:
        self.closed = True


@dataclass
class FakeSessions:
    device: FakeDevice
    fail: tuple[str, int] | None = None
    opened: list[FakeSession] = field(default_factory=list)
    staged: list[Staged] = field(default_factory=list)
    runs: dict[str, int] = field(default_factory=dict)

    def bind(
        self,
        model: bytes,
        inputs: Mapping[str, Tensor[FakeBuffer]],
        outputs: Mapping[str, Tensor[FakeBuffer]],
    ) -> FakeSession:
        assert all(not tensor.buffer.released for tensor in (*inputs.values(), *outputs.values()))
        self.opened.append(FakeSession(self, model.decode()))
        return self.opened[-1]

    def stage(self, tensor: Tensor[FakeBuffer]) -> Staged:
        if self.fail == ("stage", len(self.staged) + 1):
            raise RuntimeError("stage failed")
        self.staged.append(Staged(len(self.staged)))
        self.device.events.append("stage")
        return self.staged[-1]

    def read(self, staged: Staged) -> np.ndarray:
        if self.fail == ("read", staged.patch + 1):
            raise RuntimeError("read failed")
        # Alternate full and empty patch masks.
        return np.full(PATCH_SIZE**3, 1.0 if staged.patch % 2 == 0 else -1.0, np.float32)


def _bundle() -> ModelPBundle:
    manifest = ModelPManifest.model_construct(
        spatial_projection_channels=2,
        deepsets_hidden=4,
        halo_voxels=HALO,
        spatial_strides=STRIDES,
        graphs={"rays.onnx": "0" * 64},
    )
    return ModelPBundle(manifest, b"context", b"rays", b"decoder", CHUNK, CORE)


@contextmanager
def _backend(
    device: FakeDevice, sessions: FakeSessions, volume: np.ndarray
) -> Iterator[PatchBackend]:
    ct = device.empty(volume.shape, volume.dtype)
    request = ModelPRequest(device, sessions, _bundle(), ct, volume.shape)
    try:
        yield PatchBackend("Fake", "FakeProvider", request.open_pipeline, request.prepare)
    finally:
        request.close()
        device.release(ct)


def _predict(device: FakeDevice, sessions: FakeSessions, queue_depth: int = 1, observer=None):
    image = sitk.GetImageFromArray(np.full((16,) * 3, 200, np.float32))
    return predict_image(
        image,
        POLYLINES,
        lambda volume: _backend(device, sessions, volume),
        queue_depth,
        observer,
        ray_chunk=CHUNK,
    )


def _count(metadata: Mapping[str, object], key: str) -> int:
    value = metadata[key]
    assert isinstance(value, int)
    return value


def _assert_released(device: FakeDevice, sessions: FakeSessions) -> None:
    assert device.buffers and all(buffer.released for buffer in device.buffers)
    assert device.kernels and all(kernel.closed for kernel in device.kernels)
    assert all(session.closed for session in sessions.opened)
    assert all(staged.closed for staged in sessions.staged)


@pytest.mark.parametrize("queue_depth", [1, 2, 4])
def test_patches_run_chunk_by_chunk_after_one_tile_encoding(queue_depth):
    device, progress = FakeDevice(), []
    sessions = FakeSessions(device)
    mask, metadata = _predict(device, sessions, queue_depth, progress.append)

    patches, chunks, tiles = (
        _count(metadata, key) for key in ("patches", "ray_chunks", "context_tiles")
    )
    assert patches == 2 and metadata["ray_chunk_size"] == CHUNK and metadata["tile_core"] == CORE
    assert metadata["capacity_groups"] == [{"capacity": CHUNK, "patches": patches}]
    assert metadata["padded_ray_slots"] == chunks * CHUNK > _count(metadata, "gathered_ray_slots")
    assert metadata["encoded_rays"] == CHUNK
    assert [(update.completed, update.total) for update in progress] == [(1, 2), (2, 2)]
    # Every tile is cropped, encoded and stored before the first patch.
    encoding = device.events[: device.events.index("synchronize") + 1]
    assert encoding == [*["context_crop", "context", *["store_core"] * 3] * tiles, "synchronize"]
    per_patch = device.events[len(encoding) :]
    assert per_patch.count("rays") == chunks and per_patch.count("decoder") == patches
    first = per_patch[: per_patch.index("stage") + 1]
    assert first[:4] == ["patch_inputs", "sample_context", "rays", "merge_partials"]
    assert first[-2:] == ["decoder", "stage"]
    assert len(first) == 4 * first.count("rays") + 2
    # One context session per request; one rays and one decoder session for every patch.
    assert [session.name for session in sessions.opened] == ["context", "rays", "decoder"]
    assert len(sessions.staged) == patches
    # The first patch's logits are positive everywhere, the second's negative.
    assert sitk.GetArrayFromImage(mask).all()
    _assert_released(device, sessions)


@pytest.mark.parametrize("queue_depth", [1, 2, 4])
@pytest.mark.parametrize(
    "fail",
    [("context", 2), ("rays", 3), ("decoder", 2), ("stage", 2), ("read", 1), ("read", 2)],
    ids=["tile", "mid-chunk", "mid-patch", "stage", "first-read", "second-read"],
)
def test_failures_release_every_device_resource(queue_depth, fail):
    device = FakeDevice()
    sessions = FakeSessions(device, fail)
    with pytest.raises(RuntimeError, match="failed"):
        _predict(device, sessions, queue_depth)
    _assert_released(device, sessions)


@pytest.mark.parametrize("queue_depth", [2, 4])
@pytest.mark.parametrize("error", [RuntimeError, CancelledError])
def test_abandoned_consumer_closes_pending_readbacks(queue_depth, error):
    device = FakeDevice()
    sessions = FakeSessions(device)

    def cancel(_progress: PatchProgress) -> None:
        raise error("cancelled")

    with pytest.raises(error, match="cancelled"):
        _predict(device, sessions, queue_depth, cancel)
    # Both patches were in flight; the first completed and the observer stopped the request.
    assert len(sessions.staged) == 2 and sessions.runs["decoder"] == 2
    _assert_released(device, sessions)


@pytest.mark.parametrize("queue_depth", [0, 3, 8])
def test_execution_rejects_an_unsupported_queue_depth(queue_depth):
    with pytest.raises(ValueError, match="Queue depth"):
        CudaExecution(queue_depth=queue_depth)


@pytest.mark.parametrize(
    ("sizes", "message"),
    [((0, CORE), "ray_chunk_size"), ((CHUNK, 8.0), "tile_core")],
)
def test_execution_rejects_invalid_session_sizes(sizes, message):
    with pytest.raises(ValueError, match=message):
        runtime.ModelPExecution(CudaExecution(), *sizes)


@pytest.mark.parametrize("backend", ["dawn", "cuda", "cpu"])
def test_image_inference_opens_the_selected_backend_with_the_prepared_bundle(
    monkeypatch, tmp_path, backend
):
    bundle = _bundle()
    image = sitk.GetImageFromArray(np.arange(16**3, dtype=np.int16).reshape((16,) * 3))
    image.SetSpacing((0.8, 1.1, 1.4))
    image.SetOrigin((20, -30, 40))
    image.SetDirection((0, -1, 0, 1, 0, 0, 0, 0, 1))

    def load_bundle(directory, *, ray_chunk, tile_core):
        assert (directory, ray_chunk, tile_core) == (tmp_path, CHUNK, CORE)
        return bundle

    @contextmanager
    def open_backend(*args):
        *_assets, prepared, volume = args
        assert prepared is bundle and volume.dtype == np.float32 and volume.shape == (16,) * 3
        device = FakeDevice()
        with _backend(device, FakeSessions(device), volume) as patch_backend:
            yield patch_backend

    monkeypatch.setattr(runtime, "load_bundle", load_bundle)
    monkeypatch.setattr(f"model_p_inference.{backend}_runtime.open_{backend}", open_backend)
    policy = {
        "dawn": DawnExecution(assets=tmp_path),
        "cuda": CudaExecution(),
        "cpu": CpuExecution(),
    }[backend]
    execution = runtime.ModelPExecution(policy, CHUNK, CORE)
    mask, metadata = runtime.predict_model_p_image(image, tmp_path, POLYLINES, execution)
    assert metadata["worker"] == "model_p" and metadata["backend"] == "Fake"
    assert metadata["ray_chunk_size"] == CHUNK and metadata["graphs"] == {"rays.onnx": "0" * 64}
    for getter in ("GetSize", "GetSpacing", "GetOrigin", "GetDirection"):
        assert getattr(mask, getter)() == getattr(image, getter)()
    assert sitk.GetArrayFromImage(mask).all()
