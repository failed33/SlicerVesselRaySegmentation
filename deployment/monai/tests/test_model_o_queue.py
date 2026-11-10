"""Bounded GPU submissions retain outputs and release pending readbacks on failure."""

from __future__ import annotations

from contextlib import closing
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from model_o_inference import dawn_runtime, runtime
from ray_patch_inference import driver
from ray_patch_inference.planning import PatchPlan


class _Buffer:
    def __init__(self, values: np.ndarray) -> None:
        self.values = values.copy()
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _Host:
    backend = "Vulkan"

    def __init__(self) -> None:
        self.events: list[str] = []
        self.buffers: list[_Buffer] = []
        self.stages: list[_Buffer] = []
        self.fail_stage: int | None = None
        self.fail_read: int | None = None
        self.reads = 0

    def empty(self, shape: tuple[int, ...], dtype: np.dtype) -> _Buffer:
        buffer = _Buffer(np.zeros(shape, dtype=dtype).view(np.uint32).reshape(-1))
        self.buffers.append(buffer)
        return buffer

    def upload(self, buffer: _Buffer, values: np.ndarray) -> None:
        self.events.append("write")
        buffer.values = values.copy().reshape(-1)

    def stage_readback(self, buffer: _Buffer) -> _Buffer:
        if len(self.stages) + 1 == self.fail_stage:
            raise RuntimeError("stage failed")
        self.events.append("stage")
        staging = _Buffer(buffer.values)
        self.stages.append(staging)
        return staging

    def read_staging(self, staging: _Buffer, dtype=np.float32) -> np.ndarray:
        self.events.append("read")
        self.reads += 1
        if self.reads == self.fail_read:
            # Native mapping can fail before read_staging enters its cleanup block.
            raise RuntimeError("map failed")
        values = staging.values.astype(dtype).copy()
        staging.close()
        return values

    def close(self) -> None:
        self.events.append("host closed")


def _patch_dawn_group(monkeypatch, host: _Host, *, nonfinite: float | None = None, on_close=None):
    """Replace the shader inputs and ORT session of each real Dawn pipeline."""
    current = [0.0]
    borrowed_ct = []

    def generate(_center, h0):
        host.events.append("generate")
        current[0] = h0

    class Session:
        native_session = SimpleNamespace(get_providers=lambda: ["WebGpuExecutionProvider"])

        def bind(self, _inputs, *, outputs):
            self.logits = outputs["mask_logits"].owner

        def submit(self):
            host.events.append("ort")
            self.logits.values = np.full(48**3, current[0] - 0.5, dtype=np.float32)
            if nonfinite is not None:
                self.logits.values[0] = nonfinite

        def close(self):
            if on_close is not None:
                on_close()

    def inputs(_host, _case, *, ct_buffer, initialize):
        assert not initialize
        borrowed_ct.append(ct_buffer)
        return SimpleNamespace(
            write_geometry=lambda _geometry: host.events.append("geometry"),
            generate=generate,
            gpu_inputs={},
            close=lambda: None,
        )

    monkeypatch.setattr(dawn_runtime, "DawnPatchInputs", inputs)
    monkeypatch.setattr(dawn_runtime, "create_model_o_session", lambda *_args: Session())
    return borrowed_ct


def _pipeline(monkeypatch, host: _Host, *, nonfinite: float | None = None):
    _patch_dawn_group(monkeypatch, host, nonfinite=nonfinite)
    case = next(_cases(1))[1]
    return dawn_runtime.DawnPatchInference(
        host, Path("unused.onnx"), case, host.empty((1,), np.float32)
    )


def _case(plan: PatchPlan) -> SimpleNamespace:
    return SimpleNamespace(
        packed_geometry=np.zeros((1, 7), dtype=np.uint32),
        center=plan.center_zyx,
        h0=plan.h0,
        n_rays=1,
    )


def _cases(count: int):
    for index in range(count):
        plan = PatchPlan(np.array([24, 24, 24]), np.array([index]), (index + 1) / 10)
        yield plan, _case(plan)


@pytest.mark.parametrize("queue_depth", [1, 2, 4])
def test_window_copies_each_output_before_reuse_and_collects_partial_tail(
    monkeypatch, queue_depth
) -> None:
    host = _Host()
    pipeline = _pipeline(monkeypatch, host)
    saved = []
    with closing(driver._predict_windows(pipeline, _cases(7), queue_depth)) as predictions:
        for plan, mask in predictions:
            saved.append(mask)
            np.testing.assert_array_equal(mask, np.full((48,) * 3, plan.h0 > 0.5, bool))
    expected = []
    submit_events = ["geometry", "generate", "ort", "stage"]
    for start in range(0, 7, queue_depth):
        count = min(queue_depth, 7 - start)
        expected.extend(submit_events * count + ["read"] * count)
    assert host.events == expected
    assert len(host.stages) == 7 and all(stage.closed for stage in host.stages)
    for index, mask in enumerate(saved):
        np.testing.assert_array_equal(mask, np.full((48,) * 3, (index + 1) / 10 > 0.5, bool))
        assert not np.shares_memory(mask, pipeline.logits.values)
    assert not np.shares_memory(saved[0], saved[-1])


@pytest.mark.parametrize("queue_depth", [1, 2, 4])
@pytest.mark.parametrize(
    "failure", ["second_stage", "first_map", "second_map", "nan", "positive_inf", "negative_inf"]
)
def test_submission_and_collection_failures_close_all_pending_stages(
    monkeypatch, queue_depth, failure
) -> None:
    host = _Host()
    pipeline = _pipeline(
        monkeypatch,
        host,
        nonfinite={"nan": np.nan, "positive_inf": np.inf, "negative_inf": -np.inf}.get(failure),
    )
    if failure == "second_stage":
        host.fail_stage = 2
    elif failure in ("first_map", "second_map"):
        host.fail_read = 1 if failure == "first_map" else 2
    with pytest.raises(RuntimeError, match="stage failed|map failed|non-finite"):
        with closing(driver._predict_windows(pipeline, _cases(7), queue_depth)) as predictions:
            list(predictions)
    assert host.stages and all(stage.closed for stage in host.stages)
    expected_stages = (
        1
        if failure == "second_stage"
        else (max(2, queue_depth) if failure == "second_map" else queue_depth)
    )
    assert len(host.stages) == expected_stages


@pytest.mark.parametrize("queue_depth", [2, 4])
@pytest.mark.parametrize("failure", ["observer", "merge"])
def test_consumer_failure_closes_uncollected_stages_before_group_and_ct(
    monkeypatch, tmp_path, queue_depth, failure
) -> None:
    host = _Host()
    plans = [plan for plan, _case in _cases(7)]
    volume = np.zeros((48,) * 3, dtype=np.float32)
    closed = []

    def close_group():
        assert all(stage.closed for stage in host.stages)
        assert not any(ct.closed for ct in borrowed_ct)
        closed.append("group")

    def fail(*_args):
        raise RuntimeError("consumer failed")

    borrowed_ct = _patch_dawn_group(monkeypatch, host, on_close=close_group)
    monkeypatch.setattr(dawn_runtime, "DawnHost", lambda _path: host)
    monkeypatch.setattr(dawn_runtime.ort, "register_execution_provider_library", lambda *_: None)
    monkeypatch.setattr(dawn_runtime.ort, "unregister_execution_provider_library", lambda *_: None)
    monkeypatch.setattr(driver, "_ray_case", lambda _volume, _context, plan, _capacity: _case(plan))
    if failure == "merge":
        from ray_patch_inference.stitching import MaskMerger

        monkeypatch.setattr(MaskMerger, "aggregate", fail)
    run = driver._PatchRun(
        SimpleNamespace(array=volume), None, driver._capacity_groups(plans), queue_depth
    )
    execution = runtime.ModelOExecution(
        backend="dawn",
        assets=tmp_path,
        queue_depth=queue_depth,
        observer=fail if failure == "observer" else None,
    )
    open_backend = partial(runtime._open_backend, execution, Path("unused.onnx"))
    with pytest.raises(RuntimeError, match="consumer failed"):
        driver._infer(run, open_backend, execution.observer)
    assert closed == ["group"]
    assert len(borrowed_ct) == 1 and borrowed_ct[0].closed
    assert host.events[-1] == "host closed"
    assert len(host.stages) == queue_depth
    assert all(stage.closed for stage in host.stages)
    assert all(buffer.closed for buffer in host.buffers)
    assert host.reads == 1


def test_each_prediction_reads_current_logits_without_stale_invalid_state(monkeypatch) -> None:
    host = _Host()
    pipeline = _pipeline(monkeypatch, host)
    pipeline.logits.values = np.full(48**3, np.nan, np.float32)
    _plan, case = next(_cases(1))
    with closing(pipeline.submit(case)) as pending:
        np.testing.assert_array_equal(pipeline.collect(pending), np.zeros((48,) * 3, bool))


_ACQUIRED = ["logits", "inputs", "session"]
_RELEASED = ["close session", "close inputs", "close logits"]


@pytest.mark.parametrize(
    ("stage", "expected"),
    [
        ("inputs", _ACQUIRED[:1] + _RELEASED[2:]),
        ("session", _ACQUIRED[:2] + _RELEASED[1:]),
        ("bind", _ACQUIRED + _RELEASED),
        ("provider", _ACQUIRED + _RELEASED),
    ],
)
def test_dawn_pipeline_construction_failure_releases_acquired_resources_in_reverse(
    monkeypatch, stage, expected
) -> None:
    events = []

    def acquire(name, **members):
        if name == stage:
            raise RuntimeError(f"{name} failed")
        events.append(name)
        return SimpleNamespace(close=lambda: events.append(f"close {name}"), **members)

    def bind(_inputs, *, outputs):
        if stage == "bind":
            raise RuntimeError("bind failed")

    providers = [] if stage == "provider" else ["WebGpuExecutionProvider"]
    native_session = SimpleNamespace(get_providers=lambda: providers)
    monkeypatch.setattr(
        dawn_runtime, "DawnPatchInputs", lambda *_args, **_kwargs: acquire("inputs", gpu_inputs={})
    )
    monkeypatch.setattr(
        dawn_runtime,
        "create_model_o_session",
        lambda *_args: acquire("session", bind=bind, native_session=native_session),
    )
    host = SimpleNamespace(empty=lambda _shape, _dtype: acquire("logits"))
    case = next(_cases(1))[1]
    message = "did not select" if stage == "provider" else f"{stage} failed"
    with pytest.raises(RuntimeError, match=message):
        dawn_runtime.DawnPatchInference(host, Path("unused.onnx"), case, _Buffer(np.zeros(1)))
    assert events == expected


def test_cuda_pipeline_close_drops_session_state_when_input_release_fails() -> None:
    from model_o_inference.cuda_runtime import CudaPatchInference

    def fail():
        raise RuntimeError("synchronize failed")

    closed = []
    state = {"session": SimpleNamespace(close=lambda: closed.append(True)), "logits": object()}
    pipeline = object.__new__(CudaPatchInference)
    vars(pipeline).update(state, _inputs=SimpleNamespace(close=fail))
    with pytest.raises(RuntimeError, match="synchronize failed"):
        pipeline.close()
    assert closed == [True]
    assert not vars(pipeline).keys() & {*state, "_inputs"}
