"""Production Slang shader fixtures with the package's NumPy patch-input reference."""

from __future__ import annotations

import hashlib
import json
from contextlib import ExitStack, closing
from pathlib import Path
from typing import Any

import numpy as np
from ray_patch_inference.constants import PATCH_SIZE
from ray_patch_inference.inputs import reference_patch_inputs, unpack_ray_geometry
from ray_patch_inference.shader_contract import config_record, output_specs
from vessel_rays.geometry import FIXED_POINT_SCALE


def make_tensor_bridge(output: Path, rays: int) -> None:
    """Make ORT read every production buffer, including packed bool/int64."""
    import onnx
    from onnx import TensorProto, helper

    inputs, nodes, outputs = [], [], []
    types = {"float32": TensorProto.FLOAT, "bool": TensorProto.BOOL, "int64": TensorProto.INT64}
    for spec in output_specs(rays):
        inputs.append(helper.make_tensor_value_info(spec.name, types[str(spec.dtype)], spec.shape))
        cast = spec.name + "_float"
        total = spec.name + "_total"
        nodes.append(helper.make_node("Cast", [spec.name], [cast], to=TensorProto.FLOAT))
        nodes.append(helper.make_node("ReduceSum", [cast], [total], keepdims=0))
        outputs.append(helper.make_tensor_value_info(total, TensorProto.FLOAT, []))
    model = helper.make_model(
        helper.make_graph(nodes, "ModelO_buffer_contract", inputs, outputs),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    onnx.checker.check_model(model)
    (output / "tensor_bridge.onnx").write_bytes(model.SerializeToString())


def synthetic_model() -> Any:
    """A ModelO export with deterministic weights that reads all seven inputs.

    Each valid in-patch sample deposits a value of its features, HU and ray geometry
    into its voxel. Occupied voxels get logits above 0.25 and empty voxels below
    -0.25, so masks compare exactly while the logits carry every numerical step.
    """
    import json

    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from ray_patch_inference.constants import FEATURE_CHANNELS
    from ray_patch_inference.metadata import V6_METADATA

    voxels = PATCH_SIZE**3
    rng = np.random.default_rng(41)
    nodes, initializers = [], []

    def node(op: str, *inputs: str, **attributes: Any) -> str:
        name = f"{op}_{len(nodes)}"
        nodes.append(helper.make_node(op, inputs, [name], **attributes))
        return name

    def constant(value: Any) -> str:
        initializers.append(numpy_helper.from_array(np.asarray(value), f"c{len(initializers)}"))
        return initializers[-1].name

    def scatter(rows: str, updates: str) -> str:
        target = constant(np.zeros(voxels + 1, np.float32))
        deposited = node("ScatterElements", target, rows, updates, axis=0, reduction="add")
        return node("Slice", deposited, constant([0]), constant([voxels]), constant([0]))

    features = node("MatMul", "ray_features", constant(rng.normal(0, 0.8, (2, 1)).astype("f4")))
    hu = node("Unsqueeze", node("Mul", "ray_hu", constant(np.float32(1e-3))), constant([2]))
    geometry = node("Concat", "origin_zyx_norm", "direction_zyx_norm", axis=1)
    weighted = node("MatMul", geometry, constant(rng.normal(0, 0.8, (6, 1)).astype("f4")))
    ray = node("Unsqueeze", weighted, constant([1]))
    value = node("Reshape", node("Add", node("Add", features, hu), ray), constant([-1]))
    index = node("Reshape", "voxel_indices", constant([-1]))
    in_patch = node(
        "And",
        node("GreaterOrEqual", index, constant(np.int64(0))),
        node("Less", index, constant(np.int64(voxels))),
    )
    valid = node("And", node("Reshape", "ray_mask", constant([-1])), in_patch)
    safe = node("Where", valid, index, constant(np.int64(voxels)))
    total = scatter(safe, node("Where", valid, value, constant(np.float32(0))))
    count = scatter(safe, node("Cast", valid, to=TensorProto.FLOAT))
    ct = node("Reshape", "ct_patch", constant([-1]))
    occupied = node("Greater", count, constant(np.float32(0)))
    latent = node("Add", total, node("Mul", ct, constant(np.float32(0.5))))
    positive = node("Add", node("Sigmoid", latent), constant(np.float32(0.25)))
    empty = node("Sigmoid", node("Mul", ct, constant(np.float32(0.7))))
    negative = node("Sub", constant(np.float32(-0.25)), empty)
    logits = node("Where", occupied, positive, negative)
    nodes.append(
        helper.make_node(
            "Reshape",
            [logits, constant([1, 1, PATCH_SIZE, PATCH_SIZE, PATCH_SIZE])],
            ["mask_logits"],
        )
    )
    types = {"float32": TensorProto.FLOAT, "bool": TensorProto.BOOL, "int64": TensorProto.INT64}
    inputs = [
        helper.make_tensor_value_info(
            spec.name,
            types[str(spec.dtype)],
            spec.shape if spec.name == "ct_patch" else ["n_rays", *spec.shape[1:]],
        )
        for spec in output_specs(1)
    ]
    output = helper.make_tensor_value_info(
        "mask_logits", TensorProto.FLOAT, [1, 1, PATCH_SIZE, PATCH_SIZE, PATCH_SIZE]
    )
    graph = helper.make_graph(nodes, "synthetic_model_o", inputs, [output], initializers)
    opsets = [helper.make_opsetid("", 24)]
    model = helper.make_model(
        graph, opset_imports=opsets, ir_version=helper.find_min_ir_version_for(opsets)
    )
    helper.set_model_props(
        model, {"feature_channels": json.dumps(list(FEATURE_CHANNELS)), **V6_METADATA}
    )
    onnx.checker.check_model(model, full_check=True)
    return model


def generate(output: Path) -> dict[str, Any]:
    """Include signed ties, large-coordinate Q16 fractions, patch exits, tails and padding."""
    output.mkdir(parents=True, exist_ok=True)
    z, y, x = np.indices((4096, 13, 14))
    volume = (130 + 5 * z - 3 * y + 0.25 * x + 20 * np.sin(z / 3)).astype(np.float32)
    patterns = np.array(
        [
            [4.5, 5.5, 6.5, 0.25, 0, 0],
            [0, 0, 0, -0.25, 0, 0],
            [-0.5, 2, 2, 0, 0.25, 0],
            [-1.5, 3, 3, 0.25, 0, 0],
            [11.5, 12.5, 13.5, 0, 0, 0],
            [5, 6, 7, 0, 0, 0],
            [10, 11, 12, -0.25, -0.5, -0.75],
            [-0.5 + 1 / FIXED_POINT_SCALE, 2, 2, 0, 0, 0],
            [-0.5 - 1 / FIXED_POINT_SCALE, 2, 2, 0, 0, 0],
            [300.5 + 1 / FIXED_POINT_SCALE, 5, 6, 0, 0, 0],
            [3072.5 + 1 / FIXED_POINT_SCALE, 5, 6, 0, 0, 0],
            [3072.5 - 1 / FIXED_POINT_SCALE, 5, 6, 0, 0, 0],
            [3072.5, 5, 6, 0, 0, 0],
            [3073.5, 5, 6, 0, 0, 0],
            # The runtime's capacity padding: stationary, two voxels before the grid.
            [-2, -2, -2, 0, 0, 0],
        ]
    )
    lattice = np.rint(patterns[np.arange(65) % len(patterns)] * FIXED_POINT_SCALE).astype(np.int32)
    hu = np.tile(np.array([0, -200, 1, 120, -1, 300, 50], np.float32), 10)[:65]
    geometry = np.column_stack((hu.view(np.uint32), lattice.view(np.uint32)))
    geometry.tofile(output / "geometry.bin")
    make_tensor_bridge(output, len(geometry))
    manifest: dict[str, Any] = {
        "rays": len(geometry),
        "volume_shape": list(volume.shape),
        "geometry": "geometry.bin",
        "cases": [],
    }
    # A one-Q16-unit offset around a half voxel produces exactly +/-1 HU.
    # Converting the whole coordinate to float32 erases that offset above 256.
    precision = np.where(z % 2 == 0, 32768.0, -32768.0).astype(np.float32)
    for label, data in (
        ("varying", volume),
        ("constant", np.full_like(volume, -200)),
        ("q16-precision", precision),
    ):
        for iteration, (center, h0) in enumerate(
            (
                (np.array([6, 6, 7]), 180.0),
                (np.array([35, 35, 35]), 0.0),
                (np.array([300, 6, 7]), 180.0),
                (np.array([3072, 6, 7]), 180.0),
            )
        ):
            name = f"{label}-{iteration}"
            manifest["cases"].append(write_case(output, data, geometry, center, h0, name))
    logits = np.array(
        [-80, -1e-7, -np.finfo(np.float32).tiny, -0.0, 0.0, np.finfo(np.float32).tiny, 1e-7, 80],
        np.float32,
    )
    logits.tofile(output / "logits.bin")
    (logits > 0).tofile(output / "mask.bin")
    (output / "model_o.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def write_case(
    output: Path,
    data: np.ndarray,
    geometry: np.ndarray,
    center: np.ndarray,
    h0: float,
    name: str,
) -> dict[str, Any]:
    """Write the common sampler fixture contract for any phantom geometry."""
    data.tofile(output / f"{name}-volume.bin")
    depth, height, width = data.shape
    z, y, x = center - PATCH_SIZE // 2
    config = config_record(
        (depth, height, width), len(geometry), h0, (int(z), int(y), int(x)), ray_start=0
    )
    config.tofile(output / f"{name}-config.bin")
    specs = []
    lattice, origin_hu = unpack_ray_geometry(geometry)
    expected = reference_patch_inputs(data, lattice, origin_hu, center, h0)
    for spec in output_specs(len(geometry)):
        filename = f"{name}-{spec.name}.bin"
        expected[spec.name].tofile(output / filename)
        specs.append(
            {
                "name": spec.name,
                "dtype": str(spec.dtype),
                "shape": list(spec.shape),
                "bytes": spec.nbytes,
                "expected": filename,
                "atol": 0.0003 if spec.name == "ray_features" else 0.0001,
                "rtol": 0.00003,
            }
        )
    return {
        "name": name,
        "volume": f"{name}-volume.bin",
        "config": f"{name}-config.bin",
        "center": center.tolist(),
        "h0": h0,
        "outputs": specs,
    }


def generate_dense(output: Path) -> None:
    """A bright cylindrical vessel and dense rays produce a nonempty trained mask."""
    output.mkdir(parents=True, exist_ok=True)
    _, y, x = np.indices((PATCH_SIZE,) * 3)
    volume = np.where((y - 24) ** 2 + (x - 24) ** 2 <= 9, 400, 40).astype(np.float32)
    angles = np.tile(np.arange(512) * np.pi * (3 - np.sqrt(5)), 8)
    rays = len(angles)
    positions = np.column_stack((np.repeat(np.arange(10, 39, 4), 512), np.full((rays, 2), 24)))
    directions = np.column_stack((np.zeros(rays), np.cos(angles), np.sin(angles))) * 0.25
    lattice = np.rint(np.column_stack((positions, directions)) * FIXED_POINT_SCALE).astype(np.int32)
    hu = np.full(rays, 400, np.float32)
    geometry = np.column_stack((hu.view(np.uint32), lattice.view(np.uint32)))
    geometry.tofile(output / "geometry.bin")
    case = write_case(output, volume, geometry, np.array([24, 24, 24]), 400, "dense-vessel-phantom")
    manifest = {
        "rays": rays,
        "volume_shape": list(volume.shape),
        "geometry": "geometry.bin",
        "cases": [case],
    }
    (output / "model_o.json").write_text(json.dumps(manifest, indent=2) + "\n")


def run_native(host: Any, directory: Path) -> dict[str, Any]:
    import onnxruntime as ort
    from dawn_ort import DeviceTensor, GpuSession
    from ray_patch_inference.dawn_inputs import DawnPatchInputs
    from ray_patch_inference.inputs import PackedRayCase

    manifest = json.loads((directory / "model_o.json").read_text())
    geometry = np.fromfile(directory / manifest["geometry"], np.uint32).reshape(-1, 7)
    results = []
    with ExitStack() as resources:
        ct = host.empty(tuple(manifest["volume_shape"]), np.float32)
        resources.callback(ct.close)
        first = manifest["cases"][0]
        volume = np.fromfile(directory / first["volume"], np.float32).reshape(
            manifest["volume_shape"]
        )
        case = PackedRayCase(volume, (1, 1, 1), geometry, np.array(first["center"]), first["h0"])
        builder = DawnPatchInputs(host, case, ct_buffer=ct, initialize=False)
        resources.callback(builder.close)
        assert builder.storage["volume_zyx"] is ct
        addresses = {name: tensor.owner.address for name, tensor in builder.gpu_inputs.items()}
        options = ort.SessionOptions()
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        totals = {}
        for spec in builder.specs:
            buffer = host.empty((), np.float32)
            resources.callback(buffer.close)
            totals[spec.name + "_total"] = DeviceTensor(buffer, (), np.float32)
        session = GpuSession(
            host,
            (directory / "tensor_bridge.onnx").read_bytes(),
            builder.gpu_inputs,
            totals,
            options=options,
        )
        resources.callback(session.close)
        session.native_session.disable_fallback()
        for spec in manifest["cases"]:
            host.upload(ct, np.fromfile(directory / spec["volume"], np.float32))
            builder.write_geometry(geometry)
            builder.generate(np.array(spec["center"]), spec["h0"])
            assert addresses == {
                name: tensor.owner.address for name, tensor in builder.gpu_inputs.items()
            }
            session.submit()
            errors = {}
            for output in spec["outputs"]:
                dtype = np.dtype(output["dtype"])
                actual = host.read(builder.input_buffers[output["name"]], dtype)
                expected = np.fromfile(directory / output["expected"], dtype)
                total = float(host.read(totals[output["name"] + "_total"].owner)[0])
                np.testing.assert_allclose(
                    total,
                    actual.astype(np.float64).sum(),
                    rtol=2e-4,
                    atol=0.002,
                    err_msg="ORT did not read the production buffer " + output["name"],
                )
                assert np.isfinite(actual).all(), output["name"]
                if dtype.kind in "biu":
                    np.testing.assert_array_equal(
                        actual, expected, err_msg=spec["name"] + output["name"]
                    )
                else:
                    np.testing.assert_allclose(
                        actual,
                        expected,
                        atol=output["atol"],
                        rtol=output["rtol"],
                        err_msg=spec["name"] + output["name"],
                    )
                errors[output["name"]] = float(
                    np.max(np.abs(actual.astype(np.float64) - expected.astype(np.float64)))
                )
            results.append(
                {
                    "name": spec["name"],
                    "status": "passed",
                    "max_absolute_error": errors,
                }
            )
        session.close()
        builder.close()
        assert not ct.closed, "Borrowed CT was released by the input builder"
        trained = run_trained_native(host, directory, manifest, ct) if "model" in manifest else None
        from ray_patch_inference.stitching import mask_from_logits

        values = np.fromfile(directory / "logits.bin", np.float32)
        logits = host.empty(values.shape, values.dtype)
        resources.callback(logits.close)
        for nonfinite in (None, np.nan, np.inf, -np.inf, None):
            data = values.copy()
            if nonfinite is not None:
                data[-1] = nonfinite
            host.upload(logits, data)
            actual = host.read(logits)
            if nonfinite is None:
                np.testing.assert_array_equal(
                    mask_from_logits(actual), np.fromfile(directory / "mask.bin", bool)
                )
            else:
                try:
                    mask_from_logits(actual)
                except RuntimeError as error:
                    assert "non-finite" in str(error)
                else:
                    raise AssertionError("Nonfinite logits were accepted")
        host.raise_errors()
    return {
        "status": "passed",
        "cases": results,
        "logit_threshold_and_nonfinite_rejection": "passed",
        "caller_buffers_reused": True,
        "borrowed_ct_retained": True,
        "ort_reads_all_seven_inputs": True,
        "trained_model": trained,
    }


def attach_model(directory: Path, path: Path) -> None:
    """Stage a private trained export and CPU references beneath ignored build/."""
    import os

    os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
    import onnxruntime as ort
    from model_o_inference.graph import prepare_model_o

    manifest_path = directory / "model_o.json"
    manifest = json.loads(manifest_path.read_text())
    model = prepare_model_o(str(path), manifest["rays"])
    (directory / "selected.onnx").write_bytes(model)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])
    # End-to-end provider arithmetic differs more than the sampled inputs.
    # Keep this tolerance separate from the strict shader checks and require
    # exact binary masks, including at the decision boundary.
    manifest["model"] = {
        "file": "selected.onnx",
        "sha256": hashlib.sha256(model).hexdigest(),
        "atol": 0.0005,
        "rtol": 0.003,
    }
    for case in manifest["cases"]:
        feeds = {
            output["name"]: np.fromfile(
                directory / output["expected"], np.dtype(output["dtype"])
            ).reshape(output["shape"])
            for output in case["outputs"]
        }
        output = session.run(["mask_logits"], feeds)[0]
        assert isinstance(output, np.ndarray), "ModelO must return a dense logit tensor"
        logits = output.reshape(-1)
        assert np.isfinite(logits).all(), "CPU trained model returned nonfinite logits"
        name = case["name"] + "-model-logits.bin"
        logits.tofile(directory / name)
        case["model_logits"] = name
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


def run_trained_native(
    host: Any, directory: Path, manifest: dict[str, Any], ct: Any
) -> dict[str, Any]:
    from model_o_inference.dawn_runtime import DawnPatchInference
    from ray_patch_inference.inputs import PackedRayCase

    model_path = directory / manifest["model"]["file"]
    assert hashlib.sha256(model_path.read_bytes()).hexdigest() == manifest["model"]["sha256"]
    geometry = np.fromfile(directory / manifest["geometry"], np.uint32).reshape(-1, 7)
    cases = []
    first = manifest["cases"][0]
    volume = np.fromfile(directory / first["volume"], np.float32).reshape(manifest["volume_shape"])
    first_case = PackedRayCase(volume, (1, 1, 1), geometry, np.array(first["center"]), first["h0"])
    with closing(DawnPatchInference(host, model_path, first_case, ct)) as pipeline:
        pipeline.session.native_session.disable_fallback()
        for spec in manifest["cases"]:
            volume = np.fromfile(directory / spec["volume"], np.float32).reshape(
                manifest["volume_shape"]
            )
            host.upload(ct, volume)
            case = PackedRayCase(volume, (1, 1, 1), geometry, np.array(spec["center"]), spec["h0"])
            with closing(pipeline.submit(case)) as readback:
                mask = pipeline.collect(readback)
            expected = np.fromfile(directory / spec["model_logits"], np.float32)
            actual = host.read(pipeline.logits)
            np.testing.assert_allclose(
                actual, expected, atol=manifest["model"]["atol"], rtol=manifest["model"]["rtol"]
            )
            np.testing.assert_array_equal(mask.reshape(-1), expected > 0)
            cases.append(
                {
                    "name": spec["name"],
                    "max_absolute_error": float(np.abs(actual - expected).max()),
                    "mask_differences": 0,
                    "foreground_voxels": int((expected > 0).sum()),
                }
            )
    return {
        "status": "passed",
        "model_sha256": manifest["model"]["sha256"],
        "cases": cases,
        "cpu_fallback_disabled": True,
        "production_binary_pipeline": True,
        "logit_tolerance": {key: manifest["model"][key] for key in ("atol", "rtol")},
    }
