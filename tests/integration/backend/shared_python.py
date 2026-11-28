"""Accept the installed numerical profile without native or serving packages."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import importlib.util
import json
import runpy
import sys
import sysconfig
from pathlib import Path

_FORBIDDEN = (
    "onnxruntime",
    "dawn_ort",
    "SimpleITK",
    "pydantic",
    "mlflow",
    "torch",
    "monai",
    "monailabel",
    "onnx",
    "skimage",
)


def check_numerical_profile(application: Path) -> dict[str, object]:
    # dawn_ort ships in vessel-gpu, a dependency, but must not load in the numerical profile.
    unexpected = [
        name
        for name in _FORBIDDEN
        if name != "dawn_ort" and importlib.util.find_spec(name) is not None
    ]
    if unexpected:
        raise AssertionError(f"Numerical environment contains unrelated dependencies: {unexpected}")
    modules = (
        "arg_inference",
        "arg_inference.plans",
        "ray_patch_inference.geometry",
        "ray_patch_inference.preparation",
        "ray_patch_inference.planning",
        "ray_patch_inference.stitching",
        "ray_patch_inference.shader_contract",
        "ray_patch_inference.shaders",
        "vessel_rays.shaders",
    )
    installed = Path(sysconfig.get_path("purelib")).resolve()
    locations = {}
    for name in modules:
        module = importlib.import_module(name)
        assert module.__file__ is not None, f"Installed module has no origin: {name}"
        location = Path(module.__file__).resolve()
        if not location.is_relative_to(installed):
            raise AssertionError(f"Imported {name} outside the installed wheel: {location}")
        locations[name] = str(location)
    fixture = runpy.run_path(str(application))
    result = fixture["application_summary"]()
    loaded = {name.split(".")[0] for name in sys.modules}
    unexpected = sorted(loaded.intersection(_FORBIDDEN))
    if unexpected:
        raise AssertionError(f"Numerical preparation imported unrelated packages: {unexpected}")
    patch_shader = importlib.import_module("ray_patch_inference.shaders").patch_shader
    raw_profile_shader = importlib.import_module("vessel_rays.shaders").raw_profile_shader
    if not (patch_shader("wgsl").code and raw_profile_shader("wgsl").code):
        raise AssertionError("The installed wheels omitted generated WGSL")
    return {
        "status": "passed",
        "python": sys.version.split()[0],
        "profile": "numerical",
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("vessel-rays", "vessel-gpu", "vessel-inference", "numpy", "scipy")
        },
        "source_imports": False,
        "module_paths": locations,
        "unrelated_dependencies": [],
        "application": result,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    application = Path(__file__).resolve().parents[1] / "runtime/application.py"
    report = check_numerical_profile(application)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
