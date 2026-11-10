"""Keep shared numerical code separate from native and serving dependencies."""

import ast
import subprocess
import sys
from pathlib import Path

import vessel_rays

_SOURCE = Path(__file__).resolve().parents[1] / "src"
# Interpreters without site packages cannot read the editable installs.
_SOURCE_PATHS = (str(_SOURCE), str(Path(vessel_rays.__path__[0]).parent))
_NUMERICAL_MODULES = (
    "inputs",
    "geometry",
    "constants",
    "preparation",
    "planning",
    "stitching",
    "shader_contract",
    "shaders",
)
# Training workers import these without native or serving dependencies.
_MODEL_P_NUMERICAL = ("context", "accumulation", "constants", "kernels", "shaders")


def _absolute_imports(path: Path) -> list[str]:
    imports = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            assert node.module is not None
            imports.append(node.module)
    return imports


def test_numerical_modules_import_only_standard_library_numpy_and_scipy():
    allowed = sys.stdlib_module_names | {"numpy", "scipy", "vessel_rays", "ray_patch_inference"}
    modules = [_SOURCE / "ray_patch_inference" / f"{module}.py" for module in _NUMERICAL_MODULES]
    modules += [_SOURCE / "model_p_inference" / f"{module}.py" for module in _MODEL_P_NUMERICAL]
    violations = [
        (module.name, name)
        for module in modules
        for name in _absolute_imports(module)
        if name.split(".")[0] not in allowed
    ]
    assert not violations, violations


def test_metadata_imports_without_site_packages(tmp_path: Path):
    # -S removes all installed site packages; this executes the real modules.
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            """
import sys
sys.path[:0] = sys.argv[1:]
import arg_inference
from arg_inference.plans import Plan, load_plan
import model_o_inference.constants
from ray_patch_inference.constants import V6_RAY_GEOMETRY
from ray_patch_inference.geometry import RayGeometryConfig
from ray_patch_inference.shaders import patch_shader
from model_p_inference.shaders import context_shader, merge_shader
from vessel_rays.shaders import raw_profile_shader
assert V6_RAY_GEOMETRY.num_rays > 0
assert patch_shader("wgsl").code and raw_profile_shader("wgsl").code
assert context_shader("wgsl").code and merge_shader("wgsl").code
assert not {'numpy', 'scipy', 'onnxruntime', 'SimpleITK', 'pydantic', 'mlflow', 'torch'} & sys.modules.keys()
""",
            *_SOURCE_PATHS,
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )


def test_graph_preparation_does_not_import_native_runtime(tmp_path: Path):
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            """
import importlib.abc
import sys
sys.path[:0] = sys.argv[1:]
class RejectNative(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'onnxruntime', 'dawn_ort'}:
            raise AssertionError(f'Graph preparation imported {fullname}')
        return None
sys.meta_path.insert(0, RejectNative())
from model_o_inference.graph import prepare_model_o
assert callable(prepare_model_o)
""",
            *_SOURCE_PATHS,
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )


def test_model_runtime_has_no_source_checkout_or_serving_dependencies():
    forbidden = {"VesselPathTracerLib", "VesselBranchSplitterLib", "monai_service", "examples"}
    violations = [
        (str(path.relative_to(_SOURCE)), name)
        for package in (
            "arg_inference",
            "model_o_inference",
            "model_p_inference",
            "ray_patch_inference",
        )
        for path in (_SOURCE / package).rglob("*.py")
        for name in _absolute_imports(path)
        if name.split(".")[0] in forbidden
    ]
    assert not violations, violations
