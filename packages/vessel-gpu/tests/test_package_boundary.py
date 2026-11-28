"""Keep the device hosts free of model, service and application dependencies."""

import ast
import sys
from pathlib import Path

_SOURCE = Path(__file__).resolve().parents[1] / "src"


def _absolute_imports(path: Path) -> list[str]:
    imports = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            assert node.module is not None
            imports.append(node.module)
    return imports


def test_hosts_import_only_standard_library_and_runtime_dependencies():
    allowed = sys.stdlib_module_names | {
        "numpy",
        "onnxruntime",
        "vessel_rays",
        "cuda_ort",
        "dawn_ort",
    }
    violations = [
        (str(path.relative_to(_SOURCE)), name)
        for path in _SOURCE.rglob("*.py")
        for name in _absolute_imports(path)
        if name.split(".")[0] not in allowed
    ]
    assert not violations, violations
