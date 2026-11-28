"""Keep the ray library free of model, native and serving dependencies."""

import ast
import sys
from pathlib import Path

_SOURCE = Path(__file__).resolve().parents[1] / "src/vessel_rays"


def _absolute_imports(path: Path) -> list[str]:
    imports = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            assert node.module is not None
            imports.append(node.module)
    return imports


def test_ray_library_does_not_import_model_or_service_packages():
    allowed = sys.stdlib_module_names | {"numpy", "scipy", "vessel_rays"}
    optional_backends = {"torch_sampling": {"torch"}, "numba_sampling": {"numba"}}
    violations = [
        (path.name, name)
        for path in _SOURCE.glob("*.py")
        for name in _absolute_imports(path)
        if name.split(".")[0] not in allowed | optional_backends.get(path.stem, set())
    ]
    assert not violations, violations
