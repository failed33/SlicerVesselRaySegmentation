"""Keep the label cleanup free of file formats, model and serving dependencies."""

import ast
import sys
from pathlib import Path

_SOURCE = Path(__file__).resolve().parents[1] / "src/vessel_calcium_cleanup"


def _absolute_imports(path: Path) -> list[str]:
    imports = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            assert node.module is not None
            imports.append(node.module)
    return imports


def test_cleanup_imports_only_numerics_and_the_ray_library():
    allowed = sys.stdlib_module_names | {"numpy", "scipy", "skimage", "vessel_rays"}
    violations = [
        (path.name, name)
        for path in _SOURCE.glob("*.py")
        for name in _absolute_imports(path)
        if name.split(".")[0] not in allowed
    ]
    assert not violations, violations
