"""Public re-exports must have source documentation, including dataclass APIs."""

import ast
import inspect
import re
from dataclasses import fields, is_dataclass
from textwrap import dedent
from types import FunctionType

import pytest
import vessel_calcium_cleanup as api

PUBLIC_OBJECTS = [(name, getattr(api, name)) for name in api.__all__]
PUBLIC_OBJECTS += [
    (f"{name}.{member}", value)
    for name, obj in PUBLIC_OBJECTS.copy()
    if inspect.isclass(obj)
    for member, value in vars(obj).items()
    if not member.startswith("_") and inspect.isfunction(value)
]


@pytest.mark.parametrize("name,obj", PUBLIC_OBJECTS, ids=[name for name, _ in PUBLIC_OBJECTS])
def test_public_objects_have_source_docstrings(name: str, obj: type | FunctionType) -> None:
    definition = ast.parse(dedent(inspect.getsource(obj))).body[0]
    assert isinstance(definition, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    assert ast.get_docstring(definition), f"{name} needs a source docstring"


@pytest.mark.parametrize("name", [name for name in api.__all__ if is_dataclass(getattr(api, name))])
def test_public_data_fields_have_descriptions(name: str) -> None:
    cls = getattr(api, name)
    doc = inspect.getdoc(cls) or ""
    for field in fields(cls):
        assert re.search(rf"^{field.name}\n\s+\S", doc, re.MULTILINE), (
            f"{name}.{field.name} needs an attribute description"
        )
