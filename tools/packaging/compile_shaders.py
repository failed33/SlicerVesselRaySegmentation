"""Regenerate packaged WGSL, CUDA and reflection with the pinned Slang compiler."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
# CI runs this tool with a bare interpreter, without the workspace environment.
SOURCES = (ROOT / "packages/vessel-inference/src", ROOT / "packages/vessel-rays/src")
# vessel_rays' kernels and the shared ray sources that every kernel may include.
INCLUDE = ROOT / "packages/vessel-rays/src/vessel_rays/webgpu"
RAY_PATCH = ROOT / "packages/vessel-inference/src/ray_patch_inference/webgpu"
MODEL_P = ROOT / "packages/vessel-inference/src/model_p_inference/webgpu"
VERSION = "2026.12"
ASSETS = {
    ("Darwin", "arm64"): (
        "macos-aarch64",
        "e77cf4168b9c225cfed7fe9054b8360d8b6a30dc8c2dba209c82b9cb1fd69646",
    ),
    ("Linux", "x86_64"): (
        "linux-x86_64",
        "495682d2fd145dcc93cf762ab92e9fec1803f0c578dd0594c5d767954c46fb7b",
    ),
}
FLAGS = ["-entry", "main", "-stage", "compute", "-fp-mode", "precise"]


def download_compiler(cache: Path) -> Path:
    target, digest = ASSETS[(platform.system(), platform.machine())]
    filename = f"slang-{VERSION}-{target}.zip"
    archive = cache / filename
    cache.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        url = f"https://github.com/shader-slang/slang/releases/download/v{VERSION}/{filename}"
        with urllib.request.urlopen(url, timeout=60) as response:
            with archive.with_suffix(".partial").open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
        archive.with_suffix(".partial").replace(archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Slang compiler checksum mismatch: {archive}")
    destination = cache / target
    with zipfile.ZipFile(archive) as package:
        for member in package.infolist():
            relative = PurePosixPath(member.filename)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Invalid compiler archive path: {relative}")
            path = destination.joinpath(*relative.parts)
            if member.is_dir():
                path.mkdir(parents=True, exist_ok=True)
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(package.read(member))
            path.chmod(stat.S_IMODE(member.external_attr >> 16) or 0o644)
    return destination / "bin/slangc"


def shaders() -> dict[Path, dict[str, int]]:
    """Map each kernel source to the Python constants it is compiled with."""
    sys.path[:0] = map(str, SOURCES)
    from model_p_inference.constants import SHADER_CONSTANTS as MODEL_P_CONSTANTS
    from ray_patch_inference.constants import SHADER_CONSTANTS
    from vessel_rays.shaders import RAW_PROFILE_CONSTANTS

    return {
        INCLUDE / "raw_profiles.slang": RAW_PROFILE_CONSTANTS,
        RAY_PATCH / "patch_inputs.slang": SHADER_CONSTANTS,
        MODEL_P / "context_crop.slang": MODEL_P_CONSTANTS,
        MODEL_P / "merge_partials.slang": MODEL_P_CONSTANTS,
    }


def check_version(compiler: Path) -> None:
    version = subprocess.run(
        [str(compiler), "-version"], check=True, capture_output=True, text=True
    )
    if (version.stdout + version.stderr).strip() != VERSION:
        raise ValueError(f"Expected Slang {VERSION}, got {version.stdout}{version.stderr}")


def compile_shader(compiler: Path, source: Path, values: dict[str, int], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for target in ("wgsl", "cuda"):
        code = output / f"{source.stem}.{'cu' if target == 'cuda' else 'wgsl'}"
        reflection = output / f"{source.stem}{'.cuda' if target == 'cuda' else ''}.json"
        flags = [
            "-target",
            target,
            *FLAGS,
            "-I",
            INCLUDE.relative_to(ROOT).as_posix(),
            *(f"-D{k}={v}" for k, v in values.items()),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            depfile = Path(temporary) / "sources.d"
            subprocess.run(
                [
                    str(compiler),
                    source.relative_to(ROOT).as_posix(),
                    *flags,
                    "-o",
                    str(code),
                    "-reflection-json",
                    str(reflection),
                    "-depfile",
                    str(depfile),
                ],
                cwd=ROOT,
                check=True,
            )
            includes = included_sources(source, depfile.read_text())
        metadata = json.loads(reflection.read_text())
        dependencies = package_cuda(compiler, code, metadata) if target == "cuda" else {}
        build: dict[str, Any] = {
            "compiler": VERSION,
            "flags": flags,
            "constants": values,
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "include_sha256": {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in includes
            },
            f"{target}_sha256": hashlib.sha256(code.read_bytes()).hexdigest(),
        }
        if dependencies:
            build["dependencies"] = dependencies
        metadata["build"] = build
        reflection.write_text(json.dumps(metadata, indent=2) + "\n")


def included_sources(source: Path, depfile: str) -> list[Path]:
    """Return the shared sources a kernel included, from the compiler's Makefile depfile."""
    _target, _separator, dependencies = depfile.partition(": ")
    includes = sorted({Path(path) for path in shlex.split(dependencies)} - {source})
    if any(path.parent != INCLUDE for path in includes):
        raise ValueError(f"Kernels may include only shared ray sources: {includes}")
    return includes


def package_cuda(compiler: Path, code: Path, metadata: dict[str, Any]) -> dict[str, str]:
    """Make generated CUDA relocatable and include its matching Slang prelude."""
    prelude = compiler.parent.parent / "include/slang-cuda-prelude.h"
    text = code.read_text()
    include = f'#include "{prelude}"'
    if not text.startswith(include):
        raise ValueError("Unexpected Slang CUDA prelude include")
    code.write_text(text.replace(include, '#include "slang-cuda-prelude.h"', 1).rstrip() + "\n")
    kernels = re.findall(r'extern "C" __global__ void (\w+)\(\)', text)
    if len(kernels) != 1:
        raise ValueError("Expected one argument-free Slang CUDA kernel")
    metadata["entryPoints"][0]["name"] = kernels[0]
    dependencies = {
        "slang-cuda-prelude.h": prelude,
        "SLANG_LICENSE.txt": compiler.parent.parent / "LICENSE",
    }
    for name, path in dependencies.items():
        shutil.copyfile(path, code.parent / name)
    return {
        name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in dependencies.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", type=Path)
    parser.add_argument("--cache", type=Path, default=ROOT / "build/slang")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    compiler = args.compiler.resolve() if args.compiler else download_compiler(args.cache.resolve())
    check_version(compiler)
    for source, values in shaders().items():
        generated = source.parent / "generated"
        with tempfile.TemporaryDirectory() as staging:
            output = Path(staging) if args.check else generated
            compile_shader(compiler, source, values, output)
            if args.check:
                for path in output.iterdir():
                    packaged = generated / path.name
                    if not packaged.is_file() or packaged.read_bytes() != path.read_bytes():
                        raise ValueError(f"Generated shader is stale: {packaged}")
    print(json.dumps({"status": "verified" if args.check else "generated", "compiler": VERSION}))


if __name__ == "__main__":
    main()
