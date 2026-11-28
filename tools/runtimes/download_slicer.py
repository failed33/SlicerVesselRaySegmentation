"""Download and verify the current stable or nightly Linux Slicer application."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tarfile
from pathlib import Path

DISCOVERY = "https://download.slicer.org"
# The package server behind download.slicer.org. Its file endpoint serves byte ranges,
# so an interrupted download resumes; the item endpoint that the discovery redirects to
# starts over.
PACKAGES = "https://slicer-packages.kitware.com/api/v1"


def fetch(url: str, destination: Path) -> Path:
    # wget resumes a cut connection where it stopped and gives up after --tries.
    command = ["wget", "--no-verbose", "--tries=20", "--waitretry=10", "--retry-connrefused"]
    command += ["--timeout=30", f"--output-document={destination}", url]
    if subprocess.run(command, check=False).returncode != 0:
        raise SystemExit(f"Slicer's download server did not deliver {url}")
    return destination


def download(channel: str, output: Path) -> dict[str, str]:
    stability = {"stable": "release", "nightly": "nightly"}[channel]
    output.mkdir(parents=True, exist_ok=True)
    query = f"{DISCOVERY}/find?os=linux&stability={stability}"
    metadata = json.loads(fetch(query, output / "download.json").read_text())
    # A rebuild can replace an item's file and leave the item's metadata behind; the file
    # record describes the bytes that are served.
    item = metadata["download_url"].rsplit("/", 1)[-1]
    files = json.loads(fetch(f"{PACKAGES}/item/{item}/files", output / "files.json").read_text())
    if len(files) != 1:
        raise ValueError("Expected exactly one file in the Slicer package item")
    record = files[0]
    archive = fetch(f"{PACKAGES}/file/{record['_id']}/download", output / "slicer.tar.gz")
    with archive.open("rb") as source:
        digest = hashlib.file_digest(source, "sha512").hexdigest()
    if archive.stat().st_size != record["size"] or digest != record["sha512"]:
        raise ValueError(f"The download does not match the size and SHA-512 of {record['name']}")
    with tarfile.open(archive) as package:
        package.extractall(output / "application", filter="data")
    executables = list((output / "application").glob("*/Slicer"))
    if len(executables) != 1:
        raise ValueError("Expected exactly one Slicer launcher in the application archive")
    return {
        "slicer_executable": str(executables[0].resolve()),
        "slicer_version": ".".join(metadata["version"].split(".")[:2]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("channel", choices=("stable", "nightly"))
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    values = download(arguments.channel, arguments.output)
    print(json.dumps(values))
    if "GITHUB_OUTPUT" in os.environ:
        with Path(os.environ["GITHUB_OUTPUT"]).open("a") as destination:
            for key, value in values.items():
                destination.write(f"{key}={value}\n")
