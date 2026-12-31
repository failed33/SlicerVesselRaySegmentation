"""Local subprocess and Docker adapters for runtime-neutral invocations."""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import BinaryIO

from label_inference.control import check_cancelled
from pydantic import TypeAdapter, ValidationError

from monai_service.adapters.bindings import (
    binding_destination,
    expand_arguments,
    resolve_binding_paths,
)
from monai_service.contracts import (
    ExecutionError,
    ExecutionResult,
    ExecutionTimeout,
    FileBinding,
    Invocation,
    ProgressReport,
)
from monai_service.schemas.execution import ContainerConfig, ProcessConfig

STDERR_TAIL_BYTES = 8192
CANCELLATION_POLL_SECONDS = 0.2
logger = logging.getLogger(__name__)
type ProcessCleanup = Callable[[], None]


def _group_has_live_members(group_id: int) -> bool:
    try:
        snapshot = subprocess.run(
            ["ps", "-A", "-o", "pgid=", "-o", "stat="],
            capture_output=True,
            text=True,
            check=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise ExecutionError("Could not inspect inference process-group cleanup") from error
    for row in snapshot.stdout.splitlines():
        fields = row.split()
        if len(fields) != 2:
            raise ExecutionError("Could not inspect inference process-group cleanup")
        if fields[0] != str(group_id):
            continue
        if not fields[1].startswith("Z"):
            return True
    return False


def _darwin_group_is_already_stopped(group_id: int) -> bool:
    # Darwin excludes zombies from killpg, returning EPERM even when every
    # group member has exited. A live member or failed inspection is not success.
    return sys.platform == "darwin" and not _group_has_live_members(group_id)


def _stop_process_group(group_id: int) -> None:
    try:
        os.killpg(group_id, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError as error:
        if not _darwin_group_is_already_stopped(group_id):
            raise ExecutionError("Could not stop inference process group") from error


def _stop_process(process: subprocess.Popen[bytes]) -> None:
    try:
        if os.name == "posix":
            _stop_process_group(process.pid)
        elif process.poll() is None:
            process.kill()
    finally:
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired as error:
            raise ExecutionError("Could not stop inference process") from error


def _log_failure(stderr_log: BinaryIO) -> None:
    stderr_log.seek(0, os.SEEK_END)
    stderr_log.seek(max(0, stderr_log.tell() - STDERR_TAIL_BYTES))
    tail = stderr_log.read(STDERR_TAIL_BYTES).decode("utf-8", errors="replace")
    if tail:
        logger.error("Inference process stderr tail: %s", tail)


def _start_process(
    command: list[str],
    environment: Mapping[str, str] | None,
    stderr_log: BinaryIO,
    *,
    progress: bool = False,
) -> subprocess.Popen[bytes]:
    try:
        return subprocess.Popen(
            command,
            stdout=subprocess.PIPE if progress else subprocess.DEVNULL,
            stderr=stderr_log,
            start_new_session=os.name == "posix",
            env={**os.environ, **(environment or {})},
        )
    except OSError as error:
        raise ExecutionError("Could not start inference process") from error


def _wait_for_exit(process: subprocess.Popen[bytes], timeout: float) -> int:
    deadline = time.monotonic() + timeout
    while (remaining := deadline - time.monotonic()) > 0:
        check_cancelled()
        with suppress(subprocess.TimeoutExpired):
            return process.wait(timeout=min(CANCELLATION_POLL_SECONDS, remaining))
    raise ExecutionTimeout("Inference process exceeded its execution deadline")


def _finish_process(
    process: subprocess.Popen[bytes],
    exit_code: int | None,
    stderr_log: BinaryIO,
    cleanup: ProcessCleanup | None,
) -> None:
    cleanup_required = True
    try:
        _stop_process(process)
        cleanup_required = exit_code != 0
    finally:
        if cleanup_required:
            _log_failure(stderr_log)
            if cleanup is not None:
                cleanup()


@dataclass(frozen=True)
class _PatchCounts:
    """A count record a worker prints on stdout; other fields and lines are ignored."""

    completed: int
    total: int

    def __post_init__(self) -> None:
        if not 0 <= self.completed <= self.total:
            raise ValueError("Invalid patch progress counts")


_patch_counts = TypeAdapter(_PatchCounts)


def _read_worker_progress(stream: BinaryIO, report: ProgressReport) -> None:
    """Report count records and drain output even if observation is unavailable."""
    reporting = True
    for line in stream:
        try:
            counts = _patch_counts.validate_json(line, strict=True)
        except ValidationError:
            continue
        if reporting:
            try:
                report(counts.completed, counts.total)
            except Exception:
                logger.warning("Inference progress updates unavailable", exc_info=True)
                reporting = False


def _run_process(
    command: list[str],
    timeout: float,
    environment: Mapping[str, str] | None,
    progress: ProgressReport | None,
    cleanup: ProcessCleanup | None = None,
) -> None:
    check_cancelled()
    # Spool stderr to disk; only the bounded tail is read on failure.
    with tempfile.TemporaryFile() as stderr_log:
        process = _start_process(command, environment, stderr_log, progress=progress is not None)
        exit_code: int | None = None
        reader: threading.Thread | None = None
        try:
            if progress is not None:
                assert process.stdout is not None
                reader = threading.Thread(
                    target=_read_worker_progress, args=(process.stdout, progress), daemon=True
                )
                reader.start()
            exit_code = _wait_for_exit(process, timeout)
        finally:
            try:
                _finish_process(process, exit_code, stderr_log, cleanup)
            finally:
                if reader is not None:
                    reader.join(timeout=5)
                if (reader is None or not reader.is_alive()) and process.stdout is not None:
                    process.stdout.close()
        if exit_code != 0:
            raise ExecutionError(f"Inference process exited unsuccessfully with status {exit_code}")


def _container_bindings(
    bindings: tuple[FileBinding, ...],
) -> tuple[list[str], dict[str, PurePosixPath]]:
    sources = resolve_binding_paths(bindings)
    mounts = []
    paths = {}
    for binding in bindings:
        source = sources[binding.name]
        destination = binding_destination(PurePosixPath("/bindings"), binding, source)
        paths[binding.name] = destination
        access = "rw" if binding.writable else "ro"
        mounts.extend(["--volume", f"{source}:{destination}:{access}"])
    return mounts, paths


@dataclass(frozen=True)
class LocalProcessExecutor:
    supports_progress = True
    supports_cancellation = True

    config: ProcessConfig

    def run(self, invocation: Invocation, progress: ProgressReport | None) -> ExecutionResult:
        paths = resolve_binding_paths(invocation.bindings)
        _run_process(
            [*self.config.command, *expand_arguments(invocation, paths)],
            self.config.timeout_seconds,
            self.config.environment,
            progress,
        )
        return ExecutionResult("process", " ".join(self.config.command))


@dataclass(frozen=True)
class DockerExecutor:
    supports_progress = True
    supports_cancellation = True

    config: ContainerConfig
    command: tuple[str, ...] = ()

    def _command(self, invocation: Invocation, name: str) -> list[str]:
        mounts, paths = _container_bindings(invocation.bindings)
        command = [self.config.runtime, "run", "--rm", "--name", name, "--network", "none", *mounts]
        if self.config.gpus is not None:
            gpus = self.config.gpus
            request = "all" if gpus == "all" else f'"device={",".join(gpus)}"'
            command.extend(["--gpus", request])
        for device in self.config.devices:
            command.extend(["--device", f"{device.host}:{device.container}:rw"])
        for device in self.config.cdi_devices:
            command.extend(["--device", device])
        for key, value in self.config.environment.items():
            command.extend(["--env", f"{key}={value}"])
        if volume := self.config.cache_volume:
            command.extend(["--mount", f"type=volume,source={volume},target=/cache"])
            command.extend(["--env", "XDG_CACHE_HOME=/cache"])
        return [*command, self.config.image, *self.command, *expand_arguments(invocation, paths)]

    def _remove_container(self, name: str) -> None:
        try:
            result = subprocess.run(
                [self.config.runtime, "rm", "--force", name],
                capture_output=True,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise ExecutionError("Could not clean up inference container") from error
        if result.returncode == 0:
            return
        if b"No such container" in result.stderr:
            return
        raise ExecutionError("Could not clean up inference container")

    def run(self, invocation: Invocation, progress: ProgressReport | None) -> ExecutionResult:
        name = f"inference-{uuid.uuid4().hex}"
        _run_process(
            self._command(invocation, name),
            self.config.timeout_seconds,
            None,
            progress,
            cleanup=lambda: self._remove_container(name),
        )
        return ExecutionResult("docker", self.config.image)
