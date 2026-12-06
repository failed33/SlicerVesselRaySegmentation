"""What initialization installs in the host application before it contacts the server."""

from __future__ import annotations

import sys
from pathlib import Path

from ..messages import (
    PACKAGES_INSTALLED,
    VMTK_AVAILABLE,
    VMTK_AWAITS_RESTART,
    VMTK_INSTALL_FAILED,
    VMTK_UNAVAILABLE,
)
from ..monai import browser
from ..tasks import TaskController
from ..vessels.centerlines import vmtk_available
from .background import run_in_background, run_on_event_loop

PYPROJECT = Path(__file__).parents[2] / "pyproject.toml"  # the library's dependencies
REQUESTER = "Vessel Ray Segmentation"
VMTK_EXTENSION = "SlicerVMTK"


def host_tasks() -> TaskController:
    """Desktop requests block worker threads; SlicerWeb's await the browser's Fetch."""
    if sys.platform == "emscripten":
        return TaskController(run_on_event_loop, browser.fetch_models, browser.BrowserSession)
    return TaskController(run_in_background)


def prepare_host() -> list[str]:
    """Install what the host lacks and report each tool; SlicerWeb bundles its own.

    Raises when the user declines the Python packages: the server cannot be reached without.
    """
    if sys.platform == "emscripten":
        return [VMTK_AVAILABLE if vmtk_available() else VMTK_UNAVAILABLE]
    return [_install_packages(), _install_vmtk()]


def _install_packages() -> str:
    """Slicer's package manager asks before it installs the library's missing dependencies."""
    from slicer.packaging import load_pyproject_dependencies, pip_ensure

    pip_ensure(load_pyproject_dependencies(PYPROJECT), requester=REQUESTER)
    return PACKAGES_INSTALLED


def _install_vmtk() -> str:
    """Offer SlicerVMTK from the Extensions Manager where VMTK is missing.

    Slicer loads a new extension at its next start. Restarting is left to the user, because
    it discards unsaved changes to the scene.
    """
    import slicer

    if vmtk_available():
        return VMTK_AVAILABLE
    extensions = slicer.app.extensionsManagerModel()
    if extensions.isExtensionInstalled(VMTK_EXTENSION):
        return VMTK_AWAITS_RESTART
    # Tests must not change the application, and their confirmations answer themselves.
    if slicer.app.testingEnabled() or not slicer.util.confirmOkCancelDisplay(
        "Generating centerlines requires the SlicerVMTK extension. Install it now?", REQUESTER
    ):
        return VMTK_UNAVAILABLE
    interactive = extensions.interactive
    extensions.interactive = False  # report the outcome here, not in Extensions Manager dialogs
    try:
        installed = extensions.installExtensionFromServer(VMTK_EXTENSION, False)
    finally:
        extensions.interactive = interactive
    return VMTK_AWAITS_RESTART if installed else VMTK_INSTALL_FAILED
