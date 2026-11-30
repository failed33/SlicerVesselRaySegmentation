"""Initialization offers SlicerVMTK only where it would help and never during tests."""

import sys
from types import SimpleNamespace

import pytest
from VesselRaySegmentationLib import messages
from VesselRaySegmentationLib.ui import host
from VesselRaySegmentationLib.vessels import centerlines


class Extensions:
    """The Extensions Manager model's part that initialization calls."""

    def __init__(self, installed: bool, installs: bool) -> None:
        self.installed = installed
        self.installs = installs
        self.interactive = True
        self.requests = []

    def isExtensionInstalled(self, name: str) -> bool:  # noqa: N802 - Slicer's method name
        return self.installed

    def installExtensionFromServer(self, name: str, restart: bool) -> bool:  # noqa: N802
        self.requests.append((name, restart, self.interactive))
        return self.installs


@pytest.fixture
def slicer(monkeypatch):
    """A desktop Slicer without VMTK whose user confirms the offer."""

    def application(installed=False, installs=True, testing=False, confirms=True):
        extensions = Extensions(installed, installs)
        module = SimpleNamespace(
            app=SimpleNamespace(
                extensionsManagerModel=lambda: extensions, testingEnabled=lambda: testing
            ),
            util=SimpleNamespace(confirmOkCancelDisplay=lambda *_args: confirms),
        )
        monkeypatch.setitem(sys.modules, "slicer", module)
        return extensions

    monkeypatch.setattr(centerlines, "network_extraction", lambda: None)
    return application


def test_available_vmtk_needs_no_extension(slicer, monkeypatch):
    extensions = slicer()
    monkeypatch.setattr(centerlines, "network_extraction", lambda: object())
    assert host._install_vmtk() == messages.VMTK_AVAILABLE
    assert extensions.requests == []


def test_installed_extension_waits_for_the_restart(slicer):
    extensions = slicer(installed=True)
    assert host._install_vmtk() == messages.VMTK_AWAITS_RESTART
    assert extensions.requests == []


@pytest.mark.parametrize("unwanted", [{"testing": True}, {"confirms": False}])
def test_tests_and_a_declined_offer_install_nothing(slicer, unwanted):
    extensions = slicer(**unwanted)
    assert host._install_vmtk() == messages.VMTK_UNAVAILABLE
    assert extensions.requests == []


@pytest.mark.parametrize(
    ("installs", "status"),
    [(True, messages.VMTK_AWAITS_RESTART), (False, messages.VMTK_INSTALL_FAILED)],
)
def test_confirmed_offer_installs_without_restarting(slicer, installs, status):
    extensions = slicer(installs=installs)
    assert host._install_vmtk() == status
    # Quiet while it installs, never restarting, and interactive again afterwards.
    assert extensions.requests == [("SlicerVMTK", False, False)]
    assert extensions.interactive
