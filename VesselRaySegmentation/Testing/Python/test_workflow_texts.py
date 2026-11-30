"""The workflow's texts name only what every panel shows."""

from datetime import timedelta

from VesselRaySegmentationLib.messages import created, inference_finished, models_found
from VesselRaySegmentationLib.validation import missing_volume


class Node:
    def GetName(self) -> str:  # noqa: N802 - MRML's method name
        return "Presegmentation"


def test_missing_volume_names_no_step_number():
    # Neither panel numbers its steps; the CT volume is chosen in Setup.
    assert missing_volume(None) == "Select a CT volume."


def test_inference_finished_shows_the_duration_as_the_host_formats_it():
    assert (
        inference_finished("12 s", created(Node())) == "Finished in 12 s. Created Presegmentation."
    )
    # The desktop panel passes str() of its elapsed timedelta, as it always showed it.
    desktop = inference_finished(str(timedelta(seconds=12)), created(Node()))
    assert desktop == "Finished in 0:00:12. Created Presegmentation."


def test_initialization_reports_the_server_as_one_of_its_checks():
    assert models_found([object()], [object(), object()]) == (
        "Server: connected, 1 presegmentation model and 2 refinement models"
    )
