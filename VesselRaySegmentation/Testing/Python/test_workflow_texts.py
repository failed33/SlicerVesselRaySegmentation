"""The workflow's texts name only what every panel shows."""

from datetime import timedelta

from VesselRaySegmentationLib.logic import inference_finished, missing_volume


class Node:
    def GetName(self) -> str:  # noqa: N802 - MRML's method name
        return "Presegmentation"


def test_missing_volume_names_no_step_number():
    # Neither panel numbers its steps; the CT volume is chosen in Setup.
    assert missing_volume(None) == "Select a CT volume."


def test_inference_finished_shows_the_duration_as_the_host_formats_it():
    assert inference_finished("12 s", Node()) == "Finished in 12 s. Created Presegmentation."
    # The desktop panel passes str() of its elapsed timedelta, as it always showed it.
    desktop = inference_finished(str(timedelta(seconds=12)), Node())
    assert desktop == "Finished in 0:00:12. Created Presegmentation."
