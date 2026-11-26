"""The workflow's texts name only what every panel shows."""

from VesselRaySegmentationLib.logic import missing_volume


def test_missing_volume_names_no_step_number():
    # Neither panel numbers its steps; the CT volume is chosen in Setup.
    assert missing_volume(None) == "Select a CT volume."
