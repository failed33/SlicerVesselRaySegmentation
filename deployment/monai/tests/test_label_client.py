"""MONAI Label's Slicer client can segment image models through this service."""

import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import SimpleITK as sitk

SLICER_MODULE = Path(sys.prefix) / "monailabel/plugins/slicer/MONAILabel"


@pytest.fixture
def client_module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(SLICER_MODULE))
    from MONAILabelLib import client

    return client


def _slicer_parameters(model: dict) -> dict[str, object]:
    """What the module's segmentation button sends: the advertised config and two options."""
    return {**model["config"], "result_extension": ".nrrd", "result_dtype": "uint8"}


def test_shipped_slicer_client_segments_a_session_image(
    tmp_path: Path, live_service, client_module: ModuleType
) -> None:
    voxels = np.arange(60, dtype=np.float32).reshape(3, 4, 5) - 28
    volume = tmp_path / "ct.nii.gz"
    sitk.WriteImage(sitk.GetImageFromArray(voxels), str(volume))
    with live_service({}, app="tests.asgi:app") as http:
        client = client_module.MONAILabelClient(str(http.base_url), str(tmp_path))
        model = client.info()["models"]["smoke-test"]
        assert model["type"] == "segmentation"
        session = client.create_session(str(volume))["session_id"]
        result, metadata = client.infer(
            "smoke-test", "ct", _slicer_parameters(model), session_id=session
        )
        with pytest.raises(client_module.MONAILabelClientException) as rejected:
            client.infer("smoke-test", "ct", {"device": "cuda"}, session_id=session)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(sitk.ReadImage(result)), voxels > 0)
    assert metadata["test_only"] is True
    assert "422" in rejected.value.msg and json.dumps("device") in rejected.value.msg
