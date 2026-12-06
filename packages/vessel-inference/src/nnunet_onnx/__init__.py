"""Shared nnU-Net image preparation and ONNX patch inference."""

from typing import Literal

Device = Literal["auto", "cpu", "gpu", "npu"]
