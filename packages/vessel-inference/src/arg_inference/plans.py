"""ARG uses the linear-interpolation nnU-Net plan contract."""

from pathlib import Path

from nnunet_onnx.plans import Plan
from nnunet_onnx.plans import load_plan as load_nnunet_plan


def load_plan(path: Path) -> Plan:
    """Load ARG's linear-interpolation plan from an exported model bundle."""
    return load_nnunet_plan(path, image_order=1, model="ARG")
