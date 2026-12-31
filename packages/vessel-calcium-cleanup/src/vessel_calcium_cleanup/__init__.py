"""Reduce vessel labels to their contrast-filled lumen, without wall calcium.

``clean_label`` cleans one label and ``detect_calcium`` only marks the calcium inside it.
Both take NumPy arrays in ZYX order and leave them unchanged.
"""

from ._clean import CleanedLabel, clean_label, detect_calcium
from ._settings import (
    CalciumSettings,
    CastingSettings,
    FarWallSettings,
    GraphSettings,
    LabelSettings,
    LumenSettings,
    RaySettings,
    SamplingSettings,
)

__all__ = [
    "CalciumSettings",
    "CastingSettings",
    "CleanedLabel",
    "FarWallSettings",
    "GraphSettings",
    "LabelSettings",
    "LumenSettings",
    "RaySettings",
    "SamplingSettings",
    "clean_label",
    "detect_calcium",
]
