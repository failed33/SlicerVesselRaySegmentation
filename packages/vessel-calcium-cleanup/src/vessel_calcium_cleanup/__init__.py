"""Clean vessel labels: contrast-defined lumen, no wall calcium, no blurred remnants.

``clean_label`` runs the complete approved cleanup on a CT, a label and its centerlines.
Each of its steps is a public function over the same native arrays, for pipelines that
store intermediate results:

1. ``vessel_contrast`` scales the CT around the label to vessel contrast.
2. ``peel_edge`` moves the label edge to the lumen.
3. ``cast_rays`` samples CT rays from the centerlines, and ``remove_calcium`` detects
   calcium on them.
4. ``remove_plaque`` peels bright plaque from the border.
5. ``remove_far_wall`` removes the thin label left behind wall calcium.
6. ``remove_fragments`` removes blurred shells and small pieces.
7. ``remove_far_layer`` removes the thicker layers behind wall calcium.

Below them, ``cleanup`` is the calcium detector for rays that lie in its foreground, and
``cleanup_far_wall`` returns the exact voxels of both far-wall passes.

Arrays and coordinates use native ZYX order; physical lengths are in millimetres. Inputs
are borrowed and stay unchanged. The package reads no files except its bundled recipe and
the path given to ``load_recipe``.
"""

from ._api import cleanup, cleanup_far_wall
from ._casting import cast_rays, restrict_rays
from ._config import (
    CastingConfig,
    CleanupRecipe,
    EvidenceConfig,
    FarWallRecipe,
    GraphConfig,
    LabelRecipe,
    LumenRecipe,
    RayConfig,
    SamplingConfig,
    from_record,
    load_recipe,
)
from ._inputs import read_ray_samples
from ._label import CleanedLabel, clean_label, remove_calcium, remove_far_wall
from ._lumen import (
    PlaqueRemoval,
    peel_edge,
    remove_far_layer,
    remove_fragments,
    remove_plaque,
    vessel_contrast,
)
from ._types import CleanupEvidence, CleanupResult, FarWallResult, RaySamples, SourceVolume

__version__ = "0.2.0"
__all__ = [
    "CastingConfig",
    "CleanedLabel",
    "CleanupEvidence",
    "CleanupRecipe",
    "CleanupResult",
    "EvidenceConfig",
    "FarWallRecipe",
    "FarWallResult",
    "GraphConfig",
    "LabelRecipe",
    "LumenRecipe",
    "PlaqueRemoval",
    "RayConfig",
    "RaySamples",
    "SamplingConfig",
    "SourceVolume",
    "cast_rays",
    "clean_label",
    "cleanup",
    "cleanup_far_wall",
    "from_record",
    "load_recipe",
    "peel_edge",
    "read_ray_samples",
    "remove_calcium",
    "remove_far_layer",
    "remove_far_wall",
    "remove_fragments",
    "remove_plaque",
    "restrict_rays",
    "vessel_contrast",
]
