"""Settings of the label cleanup; the defaults are the approved values."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class CastingSettings:
    """Set the rays that sample the CT from the centerlines.

    Attributes
    ----------
    origin_spacing_mm
        Centerline distance between neighboring ray origins.
    num_rays
        Rays per origin.
    step_mm
        Distance between the samples of a ray.
    length_mm
        Length at which a ray ends if it is still inside its vessel branch.
    """

    origin_spacing_mm: float = 1.0
    num_rays: int = 1024
    step_mm: float = 0.25
    length_mm: float = 30.0


@dataclass(frozen=True)
class SamplingSettings:
    """Set the tiles in which calcium is detected.

    Attributes
    ----------
    tile_mm
        Width of a tile. Tiles cover the CT without overlap.
    context_mm
        Width of the region around a tile that its decisions use.
    rays_per_tile
        Largest number of rays per vessel branch and tile.
    """

    tile_mm: float = 20.0
    context_mm: float = 40.0
    rays_per_tile: int = 128


@dataclass(frozen=True)
class GraphSettings:
    """Set how lumen HU is compared between neighboring cells of voxels along a branch.

    Attributes
    ----------
    cell_stride
        Cell width in voxels.
    min_mad
        Lower bound of a cell's median absolute HU deviation.
    trim_keep
        Central fraction of a cell's HU histogram that is compared.
    calcium_mad
        Median absolute deviations above the lumen median at which calcium starts.
    calcium_floor_hu
        Smallest HU difference above the lumen median at which calcium starts.
    """

    cell_stride: int = 6
    min_mad: float = 8.0
    trim_keep: float = 0.8
    calcium_mad: float = 5.0
    calcium_floor_hu: float = 120.0


@dataclass(frozen=True)
class RaySettings:
    """Set when consecutive samples of a ray count as stable lumen.

    Attributes
    ----------
    stable_max_deviation_fraction
        Allowed deviation from the lumen HU, as a fraction of it.
    stable_min_tolerance_hu
        Lower bound of the allowed deviation.
    stable_min_length
        Smallest number of consecutive samples.
    """

    stable_max_deviation_fraction: float = 0.15
    stable_min_tolerance_hu: float = 15.0
    stable_min_length: int = 3


@dataclass(frozen=True)
class CalciumSettings:
    """Set the calcium detector.

    Attributes
    ----------
    sampling
        Tiles and rays per tile.
    graph
        HU statistics of cells, and the calcium threshold above them.
    rays
        Stable lumen along a ray.
    graph_budget_hu
        HU change that may add up along a branch before its lumen HU is no longer trusted.
    graph_anchor_voxels
        Certain lumen voxels a cell needs before its HU spreads to other cells.
    anchor_min_depth
        Depth of certain lumen, from 0 at the vessel wall to 1 at the vessel center.
    minimum_bulk_voxels
        Size from which solid pieces count as calcium without the shape of a plaque surface.
    ray_min_origins
        Ray origins that must see the HU rise at a voxel.
    growth_calcium_mad
        Like ``graph.calcium_mad``, for the weaker threshold up to which calcium grows.
    growth_calcium_floor_hu
        Like ``graph.calcium_floor_hu``, for that weaker threshold.
    """

    sampling: SamplingSettings = field(default_factory=SamplingSettings)
    graph: GraphSettings = field(default_factory=GraphSettings)
    rays: RaySettings = field(default_factory=RaySettings)
    graph_budget_hu: float = 60.0
    graph_anchor_voxels: int = 4
    anchor_min_depth: float = 0.56
    minimum_bulk_voxels: int = 20
    ray_min_origins: int = 2
    growth_calcium_mad: float = 3.0
    growth_calcium_floor_hu: float = 80.0


@dataclass(frozen=True)
class FarWallSettings:
    """Set the distances that define label left behind wall calcium.

    Attributes
    ----------
    neighbor_mm
        Largest distance from calcium to a neighboring wall voxel.
    exterior_mm
        Largest distance from calcium through the layer to the outside of the vessel.
    seed_mm
        Largest distance to a layer already found on the same branch.
    """

    neighbor_mm: float = 1.2
    exterior_mm: float = 2.0
    seed_mm: float = 2.0


@dataclass(frozen=True)
class LumenSettings:
    """Set the steps before and after calcium detection.

    Contrast is 0 in the surrounding tissue and 1 in bright lumen.

    Attributes
    ----------
    edge
        Peel edge voxels darker than this fraction of the brightest lumen nearby.
    peak_radius_mm
        Search radius for that brightest lumen.
    maximum_gap_mm
        Longest route that reconnects the pieces of a label component.
    plaque_seed
        Contrast above which plaque starts.
    plaque_growth
        Lower contrast through which plaque grows.
    blooming_mm
        Within this distance of plaque, keep only lumen that is at least 1 mm wide.
    minimum_volume_mm3
        Remove separate pieces below this volume.
    far_wall
        Distances of the label left behind wall calcium.
    """

    edge: float = 0.5
    peak_radius_mm: float = 1.5
    maximum_gap_mm: float = 5.0
    plaque_seed: float = 1.5
    plaque_growth: float = 1.2
    blooming_mm: float = 1.0
    minimum_volume_mm3: float = 20.0
    far_wall: FarWallSettings = field(default_factory=FarWallSettings)


@dataclass(frozen=True)
class LabelSettings:
    """Hold the settings of the whole cleanup.

    Attributes
    ----------
    casting
        Rays that sample the CT.
    lumen
        Steps before and after calcium detection.
    calcium
        Calcium detection.
    """

    casting: CastingSettings = field(default_factory=CastingSettings)
    lumen: LumenSettings = field(default_factory=LumenSettings)
    calcium: CalciumSettings = field(default_factory=CalciumSettings)
