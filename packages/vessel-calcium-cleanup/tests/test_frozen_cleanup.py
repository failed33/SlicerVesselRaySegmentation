"""Fixtures captured from the existing implementation before library extraction."""

from __future__ import annotations

import hashlib
import inspect
import json
from collections.abc import Callable
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest
from vessel_calcium_cleanup import (
    RaySamples,
    SourceVolume,
    cleanup,
    load_recipe,
    read_ray_samples,
)
from vessel_calcium_cleanup._fusion import fuse_source_evidence
from vessel_calcium_cleanup._sampling import SourceRays
from vessel_calcium_cleanup._source import collect_source_evidence
from vessel_rays.sampling import CpuRawProfileSampler

FIXTURES = Path(__file__).parent / "fixtures"
MANIFEST = json.loads((FIXTURES / "manifest.json").read_text())


def test_supported_python_api_and_result_contract() -> None:
    import vessel_calcium_cleanup as library

    assert set(library.__all__) == {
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
    }
    parameters = inspect.signature(library.cleanup).parameters
    assert tuple(parameters) == ("source", "rays", "recipe")
    assert parameters["recipe"].kind is inspect.Parameter.KEYWORD_ONLY
    assert parameters["recipe"].default is inspect.Parameter.empty
    for name, names in {
        "load_recipe": ("path",),
        "from_record": ("payload",),
        "read_ray_samples": ("archive",),
    }.items():
        assert tuple(inspect.signature(getattr(library, name)).parameters) == names
    assert tuple(field.name for field in fields(library.SourceVolume)) == (
        "hu",
        "foreground",
        "owners",
        "spacing_zyx",
    )
    assert tuple(field.name for field in fields(library.RaySamples)) == (
        "origins_zyx_fixed",
        "steps_zyx_fixed",
        "offsets",
        "hu",
        "positive_prefix",
        "owners",
        "origin_hu",
        "scale",
    )
    assert tuple(field.name for field in fields(library.CleanupResult)) == (
        "corrected",
        "removal",
        "evidence",
    )


@pytest.fixture(params=list(MANIFEST["cases"]))
def frozen(request: pytest.FixtureRequest) -> dict[str, np.ndarray]:
    record = MANIFEST["cases"][request.param]
    path = FIXTURES / record["file"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
    with np.load(path, allow_pickle=False) as arrays:
        return dict(arrays)


BRIGHT_BOXES = {
    "bright_wall": np.s_[12:36, 11:16, 17:23],
    "owner_tile_seam": np.s_[18:34, 11:16, 17:23],
    "anisotropic_wall": np.s_[12:36, 11:16, 17:23],
    "thin_sheet_abstention": np.s_[12:36, 15:22, 24:25],
    "thin_wire": np.s_[12:36, 18:19, 24:25],
}


@pytest.mark.parametrize("name", MANIFEST["cases"])
def test_frozen_inputs_are_a_synthetic_cylinder_with_a_bright_box(name: str) -> None:
    thick = name == "anisotropic_wall"
    z, y, x = np.indices((52, 36, 36))
    vessel = np.hypot(y - 18, x - 18) <= 8
    hu = np.where(vessel, 320, 40).astype(np.float32)
    if name in BRIGHT_BOXES:
        hu[BRIGHT_BOXES[name]] = 700 if thick else 900
    owners = np.where(vessel & (z >= 2), 0, -1)
    if name == "owner_tile_seam":
        owners[(owners == 0) & (z >= 25)] = 1

    # Four axis-aligned rays leave every origin.
    origins = np.array(
        [(level, row, 18) for level in range(3, 50, 2) for row in (16, 18, 20)], np.float64
    ).repeat(4, axis=0)
    origins[:4, 2] = 18.5
    steps = np.tile([(0, 0.25, 0), (0, -0.25, 0), (0, 0, 0.25), (0, 0, -0.25)], (72, 1))
    lattice = np.rint(np.hstack([origins, steps]) * 65536).astype(np.int32)
    sampled = CpuRawProfileSampler(hu, len(lattice), scale=65536).sample(lattice, 48)
    branches = owners[tuple(np.rint(origins).astype(int).T)]
    owned = owners.ravel()[sampled.voxel_indices] == branches[:, None]

    expected = {
        "hu_zyx": hu,
        "foreground": vessel,
        "owners": owners,
        "spacing_zyx": (3.0 if thick else 1.0, 0.5, 0.5),
        "offsets": np.arange(289) * 48,
        "ray_origin_zyx_fp": lattice[:, :3],
        "ray_step_zyx_fp": lattice[:, 3:],
        "ray_branch_idx": branches,
        "ray_origin_hu": np.full(288, 320),
        "hu_flat": sampled.hu.ravel(),
        "ray_lattice_scale": 65536,
        "gt_flat": np.logical_and.accumulate(owned, axis=1).ravel(),
    }
    with np.load(FIXTURES / MANIFEST["cases"][name]["file"], allow_pickle=False) as frozen:
        inputs = {key for key in frozen.files if not key.startswith("expected_")}
        assert inputs == set(expected)
        for key, value in expected.items():
            np.testing.assert_array_equal(frozen[key], value)


def test_whole_source_api_matches_frozen_masks_without_mutating_inputs(frozen: dict) -> None:
    before = {key: value.copy() for key, value in frozen.items()}
    source = SourceVolume(
        frozen["hu_zyx"], frozen["foreground"], frozen["owners"], frozen["spacing_zyx"]
    )
    result = cleanup(source, read_ray_samples(frozen), recipe=load_recipe())
    np.testing.assert_array_equal(result.removal, frozen["expected_removal"])
    np.testing.assert_array_equal(result.corrected, frozen["expected_corrected"])
    assert not np.shares_memory(result.corrected, source.foreground)
    assert not (result.removal & ~source.foreground).any()
    assert not (result.removal & (source.owners < 0)).any()
    assert result.evidence.removed_voxels == int(frozen["expected_removal"].sum())
    for key, value in before.items():
        np.testing.assert_array_equal(frozen[key], value)


def test_intermediate_evidence_and_global_fusion_match_frozen_source(frozen: dict) -> None:
    recipe = load_recipe()
    source = SourceVolume(
        frozen["hu_zyx"], frozen["foreground"], frozen["owners"], frozen["spacing_zyx"]
    )
    evidence = collect_source_evidence(
        source, SourceRays(read_ray_samples(frozen), source.spacing_zyx), recipe
    )
    np.testing.assert_array_equal(evidence.flags, frozen["expected_flags"])
    np.testing.assert_array_equal(evidence.reference_hu, frozen["expected_reference_hu"])
    from vessel_calcium_cleanup._types import EVIDENCE_BITS

    for name, bit in EVIDENCE_BITS.items():
        assert evidence.coverage[name] == int(np.count_nonzero(evidence.flags & bit))
    assert evidence.coverage["owned_foreground"] == int(np.count_nonzero(source.owners >= 0))
    removal = fuse_source_evidence(source, evidence, recipe.algorithm).removal
    np.testing.assert_array_equal(removal, frozen["expected_removal"])


def test_reviewed_recipe_freezes_effective_algorithm_and_application_settings() -> None:
    recipe = load_recipe()
    actual = recipe.to_dict()
    assert actual["algorithm"] == MANIFEST["effective_algorithm"]
    assert actual["sampling"] == MANIFEST["sampling"]
    assert recipe.algorithm.graph_anchor_voxels == 4
    assert recipe.sampling.core_mm == 20
    assert recipe.sampling.context_mm == 40
    assert recipe.sampling.rays_per_owner_core == 128


def test_recipe_round_trip_and_unknown_schema(tmp_path: Path) -> None:
    path = tmp_path / "recipe.json"
    recipe = load_recipe()
    path.write_text(json.dumps(recipe.to_dict()))
    assert load_recipe(path) == recipe
    payload = recipe.to_dict()
    payload["schema_version"] = 99
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="schema"):
        load_recipe(path)


def test_native_grid_contract_rejects_misaligned_ownership() -> None:
    with pytest.raises(ValueError, match="Owned voxels"):
        SourceVolume(
            np.zeros((2, 3, 4)), np.zeros((2, 3, 4), bool), np.zeros((2, 3, 4), int), np.ones(3)
        )


def test_fixture_inventory_covers_changes_and_deliberate_abstention() -> None:
    counts = {name: record["removed_voxels"] for name, record in MANIFEST["cases"].items()}
    assert counts == {
        "uniform_lumen": 0,
        "bright_wall": 696,
        "owner_tile_seam": 435,
        "anisotropic_wall": 696,
        "thin_sheet_abstention": 0,
        "thin_wire": 0,
    }


def test_missing_ray_support_abstains_without_erasing_foreground() -> None:
    with np.load(FIXTURES / "uniform_lumen.npz", allow_pickle=False) as arrays:
        source = SourceVolume(
            arrays["hu_zyx"], arrays["foreground"], arrays["owners"], arrays["spacing_zyx"]
        )
    rays = RaySamples(
        np.empty((0, 3), np.int32),
        np.empty((0, 3), np.int32),
        np.zeros(1, np.int64),
        np.empty(0, np.float32),
        np.empty(0, bool),
        np.empty(0, np.int32),
        np.empty(0, np.float32),
    )
    result = cleanup(source, rays, recipe=load_recipe())
    assert not result.removal.any()
    np.testing.assert_array_equal(result.corrected, source.foreground)
    assert result.evidence.coverage["distribution_unknown"] == int((source.owners >= 0).sum())


def test_filled_sheet_support_does_not_accept_a_one_voxel_wire() -> None:
    from vessel_calcium_cleanup._surfaces import coherent_surface_support

    y, x = np.meshgrid(np.arange(5), np.arange(5), indexing="ij")
    sheet = np.column_stack((np.zeros(25, int), y.ravel(), x.ravel()))
    wire = np.column_stack((np.zeros(25, int), np.zeros(25, int), np.arange(25)))
    results = []
    for coordinates in (sheet, wire):
        results.append(coherent_surface_support(coordinates, np.ones(3)))
    assert results[0].sum() >= 9
    assert not results[1].any()


def test_regional_rise_does_not_require_a_falling_tail() -> None:
    from vessel_calcium_cleanup._rays import RegionalOnset, propose_regional_onset
    from vessel_calcium_cleanup._types import PreparedRay

    profile = PreparedRay(
        hu=np.asarray([320.0] * 8 + [900.0] * 32),
        voxels=np.zeros((40, 3), int),
        inside=np.ones(40, bool),
        gt_exit=24,
        origin=(0, 0, 0),
        origin_inside=True,
        origin_hu=320.0,
    )
    lumen = np.arange(40) < 8
    component = (np.arange(40) >= 8) & (np.arange(40) < 24)
    proposal = propose_regional_onset(
        profile,
        reference_hu=320.0,
        lumen=lumen,
        material=component,
        config=load_recipe().algorithm.rays,
    )
    assert isinstance(proposal, RegionalOnset)
    assert proposal.interval[0] == 8
    assert proposal.interval == (8, 24)


@pytest.mark.parametrize(
    "mutation", ["partial", "missing", "unknown", "boolean", "fractional", "null"]
)
def test_recipe_rejects_incomplete_or_mistyped_records(mutation: str) -> None:
    from vessel_calcium_cleanup import from_record

    record = load_recipe().to_dict()
    if mutation == "partial":
        record = record["algorithm"]
    elif mutation == "missing":
        del record["algorithm"]["graph"]["min_mad"]
    elif mutation == "unknown":
        record["extra"] = 1
    elif mutation == "boolean":
        record["sampling"]["core_mm"] = True
    elif mutation == "fractional":
        record["sampling"]["rays_per_owner_core"] = 1.5
    else:
        record["algorithm"] = None
    with pytest.raises(ValueError):
        from_record(record)


@pytest.mark.parametrize(
    "text", ['{"schema_version": 1, "schema_version": 1}', '{"schema_version": NaN}']
)
def test_recipe_rejects_ambiguous_json(tmp_path: Path, text: str) -> None:
    path = tmp_path / "recipe.json"
    path.write_text(text)
    with pytest.raises(ValueError):
        load_recipe(path)


def test_python_execution_requires_explicit_recipe() -> None:
    # Untyped callers reach the runtime check that the static signature already enforces.
    untyped_cleanup: Callable[..., object] = cleanup
    with pytest.raises(TypeError, match="recipe"):
        untyped_cleanup(None, None)


def test_entirely_unowned_foreground_is_preserved() -> None:
    with np.load(FIXTURES / "bright_wall.npz", allow_pickle=False) as arrays:
        source = SourceVolume(
            arrays["hu_zyx"],
            arrays["foreground"],
            np.full(arrays["owners"].shape, -1, np.int16),
            arrays["spacing_zyx"],
        )
        result = cleanup(source, read_ray_samples(arrays), recipe=load_recipe())
    np.testing.assert_array_equal(result.corrected, source.foreground)
    assert not result.removal.any()
    assert result.evidence.coverage["owned_foreground"] == 0
    assert result.evidence.unowned_foreground_preserved == int(source.foreground.sum())
