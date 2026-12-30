# Vessel calcium cleanup

Turns a CTA vessel label into its contrast-filled lumen. The label edge moves to the
lumen, wall calcium and plaque leave the label, and so do the thin layers and fragments
that remain behind them.

```python
from vessel_calcium_cleanup import clean_label

cleaned = clean_label(volume_hu, label, centerlines_zyx, spacing_zyx, backend="cpu")
cleaned.mask                   # Boolean lumen on the input grid
cleaned.removed["calcium"]     # what each step removed
```

`centerlines_zyx` holds one polyline per vessel branch in voxel coordinates. `backend`
selects the `vessel_rays` sampler that casts the evidence rays: `"cpu"`, `"numba"` or
`"cuda"`. The last two need the `numba` or `torch` extra of `vessel-rays`.

The package takes and returns NumPy arrays in ZYX order. It does not extract centerlines or
write files.

## Steps

`clean_label` composes these public functions. Pipelines that store intermediate results
call them directly, in this order:

| Step in `removed` | Function | Removes |
| --- | --- | --- |
| `edge` | `vessel_contrast`, `peel_edge` | Label border darker than half of the nearby lumen |
| `calcium` | `cast_rays`, `remove_calcium` | Calcium supported by ray, shape and HU evidence |
| `plaque` | `remove_plaque` | Bright plaque and its blur at the vessel border |
| `far_wall` | `remove_far_wall` | One-voxel label behind wall calcium |
| `fragments` | `remove_fragments` | Blurred shells and pieces below the minimum volume |
| `far_layer` | `remove_far_layer` | Thicker layers behind wall calcium |

`remove_calcium` needs the branch owner of each label voxel, from
`vessel_rays.branches.compute_branch_volume`. The function docstrings describe every
argument, and [`tests/test_label.py`](tests/test_label.py) runs the steps one by one.

## Settings

`LabelRecipe()` holds the approved settings: the ray geometry (`CastingConfig`), the
calcium detector (`CleanupRecipe`, from the bundled `reviewed_v1.json`) and the thresholds
of the other steps (`LumenRecipe`). Change them with `dataclasses.replace`:

```python
from dataclasses import replace
from vessel_calcium_cleanup import LabelRecipe

recipe = LabelRecipe()
recipe = replace(recipe, lumen=replace(recipe.lumen, minimum_volume_mm3=10.0))
```

Use `load_recipe()` rather than `CleanupRecipe()` for the detector; the plain constructor
holds generic defaults. `from_record` reads and checks a complete detector recipe.

## Tests

From the repository root:

```sh
uv run --frozen --package vessel-calcium-cleanup --group test pytest --benchmark-disable packages/vessel-calcium-cleanup/tests
```

All inputs are synthetic. The arrays in `tests/fixtures` are cylinders with bright boxes;
`test_frozen_cleanup.py` rebuilds them and checks the detector's stored results.
Replace `--benchmark-disable` with `--benchmark-enable` to time single functions.
