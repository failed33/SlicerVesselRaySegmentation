# Vessel calcium cleanup

Turns a vessel label on a contrast CT into its contrast-filled lumen. The label edge moves to
the lumen, wall calcium and plaque leave the label, and so do the thin layers and fragments
that remain behind them.

```python
from vessel_calcium_cleanup import clean_label

cleaned = clean_label(ct_hu, label, centerlines_zyx, spacing_zyx, backend="cpu")
cleaned.mask  # Boolean lumen on the CT grid
cleaned.removed["calcium"]  # what each step removed
```

`label` is a Boolean mask, and `centerlines_zyx` holds one polyline per vessel branch in voxel
coordinates. `backend` selects the `vessel_rays` sampler that casts rays through the CT:
`"cpu"`, `"numba"` or `"cuda"`. The last two need the `numba` or `torch` extra of `vessel-rays`.

The package takes and returns NumPy arrays in ZYX order and leaves its inputs unchanged. It
does not extract centerlines or write files. It works only on the box around the label, so empty
space in a large CT adds almost no time.

`detect_calcium` takes the same arguments and returns only the mask of the calcium inside the
label.

## Steps

`removed` holds one mask per step, in this order. Together with `mask` they make up the label.

| Step | Removes |
| --- | --- |
| `edge` | Label border darker than half of the nearby lumen |
| `calcium` | Calcium, found by its HU, its shape and the HU rise along rays |
| `plaque` | Bright plaque and its blur at the vessel border |
| `far_wall` | One-voxel label behind wall calcium |
| `fragments` | Blurred shells and pieces below the minimum volume |
| `far_layer` | Thicker layers behind wall calcium |

## Settings

`LabelSettings()` holds the approved values: the rays (`casting`), the calcium detector
(`calcium`) and the thresholds of the other steps (`lumen`). They are plain frozen dataclasses
whose docstrings describe every field:

```python
from vessel_calcium_cleanup import LabelSettings, LumenSettings

settings = LabelSettings(lumen=LumenSettings(minimum_volume_mm3=10.0))
cleaned = clean_label(ct_hu, label, centerlines_zyx, spacing_zyx, settings, backend="cpu")
```

## Tests

From the repository root, on synthetic vessels:

```sh
uv run --frozen --package vessel-calcium-cleanup --group test pytest packages/vessel-calcium-cleanup/tests
```
