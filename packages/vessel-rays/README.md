# Vessel rays

Casts rays from vessel centerlines through a CT and samples its HU along them. The base
package needs only NumPy and SciPy.

```python
from contextlib import closing

from vessel_rays.branches import compute_branch_volume
from vessel_rays.geometry import FIXED_POINT_SCALE
from vessel_rays.origins import iter_origin_chunks, plan_origins
from vessel_rays.sampling import make_sampler

branches = compute_branch_volume(mask, centerlines, spacing_zyx)
plan = plan_origins(ct, mask, branches, centerlines, spacing_zyx, sample_spacing_mm=1.0)
with closing(make_sampler(ct, 4096, "cpu", scale=FIXED_POINT_SCALE)) as sampler:
    for rays in iter_origin_chunks(plan.origins, spacing_zyx, num_rays=1024, step_mm=0.25):
        profiles = sampler.sample(rays.lattice, length=120)
```

| Module | Contents |
| --- | --- |
| `branches` | Nearest centerline of every mask voxel, and the box around a mask |
| `polylines` | Points and tangents along a centerline at a physical spacing, both ends included |
| `origins` | Ray origins on each centerline inside its own branch, and their rays in chunks |
| `directions` | Evenly spread directions, and those most perpendicular to a tangent |
| `lattice` | Fixed-point coordinates, their rounding to voxels and to positions in a patch |
| `sampling` | Samplers, their result and `make_sampler` |
| `gpu_sampling` | Sampler on a caller-owned GPU device |
| `shaders` | The Slang ray sampling source and its generated kernels |

## Sampling

Coordinates are in ZYX order. A lattice row holds an int32 origin and step,
`(origin_z, origin_y, origin_x, step_z, step_y, step_x)`, in units of `1 / scale` voxel.
Sample `i` lies at `origin + (i + 1) * step`; its voxel follows from rounding half to even.

A ray ends at its first sample outside the volume. `SampledProfiles` returns the trilinear HU,
the flat voxel index and the number of valid samples per ray. Beyond that number HU is zero
and the index is -1. Voxels and lengths are the same for every sampler.

| Sampler | Needs | Notes |
| --- | --- | --- |
| `"cpu"` | | SciPy reference |
| `"numba"` | `numba` extra | HU equal to the reference; the first call compiles |
| `"cuda"` | `torch` extra | HU in float32 on a CUDA device |
| `GpuRawProfileSampler` | A `GpuDevice` such as `vessel-gpu`'s `DawnHost` or `CudaHost` | Slang kernel, Q16 only |

Samplers borrow the CT, so keep it unchanged until `close`. The backend is never switched
silently: a missing extra raises. Numba runs batches of 1,024 rays or more on up to four
threads.

```python
from dawn_ort import DawnHost
from vessel_rays.gpu_sampling import GpuRawProfileSampler

with closing(DawnHost(assets / "webgpu.py")) as device:
    with closing(GpuRawProfileSampler(device, ct, 4096, scale=FIXED_POINT_SCALE)) as sampler:
        profiles = sampler.sample(lattice, length=120)
```

## Build and test

From the repository root:

```sh
uv build packages/vessel-rays --out-dir build/backend/dist
uv run --frozen --package vessel-rays --all-extras --group test pytest packages/vessel-rays/tests
```
