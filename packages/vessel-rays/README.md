# Vessel rays

`vessel-rays` owns fixed-point lattices, directions, physical polyline sampling
and raw volume measurements. Import `vessel_rays` directly instead of using model
modules for shared numerics. The base wheel requires NumPy/SciPy; the `torch`
extra adds the optional Torch CPU/CUDA sampler. Neither path imports model execution.
The package also owns the shared Slang ray sampling source and the generated
raw-profile kernel, loaded by `vessel_rays.shaders` without a runtime compiler.

```python
from contextlib import closing
from vessel_rays.sampling import CpuRawProfileSampler

with closing(CpuRawProfileSampler(volume_zyx, scale=65536)) as sampler:
    profiles = sampler.sample(lattice, length=120)
```

Lattice rows are int32 `(origin_z, origin_y, origin_x, step_z, step_y, step_x)`.
Positions use int64 arithmetic and start one step beyond the origin. Results
contain raw HU, voxel indices and valid lengths; invalid suffixes use HU zero
and index -1. Callers supply scale and sample count. Polyline origins lie at most
the given spacing apart in physical arclength, including both endpoints.
`lattice.ray_lattice` builds every origin's Q16 rows, `lattice.inside_volume` is the
origin admission test on rounded voxels, `geometry.MIN_RAY_SAMPLES` is the shortest
kept ray and `lattice.patch_voxel_indices` maps samples into a patch with -1 when
they do not scatter. Datasets and serving share these definitions. Models and
datasets retain ownership of normalization and labels.

`branches.compute_branch_volume` assigns every mask voxel to its nearest centerline.
`origins.plan_origins` selects the centerline samples that their own branch owns, and
`origins.iter_origin_chunks` expands them into bounded lattice chunks for a sampler:

```python
from vessel_rays.branches import compute_branch_volume
from vessel_rays.origins import iter_origin_chunks, plan_origins

owners = compute_branch_volume(mask, paths, spacing_zyx)
plan = plan_origins(volume, mask, owners, paths, spacing_zyx, sample_spacing_mm=1.0)
for rays in iter_origin_chunks(plan.origins, spacing_zyx, num_rays=1024, step_mm=0.25):
    profiles = sampler.sample(rays.lattice, length=120)
```

Install the optional `numba` extra and explicitly select `backend="numba"`
in `make_sampler` for fused CPU sampling. It borrows the CT, stops at the first
volume exit and preserves the SciPy reference's interpolation order, float32 HU,
integer half-even indices and suffix padding. It does not impose the ModelO
patch boundary or its fixed sample count.

```python
from vessel_rays.sampling import make_sampler

with closing(make_sampler(volume_zyx, 4096, "numba", scale=65536)) as sampler:
    profiles = sampler.sample(lattice, length=120)
```

Compilation is lazy per dtype/layout and serial/parallel signature; measure its
first call separately from warm calls. Strict math disables `fastmath`, and
`cache=False` avoids compiler artifacts on disk. The class accepts `workers`
(default four, capped by Numba's configured maximum); batches below 1,024 rays
run serially. Parallel submissions are serialized across sampler instances to
support Numba's workqueue threading layer, and the caller's thread mask is
restored on success or failure. Serial calls release the GIL. CPU and CUDA
selection remain explicit; missing optional dependencies raise at selection.

`GpuRawProfileSampler` runs the same contract with the Slang kernel in
`vessel_rays/webgpu/raw_profiles.slang` on a caller-owned device that satisfies
`vessel_rays.gpu_sampling.GpuDevice`, such as `vessel-gpu`'s `DawnHost` or
`CudaHost`. It uploads the CT once, keeps capacity-sized outputs per sample
count and releases both on `close`; the caller closes the device afterwards. Voxel
indices and valid lengths equal the SciPy reference; HU is float32 interpolation.
The kernel implements the Q16 lattice only and evaluates positions in int32. The
`make_sampler` backend names are unchanged: `"cuda"` remains the Torch sampler.

```python
from dawn_ort import DawnHost
from vessel_rays.gpu_sampling import GpuRawProfileSampler

with closing(DawnHost(assets / "webgpu.py")) as device:
    with closing(GpuRawProfileSampler(device, volume_zyx, 4096, scale=65536)) as sampler:
        profiles = sampler.sample(lattice, length=120)
```

## Build and test

From the repository root:

```sh
uv build packages/vessel-rays --out-dir build/backend/dist
uv run --frozen --package vessel-rays --all-extras --group test pytest packages/vessel-rays/tests
```
