"""Optional Torch raw sampling with explicit CPU/CUDA device ownership."""

from __future__ import annotations

import time

import numpy as np

from .lattice import validate_scale
from .sampling import (
    DEFAULT_MAX_RAYS,
    SampledProfiles,
    SamplerInfo,
    _validate_lattice,
    _validate_volume,
)


def interpolate_fixed(volume, positions, scale: int):
    """Keep integer floors/fractions separate before FP32 interpolation."""
    import torch

    floors = torch.div(positions, scale, rounding_mode="floor")
    fractions = (positions - floors * scale).float() / scale
    shape = torch.tensor(volume.shape, device=volume.device)
    low, high = floors.clamp_min(0).minimum(shape - 1), (floors + 1).clamp_min(0).minimum(shape - 1)
    z, y, x = (fractions[..., axis] for axis in range(3))
    planes = []
    for plane in (low[..., 0], high[..., 0]):
        rows = []
        for row in (low[..., 1], high[..., 1]):
            left = volume[plane, row, low[..., 2]]
            right = volume[plane, row, high[..., 2]]
            rows.append(left * (1 - x) + right * x)
        planes.append(rows[0] * (1 - y) + rows[1] * y)
    return planes[0] * (1 - z) + planes[1] * z


class TorchRawProfileSampler:
    """Own one CT upload and bounded sampling on an explicitly selected device."""

    def __init__(
        self,
        volume: np.ndarray,
        max_rays: int = DEFAULT_MAX_RAYS,
        *,
        scale: int,
        device: str = "cuda",
    ) -> None:
        import torch

        _validate_volume(volume, max_rays)
        validate_scale(scale)
        self._scale = scale
        self._device = _torch_device(device)
        self._volume: torch.Tensor | None = torch.as_tensor(
            np.ascontiguousarray(volume), dtype=torch.float32, device=self._device
        )
        self._shape, self._capacity = volume.shape, max_rays
        cuda = self._device.type == "cuda"
        self.info = SamplerInfo(
            "cuda" if cuda else "torch_cpu",
            int(cuda),
            str(self._device),
            torch.cuda.get_device_name(self._device) if cuda else "CPU",
            "explicit_cuda_no_fallback" if cuda else "explicit_torch_cpu",
        )

    def sample(self, lattice: np.ndarray, length: int) -> SampledProfiles:
        import torch

        if self._volume is None:
            raise RuntimeError("Raw sampler is closed")
        _validate_lattice(lattice, length, self._capacity)
        started = time.perf_counter()
        with torch.inference_mode():
            rays = torch.as_tensor(lattice.astype(np.int64), device=self._device)
            offsets = torch.arange(1, length + 1, device=self._device)[None, :, None]
            positions = rays[:, None, :3] + offsets * rays[:, None, 3:]
            voxels = round_fixed(positions, self._scale)
            shape = torch.tensor(self._shape, device=self._device)
            inside = ((voxels >= 0) & (voxels < shape)).all(-1)
            valid = inside.long().cumprod(1).bool()
            lengths = valid.sum(1)
            indices = (voxels[..., 0] * shape[1] + voxels[..., 1]) * shape[2] + voxels[..., 2]
            indices = indices.masked_fill(~valid, -1)
            hu = interpolate_fixed(self._volume, positions, self._scale).masked_fill(~valid, 0)
            arrays = hu.cpu().numpy(), indices.cpu().numpy(), lengths.cpu().numpy()
        return SampledProfiles(
            *arrays, {"sampling_wall": time.perf_counter() - started}, self._shape
        )

    def close(self) -> None:
        self._volume = None


def round_fixed(positions, scale: int):
    """Round fixed-point tensor coordinates to integer voxels using half-to-even."""
    import torch

    quotient = torch.div(positions, scale, rounding_mode="floor")
    remainder = positions.remainder(scale)
    return (
        quotient
        + ((remainder > scale // 2) | ((remainder == scale // 2) & ((quotient & 1) != 0))).long()
    )


def _torch_device(device: str):
    import torch

    selected = torch.device(device)
    if selected.type not in {"cpu", "cuda"}:
        raise ValueError("Torch raw sampler supports explicit CPU or CUDA devices")
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA raw sampling requested but CUDA is unavailable")
    return selected
