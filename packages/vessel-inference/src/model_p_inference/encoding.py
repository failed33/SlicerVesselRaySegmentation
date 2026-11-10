"""Encode a request's touched context tiles once into the resident atlas.

Per tile: the crop kernel cuts the encoder input from the resident CT, the context
session encodes it and the store kernel keeps the three level cores in the tile's
atlas slot. Crop input, levels, session and kernels exist only while encoding, so
encoding memory is bounded by one tile and resident memory by the touched tiles.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from typing import TYPE_CHECKING, Any

import numpy as np

from .constants import ATLAS, CONTEXT_INPUT, LEVELS, TILE_SLOTS
from .kernels import AtlasStoreKernel, ContextCropKernel
from .sessions import SessionBinder, Tensor, allocate

if TYPE_CHECKING:
    from vessel_rays.gpu_sampling import GpuDevice

    from .tiles import TileLayout


class ContextAtlas[Buffer]:
    """The encoded atlas levels and the region's slot grid, resident until ``close``."""

    def __init__(
        self,
        device: GpuDevice[Buffer],
        sessions: SessionBinder[Buffer, Any],
        context_graph: bytes,
        volume: Buffer,
        volume_shape: Sequence[int],
        layout: TileLayout,
    ) -> None:
        self.layout = layout
        with ExitStack() as resources:
            self.tensors: Mapping[str, Tensor[Buffer]] = {
                TILE_SLOTS: allocate(device, resources, layout.region_tiles, np.int32),
                **{
                    name: allocate(device, resources, layout.atlas_shape(level), np.float32)
                    for level, name in enumerate(ATLAS)
                },
            }
            slots = layout.slot_grid()
            device.upload(self.tensors[TILE_SLOTS].buffer, slots)
            _encode(device, sessions, context_graph, volume, volume_shape, layout, self.buffers)
            self._resources = resources.pop_all()

    @property
    def buffers(self) -> dict[str, Buffer]:
        return {name: tensor.buffer for name, tensor in self.tensors.items()}

    def close(self) -> None:
        self._resources.close()


def _encode[Buffer](
    device: GpuDevice[Buffer],
    sessions: SessionBinder[Buffer, Any],
    context_graph: bytes,
    volume: Buffer,
    volume_shape: Sequence[int],
    layout: TileLayout,
    atlas: Mapping[str, Buffer],
) -> None:
    """Fill every atlas slot, then wait so the encoding buffers are idle when released."""
    with ExitStack() as encoding:
        context = allocate(device, encoding, (1, 1, *layout.input_shape), np.float32)
        levels = {
            name: allocate(device, encoding, (1, layout.channels, *shape), np.float32)
            for name, shape in zip(LEVELS, layout.level_shapes, strict=True)
        }
        crop = ContextCropKernel(device, volume, volume_shape, context.buffer, layout.input_shape)
        encoding.callback(crop.close)
        store_buffers = {name: tensor.buffer for name, tensor in levels.items()} | dict(atlas)
        store = AtlasStoreKernel(device, store_buffers, layout)
        encoding.callback(store.close)
        session = sessions.bind(context_graph, {CONTEXT_INPUT: context}, levels)
        encoding.callback(session.close)
        # Config records stay referenced until the device synchronizes.
        records = []
        for slot in range(layout.slots):
            records.append(crop.dispatch(layout.input_lower(slot)))
            session.submit()
            records.extend(store.dispatch(slot))
        device.synchronize()
