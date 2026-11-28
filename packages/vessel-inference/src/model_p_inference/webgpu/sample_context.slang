// ModelP's context features at the rays' sample positions, read from the tiled
// atlas; model_p_inference.atlas.sample_atlas is the reference. Each invocation
// owns one sample of one ray in a grid-stride loop. Chunk row i reads geometry row
// rayStart + i and the ray mask the patch kernel wrote for the same chunk.
struct SampleConfig {
    uint rayStart; uint rayCount;
    int regionZ; int regionY; int regionX;
    uint tilesZ; uint tilesY; uint tilesX;
    uint tileCore; uint channels;
    uint stride1Z; uint stride1Y; uint stride1X;
    uint stride2Z; uint stride2Y; uint stride2X;
    uint invocations;
};
// ray_patch_inference.inputs.pack_ray_geometry's row.
struct RayGeometry {
    float originHU;
    int originZ; int originY; int originX;
    int stepZ; int stepY; int stepX;
};

StructuredBuffer<SampleConfig> config;
StructuredBuffer<RayGeometry> ray_geometry;
StructuredBuffer<uint> ray_mask;
StructuredBuffer<int> tile_slots;
StructuredBuffer<float> atlas0;
StructuredBuffer<float> atlas1;
StructuredBuffer<float> atlas2;
RWStructuredBuffer<float> context_features;

#include "ray_lattice.slang"

static const uint LEVEL_COUNT = 3;

// Floor division by a positive divisor; WGSL and CUDA truncate toward zero.
int floorDiv(int value, int divisor) {
    int quotient = value / divisor;
    return quotient * divisor > value ? quotient - 1 : quotient;
}
int3 floorDiv3(int3 value, int3 divisor) {
    return int3(floorDiv(value.x, divisor.x), floorDiv(value.y, divisor.y), floorDiv(value.z, divisor.z));
}
float atlasValue(uint level, uint index) {
    if (level == 0) return atlas0[index];
    if (level == 1) return atlas1[index];
    return atlas2[index];
}
// Trilinear grid_sample with zero padding over one level of the atlas. offset is
// the sample's integer voxel from the region corner and fraction its Q16 part.
void sampleLevel(uint level, int3 stride, int3 offset, float3 fraction, uint output) {
    SampleConfig c = config[0];
    int3 tiles = int3(c.tilesZ, c.tilesY, c.tilesX);
    int3 cores = int3(c.tileCore) / stride;
    int coreSize = cores.x * cores.y * cores.z;
    int3 base = floorDiv3(offset, stride);
    float3 upper = (float3(offset - base * stride) + fraction) / float3(stride);
    // Absent corners keep index -1 and contribute nothing.
    int indices[8];
    float weights[8];
    for (int corner = 0; corner < 8; ++corner) {
        int3 bit = int3((corner >> 2) & 1, (corner >> 1) & 1, corner & 1);
        int3 cell = base + bit;
        int3 tile = floorDiv3(cell, cores);
        int3 local = cell - tile * cores;
        int slot = -1;
        if (all(tile >= 0) && all(tile < tiles)) {
            slot = tile_slots[(tile.x * tiles.y + tile.y) * tiles.z + tile.z];
        }
        indices[corner] = slot < 0 ? -1
            : slot * int(c.channels) * coreSize + (local.x * cores.y + local.y) * cores.z + local.z;
        float3 weight = float3(bit) * upper + float3(1 - bit) * (1.0 - upper);
        weights[corner] = weight.x * weight.y * weight.z;
    }
    for (uint channel = 0; channel < c.channels; ++channel) {
        float total = 0.0;
        for (int corner = 0; corner < 8; ++corner) {
            if (indices[corner] >= 0) {
                total += weights[corner] * atlasValue(level, uint(indices[corner] + int(channel) * coreSize));
            }
        }
        context_features[output + channel * RAY_LENGTH] = total;
    }
}

[shader("compute")]
[numthreads(WORKGROUP_SIZE, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    SampleConfig c = config[0];
    uint count = c.rayCount * RAY_LENGTH;
    int3 strides[LEVEL_COUNT] = {
        int3(1, 1, 1),
        int3(c.stride1Z, c.stride1Y, c.stride1X),
        int3(c.stride2Z, c.stride2Y, c.stride2X),
    };
    for (uint sample = id.x; sample < count; sample += c.invocations) {
        uint ray = sample / RAY_LENGTH;
        uint k = sample - ray * RAY_LENGTH;
        uint first = ray * LEVEL_COUNT * c.channels * RAY_LENGTH + k;
        // The patch kernel packs four bool bytes per mask word.
        bool valid = ((ray_mask[sample / 4] >> ((sample % 4) * 8)) & 255u) != 0;
        if (!valid) {
            for (uint channel = 0; channel < LEVEL_COUNT * c.channels; ++channel) {
                context_features[first + channel * RAY_LENGTH] = 0.0;
            }
            continue;
        }
        RayGeometry geometry = ray_geometry[c.rayStart + ray];
        int3 originFP = int3(geometry.originZ, geometry.originY, geometry.originX);
        int3 stepFP = int3(geometry.stepZ, geometry.stepY, geometry.stepX);
        int3 positionFP = RAY_SAMPLE_FP(originFP, stepFP, k);
        int3 offset = (positionFP >> 16) - int3(c.regionZ, c.regionY, c.regionX);
        float3 fraction = float3(positionFP & 65535) / float(FIXED_POINT_SCALE);
        for (uint level = 0; level < LEVEL_COUNT; ++level) {
            sampleLevel(level, strides[level], offset, fraction, first + level * c.channels * RAY_LENGTH);
        }
    }
}
