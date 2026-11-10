// Raw HU profiles on the Q16 lattice; vessel_rays.sampling documents the contract.
// Each invocation samples one ray and pads its invalid suffix with 0 HU and index -1.
struct RawConfig { uint depth; uint height; uint width; uint rayCount; uint samples; };
struct RayLattice { int originZ; int originY; int originX; int stepZ; int stepY; int stepX; };

StructuredBuffer<RawConfig> config;
StructuredBuffer<float> volume_zyx;
StructuredBuffer<RayLattice> lattice;
RWStructuredBuffer<float> hu;
RWStructuredBuffer<int> voxel_indices;
RWStructuredBuffer<int> valid_lengths;

#include "rays.slang"

[shader("compute")]
[numthreads(WORKGROUP_SIZE, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint ray = id.x;
    if (ray >= config[0].rayCount) return;
    RayLattice row = lattice[ray];
    int3 originFP = int3(row.originZ, row.originY, row.originX);
    int3 stepFP = int3(row.stepZ, row.stepY, row.stepX);
    uint samples = config[0].samples;
    uint validCount = 0;
    for (; validCount < samples; ++validCount) {
        int3 posFP = RAY_SAMPLE_FP(originFP, stepFP, validCount);
        int3 voxel = roundVoxel(posFP);
        if (!inVolume(voxel)) break;
        hu[ray * samples + validCount] = sampleHU(posFP);
        voxel_indices[ray * samples + validCount] = int(volumeIndex(voxel));
    }
    valid_lengths[ray] = int(validCount);
    for (uint k = validCount; k < samples; ++k) {
        hu[ray * samples + k] = 0.0;
        voxel_indices[ray * samples + k] = -1;
    }
}
