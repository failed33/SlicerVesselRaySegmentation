// The v6 Q16 ray sampling and seven patch input tensors;
// ray_patch_inference.inputs.reference_patch_inputs is the reference.
// Each invocation owns one complete ray, including its packed mask words.
// Output row i holds geometry row rayStart + i, so one upload serves every chunk.
struct PatchConfig {
    uint depth; uint height; uint width; uint rayCount;
    int cornerZ; int cornerY; int cornerX; float h0;
    uint rayStart;
};
struct RayGeometry {
    float originHU;
    int originZ; int originY; int originX;
    int stepZ; int stepY; int stepX;
};
// Three scalars preserve ONNX's 12-byte row stride. float3 arrays do not.
struct PackedZYX { float z; float y; float x; };

StructuredBuffer<PatchConfig> config;
StructuredBuffer<float> volume_zyx;
StructuredBuffer<RayGeometry> ray_geometry;
RWStructuredBuffer<float> ray_features;
RWStructuredBuffer<uint> ray_mask;
RWStructuredBuffer<PackedZYX> origin_zyx_norm;
RWStructuredBuffer<PackedZYX> direction_zyx_norm;
RWStructuredBuffer<uint2> voxel_indices;
RWStructuredBuffer<float> ray_hu;
RWStructuredBuffer<float> ct_patch;

static const uint PATCH_VOXELS = PATCH_SIZE * PATCH_SIZE * PATCH_SIZE;
#if FEATURE_COUNT != 2
#error Ray-patch inputs require normalized HU and position, in that order.
#endif
#include "rays.slang"

int3 patchCorner() { return int3(config[0].cornerZ, config[0].cornerY, config[0].cornerX); }
bool inPatch(int3 v) { return all(v >= 0) && all(v < int(PATCH_SIZE)); }
uint patchIndex(int3 v) {
    return uint(v.x) * PATCH_SIZE * PATCH_SIZE + uint(v.y) * PATCH_SIZE + uint(v.z);
}
float3 toFloat(int3 v) { return float3(v) / float(FIXED_POINT_SCALE); }
void writeMask(uint index, bool valid) {
    uint word = index / 4;
    if (index % 4 == 0) ray_mask[word] = 0;
    ray_mask[word] |= uint(valid) << ((index % 4) * 8);
}
void writeGeometry(uint ray, int3 originFP, int3 stepFP) {
    float3 relativeBase = float3((originFP >> 16) - patchCorner());
    float3 fraction = float3(originFP & 65535) / float(FIXED_POINT_SCALE);
    float3 origin = (relativeBase + fraction) / float(PATCH_SIZE);
    float3 direction = toFloat(stepFP) / float(PATCH_SIZE);
    origin_zyx_norm[ray] = { origin.x, origin.y, origin.z };
    direction_zyx_norm[ray] = { direction.x, direction.y, direction.z };
}
void buildRay(uint ray) {
    RayGeometry geometry = ray_geometry[config[0].rayStart + ray];
    int3 originFP = int3(geometry.originZ, geometry.originY, geometry.originX);
    int3 stepFP = int3(geometry.stepZ, geometry.stepY, geometry.stepX);
    float h0 = max(abs(geometry.originHU), 1.0);
    int3 corner = patchCorner();
    writeGeometry(ray, originFP, stepFP);
    uint validCount = 0;
    bool stopped = false;
    for (uint k = 0; k < RAY_LENGTH; ++k) {
        int3 posFP = RAY_SAMPLE_FP(originFP, stepFP, k);
        int3 voxel = roundVoxel(posFP);
        int3 local = voxel - corner;
        // Match training: rays keep their physical prefix up to the first volume
        // exit; only samples inside that prefix and the patch scatter.
        bool valid = !stopped && inVolume(voxel);
        uint sample = ray * RAY_LENGTH + k;
        float hu = valid ? sampleHU(posFP) : 0.0;
        ray_hu[sample] = hu;
        ray_features[sample * FEATURE_COUNT] = hu / h0;
        // Two all-ones words are the int64 index -1 of samples that do not scatter.
        voxel_indices[sample] = valid && inPatch(local) ? uint2(patchIndex(local), 0) : uint2(~0u, ~0u);
        writeMask(sample, valid);
        if (valid) validCount += 1;
        else stopped = true;
    }
    float lengthMinusOne = max(float(validCount) - 1.0, 1.0);
    for (uint k = 0; k < RAY_LENGTH; ++k) {
        uint sample = ray * RAY_LENGTH + k;
        ray_features[sample * FEATURE_COUNT + 1] = k < validCount ? float(k) / lengthMinusOne : 0.0;
    }
}
void buildPatch(uint index) {
    uint z = index / (PATCH_SIZE * PATCH_SIZE);
    uint rem = index - z * PATCH_SIZE * PATCH_SIZE;
    uint y = rem / PATCH_SIZE;
    uint x = rem - y * PATCH_SIZE;
    int3 voxel = patchCorner() + int3(z, y, x);
    float value = inVolume(voxel) ? volume_zyx[volumeIndex(voxel)] : 0.0;
    float h0 = config[0].h0;
    ct_patch[index] = h0 > 1.0e-6 ? value / h0 : value;
}
[shader("compute")]
// FIXME: undefined identifier 'WORKGROUP_SIZE'.(30015) and its complaining about 'PATCH_SIZE' being an undefined identifier.
[numthreads(WORKGROUP_SIZE, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint rays = config[0].rayCount;
    if (id.x < rays) { buildRay(id.x); return; }
    uint patchTask = id.x - rays;
    if (patchTask < PATCH_VOXELS) buildPatch(patchTask);
}
