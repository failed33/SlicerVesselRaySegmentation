// Q16 ray lattice sampling; vessel_rays.sampling.CpuRawProfileSampler is the reference.
// Kernels include this file textually, so their generated code equals inlined source.
// The includer declares `StructuredBuffer<float> volume_zyx` and `config`, whose
// element has uint depth, height and width fields.
// FIXED_POINT_SCALE is vessel_rays.geometry's, passed by compile_shaders.py. Shifts
// by 16 and masks of 65535, here and in including kernels, are its floor and
// fraction; this guard is the one place that ties them to the scale.
#if FIXED_POINT_SCALE != 65536
#error Ray sampling requires the Q16 lattice.
#endif

// Sample k lies k + 1 steps beyond the unsampled origin. A ray is valid up to its
// first sample whose rounded voxel leaves the volume, even if later samples re-enter.
// A macro keeps the including kernels' generated code identical to an inlined loop.
#define RAY_SAMPLE_FP(originFP, stepFP, k) ((originFP) + (stepFP) * int((k) + 1))

int3 dimensions() { return int3(config[0].depth, config[0].height, config[0].width); }
bool inVolume(int3 v) { return all(v >= 0) && all(v < dimensions()); }
uint volumeIndex(int3 v) {
    return uint(v.x) * config[0].height * config[0].width + uint(v.y) * config[0].width + uint(v.z);
}
int roundFixed(int value) {
    // Arithmetic shift is floor; low bits are the nonnegative Q16 fraction.
    // Avoid signed division/remainder lowering differences on negative borders.
    int quotient = value >> 16;
    int remainder = value & 65535;
    int half = FIXED_POINT_SCALE / 2;
    if (remainder < half) return quotient;
    if (remainder > half) return quotient + 1;
    return ((quotient & 1) == 0) ? quotient : quotient + 1;
}
int3 roundVoxel(int3 v) { return int3(roundFixed(v.x), roundFixed(v.y), roundFixed(v.z)); }
float loadClamped(int3 v) { return volume_zyx[volumeIndex(clamp(v, 0, dimensions() - 1))]; }
// Trilinear HU with nearest-edge extension, like SciPy's order-1 "nearest" mode.
float sampleHU(int3 posFP) {
    // Split before conversion: float32 whole coordinates lose low Q16 bits
    // above voxel 256, changing interpolation even though scatter stays exact.
    int3 lo = posFP >> 16;
    float3 fraction = float3(posFP & 65535) / float(FIXED_POINT_SCALE);
    float c00 = lerp(loadClamped(lo), loadClamped(lo + int3(0, 0, 1)), fraction.z);
    float c01 = lerp(loadClamped(lo + int3(0, 1, 0)), loadClamped(lo + int3(0, 1, 1)), fraction.z);
    float c10 = lerp(loadClamped(lo + int3(1, 0, 0)), loadClamped(lo + int3(1, 0, 1)), fraction.z);
    float c11 = lerp(loadClamped(lo + int3(1, 1, 0)), loadClamped(lo + int3(1, 1, 1)), fraction.z);
    float c0 = lerp(c00, c01, fraction.y);
    float c1 = lerp(c10, c11, fraction.y);
    return lerp(c0, c1, fraction.x);
}
