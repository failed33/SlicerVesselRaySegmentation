// ModelP's CT context crop of one tile input from the resident CT;
// model_p_inference.context.crop_context is the reference. Invocations stride over
// the context, so any extent fits one dispatch within the workgroup limit.
struct ContextConfig {
    uint depth; uint height; uint width;
    int lowerZ; int lowerY; int lowerX;
    uint contextDepth; uint contextHeight; uint contextWidth;
    uint invocations;
};

StructuredBuffer<ContextConfig> config;
StructuredBuffer<float> volume_zyx;
RWStructuredBuffer<float> ct_context;

#include "rays.slang"

[shader("compute")]
[numthreads(WORKGROUP_SIZE, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    ContextConfig c = config[0];
    int3 lower = int3(c.lowerZ, c.lowerY, c.lowerX);
    uint plane = c.contextHeight * c.contextWidth;
    uint count = c.contextDepth * plane;
    for (uint index = id.x; index < count; index += c.invocations) {
        uint z = index / plane;
        uint rem = index - z * plane;
        uint y = rem / c.contextWidth;
        uint x = rem - y * c.contextWidth;
        // Edge voxels repeat beyond the CT, like training's clipped source indices.
        ct_context[index] = loadClamped(lower + int3(z, y, x)) / 1000.0;
    }
}
