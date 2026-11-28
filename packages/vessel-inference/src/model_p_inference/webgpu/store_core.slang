// Copy the kept core of one encoder level of one tile into its atlas slot;
// model_p_inference.atlas.build_atlas is the reference. The level grid is the
// context session's [1, channels, levelDepth, levelHeight, levelWidth] output; the
// core starts offset voxels in on each axis. Invocations stride over the slot.
struct StoreConfig {
    uint channels;
    uint levelDepth; uint levelHeight; uint levelWidth;
    uint coreDepth; uint coreHeight; uint coreWidth;
    uint offsetZ; uint offsetY; uint offsetX;
    uint slot; uint invocations;
};

StructuredBuffer<StoreConfig> config;
StructuredBuffer<float> level;
RWStructuredBuffer<float> atlas;

[shader("compute")]
[numthreads(WORKGROUP_SIZE, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    StoreConfig c = config[0];
    uint plane = c.coreHeight * c.coreWidth;
    uint core = c.coreDepth * plane;
    uint count = c.channels * core;
    for (uint index = id.x; index < count; index += c.invocations) {
        uint channel = index / core;
        uint rem = index - channel * core;
        uint z = rem / plane;
        rem -= z * plane;
        uint y = rem / c.coreWidth;
        uint x = rem - y * c.coreWidth;
        uint source = ((channel * c.levelDepth + z + c.offsetZ) * c.levelHeight + y + c.offsetY)
            * c.levelWidth + x + c.offsetX;
        atlas[c.slot * count + index] = level[source];
    }
}
