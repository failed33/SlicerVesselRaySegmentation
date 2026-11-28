// Merge one ray chunk's deposits into the resident accumulators;
// model_p_inference.accumulation.merge_partials is the reference. The first chunk
// assigns, so no clear pass is needed. Each invocation owns whole elements in a
// grid-stride loop, so the merge is deterministic and needs no atomics.
struct MergeConfig { uint features; uint voxels; uint firstChunk; uint invocations; };

StructuredBuffer<MergeConfig> config;
StructuredBuffer<float> chunk_sum;
StructuredBuffer<float> chunk_max;
StructuredBuffer<float> chunk_count;
RWStructuredBuffer<float> feature_sum;
RWStructuredBuffer<float> feature_max;
RWStructuredBuffer<float> feature_count;

[shader("compute")]
[numthreads(WORKGROUP_SIZE, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    MergeConfig c = config[0];
    bool assign = c.firstChunk != 0;
    for (uint i = id.x; i < c.features; i += c.invocations) {
        feature_sum[i] = assign ? chunk_sum[i] : feature_sum[i] + chunk_sum[i];
        feature_max[i] = assign ? chunk_max[i] : max(feature_max[i], chunk_max[i]);
    }
    for (uint i = id.x; i < c.voxels; i += c.invocations) {
        feature_count[i] = assign ? chunk_count[i] : feature_count[i] + chunk_count[i];
    }
}
