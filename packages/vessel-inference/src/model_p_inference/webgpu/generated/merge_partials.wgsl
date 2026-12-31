struct MergeConfig_std430_0
{
    @align(4) features_0 : u32,
    @align(4) voxels_0 : u32,
    @align(4) firstChunk_0 : u32,
    @align(4) invocations_0 : u32,
};

@binding(0) @group(0) var<storage, read> config_0 : array<MergeConfig_std430_0>;

@binding(4) @group(0) var<storage, read_write> feature_sum_0 : array<f32>;

@binding(1) @group(0) var<storage, read> chunk_sum_0 : array<f32>;

@binding(5) @group(0) var<storage, read_write> feature_max_0 : array<f32>;

@binding(2) @group(0) var<storage, read> chunk_max_0 : array<f32>;

@binding(6) @group(0) var<storage, read_write> feature_count_0 : array<f32>;

@binding(3) @group(0) var<storage, read> chunk_count_0 : array<f32>;

@compute
@workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id_0 : vec3<u32>)
{
    var _S1 : f32;
    var c_0 : MergeConfig_std430_0 = config_0[i32(0)];
    var _S2 : bool = (c_0.firstChunk_0) != u32(0);
    var _S3 : u32 = id_0.x;
    var i_0 : u32 = _S3;
    loop
    {
        if((i_0 < (c_0.features_0)))
        {
        }
        else
        {
            break;
        }
        var _S4 : u32 = i_0;
        if(_S2)
        {
            _S1 = chunk_sum_0[i_0];
        }
        else
        {
            _S1 = feature_sum_0[i_0] + chunk_sum_0[i_0];
        }
        feature_sum_0[_S4] = _S1;
        var _S5 : u32 = i_0;
        var _S6 : f32;
        if(_S2)
        {
            _S6 = chunk_max_0[i_0];
        }
        else
        {
            _S6 = max(feature_max_0[i_0], chunk_max_0[i_0]);
        }
        feature_max_0[_S5] = _S6;
        i_0 = i_0 + c_0.invocations_0;
    }
    i_0 = _S3;
    loop
    {
        if((i_0 < (c_0.voxels_0)))
        {
        }
        else
        {
            break;
        }
        var _S7 : u32 = i_0;
        if(_S2)
        {
            _S1 = chunk_count_0[i_0];
        }
        else
        {
            _S1 = feature_count_0[i_0] + chunk_count_0[i_0];
        }
        feature_count_0[_S7] = _S1;
        i_0 = i_0 + c_0.invocations_0;
    }
    return;
}

