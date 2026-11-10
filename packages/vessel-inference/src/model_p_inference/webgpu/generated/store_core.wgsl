struct StoreConfig_std430_0
{
    @align(4) channels_0 : u32,
    @align(4) levelDepth_0 : u32,
    @align(4) levelHeight_0 : u32,
    @align(4) levelWidth_0 : u32,
    @align(4) coreDepth_0 : u32,
    @align(4) coreHeight_0 : u32,
    @align(4) coreWidth_0 : u32,
    @align(4) offsetZ_0 : u32,
    @align(4) offsetY_0 : u32,
    @align(4) offsetX_0 : u32,
    @align(4) slot_0 : u32,
    @align(4) invocations_0 : u32,
};

@binding(0) @group(0) var<storage, read> config_0 : array<StoreConfig_std430_0>;

@binding(2) @group(0) var<storage, read_write> atlas_0 : array<f32>;

@binding(1) @group(0) var<storage, read> level_0 : array<f32>;

@compute
@workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id_0 : vec3<u32>)
{
    var c_0 : StoreConfig_std430_0 = config_0[i32(0)];
    var plane_0 : u32 = c_0.coreHeight_0 * c_0.coreWidth_0;
    var core_0 : u32 = c_0.coreDepth_0 * plane_0;
    var _S1 : u32 = c_0.channels_0 * core_0;
    var index_0 : u32 = id_0.x;
    for(;;)
    {
        if(index_0 < _S1)
        {
        }
        else
        {
            break;
        }
        var channel_0 : u32 = index_0 / core_0;
        var rem_0 : u32 = index_0 - channel_0 * core_0;
        var z_0 : u32 = rem_0 / plane_0;
        var rem_1 : u32 = rem_0 - z_0 * plane_0;
        var y_0 : u32 = rem_1 / c_0.coreWidth_0;
        atlas_0[c_0.slot_0 * _S1 + index_0] = level_0[((channel_0 * c_0.levelDepth_0 + z_0 + c_0.offsetZ_0) * c_0.levelHeight_0 + y_0 + c_0.offsetY_0) * c_0.levelWidth_0 + (rem_1 - y_0 * c_0.coreWidth_0) + c_0.offsetX_0];
        index_0 = index_0 + c_0.invocations_0;
    }
    return;
}

