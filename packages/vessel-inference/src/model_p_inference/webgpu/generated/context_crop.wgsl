struct ContextConfig_std430_0
{
    @align(4) depth_0 : u32,
    @align(4) height_0 : u32,
    @align(4) width_0 : u32,
    @align(4) lowerZ_0 : i32,
    @align(4) lowerY_0 : i32,
    @align(4) lowerX_0 : i32,
    @align(4) contextDepth_0 : u32,
    @align(4) contextHeight_0 : u32,
    @align(4) contextWidth_0 : u32,
    @align(4) cornerZ_0 : i32,
    @align(4) cornerY_0 : i32,
    @align(4) cornerX_0 : i32,
    @align(4) invocations_0 : u32,
};

@binding(0) @group(0) var<storage, read> config_0 : array<ContextConfig_std430_0>;

@binding(3) @group(0) var<storage, read_write> context_origin_zyx_0 : array<f32>;

@binding(2) @group(0) var<storage, read_write> ct_context_0 : array<f32>;

@binding(1) @group(0) var<storage, read> volume_zyx_0 : array<f32>;

fn dimensions_0() -> vec3<i32>
{
    return vec3<i32>(i32(config_0[i32(0)].depth_0), i32(config_0[i32(0)].height_0), i32(config_0[i32(0)].width_0));
}

fn volumeIndex_0( v_0 : vec3<i32>) -> u32
{
    return u32(v_0.x) * config_0[i32(0)].height_0 * config_0[i32(0)].width_0 + u32(v_0.y) * config_0[i32(0)].width_0 + u32(v_0.z);
}

fn loadClamped_0( v_1 : vec3<i32>) -> f32
{
    return volume_zyx_0[volumeIndex_0(clamp(v_1, vec3<i32>(i32(0)), dimensions_0() - vec3<i32>(i32(1))))];
}

@compute
@workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id_0 : vec3<u32>)
{
    var c_0 : ContextConfig_std430_0 = config_0[i32(0)];
    var lower_0 : vec3<i32> = vec3<i32>(c_0.lowerZ_0, c_0.lowerY_0, c_0.lowerX_0);
    var _S1 : u32 = id_0.x;
    if(_S1 == u32(0))
    {
        var origin_0 : vec3<i32> = lower_0 - vec3<i32>(c_0.cornerZ_0, c_0.cornerY_0, c_0.cornerX_0);
        context_origin_zyx_0[i32(0)] = f32(origin_0.x);
        context_origin_zyx_0[i32(1)] = f32(origin_0.y);
        context_origin_zyx_0[i32(2)] = f32(origin_0.z);
    }
    var plane_0 : u32 = c_0.contextHeight_0 * c_0.contextWidth_0;
    var _S2 : u32 = c_0.contextDepth_0 * plane_0;
    var index_0 : u32 = _S1;
    for(;;)
    {
        if(index_0 < _S2)
        {
        }
        else
        {
            break;
        }
        var z_0 : u32 = index_0 / plane_0;
        var rem_0 : u32 = index_0 - z_0 * plane_0;
        var y_0 : u32 = rem_0 / c_0.contextWidth_0;
        ct_context_0[index_0] = loadClamped_0(lower_0 + vec3<i32>(i32(z_0), i32(y_0), i32(rem_0 - y_0 * c_0.contextWidth_0))) / 1000.0f;
        index_0 = index_0 + c_0.invocations_0;
    }
    return;
}

