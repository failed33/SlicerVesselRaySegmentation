struct RawConfig_std430_0
{
    @align(4) depth_0 : u32,
    @align(4) height_0 : u32,
    @align(4) width_0 : u32,
    @align(4) rayCount_0 : u32,
    @align(4) samples_0 : u32,
};

@binding(0) @group(0) var<storage, read> config_0 : array<RawConfig_std430_0>;

struct RayLattice_std430_0
{
    @align(4) originZ_0 : i32,
    @align(4) originY_0 : i32,
    @align(4) originX_0 : i32,
    @align(4) stepZ_0 : i32,
    @align(4) stepY_0 : i32,
    @align(4) stepX_0 : i32,
};

@binding(2) @group(0) var<storage, read> lattice_0 : array<RayLattice_std430_0>;

@binding(3) @group(0) var<storage, read_write> hu_0 : array<f32>;

@binding(1) @group(0) var<storage, read> volume_zyx_0 : array<f32>;

@binding(4) @group(0) var<storage, read_write> voxel_indices_0 : array<i32>;

@binding(5) @group(0) var<storage, read_write> valid_lengths_0 : array<i32>;

fn roundFixed_0( value_0 : i32) -> i32
{
    var quotient_0 : i32 = (value_0 >> (u32(16)));
    var remainder_0 : i32 = (value_0 & (i32(65535)));
    if((remainder_0 < i32(32768)))
    {
        return quotient_0;
    }
    if((remainder_0 > i32(32768)))
    {
        return quotient_0 + i32(1);
    }
    var _S1 : i32;
    if(((quotient_0 & (i32(1)))) == i32(0))
    {
        _S1 = quotient_0;
    }
    else
    {
        _S1 = quotient_0 + i32(1);
    }
    return _S1;
}

fn roundVoxel_0( v_0 : vec3<i32>) -> vec3<i32>
{
    return vec3<i32>(roundFixed_0(v_0.x), roundFixed_0(v_0.y), roundFixed_0(v_0.z));
}

fn dimensions_0() -> vec3<i32>
{
    return vec3<i32>(i32(config_0[i32(0)].depth_0), i32(config_0[i32(0)].height_0), i32(config_0[i32(0)].width_0));
}

fn inVolume_0( v_1 : vec3<i32>) -> bool
{
    var _S2 : bool;
    if((all(((v_1 >= vec3<i32>(i32(0)))))))
    {
        _S2 = (all(((v_1 < (dimensions_0())))));
    }
    else
    {
        _S2 = false;
    }
    return _S2;
}

fn volumeIndex_0( v_2 : vec3<i32>) -> u32
{
    return u32(v_2.x) * config_0[i32(0)].height_0 * config_0[i32(0)].width_0 + u32(v_2.y) * config_0[i32(0)].width_0 + u32(v_2.z);
}

fn loadClamped_0( v_3 : vec3<i32>) -> f32
{
    return volume_zyx_0[volumeIndex_0(clamp(v_3, vec3<i32>(i32(0)), dimensions_0() - vec3<i32>(i32(1))))];
}

fn sampleHU_0( posFP_0 : vec3<i32>) -> f32
{
    var lo_0 : vec3<i32> = (posFP_0 >> (vec3<u32>(u32(16))));
    var fraction_0 : vec3<f32> = vec3<f32>((posFP_0 & (vec3<i32>(i32(65535))))) / vec3<f32>(6.5536e+04f);
    var _S3 : f32 = fraction_0.z;
    var _S4 : f32 = fraction_0.y;
    return mix(mix(mix(loadClamped_0(lo_0), loadClamped_0(lo_0 + vec3<i32>(i32(0), i32(0), i32(1))), _S3), mix(loadClamped_0(lo_0 + vec3<i32>(i32(0), i32(1), i32(0))), loadClamped_0(lo_0 + vec3<i32>(i32(0), i32(1), i32(1))), _S3), _S4), mix(mix(loadClamped_0(lo_0 + vec3<i32>(i32(1), i32(0), i32(0))), loadClamped_0(lo_0 + vec3<i32>(i32(1), i32(0), i32(1))), _S3), mix(loadClamped_0(lo_0 + vec3<i32>(i32(1), i32(1), i32(0))), loadClamped_0(lo_0 + vec3<i32>(i32(1), i32(1), i32(1))), _S3), _S4), fraction_0.x);
}

@compute
@workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id_0 : vec3<u32>)
{
    var ray_0 : u32 = id_0.x;
    if((ray_0 >= (config_0[i32(0)].rayCount_0)))
    {
        return;
    }
    var row_0 : RayLattice_std430_0 = lattice_0[ray_0];
    var _S5 : vec3<i32> = vec3<i32>(row_0.originZ_0, row_0.originY_0, row_0.originX_0);
    var _S6 : vec3<i32> = vec3<i32>(row_0.stepZ_0, row_0.stepY_0, row_0.stepX_0);
    var _S7 : RawConfig_std430_0 = config_0[i32(0)];
    var validCount_0 : u32 = u32(0);
    loop
    {
        if((validCount_0 < (_S7.samples_0)))
        {
        }
        else
        {
            break;
        }
        var _S8 : u32 = validCount_0 + u32(1);
        var posFP_1 : vec3<i32> = _S5 + _S6 * vec3<i32>(i32(_S8));
        var voxel_0 : vec3<i32> = roundVoxel_0(posFP_1);
        if(!inVolume_0(voxel_0))
        {
            break;
        }
        var _S9 : u32 = ray_0 * _S7.samples_0 + validCount_0;
        hu_0[_S9] = sampleHU_0(posFP_1);
        voxel_indices_0[_S9] = i32(volumeIndex_0(voxel_0));
        validCount_0 = _S8;
    }
    valid_lengths_0[ray_0] = i32(validCount_0);
    var k_0 : u32 = validCount_0;
    loop
    {
        if((k_0 < (_S7.samples_0)))
        {
        }
        else
        {
            break;
        }
        var _S10 : u32 = ray_0 * _S7.samples_0 + k_0;
        hu_0[_S10] = 0.0f;
        voxel_indices_0[_S10] = i32(-1);
        k_0 = k_0 + u32(1);
    }
    return;
}

