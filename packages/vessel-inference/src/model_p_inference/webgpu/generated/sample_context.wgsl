struct SampleConfig_std430_0
{
    @align(4) rayStart_0 : u32,
    @align(4) rayCount_0 : u32,
    @align(4) regionZ_0 : i32,
    @align(4) regionY_0 : i32,
    @align(4) regionX_0 : i32,
    @align(4) tilesZ_0 : u32,
    @align(4) tilesY_0 : u32,
    @align(4) tilesX_0 : u32,
    @align(4) tileCore_0 : u32,
    @align(4) channels_0 : u32,
    @align(4) stride1Z_0 : u32,
    @align(4) stride1Y_0 : u32,
    @align(4) stride1X_0 : u32,
    @align(4) stride2Z_0 : u32,
    @align(4) stride2Y_0 : u32,
    @align(4) stride2X_0 : u32,
    @align(4) invocations_0 : u32,
};

@binding(0) @group(0) var<storage, read> config_0 : array<SampleConfig_std430_0>;

@binding(2) @group(0) var<storage, read> ray_mask_0 : array<u32>;

@binding(7) @group(0) var<storage, read_write> context_features_0 : array<f32>;

struct RayGeometry_std430_0
{
    @align(4) originHU_0 : f32,
    @align(4) originZ_0 : i32,
    @align(4) originY_0 : i32,
    @align(4) originX_0 : i32,
    @align(4) stepZ_0 : i32,
    @align(4) stepY_0 : i32,
    @align(4) stepX_0 : i32,
};

@binding(1) @group(0) var<storage, read> ray_geometry_0 : array<RayGeometry_std430_0>;

@binding(3) @group(0) var<storage, read> tile_slots_0 : array<i32>;

@binding(4) @group(0) var<storage, read> atlas0_0 : array<f32>;

@binding(5) @group(0) var<storage, read> atlas1_0 : array<f32>;

@binding(6) @group(0) var<storage, read> atlas2_0 : array<f32>;

fn floorDiv_0( value_0 : i32,  divisor_0 : i32) -> i32
{
    var quotient_0 : i32 = value_0 / divisor_0;
    var _S1 : i32;
    if(((quotient_0 * divisor_0) > value_0))
    {
        _S1 = quotient_0 - i32(1);
    }
    else
    {
        _S1 = quotient_0;
    }
    return _S1;
}

fn floorDiv3_0( value_1 : vec3<i32>,  divisor_1 : vec3<i32>) -> vec3<i32>
{
    var _S2 : i32 = floorDiv_0(value_1.x, divisor_1.x);
    var _S3 : i32 = floorDiv_0(value_1.y, divisor_1.y);
    var _S4 : i32 = floorDiv_0(value_1.z, divisor_1.z);
    return vec3<i32>(_S2, _S3, _S4);
}

fn atlasValue_0( level_0 : u32,  index_0 : u32) -> f32
{
    if(level_0 == u32(0))
    {
        return atlas0_0[index_0];
    }
    if(level_0 == u32(1))
    {
        return atlas1_0[index_0];
    }
    return atlas2_0[index_0];
}

fn sampleLevel_0( level_1 : u32,  stride_0 : vec3<i32>,  offset_0 : vec3<i32>,  fraction_0 : vec3<f32>,  output_0 : u32)
{
    var c_0 : SampleConfig_std430_0 = config_0[i32(0)];
    var _S5 : i32 = i32(c_0.tilesY_0);
    var _S6 : i32 = i32(c_0.tilesX_0);
    var _S7 : vec3<i32> = vec3<i32>(i32(c_0.tilesZ_0), _S5, _S6);
    var cores_0 : vec3<i32> = vec3<i32>(vec3<u32>(c_0.tileCore_0)) / stride_0;
    var _S8 : i32 = cores_0.y;
    var _S9 : i32 = cores_0.z;
    var _S10 : i32 = cores_0.x * _S8 * _S9;
    var base_0 : vec3<i32> = floorDiv3_0(offset_0, stride_0);
    var _S11 : vec3<f32> = (vec3<f32>(offset_0 - base_0 * stride_0) + fraction_0) / vec3<f32>(stride_0);
    var indices_0 : array<i32, i32(8)>;
    var weights_0 : array<f32, i32(8)>;
    var corner_0 : i32 = i32(0);
    loop
    {
        if((corner_0 < i32(8)))
        {
        }
        else
        {
            break;
        }
        var bit_0 : vec3<i32> = vec3<i32>((((corner_0 >> (u32(2)))) & (i32(1))), (((corner_0 >> (u32(1)))) & (i32(1))), (corner_0 & (i32(1))));
        var cell_0 : vec3<i32> = base_0 + bit_0;
        var tile_0 : vec3<i32> = floorDiv3_0(cell_0, cores_0);
        var local_0 : vec3<i32> = cell_0 - tile_0 * cores_0;
        var _S12 : bool;
        if((all(((tile_0 >= vec3<i32>(i32(0)))))))
        {
            _S12 = (all(((tile_0 < _S7))));
        }
        else
        {
            _S12 = false;
        }
        var slot_0 : i32;
        if(_S12)
        {
            slot_0 = tile_slots_0[(tile_0.x * _S5 + tile_0.y) * _S6 + tile_0.z];
        }
        else
        {
            slot_0 = i32(-1);
        }
        var _S13 : i32 = corner_0;
        var _S14 : i32;
        if((slot_0 < i32(0)))
        {
            _S14 = i32(-1);
        }
        else
        {
            _S14 = slot_0 * i32(c_0.channels_0) * _S10 + (local_0.x * _S8 + local_0.y) * _S9 + local_0.z;
        }
        indices_0[_S13] = _S14;
        var weight_0 : vec3<f32> = vec3<f32>(bit_0) * _S11 + vec3<f32>(vec3<i32>(i32(1)) - bit_0) * (vec3<f32>(1.0f) - _S11);
        weights_0[corner_0] = weight_0.x * weight_0.y * weight_0.z;
        corner_0 = corner_0 + i32(1);
    }
    var channel_0 : u32 = u32(0);
    loop
    {
        if((channel_0 < (c_0.channels_0)))
        {
        }
        else
        {
            break;
        }
        corner_0 = i32(0);
        var total_0 : f32 = 0.0f;
        loop
        {
            if((corner_0 < i32(8)))
            {
            }
            else
            {
                break;
            }
            var _S15 : i32 = corner_0;
            if(((indices_0[_S15]) >= i32(0)))
            {
                total_0 = total_0 + weights_0[corner_0] * atlasValue_0(level_1, u32(indices_0[_S15] + i32(channel_0) * _S10));
            }
            corner_0 = corner_0 + i32(1);
        }
        context_features_0[output_0 + channel_0 * u32(120)] = total_0;
        channel_0 = channel_0 + u32(1);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id_0 : vec3<u32>)
{
    var c_1 : SampleConfig_std430_0 = config_0[i32(0)];
    var _S16 : u32 = c_1.rayCount_0 * u32(120);
    var _S17 : array<vec3<i32>, i32(3)> = array<vec3<i32>, i32(3)>( vec3<i32>(i32(1), i32(1), i32(1)), vec3<i32>(i32(c_1.stride1Z_0), i32(c_1.stride1Y_0), i32(c_1.stride1X_0)), vec3<i32>(i32(c_1.stride2Z_0), i32(c_1.stride2Y_0), i32(c_1.stride2X_0)) );
    var sample_0 : u32 = id_0.x;
    loop
    {
        if((sample_0 < _S16))
        {
        }
        else
        {
            break;
        }
        var ray_0 : u32 = sample_0 / u32(120);
        var k_0 : u32 = sample_0 - ray_0 * u32(120);
        var _S18 : u32 = ray_0 * u32(3) * c_1.channels_0 * u32(120) + k_0;
        var channel_1 : u32;
        if(!(((((ray_mask_0[sample_0 / u32(4)] >> ((sample_0 % u32(4) * u32(8))))) & (u32(255)))) != u32(0)))
        {
            channel_1 = u32(0);
            loop
            {
                if((channel_1 < (u32(3) * c_1.channels_0)))
                {
                }
                else
                {
                    break;
                }
                context_features_0[_S18 + channel_1 * u32(120)] = 0.0f;
                channel_1 = channel_1 + u32(1);
            }
            sample_0 = sample_0 + c_1.invocations_0;
            continue;
        }
        var geometry_0 : RayGeometry_std430_0 = ray_geometry_0[c_1.rayStart_0 + ray_0];
        var positionFP_0 : vec3<i32> = vec3<i32>(geometry_0.originZ_0, geometry_0.originY_0, geometry_0.originX_0) + vec3<i32>(geometry_0.stepZ_0, geometry_0.stepY_0, geometry_0.stepX_0) * vec3<i32>(i32(k_0 + u32(1)));
        var _S19 : vec3<i32> = ((positionFP_0 >> (vec3<u32>(u32(16))))) - vec3<i32>(c_1.regionZ_0, c_1.regionY_0, c_1.regionX_0);
        var _S20 : vec3<f32> = vec3<f32>((positionFP_0 & (vec3<i32>(i32(65535))))) / vec3<f32>(6.5536e+04f);
        channel_1 = u32(0);
        loop
        {
            if((channel_1 < u32(3)))
            {
            }
            else
            {
                break;
            }
            sampleLevel_0(channel_1, _S17[channel_1], _S19, _S20, _S18 + channel_1 * c_1.channels_0 * u32(120));
            channel_1 = channel_1 + u32(1);
        }
        sample_0 = sample_0 + c_1.invocations_0;
    }
    return;
}

