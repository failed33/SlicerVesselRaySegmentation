#include "slang-cuda-prelude.h"


#line 5 "packages/vessel-inference/src/model_p_inference/webgpu/sample_context.slang"
struct SampleConfig_0
{
    uint rayStart_0;
    uint rayCount_0;
    int regionZ_0;
    int regionY_0;
    int regionX_0;
    uint tilesZ_0;
    uint tilesY_0;
    uint tilesX_0;
    uint tileCore_0;
    uint channels_0;
    uint stride1Z_0;
    uint stride1Y_0;
    uint stride1X_0;
    uint stride2Z_0;
    uint stride2Y_0;
    uint stride2X_0;
    uint invocations_0;
};


#line 15
struct RayGeometry_0
{
    float originHU_0;
    int originZ_0;
    int originY_0;
    int originX_0;
    int stepZ_0;
    int stepY_0;
    int stepX_0;
};


#line 102
struct GlobalParams_0
{
    StructuredBuffer<SampleConfig_0> config_0;
    StructuredBuffer<RayGeometry_0> ray_geometry_0;
    StructuredBuffer<uint> ray_mask_0;
    StructuredBuffer<int> tile_slots_0;
    StructuredBuffer<float> atlas0_0;
    StructuredBuffer<float> atlas1_0;
    StructuredBuffer<float> atlas2_0;
    RWStructuredBuffer<float> context_features_0;
};


#line 102
extern "C" __constant__ GlobalParams_0 SLANG_globalParams;
#define globalParams_0 (&SLANG_globalParams)

#line 7701 "hlsl.meta.slang"
__device__ bool all_0(bool3  x_0)
{

#line 7701
    bool result_0 = true;

#line 7701
    int i_0 = int(0);

#line 7753
    for(;;)
    {

#line 7753
        if(i_0 < int(3))
        {
        }
        else
        {

#line 7753
            break;
        }

#line 7754
        if(result_0)
        {

#line 7754
            result_0 = (bool((_slang_vector_get_element(x_0, i_0))));

#line 7754
        }
        else
        {

#line 7754
            result_0 = false;

#line 7754
        }

#line 7753
        i_0 = i_0 + int(1);

#line 7753
    }

    return result_0;
}


#line 7755
__device__ SampleConfig_0 slang_ldg_0(SampleConfig_0 * ptr_0)
{

#line 7755
    uint _S1 = __ldg(&ptr_0->rayStart_0);

#line 7755
    uint _S2 = __ldg(&ptr_0->rayCount_0);

#line 7755
    int _S3 = __ldg(&ptr_0->regionZ_0);

#line 7755
    int _S4 = __ldg(&ptr_0->regionY_0);

#line 7755
    int _S5 = __ldg(&ptr_0->regionX_0);

#line 7755
    uint _S6 = __ldg(&ptr_0->tilesZ_0);

#line 7755
    uint _S7 = __ldg(&ptr_0->tilesY_0);

#line 7755
    uint _S8 = __ldg(&ptr_0->tilesX_0);

#line 7755
    uint _S9 = __ldg(&ptr_0->tileCore_0);

#line 7755
    uint _S10 = __ldg(&ptr_0->channels_0);

#line 7755
    uint _S11 = __ldg(&ptr_0->stride1Z_0);

#line 7755
    uint _S12 = __ldg(&ptr_0->stride1Y_0);

#line 7755
    uint _S13 = __ldg(&ptr_0->stride1X_0);

#line 7755
    uint _S14 = __ldg(&ptr_0->stride2Z_0);

#line 7755
    uint _S15 = __ldg(&ptr_0->stride2Y_0);

#line 7755
    uint _S16 = __ldg(&ptr_0->stride2X_0);

#line 7755
    uint _S17 = __ldg(&ptr_0->invocations_0);

#line 7755
    SampleConfig_0 _S18 = { _S1, _S2, _S3, _S4, _S5, _S6, _S7, _S8, _S9, _S10, _S11, _S12, _S13, _S14, _S15, _S16, _S17 };

#line 7755
    return _S18;
}


#line 1340 "core.meta.slang"
__device__ RayGeometry_0 slang_ldg_1(RayGeometry_0 * ptr_1)
{

#line 1340
    float _S19 = __ldg(&ptr_1->originHU_0);

#line 1340
    int _S20 = __ldg(&ptr_1->originZ_0);

#line 1340
    int _S21 = __ldg(&ptr_1->originY_0);

#line 1340
    int _S22 = __ldg(&ptr_1->originX_0);

#line 1340
    int _S23 = __ldg(&ptr_1->stepZ_0);

#line 1340
    int _S24 = __ldg(&ptr_1->stepY_0);

#line 1340
    int _S25 = __ldg(&ptr_1->stepX_0);

#line 1340
    RayGeometry_0 _S26 = { _S19, _S20, _S21, _S22, _S23, _S24, _S25 };

#line 1340
    return _S26;
}


#line 35 "packages/vessel-inference/src/model_p_inference/webgpu/sample_context.slang"
__device__ int floorDiv_0(int value_0, int divisor_0)
{

#line 36
    int quotient_0 = value_0 / divisor_0;

#line 36
    int _S27;
    if((quotient_0 * divisor_0) > value_0)
    {

#line 37
        _S27 = quotient_0 - int(1);

#line 37
    }
    else
    {

#line 37
        _S27 = quotient_0;

#line 37
    }

#line 37
    return _S27;
}


#line 39
__device__ int3  floorDiv3_0(int3  value_1, int3  divisor_1)
{

#line 40
    int _S28 = floorDiv_0(value_1.x, divisor_1.x);

#line 40
    int _S29 = floorDiv_0(value_1.y, divisor_1.y);

#line 40
    int _S30 = floorDiv_0(value_1.z, divisor_1.z);

#line 40
    return make_int3 (_S28, _S29, _S30);
}


#line 42
__device__ float atlasValue_0(uint level_0, uint index_0)
{

#line 43
    if(level_0 == 0U)
    {

#line 43
        float _S31 = __ldg((&(globalParams_0->atlas0_0)[index_0]));

#line 43
        return _S31;
    }

#line 44
    if(level_0 == 1U)
    {

#line 44
        float _S32 = __ldg((&(globalParams_0->atlas1_0)[index_0]));

#line 44
        return _S32;
    }

#line 44
    float _S33 = __ldg((&(globalParams_0->atlas2_0)[index_0]));
    return _S33;
}


__device__ void sampleLevel_0(uint level_1, int3  stride_0, int3  offset_0, float3  fraction_0, uint output_0)
{

#line 49
    SampleConfig_0 _S34 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

    int _S35 = int(_S34.tilesY_0);

#line 51
    int _S36 = int(_S34.tilesX_0);

#line 51
    int3  _S37 = make_int3 (int(_S34.tilesZ_0), _S35, _S36);
    uint3  _S38 = make_uint3 (_S34.tileCore_0);

#line 52
    int3  _S39 = make_int3 ((int)_S38.x, (int)_S38.y, (int)_S38.z);

#line 52
    int3  cores_0 = _S39 / stride_0;
    int _S40 = cores_0.y;

#line 53
    int _S41 = cores_0.z;

#line 53
    int _S42 = cores_0.x * _S40 * _S41;
    int3  base_0 = floorDiv3_0(offset_0, stride_0);
    int3  _S43 = offset_0 - base_0 * stride_0;

#line 55
    float3  _S44 = make_float3 ((float)_S43.x, (float)_S43.y, (float)_S43.z);

#line 55
    float3  _S45 = make_float3 ((float)stride_0.x, (float)stride_0.y, (float)stride_0.z);

#line 55
    float3  _S46 = (_S44 + fraction_0) / _S45;

    FixedArray<int, 8>  indices_0;
    FixedArray<float, 8>  weights_0;

#line 58
    int corner_0 = int(0);
    for(;;)
    {

#line 59
        if(corner_0 < int(8))
        {
        }
        else
        {

#line 59
            break;
        }

#line 60
        int3  bit_0 = make_int3 ((corner_0 >> int(2)) & int(1), (corner_0 >> int(1)) & int(1), corner_0 & int(1));
        int3  cell_0 = base_0 + bit_0;
        int3  tile_0 = floorDiv3_0(cell_0, cores_0);
        int3  local_0 = cell_0 - tile_0 * cores_0;

#line 63
        bool _S47;

        if(all_0(tile_0 >= make_int3 (int(0))))
        {

#line 65
            _S47 = all_0(tile_0 < _S37);

#line 65
        }
        else
        {

#line 65
            _S47 = false;

#line 65
        }

#line 65
        int slot_0;

#line 65
        if(_S47)
        {

#line 65
            int _S48 = __ldg((&(globalParams_0->tile_slots_0)[(tile_0.x * _S35 + tile_0.y) * _S36 + tile_0.z]));

#line 65
            slot_0 = _S48;

#line 65
        }
        else
        {

#line 65
            slot_0 = int(-1);

#line 65
        }

#line 65
        int _S49;


        if(slot_0 < int(0))
        {

#line 68
            _S49 = int(-1);

#line 68
        }
        else
        {

#line 68
            _S49 = slot_0 * int(_S34.channels_0) * _S42 + (local_0.x * _S40 + local_0.y) * _S41 + local_0.z;

#line 68
        }

#line 68
        indices_0[corner_0] = _S49;

        float3  _S50 = make_float3 ((float)bit_0.x, (float)bit_0.y, (float)bit_0.z);

#line 70
        int3  _S51 = make_int3 (int(1)) - bit_0;

#line 70
        float3  _S52 = make_float3 ((float)_S51.x, (float)_S51.y, (float)_S51.z);

#line 70
        float3  weight_0 = _S50 * _S46 + _S52 * (make_float3 (1.0f) - _S46);
        weights_0[corner_0] = weight_0.x * weight_0.y * weight_0.z;

#line 59
        corner_0 = corner_0 + int(1);

#line 59
    }

#line 59
    uint channel_0 = 0U;

#line 73
    for(;;)
    {

#line 73
        if(channel_0 < (_S34.channels_0))
        {
        }
        else
        {

#line 73
            break;
        }

#line 73
        corner_0 = int(0);

#line 73
        float total_0 = 0.0f;

        for(;;)
        {

#line 75
            if(corner_0 < int(8))
            {
            }
            else
            {

#line 75
                break;
            }

#line 76
            if((indices_0[corner_0]) >= int(0))
            {

#line 76
                total_0 = total_0 + weights_0[corner_0] * atlasValue_0(level_1, uint(indices_0[corner_0] + int(channel_0) * _S42));

#line 76
            }

#line 75
            corner_0 = corner_0 + int(1);

#line 75
        }

#line 80
        *(&(globalParams_0->context_features_0)[output_0 + channel_0 * 120U]) = total_0;

#line 73
        channel_0 = channel_0 + 1U;

#line 73
    }

#line 82
    return;
}


extern "C" __global__ void main_0()
{

#line 86
    uint3  _S53 = blockIdx * blockDim + threadIdx;

#line 86
    SampleConfig_0 _S54 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

    uint _S55 = _S54.rayCount_0 * 120U;
    FixedArray<int3 , 3>  _S56 = {
        int3 {
            int(1), int(1), int(1)
        }, int3 {
            int(_S54.stride1Z_0), int(_S54.stride1Y_0), int(_S54.stride1X_0)
        }, int3 {
            int(_S54.stride2Z_0), int(_S54.stride2Y_0), int(_S54.stride2X_0)
        }
    };

#line 89
    uint sample_0 = _S53.x;

#line 94
    for(;;)
    {

#line 94
        if(sample_0 < _S55)
        {
        }
        else
        {

#line 94
            break;
        }

#line 95
        uint ray_0 = sample_0 / 120U;
        uint k_0 = sample_0 - ray_0 * 120U;
        uint _S57 = ray_0 * 3U * _S54.channels_0 * 120U + k_0;

#line 97
        uint _S58 = __ldg((&(globalParams_0->ray_mask_0)[sample_0 / 4U]));

#line 97
        uint channel_1;


        if(!(((_S58 >> (sample_0 % 4U * 8U)) & 255U) != 0U))
        {

#line 100
            channel_1 = 0U;
            for(;;)
            {

#line 101
                if(channel_1 < (3U * _S54.channels_0))
                {
                }
                else
                {

#line 101
                    break;
                }

#line 102
                *(&(globalParams_0->context_features_0)[_S57 + channel_1 * 120U]) = 0.0f;

#line 101
                channel_1 = channel_1 + 1U;

#line 101
            }


            sample_0 = sample_0 + _S54.invocations_0;

#line 94
            continue;
        }

#line 94
        RayGeometry_0 _S59 = slang_ldg_1((&(globalParams_0->ray_geometry_0)[_S54.rayStart_0 + ray_0]));

#line 11 "packages/vessel-rays/src/vessel_rays/webgpu/ray_lattice.slang"
        int3  positionFP_0 = make_int3 (_S59.originZ_0, _S59.originY_0, _S59.originX_0) + make_int3 (_S59.stepZ_0, _S59.stepY_0, _S59.stepX_0) * make_int3 (int(k_0 + 1U));

#line 110 "packages/vessel-inference/src/model_p_inference/webgpu/sample_context.slang"
        int3  _S60 = (positionFP_0 >> make_int3 (int(16))) - make_int3 (_S54.regionZ_0, _S54.regionY_0, _S54.regionX_0);
        int3  _S61 = positionFP_0 & make_int3 (int(65535));

#line 111
        float3  _S62 = make_float3 ((float)_S61.x, (float)_S61.y, (float)_S61.z);

#line 111
        float3  _S63 = _S62 / make_float3 (6.5536e+04f);

#line 111
        channel_1 = 0U;
        for(;;)
        {

#line 112
            if(channel_1 < 3U)
            {
            }
            else
            {

#line 112
                break;
            }

#line 113
            sampleLevel_0(channel_1, _S56[channel_1], _S60, _S63, _S57 + channel_1 * _S54.channels_0 * 120U);

#line 112
            channel_1 = channel_1 + 1U;

#line 112
        }

#line 94
        sample_0 = sample_0 + _S54.invocations_0;

#line 94
    }

#line 116
    return;
}
