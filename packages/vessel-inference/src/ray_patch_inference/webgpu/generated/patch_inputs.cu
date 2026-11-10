#include "slang-cuda-prelude.h"


#line 5 "packages/vessel-inference/src/ray_patch_inference/webgpu/patch_inputs.slang"
struct PatchConfig_0
{
    uint depth_0;
    uint height_0;
    uint width_0;
    uint rayCount_0;
    int cornerZ_0;
    int cornerY_0;
    int cornerX_0;
    float h0_0;
    uint rayStart_0;
};


#line 10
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


#line 16
struct PackedZYX_0
{
    float z_0;
    float y_0;
    float x_0;
};


#line 75
struct GlobalParams_0
{
    StructuredBuffer<PatchConfig_0> config_0;
    StructuredBuffer<float> volume_zyx_0;
    StructuredBuffer<RayGeometry_0> ray_geometry_0;
    RWStructuredBuffer<float> ray_features_0;
    RWStructuredBuffer<uint> ray_mask_0;
    RWStructuredBuffer<PackedZYX_0> origin_zyx_norm_0;
    RWStructuredBuffer<PackedZYX_0> direction_zyx_norm_0;
    RWStructuredBuffer<uint2 > voxel_indices_0;
    RWStructuredBuffer<float> ray_hu_0;
    RWStructuredBuffer<float> ct_patch_0;
};


#line 75
extern "C" __constant__ GlobalParams_0 SLANG_globalParams;
#define globalParams_0 (&SLANG_globalParams)

#line 13087 "hlsl.meta.slang"
__device__ int3  min_0(int3  x_1, int3  y_1)
{

#line 7378
    int3  result_0;

#line 7378
    int i_0 = int(0);

#line 7378
    for(;;)
    {

#line 7378
        if(i_0 < int(3))
        {
        }
        else
        {

#line 7378
            break;
        }

#line 7378
        *_slang_vector_get_element_ptr(&result_0, i_0) = (I32_min((_slang_vector_get_element(x_1, i_0)), (_slang_vector_get_element(y_1, i_0))));

#line 7378
        i_0 = i_0 + int(1);

#line 7378
    }

#line 7378
    return result_0;
}


#line 12825
__device__ int3  max_0(int3  x_2, int3  y_2)
{

#line 7378
    int3  result_1;

#line 7378
    int i_1 = int(0);

#line 7378
    for(;;)
    {

#line 7378
        if(i_1 < int(3))
        {
        }
        else
        {

#line 7378
            break;
        }

#line 7378
        *_slang_vector_get_element_ptr(&result_1, i_1) = (I32_max((_slang_vector_get_element(x_2, i_1)), (_slang_vector_get_element(y_2, i_1))));

#line 7378
        i_1 = i_1 + int(1);

#line 7378
    }

#line 7378
    return result_1;
}


#line 12385
__device__ float lerp_0(float x_3, float y_3, float s_0)
{

#line 12397
    return x_3 + (y_3 - x_3) * s_0;
}


#line 9106
__device__ int3  clamp_0(int3  x_4, int3  minBound_0, int3  maxBound_0)
{

#line 9124
    return min_0(max_0(x_4, minBound_0), maxBound_0);
}


#line 7701
__device__ bool all_0(bool3  x_5)
{

#line 7701
    bool result_2 = true;

#line 7701
    int i_2 = int(0);

#line 7753
    for(;;)
    {

#line 7753
        if(i_2 < int(3))
        {
        }
        else
        {

#line 7753
            break;
        }

#line 7754
        if(result_2)
        {

#line 7754
            result_2 = (bool((_slang_vector_get_element(x_5, i_2))));

#line 7754
        }
        else
        {

#line 7754
            result_2 = false;

#line 7754
        }

#line 7753
        i_2 = i_2 + int(1);

#line 7753
    }

    return result_2;
}


#line 1340 "core.meta.slang"
__device__ PatchConfig_0 slang_ldg_0(PatchConfig_0 * ptr_0)
{

#line 1340
    uint _S1 = __ldg(&ptr_0->depth_0);

#line 1340
    uint _S2 = __ldg(&ptr_0->height_0);

#line 1340
    uint _S3 = __ldg(&ptr_0->width_0);

#line 1340
    uint _S4 = __ldg(&ptr_0->rayCount_0);

#line 1340
    int _S5 = __ldg(&ptr_0->cornerZ_0);

#line 1340
    int _S6 = __ldg(&ptr_0->cornerY_0);

#line 1340
    int _S7 = __ldg(&ptr_0->cornerX_0);

#line 1340
    float _S8 = __ldg(&ptr_0->h0_0);

#line 1340
    uint _S9 = __ldg(&ptr_0->rayStart_0);

#line 1340
    PatchConfig_0 _S10 = { _S1, _S2, _S3, _S4, _S5, _S6, _S7, _S8, _S9 };

#line 1340
    return _S10;
}


#line 1340
__device__ RayGeometry_0 slang_ldg_1(RayGeometry_0 * ptr_1)
{

#line 1340
    float _S11 = __ldg(&ptr_1->originHU_0);

#line 1340
    int _S12 = __ldg(&ptr_1->originZ_0);

#line 1340
    int _S13 = __ldg(&ptr_1->originY_0);

#line 1340
    int _S14 = __ldg(&ptr_1->originX_0);

#line 1340
    int _S15 = __ldg(&ptr_1->stepZ_0);

#line 1340
    int _S16 = __ldg(&ptr_1->stepY_0);

#line 1340
    int _S17 = __ldg(&ptr_1->stepX_0);

#line 1340
    RayGeometry_0 _S18 = { _S11, _S12, _S13, _S14, _S15, _S16, _S17 };

#line 1340
    return _S18;
}


#line 35 "packages/vessel-inference/src/ray_patch_inference/webgpu/patch_inputs.slang"
__device__ int3  patchCorner_0()
{

#line 35
    PatchConfig_0 _S19 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

#line 35
    PatchConfig_0 _S20 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

#line 35
    PatchConfig_0 _S21 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

#line 35
    return make_int3 (_S19.cornerZ_0, _S20.cornerY_0, _S21.cornerX_0);
}



__device__ float3  toFloat_0(int3  v_0)
{

#line 40
    float3  _S22 = make_float3 ((float)v_0.x, (float)v_0.y, (float)v_0.z);

#line 40
    return _S22 / make_float3 (6.5536e+04f);
}


#line 16
__device__ PackedZYX_0 PackedZYX_x24init_0(float z_1, float y_4, float x_6)
{

#line 16
    PackedZYX_0 _S23;

#line 16
    (&_S23)->z_0 = z_1;

#line 16
    (&_S23)->y_0 = y_4;

#line 16
    (&_S23)->x_0 = x_6;

#line 16
    return _S23;
}


#line 46
__device__ void writeGeometry_0(uint ray_0, int3  originFP_0, int3  stepFP_0)
{

#line 47
    int3  _S24 = (originFP_0 >> make_int3 (int(16))) - patchCorner_0();

#line 47
    float3  _S25 = make_float3 ((float)_S24.x, (float)_S24.y, (float)_S24.z);
    int3  _S26 = originFP_0 & make_int3 (int(65535));

#line 48
    float3  _S27 = make_float3 ((float)_S26.x, (float)_S26.y, (float)_S26.z);
    float3  origin_0 = (_S25 + _S27 / make_float3 (6.5536e+04f)) / make_float3 (48.0f);
    float3  direction_0 = toFloat_0(stepFP_0) / make_float3 (48.0f);
    *(&(globalParams_0->origin_zyx_norm_0)[ray_0]) = PackedZYX_x24init_0(origin_0.x, origin_0.y, origin_0.z);
    *(&(globalParams_0->direction_zyx_norm_0)[ray_0]) = PackedZYX_x24init_0(direction_0.x, direction_0.y, direction_0.z);
    return;
}


#line 22 "packages/vessel-rays/src/vessel_rays/webgpu/rays.slang"
__device__ int roundFixed_0(int value_0)
{

    int quotient_0 = value_0 >> int(16);
    int remainder_0 = value_0 & int(65535);

    if(remainder_0 < int(32768))
    {

#line 28
        return quotient_0;
    }

#line 29
    if(remainder_0 > int(32768))
    {

#line 29
        return quotient_0 + int(1);
    }

#line 29
    int _S28;
    if((quotient_0 & int(1)) == int(0))
    {

#line 30
        _S28 = quotient_0;

#line 30
    }
    else
    {

#line 30
        _S28 = quotient_0 + int(1);

#line 30
    }

#line 30
    return _S28;
}


#line 32
__device__ int3  roundVoxel_0(int3  v_1)
{

#line 32
    return make_int3 (roundFixed_0(v_1.x), roundFixed_0(v_1.y), roundFixed_0(v_1.z));
}


#line 17
__device__ int3  dimensions_0()
{

#line 17
    PatchConfig_0 _S29 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

#line 17
    int _S30 = int(_S29.depth_0);

#line 17
    PatchConfig_0 _S31 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

#line 17
    int _S32 = int(_S31.height_0);

#line 17
    PatchConfig_0 _S33 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

#line 17
    return make_int3 (_S30, _S32, int(_S33.width_0));
}


#line 18
__device__ bool inVolume_0(int3  v_2)
{

#line 18
    bool _S34;

#line 18
    if(all_0(v_2 >= make_int3 (int(0))))
    {

#line 18
        _S34 = all_0(v_2 < (dimensions_0()));

#line 18
    }
    else
    {

#line 18
        _S34 = false;

#line 18
    }

#line 18
    return _S34;
}


#line 19
__device__ uint volumeIndex_0(int3  v_3)
{

#line 20
    uint _S35 = uint(v_3.x);

#line 20
    PatchConfig_0 _S36 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

#line 20
    uint _S37 = _S35 * _S36.height_0;

#line 20
    PatchConfig_0 _S38 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

#line 20
    uint _S39 = _S37 * _S38.width_0;

#line 20
    uint _S40 = uint(v_3.y);

#line 20
    PatchConfig_0 _S41 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

#line 20
    return _S39 + _S40 * _S41.width_0 + uint(v_3.z);
}


#line 33
__device__ float loadClamped_0(int3  v_4)
{

#line 33
    float _S42 = __ldg((&(globalParams_0->volume_zyx_0)[volumeIndex_0(clamp_0(v_4, make_int3 (int(0)), dimensions_0() - make_int3 (int(1))))]));

#line 33
    return _S42;
}


#line 35
__device__ float sampleHU_0(int3  posFP_0)
{

    int3  lo_0 = posFP_0 >> make_int3 (int(16));
    int3  _S43 = posFP_0 & make_int3 (int(65535));

#line 39
    float3  _S44 = make_float3 ((float)_S43.x, (float)_S43.y, (float)_S43.z);

#line 39
    float3  fraction_0 = _S44 / make_float3 (6.5536e+04f);
    float _S45 = fraction_0.z;



    float _S46 = fraction_0.y;

    return lerp_0(lerp_0(lerp_0(loadClamped_0(lo_0), loadClamped_0(lo_0 + make_int3 (int(0), int(0), int(1))), _S45), lerp_0(loadClamped_0(lo_0 + make_int3 (int(0), int(1), int(0))), loadClamped_0(lo_0 + make_int3 (int(0), int(1), int(1))), _S45), _S46), lerp_0(lerp_0(loadClamped_0(lo_0 + make_int3 (int(1), int(0), int(0))), loadClamped_0(lo_0 + make_int3 (int(1), int(0), int(1))), _S45), lerp_0(loadClamped_0(lo_0 + make_int3 (int(1), int(1), int(0))), loadClamped_0(lo_0 + make_int3 (int(1), int(1), int(1))), _S45), _S46), fraction_0.x);
}


#line 36 "packages/vessel-inference/src/ray_patch_inference/webgpu/patch_inputs.slang"
__device__ bool inPatch_0(int3  v_5)
{

#line 36
    bool _S47;

#line 36
    if(all_0(v_5 >= make_int3 (int(0))))
    {

#line 36
        _S47 = all_0(v_5 < make_int3 (int(48)));

#line 36
    }
    else
    {

#line 36
        _S47 = false;

#line 36
    }

#line 36
    return _S47;
}


#line 37
__device__ uint patchIndex_0(int3  v_6)
{

#line 38
    return uint(v_6.x) * 48U * 48U + uint(v_6.y) * 48U + uint(v_6.z);
}

__device__ void writeMask_0(uint index_0, bool valid_0)
{

#line 42
    uint word_0 = index_0 / 4U;
    uint _S48 = index_0 % 4U;

#line 43
    if(_S48 == 0U)
    {

#line 43
        *(&(globalParams_0->ray_mask_0)[word_0]) = 0U;

#line 43
    }
    uint * _S49 = (&(globalParams_0->ray_mask_0)[word_0]);

#line 44
    *_S49 = (*_S49) | (uint(valid_0) << (_S48 * 8U));
    return;
}


#line 54
__device__ void buildRay_0(uint ray_1)
{

#line 54
    float hu_0;

#line 54
    PatchConfig_0 _S50 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

#line 54
    RayGeometry_0 _S51 = slang_ldg_1((&(globalParams_0->ray_geometry_0)[_S50.rayStart_0 + ray_1]));

    int3  originFP_1 = make_int3 (_S51.originZ_0, _S51.originY_0, _S51.originX_0);
    int3  stepFP_1 = make_int3 (_S51.stepZ_0, _S51.stepY_0, _S51.stepX_0);
    float _S52 = (F32_max(((F32_abs((_S51.originHU_0)))), (1.0f)));
    int3  _S53 = patchCorner_0();
    writeGeometry_0(ray_1, originFP_1, stepFP_1);

#line 60
    bool stopped_0 = false;

#line 60
    uint k_0 = 0U;

#line 60
    uint validCount_0 = 0U;


    for(;;)
    {

#line 63
        if(k_0 < 120U)
        {
        }
        else
        {

#line 63
            break;
        }

#line 15 "packages/vessel-rays/src/vessel_rays/webgpu/rays.slang"
        uint _S54 = k_0 + 1U;

#line 15
        int3  posFP_1 = originFP_1 + stepFP_1 * make_int3 (int(_S54));

#line 65 "packages/vessel-inference/src/ray_patch_inference/webgpu/patch_inputs.slang"
        int3  voxel_0 = roundVoxel_0(posFP_1);
        int3  local_0 = voxel_0 - _S53;

#line 66
        bool valid_1;


        if(!stopped_0)
        {

#line 69
            valid_1 = inVolume_0(voxel_0);

#line 69
        }
        else
        {

#line 69
            valid_1 = false;

#line 69
        }
        uint sample_0 = ray_1 * 120U + k_0;
        if(valid_1)
        {

#line 71
            hu_0 = sampleHU_0(posFP_1);

#line 71
        }
        else
        {

#line 71
            hu_0 = 0.0f;

#line 71
        }
        *(&(globalParams_0->ray_hu_0)[sample_0]) = hu_0;
        *(&(globalParams_0->ray_features_0)[sample_0 * 2U]) = hu_0 / _S52;

        uint2  * _S55 = (&(globalParams_0->voxel_indices_0)[sample_0]);

#line 75
        bool _S56;

#line 75
        if(valid_1)
        {

#line 75
            _S56 = inPatch_0(local_0);

#line 75
        }
        else
        {

#line 75
            _S56 = false;

#line 75
        }

#line 75
        uint2  _S57;

#line 75
        if(_S56)
        {

#line 75
            _S57 = make_uint2 (patchIndex_0(local_0), 0U);

#line 75
        }
        else
        {

#line 75
            _S57 = make_uint2 (4294967295U, 4294967295U);

#line 75
        }

#line 75
        *_S55 = _S57;
        writeMask_0(sample_0, valid_1);
        if(valid_1)
        {

#line 77
            validCount_0 = validCount_0 + 1U;

#line 77
        }
        else
        {

#line 77
            stopped_0 = true;

#line 77
        }

#line 63
        k_0 = _S54;

#line 63
    }

#line 80
    float _S58 = (F32_max((float(validCount_0) - 1.0f), (1.0f)));

#line 80
    k_0 = 0U;
    for(;;)
    {

#line 81
        if(k_0 < 120U)
        {
        }
        else
        {

#line 81
            break;
        }
        float * _S59 = (&(globalParams_0->ray_features_0)[(ray_1 * 120U + k_0) * 2U + 1U]);

#line 83
        if(k_0 < validCount_0)
        {

#line 83
            hu_0 = float(k_0) / _S58;

#line 83
        }
        else
        {

#line 83
            hu_0 = 0.0f;

#line 83
        }

#line 83
        *_S59 = hu_0;

#line 81
        k_0 = k_0 + 1U;

#line 81
    }



    return;
}


#line 86
__device__ void buildPatch_0(uint index_1)
{

#line 87
    uint z_2 = index_1 / 2304U;
    uint rem_0 = index_1 - z_2 * 48U * 48U;
    uint y_5 = rem_0 / 48U;

    int3  voxel_1 = patchCorner_0() + make_int3 (int(z_2), int(y_5), int(rem_0 - y_5 * 48U));

#line 91
    float value_1;
    if(inVolume_0(voxel_1))
    {

#line 92
        float _S60 = __ldg((&(globalParams_0->volume_zyx_0)[volumeIndex_0(voxel_1)]));

#line 92
        value_1 = _S60;

#line 92
    }
    else
    {

#line 92
        value_1 = 0.0f;

#line 92
    }

#line 92
    PatchConfig_0 _S61 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

    float * _S62 = (&(globalParams_0->ct_patch_0)[index_1]);

#line 94
    if((_S61.h0_0) > 9.99999997475242708e-07f)
    {

#line 94
        value_1 = value_1 / _S61.h0_0;

#line 94
    }

#line 94
    *_S62 = value_1;
    return;
}


extern "C" __global__ void main_0()
{

#line 99
    uint3  _S63 = blockIdx * blockDim + threadIdx;

#line 99
    PatchConfig_0 _S64 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

    uint _S65 = _S63.x;

#line 101
    if(_S65 < (_S64.rayCount_0))
    {

#line 101
        buildRay_0(_S65);

#line 101
        return;
    }

#line 102
    uint patchTask_0 = _S65 - _S64.rayCount_0;
    if(patchTask_0 < 110592U)
    {

#line 103
        buildPatch_0(patchTask_0);

#line 103
    }
    return;
}
