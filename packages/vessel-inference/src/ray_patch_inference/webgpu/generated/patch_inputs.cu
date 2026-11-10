#include "slang-cuda-prelude.h"


#line 4 "packages/vessel-inference/src/ray_patch_inference/webgpu/patch_inputs.slang"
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
};


#line 8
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


#line 14
struct PackedZYX_0
{
    float z_0;
    float y_0;
    float x_0;
};


#line 73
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


#line 73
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
    PatchConfig_0 _S9 = { _S1, _S2, _S3, _S4, _S5, _S6, _S7, _S8 };

#line 1340
    return _S9;
}


#line 1340
__device__ RayGeometry_0 slang_ldg_1(RayGeometry_0 * ptr_1)
{

#line 1340
    float _S10 = __ldg(&ptr_1->originHU_0);

#line 1340
    int _S11 = __ldg(&ptr_1->originZ_0);

#line 1340
    int _S12 = __ldg(&ptr_1->originY_0);

#line 1340
    int _S13 = __ldg(&ptr_1->originX_0);

#line 1340
    int _S14 = __ldg(&ptr_1->stepZ_0);

#line 1340
    int _S15 = __ldg(&ptr_1->stepY_0);

#line 1340
    int _S16 = __ldg(&ptr_1->stepX_0);

#line 1340
    RayGeometry_0 _S17 = { _S10, _S11, _S12, _S13, _S14, _S15, _S16 };

#line 1340
    return _S17;
}


#line 33 "packages/vessel-inference/src/ray_patch_inference/webgpu/patch_inputs.slang"
__device__ int3  patchCorner_0()
{

#line 33
    PatchConfig_0 _S18 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

#line 33
    PatchConfig_0 _S19 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

#line 33
    PatchConfig_0 _S20 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

#line 33
    return make_int3 (_S18.cornerZ_0, _S19.cornerY_0, _S20.cornerX_0);
}



__device__ float3  toFloat_0(int3  v_0)
{

#line 38
    float3  _S21 = make_float3 ((float)v_0.x, (float)v_0.y, (float)v_0.z);

#line 38
    return _S21 / make_float3 (6.5536e+04f);
}


#line 14
__device__ PackedZYX_0 PackedZYX_x24init_0(float z_1, float y_4, float x_6)
{

#line 14
    PackedZYX_0 _S22;

#line 14
    (&_S22)->z_0 = z_1;

#line 14
    (&_S22)->y_0 = y_4;

#line 14
    (&_S22)->x_0 = x_6;

#line 14
    return _S22;
}


#line 44
__device__ void writeGeometry_0(uint ray_0, int3  originFP_0, int3  stepFP_0)
{

#line 45
    int3  _S23 = (originFP_0 >> make_int3 (int(16))) - patchCorner_0();

#line 45
    float3  _S24 = make_float3 ((float)_S23.x, (float)_S23.y, (float)_S23.z);
    int3  _S25 = originFP_0 & make_int3 (int(65535));

#line 46
    float3  _S26 = make_float3 ((float)_S25.x, (float)_S25.y, (float)_S25.z);
    float3  origin_0 = (_S24 + _S26 / make_float3 (6.5536e+04f)) / make_float3 (48.0f);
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
    int _S27;
    if((quotient_0 & int(1)) == int(0))
    {

#line 30
        _S27 = quotient_0;

#line 30
    }
    else
    {

#line 30
        _S27 = quotient_0 + int(1);

#line 30
    }

#line 30
    return _S27;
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
    PatchConfig_0 _S28 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

#line 17
    int _S29 = int(_S28.depth_0);

#line 17
    PatchConfig_0 _S30 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

#line 17
    int _S31 = int(_S30.height_0);

#line 17
    PatchConfig_0 _S32 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

#line 17
    return make_int3 (_S29, _S31, int(_S32.width_0));
}


#line 18
__device__ bool inVolume_0(int3  v_2)
{

#line 18
    bool _S33;

#line 18
    if(all_0(v_2 >= make_int3 (int(0))))
    {

#line 18
        _S33 = all_0(v_2 < (dimensions_0()));

#line 18
    }
    else
    {

#line 18
        _S33 = false;

#line 18
    }

#line 18
    return _S33;
}


#line 19
__device__ uint volumeIndex_0(int3  v_3)
{

#line 20
    uint _S34 = uint(v_3.x);

#line 20
    PatchConfig_0 _S35 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

#line 20
    uint _S36 = _S34 * _S35.height_0;

#line 20
    PatchConfig_0 _S37 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

#line 20
    uint _S38 = _S36 * _S37.width_0;

#line 20
    uint _S39 = uint(v_3.y);

#line 20
    PatchConfig_0 _S40 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

#line 20
    return _S38 + _S39 * _S40.width_0 + uint(v_3.z);
}


#line 33
__device__ float loadClamped_0(int3  v_4)
{

#line 33
    float _S41 = __ldg((&(globalParams_0->volume_zyx_0)[volumeIndex_0(clamp_0(v_4, make_int3 (int(0)), dimensions_0() - make_int3 (int(1))))]));

#line 33
    return _S41;
}


#line 35
__device__ float sampleHU_0(int3  posFP_0)
{

    int3  lo_0 = posFP_0 >> make_int3 (int(16));
    int3  _S42 = posFP_0 & make_int3 (int(65535));

#line 39
    float3  _S43 = make_float3 ((float)_S42.x, (float)_S42.y, (float)_S42.z);

#line 39
    float3  fraction_0 = _S43 / make_float3 (6.5536e+04f);
    float _S44 = fraction_0.z;



    float _S45 = fraction_0.y;

    return lerp_0(lerp_0(lerp_0(loadClamped_0(lo_0), loadClamped_0(lo_0 + make_int3 (int(0), int(0), int(1))), _S44), lerp_0(loadClamped_0(lo_0 + make_int3 (int(0), int(1), int(0))), loadClamped_0(lo_0 + make_int3 (int(0), int(1), int(1))), _S44), _S45), lerp_0(lerp_0(loadClamped_0(lo_0 + make_int3 (int(1), int(0), int(0))), loadClamped_0(lo_0 + make_int3 (int(1), int(0), int(1))), _S44), lerp_0(loadClamped_0(lo_0 + make_int3 (int(1), int(1), int(0))), loadClamped_0(lo_0 + make_int3 (int(1), int(1), int(1))), _S44), _S45), fraction_0.x);
}


#line 34 "packages/vessel-inference/src/ray_patch_inference/webgpu/patch_inputs.slang"
__device__ bool inPatch_0(int3  v_5)
{

#line 34
    bool _S46;

#line 34
    if(all_0(v_5 >= make_int3 (int(0))))
    {

#line 34
        _S46 = all_0(v_5 < make_int3 (int(48)));

#line 34
    }
    else
    {

#line 34
        _S46 = false;

#line 34
    }

#line 34
    return _S46;
}


#line 35
__device__ uint patchIndex_0(int3  v_6)
{

#line 36
    return uint(v_6.x) * 48U * 48U + uint(v_6.y) * 48U + uint(v_6.z);
}

__device__ void writeMask_0(uint index_0, bool valid_0)
{

#line 40
    uint word_0 = index_0 / 4U;
    uint _S47 = index_0 % 4U;

#line 41
    if(_S47 == 0U)
    {

#line 41
        *(&(globalParams_0->ray_mask_0)[word_0]) = 0U;

#line 41
    }
    uint * _S48 = (&(globalParams_0->ray_mask_0)[word_0]);

#line 42
    *_S48 = (*_S48) | (uint(valid_0) << (_S47 * 8U));
    return;
}


#line 52
__device__ void buildRay_0(uint ray_1)
{

#line 52
    float hu_0;

#line 52
    RayGeometry_0 _S49 = slang_ldg_1((&(globalParams_0->ray_geometry_0)[ray_1]));

    int3  originFP_1 = make_int3 (_S49.originZ_0, _S49.originY_0, _S49.originX_0);
    int3  stepFP_1 = make_int3 (_S49.stepZ_0, _S49.stepY_0, _S49.stepX_0);
    float _S50 = (F32_max(((F32_abs((_S49.originHU_0)))), (1.0f)));
    int3  _S51 = patchCorner_0();
    writeGeometry_0(ray_1, originFP_1, stepFP_1);

#line 58
    bool stopped_0 = false;

#line 58
    uint k_0 = 0U;

#line 58
    uint validCount_0 = 0U;


    for(;;)
    {

#line 61
        if(k_0 < 120U)
        {
        }
        else
        {

#line 61
            break;
        }

#line 15 "packages/vessel-rays/src/vessel_rays/webgpu/rays.slang"
        uint _S52 = k_0 + 1U;

#line 15
        int3  posFP_1 = originFP_1 + stepFP_1 * make_int3 (int(_S52));

#line 63 "packages/vessel-inference/src/ray_patch_inference/webgpu/patch_inputs.slang"
        int3  voxel_0 = roundVoxel_0(posFP_1);
        int3  local_0 = voxel_0 - _S51;

#line 64
        bool valid_1;


        if(!stopped_0)
        {

#line 67
            valid_1 = inVolume_0(voxel_0);

#line 67
        }
        else
        {

#line 67
            valid_1 = false;

#line 67
        }
        uint sample_0 = ray_1 * 120U + k_0;
        if(valid_1)
        {

#line 69
            hu_0 = sampleHU_0(posFP_1);

#line 69
        }
        else
        {

#line 69
            hu_0 = 0.0f;

#line 69
        }
        *(&(globalParams_0->ray_hu_0)[sample_0]) = hu_0;
        *(&(globalParams_0->ray_features_0)[sample_0 * 2U]) = hu_0 / _S50;

        uint2  * _S53 = (&(globalParams_0->voxel_indices_0)[sample_0]);

#line 73
        bool _S54;

#line 73
        if(valid_1)
        {

#line 73
            _S54 = inPatch_0(local_0);

#line 73
        }
        else
        {

#line 73
            _S54 = false;

#line 73
        }

#line 73
        uint2  _S55;

#line 73
        if(_S54)
        {

#line 73
            _S55 = make_uint2 (patchIndex_0(local_0), 0U);

#line 73
        }
        else
        {

#line 73
            _S55 = make_uint2 (4294967295U, 4294967295U);

#line 73
        }

#line 73
        *_S53 = _S55;
        writeMask_0(sample_0, valid_1);
        if(valid_1)
        {

#line 75
            validCount_0 = validCount_0 + 1U;

#line 75
        }
        else
        {

#line 75
            stopped_0 = true;

#line 75
        }

#line 61
        k_0 = _S52;

#line 61
    }

#line 78
    float _S56 = (F32_max((float(validCount_0) - 1.0f), (1.0f)));

#line 78
    k_0 = 0U;
    for(;;)
    {

#line 79
        if(k_0 < 120U)
        {
        }
        else
        {

#line 79
            break;
        }
        float * _S57 = (&(globalParams_0->ray_features_0)[(ray_1 * 120U + k_0) * 2U + 1U]);

#line 81
        if(k_0 < validCount_0)
        {

#line 81
            hu_0 = float(k_0) / _S56;

#line 81
        }
        else
        {

#line 81
            hu_0 = 0.0f;

#line 81
        }

#line 81
        *_S57 = hu_0;

#line 79
        k_0 = k_0 + 1U;

#line 79
    }



    return;
}


#line 84
__device__ void buildPatch_0(uint index_1)
{

#line 85
    uint z_2 = index_1 / 2304U;
    uint rem_0 = index_1 - z_2 * 48U * 48U;
    uint y_5 = rem_0 / 48U;

    int3  voxel_1 = patchCorner_0() + make_int3 (int(z_2), int(y_5), int(rem_0 - y_5 * 48U));

#line 89
    float value_1;
    if(inVolume_0(voxel_1))
    {

#line 90
        float _S58 = __ldg((&(globalParams_0->volume_zyx_0)[volumeIndex_0(voxel_1)]));

#line 90
        value_1 = _S58;

#line 90
    }
    else
    {

#line 90
        value_1 = 0.0f;

#line 90
    }

#line 90
    PatchConfig_0 _S59 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

    float * _S60 = (&(globalParams_0->ct_patch_0)[index_1]);

#line 92
    if((_S59.h0_0) > 9.99999997475242708e-07f)
    {

#line 92
        value_1 = value_1 / _S59.h0_0;

#line 92
    }

#line 92
    *_S60 = value_1;
    return;
}


extern "C" __global__ void main_0()
{

#line 97
    uint3  _S61 = blockIdx * blockDim + threadIdx;

#line 97
    PatchConfig_0 _S62 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

    uint _S63 = _S61.x;

#line 99
    if(_S63 < (_S62.rayCount_0))
    {

#line 99
        buildRay_0(_S63);

#line 99
        return;
    }

#line 100
    uint patchTask_0 = _S63 - _S62.rayCount_0;
    if(patchTask_0 < 110592U)
    {

#line 101
        buildPatch_0(patchTask_0);

#line 101
    }
    return;
}
