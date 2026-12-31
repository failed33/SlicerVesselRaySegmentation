#include "slang-cuda-prelude.h"


#line 3 "packages/vessel-rays/src/vessel_rays/webgpu/raw_profiles.slang"
struct RawConfig_0
{
    uint depth_0;
    uint height_0;
    uint width_0;
    uint rayCount_0;
    uint samples_0;
};


#line 4
struct RayLattice_0
{
    int originZ_0;
    int originY_0;
    int originX_0;
    int stepZ_0;
    int stepY_0;
    int stepX_0;
};


#line 30
struct GlobalParams_0
{
    StructuredBuffer<RawConfig_0> config_0;
    StructuredBuffer<float> volume_zyx_0;
    StructuredBuffer<RayLattice_0> lattice_0;
    RWStructuredBuffer<float> hu_0;
    RWStructuredBuffer<int> voxel_indices_0;
    RWStructuredBuffer<int> valid_lengths_0;
};


#line 30
extern "C" __constant__ GlobalParams_0 SLANG_globalParams;
#define globalParams_0 (&SLANG_globalParams)

#line 13475 "hlsl.meta.slang"
static __device__ float lerp_0(float x_0, float y_0, float s_0)
{

#line 13487
    return x_0 + (y_0 - x_0) * s_0;
}


#line 9983
static __device__ int3  clamp_0(int3  x_1, int3  minBound_0, int3  maxBound_0)
{

#line 10001
    int3  result_0;

#line 10001
    *&((&result_0)->x) = (I32_max((x_1.x), (minBound_0.x)));

#line 10001
    *&((&result_0)->y) = (I32_max((x_1.y), (minBound_0.y)));

#line 10001
    *&((&result_0)->z) = (I32_max((x_1.z), (minBound_0.z)));

#line 10001
    int3  result_1;

#line 10001
    *&((&result_1)->x) = (I32_min((result_0.x), (maxBound_0.x)));

#line 10001
    *&((&result_1)->y) = (I32_min((result_0.y), (maxBound_0.y)));

#line 10001
    *&((&result_1)->z) = (I32_min((result_0.z), (maxBound_0.z)));

#line 10001
    return result_1;
}


#line 8575
static __device__ bool all_0(bool3  x_2)
{

#line 8575
    bool result_2 = true;

#line 8575
    int i_0 = int(0);

#line 8627
    for(;;)
    {

#line 8627
        if(i_0 < int(3))
        {
        }
        else
        {

#line 8627
            break;
        }

#line 8628
        if(result_2)
        {

#line 8628
            result_2 = (bool((_slang_vector_get_element(x_2, i_0))));

#line 8628
        }
        else
        {

#line 8628
            result_2 = false;

#line 8628
        }

#line 8627
        i_0 = i_0 + int(1);

#line 8627
    }

    return result_2;
}


#line 8629
static __device__ RawConfig_0 slang_ldg_0(RawConfig_0 * ptr_0)
{

#line 8629
    uint _S1 = __ldg(&ptr_0->depth_0);

#line 8629
    uint _S2 = __ldg(&ptr_0->height_0);

#line 8629
    uint _S3 = __ldg(&ptr_0->width_0);

#line 8629
    uint _S4 = __ldg(&ptr_0->rayCount_0);

#line 8629
    uint _S5 = __ldg(&ptr_0->samples_0);

#line 8629
    RawConfig_0 _S6 = { _S1, _S2, _S3, _S4, _S5 };

#line 8629
    return _S6;
}


#line 8629
static __device__ RayLattice_0 slang_ldg_1(RayLattice_0 * ptr_1)
{

#line 8629
    int _S7 = __ldg(&ptr_1->originZ_0);

#line 8629
    int _S8 = __ldg(&ptr_1->originY_0);

#line 8629
    int _S9 = __ldg(&ptr_1->originX_0);

#line 8629
    int _S10 = __ldg(&ptr_1->stepZ_0);

#line 8629
    int _S11 = __ldg(&ptr_1->stepY_0);

#line 8629
    int _S12 = __ldg(&ptr_1->stepX_0);

#line 8629
    RayLattice_0 _S13 = { _S7, _S8, _S9, _S10, _S11, _S12 };

#line 8629
    return _S13;
}


#line 13 "packages/vessel-rays/src/vessel_rays/webgpu/rays.slang"
static __device__ int roundFixed_0(int value_0)
{

    int quotient_0 = value_0 >> int(16);
    int remainder_0 = value_0 & int(65535);

    if(remainder_0 < int(32768))
    {

#line 19
        return quotient_0;
    }

#line 20
    if(remainder_0 > int(32768))
    {

#line 20
        return quotient_0 + int(1);
    }

#line 20
    int _S14;
    if((quotient_0 & int(1)) == int(0))
    {

#line 21
        _S14 = quotient_0;

#line 21
    }
    else
    {

#line 21
        _S14 = quotient_0 + int(1);

#line 21
    }

#line 21
    return _S14;
}


#line 23
static __device__ int3  roundVoxel_0(int3  v_0)
{

#line 23
    return make_int3 (roundFixed_0(v_0.x), roundFixed_0(v_0.y), roundFixed_0(v_0.z));
}


#line 8
static __device__ int3  dimensions_0()
{

#line 8
    RawConfig_0 _S15 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

#line 8
    int _S16 = int(_S15.depth_0);

#line 8
    RawConfig_0 _S17 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

#line 8
    int _S18 = int(_S17.height_0);

#line 8
    RawConfig_0 _S19 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

#line 8
    return make_int3 (_S16, _S18, int(_S19.width_0));
}


#line 9
static __device__ bool inVolume_0(int3  v_1)
{

#line 9
    bool _S20;

#line 9
    if(all_0(v_1 >= make_int3 (int(0))))
    {

#line 9
        _S20 = all_0(v_1 < (dimensions_0()));

#line 9
    }
    else
    {

#line 9
        _S20 = false;

#line 9
    }

#line 9
    return _S20;
}


#line 10
static __device__ uint volumeIndex_0(int3  v_2)
{

#line 11
    uint _S21 = uint(v_2.x);

#line 11
    RawConfig_0 _S22 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

#line 11
    uint _S23 = _S21 * _S22.height_0;

#line 11
    RawConfig_0 _S24 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

#line 11
    uint _S25 = _S23 * _S24.width_0;

#line 11
    uint _S26 = uint(v_2.y);

#line 11
    RawConfig_0 _S27 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

#line 11
    return _S25 + _S26 * _S27.width_0 + uint(v_2.z);
}


#line 24
static __device__ float loadClamped_0(int3  v_3)
{

#line 24
    float _S28 = __ldg((&(globalParams_0->volume_zyx_0)[volumeIndex_0(clamp_0(v_3, make_int3 (int(0)), dimensions_0() - make_int3 (int(1))))]));

#line 24
    return _S28;
}


#line 26
static __device__ float sampleHU_0(int3  posFP_0)
{

    int3  lo_0 = posFP_0 >> make_int3 (int(16));
    int3  _S29 = posFP_0 & make_int3 (int(65535));

#line 30
    float3  _S30 = make_float3 ((float)_S29.x, (float)_S29.y, (float)_S29.z);

#line 30
    float3  fraction_0 = _S30 / make_float3 (6.5536e+04f);
    float _S31 = fraction_0.z;



    float _S32 = fraction_0.y;

    return lerp_0(lerp_0(lerp_0(loadClamped_0(lo_0), loadClamped_0(lo_0 + make_int3 (int(0), int(0), int(1))), _S31), lerp_0(loadClamped_0(lo_0 + make_int3 (int(0), int(1), int(0))), loadClamped_0(lo_0 + make_int3 (int(0), int(1), int(1))), _S31), _S32), lerp_0(lerp_0(loadClamped_0(lo_0 + make_int3 (int(1), int(0), int(0))), loadClamped_0(lo_0 + make_int3 (int(1), int(0), int(1))), _S31), lerp_0(loadClamped_0(lo_0 + make_int3 (int(1), int(1), int(0))), loadClamped_0(lo_0 + make_int3 (int(1), int(1), int(1))), _S31), _S32), fraction_0.x);
}


#line 17 "packages/vessel-rays/src/vessel_rays/webgpu/raw_profiles.slang"
extern "C" __global__ void main_0()
{

#line 18
    uint ray_0 = (blockIdx * blockDim + threadIdx).x;

#line 18
    RawConfig_0 _S33 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));
    if(ray_0 >= (_S33.rayCount_0))
    {

#line 19
        return;
    }

#line 19
    RayLattice_0 _S34 = slang_ldg_1((&(globalParams_0->lattice_0)[ray_0]));

    int3  _S35 = make_int3 (_S34.originZ_0, _S34.originY_0, _S34.originX_0);
    int3  _S36 = make_int3 (_S34.stepZ_0, _S34.stepY_0, _S34.stepX_0);

#line 22
    RawConfig_0 _S37 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

#line 22
    uint validCount_0 = 0U;


    for(;;)
    {

#line 25
        if(validCount_0 < (_S37.samples_0))
        {
        }
        else
        {

#line 25
            break;
        }

#line 11 "packages/vessel-rays/src/vessel_rays/webgpu/ray_lattice.slang"
        uint _S38 = validCount_0 + 1U;

#line 11
        int3  posFP_1 = _S35 + _S36 * make_int3 (int(_S38));

#line 27 "packages/vessel-rays/src/vessel_rays/webgpu/raw_profiles.slang"
        int3  voxel_0 = roundVoxel_0(posFP_1);
        if(!inVolume_0(voxel_0))
        {

#line 28
            break;
        }

#line 29
        uint _S39 = ray_0 * _S37.samples_0 + validCount_0;

#line 29
        *(&(globalParams_0->hu_0)[_S39]) = sampleHU_0(posFP_1);
        *(&(globalParams_0->voxel_indices_0)[_S39]) = int(volumeIndex_0(voxel_0));

#line 25
        validCount_0 = _S38;

#line 25
    }

#line 32
    *(&(globalParams_0->valid_lengths_0)[ray_0]) = int(validCount_0);

#line 32
    uint k_0 = validCount_0;
    for(;;)
    {

#line 33
        if(k_0 < (_S37.samples_0))
        {
        }
        else
        {

#line 33
            break;
        }

#line 34
        uint _S40 = ray_0 * _S37.samples_0 + k_0;

#line 34
        *(&(globalParams_0->hu_0)[_S40]) = 0.0f;
        *(&(globalParams_0->voxel_indices_0)[_S40]) = int(-1);

#line 33
        k_0 = k_0 + 1U;

#line 33
    }



    return;
}
