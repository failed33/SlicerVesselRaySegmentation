#include "slang-cuda-prelude.h"


#line 4 "packages/vessel-inference/src/model_p_inference/webgpu/context_crop.slang"
struct ContextConfig_0
{
    uint depth_0;
    uint height_0;
    uint width_0;
    int lowerZ_0;
    int lowerY_0;
    int lowerX_0;
    uint contextDepth_0;
    uint contextHeight_0;
    uint contextWidth_0;
    uint invocations_0;
};


#line 30
struct GlobalParams_0
{
    StructuredBuffer<ContextConfig_0> config_0;
    StructuredBuffer<float> volume_zyx_0;
    RWStructuredBuffer<float> ct_context_0;
};


#line 30
extern "C" __constant__ GlobalParams_0 SLANG_globalParams;
#define globalParams_0 (&SLANG_globalParams)

#line 13087 "hlsl.meta.slang"
__device__ int3  min_0(int3  x_0, int3  y_0)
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
        *_slang_vector_get_element_ptr(&result_0, i_0) = (I32_min((_slang_vector_get_element(x_0, i_0)), (_slang_vector_get_element(y_0, i_0))));

#line 7378
        i_0 = i_0 + int(1);

#line 7378
    }

#line 7378
    return result_0;
}


#line 12825
__device__ int3  max_0(int3  x_1, int3  y_1)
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
        *_slang_vector_get_element_ptr(&result_1, i_1) = (I32_max((_slang_vector_get_element(x_1, i_1)), (_slang_vector_get_element(y_1, i_1))));

#line 7378
        i_1 = i_1 + int(1);

#line 7378
    }

#line 7378
    return result_1;
}


#line 9106
__device__ int3  clamp_0(int3  x_2, int3  minBound_0, int3  maxBound_0)
{

#line 9124
    return min_0(max_0(x_2, minBound_0), maxBound_0);
}


#line 9124
__device__ ContextConfig_0 slang_ldg_0(ContextConfig_0 * ptr_0)
{

#line 9124
    uint _S1 = __ldg(&ptr_0->depth_0);

#line 9124
    uint _S2 = __ldg(&ptr_0->height_0);

#line 9124
    uint _S3 = __ldg(&ptr_0->width_0);

#line 9124
    int _S4 = __ldg(&ptr_0->lowerZ_0);

#line 9124
    int _S5 = __ldg(&ptr_0->lowerY_0);

#line 9124
    int _S6 = __ldg(&ptr_0->lowerX_0);

#line 9124
    uint _S7 = __ldg(&ptr_0->contextDepth_0);

#line 9124
    uint _S8 = __ldg(&ptr_0->contextHeight_0);

#line 9124
    uint _S9 = __ldg(&ptr_0->contextWidth_0);

#line 9124
    uint _S10 = __ldg(&ptr_0->invocations_0);

#line 9124
    ContextConfig_0 _S11 = { _S1, _S2, _S3, _S4, _S5, _S6, _S7, _S8, _S9, _S10 };

#line 9124
    return _S11;
}


#line 8 "packages/vessel-rays/src/vessel_rays/webgpu/rays.slang"
__device__ int3  dimensions_0()
{

#line 8
    ContextConfig_0 _S12 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

#line 8
    int _S13 = int(_S12.depth_0);

#line 8
    ContextConfig_0 _S14 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

#line 8
    int _S15 = int(_S14.height_0);

#line 8
    ContextConfig_0 _S16 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

#line 8
    return make_int3 (_S13, _S15, int(_S16.width_0));
}


#line 10
__device__ uint volumeIndex_0(int3  v_0)
{

#line 11
    uint _S17 = uint(v_0.x);

#line 11
    ContextConfig_0 _S18 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

#line 11
    uint _S19 = _S17 * _S18.height_0;

#line 11
    ContextConfig_0 _S20 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

#line 11
    uint _S21 = _S19 * _S20.width_0;

#line 11
    uint _S22 = uint(v_0.y);

#line 11
    ContextConfig_0 _S23 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

#line 11
    return _S21 + _S22 * _S23.width_0 + uint(v_0.z);
}


#line 24
__device__ float loadClamped_0(int3  v_1)
{

#line 24
    float _S24 = __ldg((&(globalParams_0->volume_zyx_0)[volumeIndex_0(clamp_0(v_1, make_int3 (int(0)), dimensions_0() - make_int3 (int(1))))]));

#line 24
    return _S24;
}


#line 19 "packages/vessel-inference/src/model_p_inference/webgpu/context_crop.slang"
extern "C" __global__ void main_0()
{

#line 19
    uint3  _S25 = blockIdx * blockDim + threadIdx;

#line 19
    ContextConfig_0 _S26 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

    int3  _S27 = make_int3 (_S26.lowerZ_0, _S26.lowerY_0, _S26.lowerX_0);
    uint plane_0 = _S26.contextHeight_0 * _S26.contextWidth_0;
    uint _S28 = _S26.contextDepth_0 * plane_0;

#line 23
    uint index_0 = _S25.x;
    for(;;)
    {

#line 24
        if(index_0 < _S28)
        {
        }
        else
        {

#line 24
            break;
        }

#line 25
        uint z_0 = index_0 / plane_0;
        uint rem_0 = index_0 - z_0 * plane_0;
        uint y_2 = rem_0 / _S26.contextWidth_0;


        *(&(globalParams_0->ct_context_0)[index_0]) = loadClamped_0(_S27 + make_int3 (int(z_0), int(y_2), int(rem_0 - y_2 * _S26.contextWidth_0))) / 1000.0f;

#line 24
        index_0 = index_0 + _S26.invocations_0;

#line 24
    }

#line 32
    return;
}
