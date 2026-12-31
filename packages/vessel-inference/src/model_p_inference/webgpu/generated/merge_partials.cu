#include "slang-cuda-prelude.h"


#line 5 "packages/vessel-inference/src/model_p_inference/webgpu/merge_partials.slang"
struct MergeConfig_0
{
    uint features_0;
    uint voxels_0;
    uint firstChunk_0;
    uint invocations_0;
};


#line 21
struct GlobalParams_0
{
    StructuredBuffer<MergeConfig_0> config_0;
    StructuredBuffer<float> chunk_sum_0;
    StructuredBuffer<float> chunk_max_0;
    StructuredBuffer<float> chunk_count_0;
    RWStructuredBuffer<float> feature_sum_0;
    RWStructuredBuffer<float> feature_max_0;
    RWStructuredBuffer<float> feature_count_0;
};


#line 21
extern "C" __constant__ GlobalParams_0 SLANG_globalParams;
#define globalParams_0 (&SLANG_globalParams)

#line 13851 "hlsl.meta.slang"
static __device__ MergeConfig_0 slang_ldg_0(MergeConfig_0 * ptr_0)
{

#line 13851
    uint _S1 = __ldg(&ptr_0->features_0);

#line 13851
    uint _S2 = __ldg(&ptr_0->voxels_0);

#line 13851
    uint _S3 = __ldg(&ptr_0->firstChunk_0);

#line 13851
    uint _S4 = __ldg(&ptr_0->invocations_0);

#line 13851
    MergeConfig_0 _S5 = { _S1, _S2, _S3, _S4 };

#line 13851
    return _S5;
}


#line 17 "packages/vessel-inference/src/model_p_inference/webgpu/merge_partials.slang"
extern "C" __global__ void main_0()
{

#line 17
    float _S6;

#line 17
    uint3  _S7 = blockIdx * blockDim + threadIdx;

#line 17
    MergeConfig_0 _S8 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

    bool _S9 = (_S8.firstChunk_0) != 0U;
    uint _S10 = _S7.x;

#line 20
    uint i_0 = _S10;

#line 20
    for(;;)
    {

#line 20
        if(i_0 < (_S8.features_0))
        {
        }
        else
        {

#line 20
            break;
        }

#line 21
        float * _S11 = (&(globalParams_0->feature_sum_0)[i_0]);

#line 21
        if(_S9)
        {

#line 21
            float _S12 = __ldg((&(globalParams_0->chunk_sum_0)[i_0]));

#line 21
            _S6 = _S12;

#line 21
        }
        else
        {

#line 21
            float _S13 = *(&(globalParams_0->feature_sum_0)[i_0]);

#line 21
            float _S14 = __ldg((&(globalParams_0->chunk_sum_0)[i_0]));

#line 21
            _S6 = _S13 + _S14;

#line 21
        }

#line 21
        *_S11 = _S6;
        float * _S15 = (&(globalParams_0->feature_max_0)[i_0]);

#line 22
        float _S16;

#line 22
        if(_S9)
        {

#line 22
            float _S17 = __ldg((&(globalParams_0->chunk_max_0)[i_0]));

#line 22
            _S16 = _S17;

#line 22
        }
        else
        {

#line 22
            float _S18 = *(&(globalParams_0->feature_max_0)[i_0]);

#line 22
            float _S19 = __ldg((&(globalParams_0->chunk_max_0)[i_0]));

#line 22
            _S16 = (F32_max((_S18), (_S19)));

#line 22
        }

#line 22
        *_S15 = _S16;

#line 20
        i_0 = i_0 + _S8.invocations_0;

#line 20
    }

#line 20
    i_0 = _S10;



    for(;;)
    {

#line 24
        if(i_0 < (_S8.voxels_0))
        {
        }
        else
        {

#line 24
            break;
        }

#line 25
        float * _S20 = (&(globalParams_0->feature_count_0)[i_0]);

#line 25
        if(_S9)
        {

#line 25
            float _S21 = __ldg((&(globalParams_0->chunk_count_0)[i_0]));

#line 25
            _S6 = _S21;

#line 25
        }
        else
        {

#line 25
            float _S22 = *(&(globalParams_0->feature_count_0)[i_0]);

#line 25
            float _S23 = __ldg((&(globalParams_0->chunk_count_0)[i_0]));

#line 25
            _S6 = _S22 + _S23;

#line 25
        }

#line 25
        *_S20 = _S6;

#line 24
        i_0 = i_0 + _S8.invocations_0;

#line 24
    }


    return;
}
