#include "slang-cuda-prelude.h"


#line 5 "packages/vessel-inference/src/model_p_inference/webgpu/store_core.slang"
struct StoreConfig_0
{
    uint channels_0;
    uint levelDepth_0;
    uint levelHeight_0;
    uint levelWidth_0;
    uint coreDepth_0;
    uint coreHeight_0;
    uint coreWidth_0;
    uint offsetZ_0;
    uint offsetY_0;
    uint offsetX_0;
    uint slot_0;
    uint invocations_0;
};


#line 33
struct GlobalParams_0
{
    StructuredBuffer<StoreConfig_0> config_0;
    StructuredBuffer<float> level_0;
    RWStructuredBuffer<float> atlas_0;
};


#line 33
extern "C" __constant__ GlobalParams_0 SLANG_globalParams;
#define globalParams_0 (&SLANG_globalParams)

#line 93 "core"
__device__ StoreConfig_0 slang_ldg_0(StoreConfig_0 * ptr_0)
{

#line 93
    uint _S1 = __ldg(&ptr_0->channels_0);

#line 93
    uint _S2 = __ldg(&ptr_0->levelDepth_0);

#line 93
    uint _S3 = __ldg(&ptr_0->levelHeight_0);

#line 93
    uint _S4 = __ldg(&ptr_0->levelWidth_0);

#line 93
    uint _S5 = __ldg(&ptr_0->coreDepth_0);

#line 93
    uint _S6 = __ldg(&ptr_0->coreHeight_0);

#line 93
    uint _S7 = __ldg(&ptr_0->coreWidth_0);

#line 93
    uint _S8 = __ldg(&ptr_0->offsetZ_0);

#line 93
    uint _S9 = __ldg(&ptr_0->offsetY_0);

#line 93
    uint _S10 = __ldg(&ptr_0->offsetX_0);

#line 93
    uint _S11 = __ldg(&ptr_0->slot_0);

#line 93
    uint _S12 = __ldg(&ptr_0->invocations_0);

#line 93
    StoreConfig_0 _S13 = { _S1, _S2, _S3, _S4, _S5, _S6, _S7, _S8, _S9, _S10, _S11, _S12 };

#line 93
    return _S13;
}


#line 19 "packages/vessel-inference/src/model_p_inference/webgpu/store_core.slang"
extern "C" __global__ void main_0()
{

#line 19
    uint3  _S14 = blockIdx * blockDim + threadIdx;

#line 19
    StoreConfig_0 _S15 = slang_ldg_0((&(globalParams_0->config_0)[int(0)]));

    uint plane_0 = _S15.coreHeight_0 * _S15.coreWidth_0;
    uint core_0 = _S15.coreDepth_0 * plane_0;
    uint _S16 = _S15.channels_0 * core_0;

#line 23
    uint index_0 = _S14.x;
    for(;;)
    {

#line 24
        if(index_0 < _S16)
        {
        }
        else
        {

#line 24
            break;
        }

#line 25
        uint channel_0 = index_0 / core_0;
        uint rem_0 = index_0 - channel_0 * core_0;
        uint z_0 = rem_0 / plane_0;
        uint rem_1 = rem_0 - z_0 * plane_0;
        uint y_0 = rem_1 / _S15.coreWidth_0;



        float * _S17 = (&(globalParams_0->atlas_0)[_S15.slot_0 * _S16 + index_0]);

#line 33
        float _S18 = __ldg((&(globalParams_0->level_0)[((channel_0 * _S15.levelDepth_0 + z_0 + _S15.offsetZ_0) * _S15.levelHeight_0 + y_0 + _S15.offsetY_0) * _S15.levelWidth_0 + (rem_1 - y_0 * _S15.coreWidth_0) + _S15.offsetX_0]));

#line 33
        *_S17 = _S18;

#line 24
        index_0 = index_0 + _S15.invocations_0;

#line 24
    }

#line 35
    return;
}
