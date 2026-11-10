// The Q16 ray lattice shared by every kernel that evaluates ray samples.
// FIXED_POINT_SCALE is vessel_rays.geometry's, passed by compile_shaders.py. Shifts
// by 16 and masks of 65535, here and in including kernels, are its floor and
// fraction; this guard is the one place that ties them to the scale.
#if FIXED_POINT_SCALE != 65536
#error Ray sampling requires the Q16 lattice.
#endif

// Sample k lies k + 1 steps beyond the unsampled origin.
// A macro keeps the including kernels' generated code identical to an inlined loop.
#define RAY_SAMPLE_FP(originFP, stepFP, k) ((originFP) + (stepFP) * int((k) + 1))
