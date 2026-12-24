// Convert a dense projection once per prompt chunk rather than for every tile
// of 128 positions. Match gemm_q's conversion and leave w.scale to the GEMM.
#if __CUDA_ARCH__ == 750 && !MMA_FMA
#define EXPAND_HALF(T, NAME, SBB)                                                                      \
    extern "C" __global__ void expand_half_##NAME(const u8* w, u16* out, int n) {                       \
        int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;                                          \
        if (i >= n) return;                                                                            \
        float v[8];                                                                                    \
        deq8s<T>(w + (i / 256) * SBB, (i % 256) / 8, v);                                             \
        *(uint4*)(out + i) = make_uint4(h2pack(v[0], v[1]), h2pack(v[2], v[3]),                        \
                                        h2pack(v[4], v[5]), h2pack(v[6], v[7]));                       \
    }
EXPAND_HALF(8, q8_0, 272)
EXPAND_HALF(12, q4_k, 144)
EXPAND_HALF(13, q5_k, 176)
EXPAND_HALF(14, q6_k, 210)
EXPAND_HALF(23, iq4_xs, 136)
#undef EXPAND_HALF
#endif
