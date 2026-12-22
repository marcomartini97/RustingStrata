// One CTA owns a row. Keep the 256 summation lanes of rms_norm and
// eliminate its second activation read. The other 256 lanes in rms_norm
// contribute only zeros to block_sum. Each lane owns its in-place writes.
template<int N>
__device__ __forceinline__ void rms_cached_row(float* x, const float* w, float* out,
                                               float eps, const float* res) {
    float a[N / 256], sum = 0.f;
    #pragma unroll
    for (int j = 0; j < N / 256; ++j) {
        int i = threadIdx.x + 256 * j;
        float v = x[i];
        if (res) {
            v += res[i];
            x[i] = v;
        }
        a[j] = v;
        sum += v * v;
    }
    float scale = 1.f / sqrtf(block_sum(sum) / (float)N + eps);
    #pragma unroll
    for (int j = 0; j < N / 256; ++j) {
        int i = threadIdx.x + 256 * j;
        out[i] = a[j] * scale * w[i];
    }
}

extern "C" __global__ void rms_cached(float* x, int xs, const float* w, float* out,
                                      int ys, int n, float eps, const float* res, int wr) {
    size_t r = blockIdx.x;
    x += r * xs;
    if (res) res += r * xs;
    out += r * ys;
    w += (r % wr) * n;
    if (n == 768) rms_cached_row<768>(x, w, out, eps, res);  // the latents of NemoChonk's experts
    else if (n == 2048) rms_cached_row<2048>(x, w, out, eps, res);
    else if (n == 4096) rms_cached_row<4096>(x, w, out, eps, res);
    else rms_cached_row<8192>(x, w, out, eps, res);
}

// Ada processes pairs to keep more warps available on short batches.
// Blackwell processes four values with one 128-bit load per operand.
#if STRATA_VEC == 2
typedef float2 StrataVec;
#else
typedef float4 StrataVec;
#endif

template<bool Clamp>
__device__ __forceinline__ float gate_value(float g, float u, float lim) {
    if (Clamp) {
        g = fminf(g, lim);
        u = fminf(fmaxf(u, -lim), lim);
    }
    return silu(g) * u;
}

extern "C" __global__ void swiglu_vec(StrataVec* g, const StrataVec* u, int n, float lim, int clamp) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n / STRATA_VEC) return;
    StrataVec a = g[i], b = u[i];
    #define GATE(c) a.c = clamp ? gate_value<true>(a.c, b.c, lim) : gate_value<false>(a.c, b.c, lim)
    GATE(x);
    GATE(y);
    #if STRATA_VEC == 4
    GATE(z);
    GATE(w);
    #endif
    #undef GATE
    g[i] = a;
}

extern "C" __global__ void add_vec(StrataVec* x, const StrataVec* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n / STRATA_VEC) return;
    StrataVec a = x[i], b = y[i];
    a.x += b.x;
    a.y += b.y;
    #if STRATA_VEC == 4
    a.z += b.z;
    a.w += b.w;
    #endif
    x[i] = a;
}

// NemoChonk's expert activation (nemo_act).
__device__ __forceinline__ float nemo_act_value(float x) {
    float a = x > 0.f ? 16.f * tanhf(x * 0.0625f) : 0.f;
    return a * a;
}

extern "C" __global__ void nemo_act_vec(StrataVec* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n / STRATA_VEC) return;
    StrataVec a = x[i];
    a.x = nemo_act_value(a.x);
    a.y = nemo_act_value(a.y);
    #if STRATA_VEC == 4
    a.z = nemo_act_value(a.z);
    a.w = nemo_act_value(a.w);
    #endif
    x[i] = a;
}

// nemo_hc_add: the three interleaved streams of STRATA_VEC channels are three vectors.
extern "C" __global__ void nemo_hc_add_vec(StrataVec* s, const StrataVec* y, const StrataVec* z,
                                           const float* mix, const float* write, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n / STRATA_VEC) return;
    union { StrataVec v[3]; float f[3 * STRATA_VEC]; } a;
    union { StrataVec v; float f[STRATA_VEC]; } u, r;
    #pragma unroll
    for (int j = 0; j < 3; ++j) a.v[j] = s[3 * i + j];
    u.v = y[i];
    if (z) r.v = z[i];
    #pragma unroll
    for (int k = 0; k < STRATA_VEC; ++k) {
        float s0 = a.f[3 * k], s1 = a.f[3 * k + 1], s2 = a.f[3 * k + 2];
        float d = u.f[k] + (z ? r.f[k] : 0.f);
        a.f[3 * k]     = s0 * mix[0] + s1 * mix[1] + s2 * mix[2] + write[0] * d;
        a.f[3 * k + 1] = s0 * mix[3] + s1 * mix[4] + s2 * mix[5] + write[1] * d;
        a.f[3 * k + 2] = s0 * mix[6] + s1 * mix[7] + s2 * mix[8] + write[2] * d;
    }
    #pragma unroll
    for (int j = 0; j < 3; ++j) s[3 * i + j] = a.v[j];
}
