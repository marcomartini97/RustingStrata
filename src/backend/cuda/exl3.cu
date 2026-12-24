// Dense EXL3 projections computed from the trellis (exl3.rs), compiled apart from kernels.cu on the first upload of
// such a matrix. y = scale * svh * H(inner (H(suh * x))), H the normalized 128-wide Hadamard transform and `inner`
// 16x16 tiles, output tile major, of 4 * k2 words each: exl3::matvec on the CPU is the reference.
// Rows of the matrix may be stored as (h, g, inner) groups and wanted as (g, h, inner) (NemoChonk's GDP k and v):
// `place` maps a stored row to its row in y. The product is written there already, so exl3_out works in place.
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;

__device__ __forceinline__ float unpack(u16 a) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(a));
    return x;
}
__device__ __forceinline__ u16 pack(float x) {
    u16 a;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(a) : "f"(x));
    return a;
}
// The mul1 codebook: 1024 + the byte sum of state * mult, through ExLlamaV3's fp16 affine map. The sum is below 1024,
// so it goes straight into the mantissa of 2^10.
__device__ __forceinline__ float affine(u32 state) {
    u32 n = __dp4a(state * 0x83dcd12du, 0x01010101u, 0u);
    return fmaf(__uint_as_float(0x44800000u + n * 8192u), 0.00676727294921875f, -10.3828125f);
}
// Its value rounded to fp16, by Dekker's split: equal to the conversion for all 1021 sums, at the rate of plain
// arithmetic. The intrinsics keep the compiler from fusing it away.
__device__ __forceinline__ float round16(float v) {
    float c = __fmul_rn(v, 8193.f);
    return __fsub_rn(c, __fsub_rn(c, v));
}
// The weights of one tile that belong to outputs g and g + 8 (g < 8) are 32 consecutive ones of the trellis: 16 * K2
// bits, each weight's 16-bit state ending at its last bit. `s` holds these bits and the 16 before them (the tile is a
// ring), first bit first.
template <int K2> struct Group {
    static constexpr int NW = 4 * K2, N = (16 * K2 + 47) / 32;
    u32 s[N + 1];
    __device__ __forceinline__ void load(const u32* tile, int g) {
        int b0 = 16 * g * K2 - 16, j = g ? b0 >> 5 : NW - 1;
        #pragma unroll
        for (int i = 0; i < N; i++) s[i] = tile[j + i < NW ? j + i : j + i - NW];
        s[N] = K2 % 2 ? tile[j + N < NW ? j + N : j + N - NW] : 0;
        if (K2 % 2 == 0 || b0 & 31)  // a half word in
            #pragma unroll
            for (int i = 0; i < N; i++) s[i] = s[i] << 16 | s[i + 1] >> 16;
    }
    // Weight t < 32: output g + 8 * half(t), input col(t).
    __device__ __forceinline__ float get(int t) const {
        int e = t / 2 * K2 + (t % 2 ? K2 : K2 / 2), q = e / 32, o = e % 32;
        return affine((o <= 16 ? s[q] >> (16 - o) : __funnelshift_l(s[q + 1], s[q], o) >> 16) & 65535u);
    }
    static __device__ __forceinline__ int half(int t) { return t >> 2 & 1; }
    static __device__ __forceinline__ int col(int t) { return (t >> 3) * 2 + (t >> 1 & 1) * 8 + (t & 1); }
};
__device__ __forceinline__ int place(int r, int rows, int h, int g) {
    if (g <= 1) return r;
    int inner = rows / (h * g), b = r / inner;
    return (b % g * h + b / g) * inner + r % inner;
}
__device__ __forceinline__ float hadamard(float v, float* tmp) {
    int i = threadIdx.x;
    for (int s = 1; s < 32; s *= 2) {
        float o = __shfl_xor_sync(0xffffffff, v, s);
        v = i & s ? o - v : v + o;
    }
    for (int s = 32; s < 128; s *= 2) {
        tmp[i] = v;
        __syncthreads();
        float o = tmp[i ^ s];
        __syncthreads();
        v = i & s ? o - v : v + o;
    }
    return v * 0.08838834764831845f;
}

// The scale of `exl3_scale` from the largest magnitude each of a block's 256 threads saw.
__device__ __forceinline__ void power(float m, float* sc) {
    for (int s = 16; s; s /= 2) m = fmaxf(m, __shfl_down_sync(0xffffffff, m, s));
    __shared__ float w[8];
    if (threadIdx.x % 32 == 0) w[threadIdx.x / 32] = m;
    __syncthreads();
    if (threadIdx.x) return;
    for (int i = 1; i < 8; i++) m = fmaxf(m, w[i]);
    // m in [2^e, 2^(e+1)) -> below 2^15 after the transform's factor of 11.3
    int e = (int)(__float_as_uint(m) >> 23) - 127;
    e = min(max(11 - e, -126), 127);
    *sc = m > 0.f ? __uint_as_float((u32)(e + 127) << 23) : 1.f;
}

// sc[t]: a power of two that keeps every transformed activation of row t inside fp16 (|H v| <= sqrt(128) max|v|).
extern "C" __global__ void exl3_scale(const float* x, int xs, const u16* suh, float* sc, int cols) {
    int t = blockIdx.x;
    float m = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) m = fmaxf(m, fabsf(x[(size_t)t * xs + i] * unpack(suh[i])));
    power(m, sc + t);
}

// out = H(suh * x): floats when sc is null, else halves of sc[t] times it.
extern "C" __global__ void exl3_in(const float* x, int xs, const u16* suh, void* out, const float* sc, int cols) {
    __shared__ float tmp[128];
    int t = blockIdx.y, i = blockIdx.x * 128 + threadIdx.x;
    float v = hadamard(x[(size_t)t * xs + i] * unpack(suh[i]), tmp);
    if (sc) ((u16*)out)[(size_t)t * cols + i] = pack(v * sc[t]);
    else ((float*)out)[(size_t)t * cols + i] = v;
}

// NT <= 4 activations a block and one output tile of 16 rows, in 64 threads: a thread takes 4 rows (two groups) of
// every 16th tile, so that the 16 activations it reads serve 64 weights. With `ids`, block row b covers the 128-row
// bands of rows ids[b / 8] one after another and y is n_ids bands of 128.
template <int K2, int NT>
__device__ __forceinline__ void rows_k(const u32* w, const float* xt, float* y, int ys, int cols, int rows, int h, int g,
                                       const u32* ids, int t0) {
    typedef Group<K2> G;
    // A step's 256 activations are read once a block, a step ahead like the weights.
    __shared__ __align__(16) float sx[NT][256];
    int b = blockIdx.x, c = threadIdx.x / 16, slot = threadIdx.x % 16;
    int n_it = cols / 16, ot = ids ? (int)(ids[b / 8] / 128) * 8 + b % 8 : b;
    const u32* rw = w + (size_t)ot * n_it * G::NW;
    float s[NT][2][2] = {};
    float4 nx[NT];
    G cur[2], next[2];
    auto fetch = [&](int i0) {
        if (i0 + slot < n_it) {
            const u32* tile = rw + (size_t)(i0 + slot) * G::NW;
            next[0].load(tile, c);
            next[1].load(tile, c + 4);
        }
        int i = i0 * 16 + 4 * threadIdx.x;
        #pragma unroll
        for (int m = 0; m < NT; m++)
            if (i < cols) nx[m] = *(const float4*)(xt + (size_t)(t0 + m) * cols + i);
    };
    fetch(0);
    for (int i0 = 0; i0 < n_it; i0 += 16) {
        cur[0] = next[0]; cur[1] = next[1];
        #pragma unroll
        for (int m = 0; m < NT; m++) *(float4*)(sx[m] + 4 * threadIdx.x) = nx[m];
        __syncthreads();
        if (i0 + 16 < n_it) fetch(i0 + 16);
        if (i0 + slot < n_it) {
            float v[NT][16];
            #pragma unroll
            for (int m = 0; m < NT; m++)
                #pragma unroll
                for (int i = 0; i < 4; i++) *(float4*)(v[m] + 4 * i) = *(const float4*)(sx[m] + slot * 16 + 4 * i);
            #pragma unroll
            for (int t = 0; t < 32; t++) {
                #pragma unroll
                for (int k = 0; k < 2; k++) {
                    float q = round16(cur[k].get(t));
                    #pragma unroll
                    for (int m = 0; m < NT; m++) s[m][k][G::half(t)] = fmaf(q, v[m][G::col(t)], s[m][k][G::half(t)]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int m = 0; m < NT; m++)
        #pragma unroll
        for (int k = 0; k < 2; k++)
            #pragma unroll
            for (int hh = 0; hh < 2; hh++) {
                float v = s[m][k][hh];
                #pragma unroll
                for (int d = 8; d; d /= 2) v += __shfl_down_sync(0xffffffff, v, d, 16);
                int r = b * 16 + c + 4 * k + 8 * hh;
                if (!slot) y[(size_t)(t0 + m) * ys + (ids ? r : place(r, rows, h, g))] = v;
            }
}

extern "C" __global__ void exl3_out(float* y, int ys, const u16* svh, float scale, int rows, int h, int g) {
    __shared__ float tmp[128];
    int i = blockIdx.x * 128 + threadIdx.x;
    float* p = y + (size_t)blockIdx.y * ys + place(i, rows, h, g);
    *p = hadamard(*p, tmp) * unpack(svh[i]) * scale;
}

// exl3_out for exl3_rows with `ids`: y[t][i] = row ids[i] of the product, from the bands in `band` (bs a row).
extern "C" __global__ void exl3_out_ids(const float* band, int bs, float* y, int ys, const u16* svh, float scale, const u32* ids) {
    __shared__ float tmp[128];
    int b = blockIdx.x, i = threadIdx.x;
    float v = hadamard(band[(size_t)blockIdx.y * bs + b * 128 + i], tmp);
    if (i == (int)(ids[b] % 128)) y[(size_t)blockIdx.y * ys + b] = v * unpack(svh[ids[b]]) * scale;
}

#if __CUDA_ARCH__ >= 750
__device__ __forceinline__ void mma16816(float* c, const u32* a, const u32* b) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[2]), "r"(a[3]), "r"(b[1]));
#endif
}

// The product for a prompt: 128 activations (halves) by 64 rows a block of 256 threads, 64 inputs a step, fp32 sums.
// Half of the threads decode a step's 16 tiles and the other half load its activations, during the step before.
template <int K2>
__device__ __forceinline__ void gemm_k(const u32* w, const u16* xt, const float* sc, float* y, int ys, int nt, int cols,
                                       int rows, int h, int g, int m0) {
    constexpr int BK = 64, P = BK + 8;
    __shared__ __align__(16) u16 xs[128 * P], ws[64 * P];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, t = lane & 3;
    int n0 = blockIdx.x * 64, cnt = min(128, nt - m0), n_it = cols / 16;
    int wm = (warp >> 1) * 32, wn = (warp & 1) * 32, tt = tid % 16, c = tid / 16;
    u32 buf[32];
    auto fetch = [&](int kb) {
        if (tid < 128) {
            Group<K2> a;
            a.load(w + ((size_t)(n0 / 16 + tt / 4) * n_it + kb / 16 + tt % 4) * (4 * K2), c);
            #pragma unroll
            for (int i = 0; i < 16; i++) buf[i] = pack(a.get(2 * i)) | (u32)pack(a.get(2 * i + 1)) << 16;
        } else {
            #pragma unroll
            for (int q = 0; q < 8; q++) {
                int i = tid - 128 + q * 128, r = i / 8;
                uint4 v = r < cnt ? *(const uint4*)(xt + (size_t)(m0 + r) * cols + kb + i % 8 * 8) : make_uint4(0, 0, 0, 0);
                buf[4 * q] = v.x; buf[4 * q + 1] = v.y; buf[4 * q + 2] = v.z; buf[4 * q + 3] = v.w;
            }
        }
    };
    auto store = [&]() {
        if (tid < 128) {
            #pragma unroll
            for (int i = 0; i < 16; i++)
                *(u32*)(ws + (tt / 4 * 16 + c + 8 * Group<K2>::half(2 * i)) * P + tt % 4 * 16 + Group<K2>::col(2 * i)) = buf[i];
        } else {
            #pragma unroll
            for (int q = 0; q < 8; q++) {
                int i = tid - 128 + q * 128;
                *(uint4*)(xs + i / 8 * P + i % 8 * 8) = make_uint4(buf[4 * q], buf[4 * q + 1], buf[4 * q + 2], buf[4 * q + 3]);
            }
        }
    };
    float acc[2][4][4] = {};
    fetch(0);
    for (int kb = 0; kb < cols; kb += BK) {
        store();
        __syncthreads();
        if (kb + BK < cols) fetch(kb + BK);
        if (wm < cnt)
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            u32 a[2][4], b[4][2];
            #pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                const u16* q = xs + (wm + mt * 16 + g8) * P + kk + 2 * t;
                a[mt][0] = *(const u32*)q; a[mt][1] = *(const u32*)(q + 8 * P);
                a[mt][2] = *(const u32*)(q + 8); a[mt][3] = *(const u32*)(q + 8 * P + 8);
            }
            #pragma unroll
            for (int n = 0; n < 4; n++) {
                const u16* q = ws + (wn + n * 8 + g8) * P + kk + 2 * t;
                b[n][0] = *(const u32*)q; b[n][1] = *(const u32*)(q + 8);
            }
            #pragma unroll
            for (int mt = 0; mt < 2; mt++)
                #pragma unroll
                for (int n = 0; n < 4; n++) mma16816(acc[mt][n], a[mt], b[n]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int mt = 0; mt < 2; mt++)
        #pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            int r = wm + mt * 16 + g8 + 8 * hh;
            if (r >= cnt) continue;
            float inv = 1.f / sc[m0 + r];
            #pragma unroll
            for (int n = 0; n < 4; n++) {
                int o = place(n0 + wn + n * 8 + 2 * t, rows, h, g);
                float* yr = y + (size_t)(m0 + r) * ys + o;
                yr[0] = acc[mt][n][2 * hh] * inv;
                yr[1] = acc[mt][n][2 * hh + 1] * inv;
            }
        }
}
#endif

// The routed experts of NemoChonk's packs. A group is one expert, `offset` 16-byte units from `base`, with up to 4 or 128
// of the pairs that use it; a pair is a token and the expert's weight for it. An expert is
// [up trellis | down trellis | up suh, svh | down suh, svh]. `p0` and `g0` are a launch's first pair and group.
constexpr int LAT = 768, FF = 4096;
struct Set { u32 offset, ku, kd, first, count, pad; };
struct Pair { u32 set, tok; float weight; };
__device__ __forceinline__ const u32* trellis(const u8* base, const Set& g, int down) {
    return (const u32*)(base + (size_t)g.offset * 16 + (down ? LAT * FF / 16 * g.ku : 0));
}
__device__ __forceinline__ const u16* scales(const u8* base, const Set& g) {
    return (const u16*)(base + (size_t)g.offset * 16 + LAT * FF / 16 * (g.ku + g.kd));
}
// Of the latent times suh, or of hidden rows that have it.
extern "C" __global__ void exl_scale(const u8* base, const Set* sets, const Pair* pairs, int p0, const float* x, float* sc, int hidden) {
    int q = p0 + blockIdx.x;
    float m = 0.f;
    if (hidden) for (int i = threadIdx.x; i < FF; i += blockDim.x) m = fmaxf(m, fabsf(x[(size_t)q * FF + i]));
    else {
        const u16* suh = scales(base, sets[pairs[q].set]);
        for (int i = threadIdx.x; i < LAT; i += blockDim.x) m = fmaxf(m, fabsf(x[(size_t)pairs[q].tok * LAT + i] * unpack(suh[i])));
    }
    power(m, sc + q);
}
extern "C" __global__ void exl_in(const u8* base, const Set* sets, const Pair* pairs, int p0, const float* latent, void* out, const float* sc) {
    __shared__ float tmp[128];
    int q = p0 + blockIdx.y, i = blockIdx.x * 128 + threadIdx.x;
    float v = hadamard(latent[(size_t)pairs[q].tok * LAT + i] * unpack(scales(base, sets[pairs[q].set])[i]), tmp);
    if (sc) ((u16*)out)[(size_t)q * LAT + i] = pack(v * sc[q]);
    else ((float*)out)[(size_t)q * LAT + i] = v;
}
// Finishes the up projection, squares its soft-capped positive part and starts the down projection, whose transform
// `exl_half` does when the scale has to be known first.
extern "C" __global__ void exl_act(const u8* base, const Set* sets, const Pair* pairs, int p0, float* a, int half) {
    __shared__ float tmp[128];
    int q = p0 + blockIdx.y, i = blockIdx.x * 128 + threadIdx.x;
    const u16* s = scales(base, sets[pairs[q].set]) + LAT;
    float v = hadamard(a[(size_t)q * FF + i], tmp) * unpack(s[i]);
    float t = 16.f * tanhf(fmaxf(v, 0.f) / 16.f);
    v = t * t * unpack(s[FF + i]);
    a[(size_t)q * FF + i] = half ? v : hadamard(v, tmp);
}
extern "C" __global__ void exl_half(int p0, const float* a, u16* out, const float* sc) {
    __shared__ float tmp[128];
    int q = p0 + blockIdx.y, i = blockIdx.x * 128 + threadIdx.x;
    out[(size_t)q * FF + i] = pack(hadamard(a[(size_t)q * FF + i], tmp) * sc[q]);
}
// Finishes the down projections and adds them to their tokens' sums: token t has pairs order[start[t]..start[t + 1]].
extern "C" __global__ void exl_reduce(const u8* base, const Set* sets, const Pair* pairs, const float* y, float* out,
                                      const u32* start, const u32* order) {
    __shared__ float tmp[128];
    int t = blockIdx.y, i = blockIdx.x * 128 + threadIdx.x;
    float sum = out[(size_t)t * LAT + i];
    for (u32 o = start[t]; o < start[t + 1]; o++) {
        Pair p = pairs[order[o]];
        sum = fmaf(hadamard(y[(size_t)order[o] * LAT + i], tmp) * unpack(scales(base, sets[p.set])[LAT + 2 * FF + i]), p.weight, sum);
    }
    out[(size_t)t * LAT + i] = sum;
}

#if __CUDA_ARCH__ >= 750
#define GEMM_K(K2)                                                                                                       \
    extern "C" __global__ void exl3_gemm_##K2(const u32* w, const u16* xt, const float* sc, float* y, int ys, int nt,   \
                                              int cols, int rows, int h, int g) {                                        \
        gemm_k<K2>(w, xt, sc, y, ys, nt, cols, rows, h, g, blockIdx.y * 128);                                                         \
    }
#define MANY_K(K2)                                                                                                      \
    extern "C" __global__ void exl_many_##K2(const u8* base, const Set* sets, int g0, const u16* xt, const float* sc,   \
                                             float* y, int down) {                                                      \
        Set g = sets[g0 + blockIdx.y];                                                                                  \
        int cols = down ? FF : LAT, rows = down ? LAT : FF;                                                             \
        gemm_k<K2>(trellis(base, g, down), xt + (size_t)g.first * cols, sc + g.first, y + (size_t)g.first * rows, rows, \
                   g.count, cols, rows, 1, 1, 0);                                                                       \
    }
#else
#define GEMM_K(K2)
#define MANY_K(K2)
#endif
#define FEW_K(K2)                                                                                                       \
    extern "C" __global__ void exl_few_##K2(const u8* base, const Set* sets, int g0, const float* x, float* y, int down) {\
        Set g = sets[g0 + blockIdx.y];                                                                                  \
        int cols = down ? FF : LAT, rows = down ? LAT : FF;                                                             \
        const u32* w = trellis(base, g, down);                                                                          \
        x += (size_t)g.first * cols;                                                                                    \
        y += (size_t)g.first * rows;                                                                                    \
        switch (g.count) {                                                                                              \
            case 1: rows_k<K2, 1>(w, x, y, rows, cols, rows, 1, 1, 0, 0); break;                                        \
            case 2: rows_k<K2, 2>(w, x, y, rows, cols, rows, 1, 1, 0, 0); break;                                        \
            case 3: rows_k<K2, 3>(w, x, y, rows, cols, rows, 1, 1, 0, 0); break;                                        \
            default: rows_k<K2, 4>(w, x, y, rows, cols, rows, 1, 1, 0, 0);                                              \
        }                                                                                                               \
    }
#define RATE(K2)                                                                                                         \
    extern "C" __global__ void exl3_rows_##K2(const u32* w, const float* xt, float* y, int ys, int nt, int cols,         \
                                              int rows, int h, int g, const u32* ids) {                                  \
        switch (min(4, nt - (int)blockIdx.y * 4)) {                                                                      \
            case 1: rows_k<K2, 1>(w, xt, y, ys, cols, rows, h, g, ids, blockIdx.y * 4); break;                                       \
            case 2: rows_k<K2, 2>(w, xt, y, ys, cols, rows, h, g, ids, blockIdx.y * 4); break;                                       \
            case 3: rows_k<K2, 3>(w, xt, y, ys, cols, rows, h, g, ids, blockIdx.y * 4); break;                                       \
            default: rows_k<K2, 4>(w, xt, y, ys, cols, rows, h, g, ids, blockIdx.y * 4);                                               \
        }                                                             \
    }                                                                                                                    \
    GEMM_K(K2) MANY_K(K2) FEW_K(K2)
RATE(2) RATE(3) RATE(4) RATE(5) RATE(6) RATE(7) RATE(8) RATE(10) RATE(12) RATE(14) RATE(16)
