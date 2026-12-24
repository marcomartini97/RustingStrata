// qwen4exp hyper-connection read for decode and short verify batches on Turing RTX. Appended after kernels.cu by
// NVRTC. Three launches replace hc_write_norm, the down/inject GEMV, hc_silu, the up GEMV and hc_mix_q:
//   hc_write_norm_q  the pending stream write and per-stream norm (hc_write_norm's code), then xn quantized once
//   hc_down_q8       down and inject over KS column slices: 8 warps a block, a warp one row of one slice
//   hc_up_mix_q8     the slices summed and silu'd, the up rows of 32 mixed values of every stream, the mix and its
//                    quantization (hc_mix_q's arithmetic)
// Q8_0 rows are staged a warp at a time through shared memory with 16-byte loads (their 34-byte blocks only allow
// 2-byte global loads), then a lane takes whole 32-value blocks.
#if __CUDA_ARCH__ == 750 && !MMA_FMA

#define HC_KS 8          // column slices of the down GEMV
#define HC_SLICE 1024    // columns a slice (32 Q8_0 blocks: one a lane)
#define HC_SLICE_B 1088  // bytes of a Q8_0 slice
#define HC_NT 4          // most tokens a launch takes

// hc_write_norm, then the normalized rows quantized as quant_xq lays them out at xq: nt rows of hc * n int8, then the
// rows' per-32 scales. grid = (hc, nt), block 512.
extern "C" __global__ void hc_write_norm_q(float* r, float* out, const float* inj, const float* w, float* xn, int n, int hc,
                                           int clear, float eps, unsigned int* cnt, signed char* xq, int nt) {
    int c = blockIdx.x, t = blockIdx.y, d = hc * n;
    float* xr = r + ((size_t)t * hc + c) * n;
    float* ot = out + (size_t)t * n;
    float gc = 2.0f * sigmoid(inj[t * hc + c] / (float)hc);
    for (int i = threadIdx.x; i < n; i += blockDim.x) xr[i] += ot[i] * gc;
    __syncthreads();
    w += (size_t)c * n;
    float* o = xn + ((size_t)t * hc + c) * n;
    float s = 0.0f;
    if (threadIdx.x < 256) {
        int i = threadIdx.x;
        for (; i + 768 < n; i += 1024) {
            float a = xr[i], b = xr[i + 256], cc = xr[i + 512], dd = xr[i + 768];
            s += a * a; s += b * b; s += cc * cc; s += dd * dd;
        }
        for (; i < n; i += 256) s += xr[i] * xr[i];
    }
    float sc = 1.0f / sqrtf(block_sum(s) / (float)n + eps);
    int i = threadIdx.x, bd = blockDim.x;
    for (; i + 3 * bd < n; i += 4 * bd) {
        float a = xr[i] * sc * w[i], b = xr[i + bd] * sc * w[i + bd], cc = xr[i + 2 * bd] * sc * w[i + 2 * bd], dd = xr[i + 3 * bd] * sc * w[i + 3 * bd];
        o[i] = a; o[i + bd] = b; o[i + 2 * bd] = cc; o[i + 3 * bd] = dd;
    }
    for (; i < n; i += bd) o[i] = xr[i] * sc * w[i];
    __syncthreads();  // this block's o, read back by other threads below
    for (int j = threadIdx.x * 8; j < n; j += blockDim.x * 8)
        quant8(*(const float4*)(o + j), *(const float4*)(o + j + 4), c * n + j, xq + (size_t)t * d, (float*)(xq + (size_t)nt * d) + t * (d / 32));
    if (!clear) return;
    __shared__ unsigned int ticket;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) ticket = atomicAdd(cnt + t, 1u);
    __syncthreads();
    if (ticket != (unsigned)hc - 1) return;
    for (int j = threadIdx.x; j < n; j += blockDim.x) ot[j] = 0.0f;
    if (threadIdx.x == 0) cnt[t] = 0;
}

// The 32 int8 values of a Q8_0 block at b + 2 (2-byte aligned, in shared memory) as 8 words.
__device__ __forceinline__ void hc_q8_words(const u8* b, int* q) {
    const unsigned short* h = (const unsigned short*)(b + 2);
#pragma unroll
    for (int j = 0; j < 8; j++) q[j] = (int)((unsigned)h[2 * j] | ((unsigned)h[2 * j + 1] << 16));
}

__device__ __forceinline__ int hc_dot32(const int* q, int4 x0, int4 x1) {
    return __dp4a(q[0], x0.x, __dp4a(q[1], x0.y, __dp4a(q[2], x0.z, __dp4a(q[3], x0.w,
           __dp4a(q[4], x1.x, __dp4a(q[5], x1.y, __dp4a(q[6], x1.z, __dp4a(q[7], x1.w, 0))))))));
}

// part[(t * HC_KS + s) * rows + row] = Q8_0 row `row` . x[t] over columns [s HC_SLICE, (s + 1) HC_SLICE). Rows below rd
// are down's (at wd), the others inject's (at wi). x: nt int8 rows of cols then their per-32 scales (quant_xq).
// grid = (rows / 8 rounded up, HC_KS), block 256. Both matrices 16-byte aligned, cols = HC_KS * HC_SLICE.
extern "C" __global__ void __launch_bounds__(256) hc_down_q8(const u8* wd, const u8* wi, int rd, int rows, int cols,
                                                              const signed char* xq, int nt, float sc, float* part) {
    __shared__ __align__(16) u8 sw[8][HC_SLICE_B];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 8 + warp, s = blockIdx.y;
    if (row >= rows) return;
    size_t rb = (size_t)cols / 32 * 34;
    const uint4* src = (const uint4*)((row < rd ? wd + row * rb : wi + (row - rd) * rb) + (size_t)s * HC_SLICE_B);
    uint4* dst = (uint4*)sw[warp];
    uint4 a = src[lane], b = src[lane + 32], e;
    if (lane < 4) e = src[lane + 64];
    dst[lane] = a; dst[lane + 32] = b;
    if (lane < 4) dst[lane + 64] = e;
    __syncwarp();
    const u8* blk = sw[warp] + 34 * lane;
    float dw = h2f(*(const unsigned short*)blk);
    int q[8];
    hc_q8_words(blk, q);
    int kb = s * (HC_SLICE / 32) + lane;
    const float* xd = (const float*)(xq + (size_t)nt * cols);
    float acc[HC_NT];
#pragma unroll
    for (int t = 0; t < HC_NT; t++) {
        acc[t] = 0.0f;
        if (t < nt) {
            const int4* xv = (const int4*)(xq + (size_t)t * cols + kb * 32);
            acc[t] = dw * xd[t * (cols / 32) + kb] * (float)hc_dot32(q, xv[0], xv[1]);
        }
    }
#pragma unroll
    for (int t = 0; t < HC_NT; t++) {
        if (t >= nt) break;
        float v = warp_sum(acc[t]);
        if (lane == 0) part[((size_t)t * HC_KS + s) * rows + row] = v * sc;
    }
}

// Block b: mixed values i in [32 b, 32 b + 32) of every token. lo[t] = silu(sum of down's slices * hs) (hc_silu's
// arithmetic, rank values), quantized as quant_x does; hg = up . lo for the rows c n + i of every stream c (the up
// matrix: hc n rows of rank = 256 columns, Q8_0, 16-byte aligned); h[t][i] = sum over c of xn * sigmoid(hg) / hc,
// written to out and quantized as hc_mix_q does (xq: nt rows of n int8, then their per-32 scales). Block 0 also
// writes the injection weights inj[t][c] (rows rank + c of part). grid = n / 32, block 256, hc = 4.
extern "C" __global__ void __launch_bounds__(256) hc_up_mix_q8(const float* part, int prow, const u8* wu, float usc,
                                                                const float* xn, float* out, signed char* xq, float* inj,
                                                                int n, float hs, int nt) {
    const int HC = 4, RANK = 256, RB = 272;  // rank columns: 8 Q8_0 blocks a row
    __shared__ __align__(16) u8 sw[8][16 * RB];
    __shared__ __align__(16) float slo[HC_NT][RANK];
    __shared__ __align__(16) signed char sq[HC_NT][RANK];
    __shared__ float sd[HC_NT][RANK / 32];
    __shared__ float shg[HC_NT][HC][32];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, i0 = blockIdx.x * 32;
    // Warp w: stream w / 2, rows i0 + 16 (w & 1) .. + 16 of it, 4352 contiguous bytes (272 16-byte words).
    int c = warp >> 1, hrow = 16 * (warp & 1);
    const uint4* src = (const uint4*)(wu + ((size_t)c * n + i0 + hrow) * RB);
    uint4 wv[9];
#pragma unroll
    for (int j = 0; j < 8; j++) wv[j] = src[lane + 32 * j];
    if (lane < 16) wv[8] = src[lane + 256];
    // lo for every token while the weights load.
    for (int k = threadIdx.x; k < nt * RANK; k += blockDim.x) {
        int t = k / RANK, r = k % RANK;
        float v = 0.0f;
        for (int s = 0; s < HC_KS; s++) v += part[((size_t)t * HC_KS + s) * prow + r];
        slo[t][r] = silu(v * hs);
    }
    if (blockIdx.x == 0 && threadIdx.x < nt * HC) {
        int t = threadIdx.x / HC, cc = threadIdx.x % HC;
        float v = 0.0f;
        for (int s = 0; s < HC_KS; s++) v += part[((size_t)t * HC_KS + s) * prow + RANK + cc];
        inj[t * HC + cc] = v;
    }
    __syncthreads();
    if (warp < nt) {  // one warp a token: 8 values a lane, as quant_x maps them
        float4 a = *(const float4*)&slo[warp][lane * 8], b = *(const float4*)&slo[warp][lane * 8 + 4];
        quant8(a, b, lane * 8, sq[warp], sd[warp]);
    }
    uint4* dst = (uint4*)sw[warp];
#pragma unroll
    for (int j = 0; j < 8; j++) dst[lane + 32 * j] = wv[j];
    if (lane < 16) dst[lane + 256] = wv[8];
    __syncthreads();
    // Lane: row lane & 15 of the warp's 16, blocks 4 (lane >> 4) .. + 4 of its 8.
    int r = lane & 15, kb0 = 4 * (lane >> 4);
    float acc[HC_NT];
#pragma unroll
    for (int t = 0; t < HC_NT; t++) acc[t] = 0.0f;
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
        int kb = kb0 + kk;
        const u8* blk = sw[warp] + r * RB + 34 * kb;
        float dw = h2f(*(const unsigned short*)blk);
        int q[8];
        hc_q8_words(blk, q);
#pragma unroll
        for (int t = 0; t < HC_NT; t++) {
            if (t < nt) {
                const int4* xv = (const int4*)&sq[t][kb * 32];
                acc[t] += dw * sd[t][kb] * (float)hc_dot32(q, xv[0], xv[1]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < HC_NT; t++) {
        if (t >= nt) break;
        float v = acc[t] + __shfl_xor_sync(0xffffffff, acc[t], 16);
        if (lane < 16) shg[t][c][hrow + r] = v * usc;
    }
    __syncthreads();
    if (warp < nt) {  // one warp a token, a value a lane: the group of 32 is this block's
        int t = warp, i = i0 + lane;
        size_t b = (size_t)t * HC * n + i;
        float h = 0.0f;
        for (int k = 0; k < HC; k++) h += xn[b + (size_t)k * n] * sigmoid(shg[t][k][lane]) / (float)HC;
        out[(size_t)t * n + i] = h;
        float mx = warp_max(fabsf(h));
        float d = mx / 127.0f, id = mx > 0.0f ? 127.0f / mx : 0.0f;
        xq[(size_t)t * n + i] = (signed char)__float2int_rn(h * id);
        if (lane == 0) ((float*)(xq + (size_t)nt * n))[t * (n / 32) + blockIdx.x] = d;
    }
}

#endif
