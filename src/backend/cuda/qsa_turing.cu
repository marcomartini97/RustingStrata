// Qwen4 sparse attention for Turing RTX. Appended after kernels.cu by NVRTC.
// The generic kernels remain available for other layouts and comparisons.
#if __CUDA_ARCH__ == 750 && !MMA_FMA

__device__ __forceinline__ unsigned qsa_half2(float a, float b) { return (unsigned)f2h(a) | ((unsigned)f2h(b) << 16); }

// Four warps per CTA score 16 queries (4 index heads each) against 64 pooled keys.
// Keep the leading fp16 and the rounded residual of every fp32 operand. Three tensor
// products recover the cross terms, dropping only the product of the two residuals.
// Reduction order and tensor core rounding can still change a close top-k decision.
extern "C" __global__ void qsa_score_tc(const float* q, const qpool_t* pool, float* score, const int* step, int r0, int rows,
                                        int nbs, int top) {
    constexpr int K = 32, M = 64, N = 64, WM = 2, WN = 2;
    constexpr int P = K + 8, WK = WM * 16, WQ = WN * 16, T = 32 * (M / WK) * (N / WQ), D = 128;
    int tid = threadIdx.x, w = tid / 32, lane = tid % 32, r1 = blockIdx.y * (N / 4), b0 = blockIdx.x * M;
    int p0 = step[0] + r0 + r1, n = min(rows - r1, N / 4), nbm = (p0 + n) / 4;
    if (b0 >= nbm || nbm <= top) return;
    int wb = w % (M / WK) * WK, wq = w / (M / WK) * WQ;
    __shared__ __align__(16) u16 tmp[2 * (M + N) * P];
    constexpr int SEP = (M + N) * P;
    float c[WM][WN][2][4] = {};
#pragma unroll
    for (int k = 0; k < D; k += K) {
        if (k) __syncthreads();
#if QSA_HALF
        // fp16 keys are exact operands: copied as stored, no residual (the key-residual product below goes too).
#pragma unroll
        for (int j = 0; j < M * K / 8 / T; j++) {
            int i = tid + j * T, r = i / (K / 8), d = i % (K / 8) * 8, idx = b0 + r;
            *(uint4*)(tmp + r * P + d) = idx < nbm ? *(const uint4*)(pool + (size_t)idx * D + k + d) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int j = 0; j < N * K / 4 / T; j++) {
            int i = tid + j * T, r = M + i / (K / 4), d = i % (K / 4) * 4, idx = r1 * 4 + r - M;
            float4 a = idx < rows * 4 ? *(const float4*)(q + idx * D + k + d) : make_float4(0, 0, 0, 0);
            uint2 h = make_uint2(qsa_half2(a.x, a.y), qsa_half2(a.z, a.w));
            *(uint2*)(tmp + r * P + d) = h;
            *(uint2*)(tmp + SEP + r * P + d) =
                make_uint2(qsa_half2(a.x - h2f(h.x), a.y - h2f(h.x >> 16)), qsa_half2(a.z - h2f(h.y), a.w - h2f(h.y >> 16)));
        }
#else
#pragma unroll
        for (int j = 0; j < (M + N) * K / 4 / T; j++) {
            int i = tid + j * T, r = i / (K / 4), d = i % (K / 4) * 4;
            int idx = r < M ? b0 + r : r1 * 4 + r - M;
            const float* src = r < M ? pool : q;
            float4 a = idx < (r < M ? nbm : rows * 4) ? *(const float4*)(src + idx * D + k + d) : make_float4(0, 0, 0, 0);
            uint2 h = make_uint2(qsa_half2(a.x, a.y), qsa_half2(a.z, a.w));
            *(uint2*)(tmp + r * P + d) = h;
            *(uint2*)(tmp + SEP + r * P + d) =
                make_uint2(qsa_half2(a.x - h2f(h.x), a.y - h2f(h.x >> 16)), qsa_half2(a.z - h2f(h.y), a.w - h2f(h.y >> 16)));
        }
#endif
        __syncthreads();
#pragma unroll
        for (int j = 0; j < K; j += 16) {
            unsigned a[WM][4], b[WN][4], ad[WM][4], bd[WN][4];
#pragma unroll
            for (int i = 0; i < WM; i++) {
                int o = (wb + i * 16 + lane % 16) * P + j + lane / 16 * 8;
                ldsm4<P, true>(a[i], tmp + o);
                if (!QSA_HALF) ldsm4<P, true>(ad[i], tmp + SEP + o);
            }
#pragma unroll
            for (int i = 0; i < WN; i++) {
                int o = (M + wq + i * 16 + lane % 16) * P + j + lane / 16 * 8;
                ldsm4<P, true>(b[i], tmp + o);
                ldsm4<P, true>(bd[i], tmp + SEP + o);
            }
#pragma unroll
            for (int i = 0; i < WM; i++)
#pragma unroll
                for (int l = 0; l < WN; l++)
#pragma unroll
                    for (int t = 0; t < 2; t++) {
                        mma16816(c[i][l][t], a[i][0], a[i][1], a[i][2], a[i][3], b[l][t], b[l][t + 2]);
                        if (!QSA_HALF) mma16816(c[i][l][t], ad[i][0], ad[i][1], ad[i][2], ad[i][3], b[l][t], b[l][t + 2]);
                        mma16816(c[i][l][t], a[i][0], a[i][1], a[i][2], a[i][3], bd[l][t], bd[l][t + 2]);
                    }
        }
    }
    // Four consecutive lanes hold scores for two queries against two keys. Each pair of
    // adjacent lanes owns one query and stores a different key from the pair.
    __syncthreads();
    float* tile = (float*)tmp;
#pragma unroll
    for (int i = 0; i < WM; i++)
#pragma unroll
        for (int l = 0; l < WN; l++)
#pragma unroll
            for (int t = 0; t < 2; t++) {
                int r = wq / 4 + l * 4 + t * 2 + ((lane >> 1) & 1);
                int ki = wb + i * 16 + lane / 4 + (lane & 1) * 8;
                float lo = fmaxf(c[i][l][t][0], 0.f) + fmaxf(c[i][l][t][1], 0.f);
                float hi = fmaxf(c[i][l][t][2], 0.f) + fmaxf(c[i][l][t][3], 0.f);
                float v = (lane & 1) ? hi : lo;
                v += __shfl_xor_sync(0xffffffff, (lane & 1) ? lo : hi, 1);
                tile[r * (M + 16) + ki] = v * 0.08838834764831845f;
            }
    __syncthreads();
    for (int i = tid; i < n * M; i += T) {
        int r = i / M, b = b0 + i % M;
        int nb = (p0 + r + 1) / 4;
        if (nb > top && b < nb) score[(size_t)(r1 + r) * nbs + b] = tile[r * (M + 16) + i % M];
    }
}

// One CTA per row. Split each histogram bin eight ways to relieve contention
// near the exponent of the most frequent scores. Suffix sums count scores strictly
// above each bin. The last pass gives an exact cutoff and the number of ties to take.
extern "C" __global__ void __launch_bounds__(1024)
    qsa_select_list(const float* score, int* sel, const int* step, int r0, int nbs, int top, int sst) {
    constexpr int H = 8;
    const int r = blockIdx.x, pos = step[0] + r0 + r, nb = (pos + 1) / 4;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const unsigned* u = (const unsigned*)score + (size_t)r * nbs;
    sel += (size_t)r * sst;
    if (nb <= top) {
        if (tid == 0) sel[0] = -1;
        return;
    }
    __shared__ int hist[H * 256], sums[8], keep;
    __shared__ unsigned cutoff;
    unsigned thr = 0, hi = 0;
    int kk = top;
    for (int sh = 24; sh >= 0; sh -= 8) {
        for (int i = tid; i < H * 256; i += 1024) hist[i] = 0;
        __syncthreads();
        for (int i = tid; i < nb; i += 1024) {
            unsigned v = u[i];
            if ((v & hi) == thr) atomicAdd(&hist[((v >> sh) & 255u) * H + tid % H], 1);
        }
        __syncthreads();
        int freq = 0, above = 0;
        if (tid < 256) {
#pragma unroll
            for (int i = 0; i < H; ++i) freq += hist[tid * H + i];
            int x = freq;
#pragma unroll
            for (int i = 1; i < 32; i *= 2) {
                int y = __shfl_down_sync(0xffffffff, x, i);
                if (lane + i < 32) x += y;
            }
            above = x - freq;
            if (lane == 0) sums[warp] = x;
        }
        __syncthreads();
        if (tid < 8) {
            int v = sums[tid], x = v;
#pragma unroll
            for (int i = 1; i < 8; i *= 2) {
                int y = __shfl_down_sync(255, x, i);
                if (lane + i < 8) x += y;
            }
            sums[tid] = x - v;
        }
        __syncthreads();
        if (tid < 256) {
            above += sums[warp];
            if (above < kk && kk <= above + freq) {
                cutoff = thr | ((unsigned)tid << sh);
                keep = kk - above;
            }
        }
        __syncthreads();
        thr = cutoff;
        kk = keep;
        hi |= 255u << sh;
    }
    // Read scores coalesced, then compact the ballots in increasing block order.
    // 65536 scores at most. Each thread scans zero, one or two groups of 32.
    __shared__ unsigned greater[2048], equal[2048];
    const int groups = (nb + 31) >> 5;
    for (int i = tid; i < groups * 32; i += 1024) {
        unsigned v = i < nb ? u[i] : 0;
        unsigned gt = __ballot_sync(0xffffffff, v > thr);
        unsigned eq = __ballot_sync(0xffffffff, i < nb && v == thr);
        if (!lane) {
            greater[i >> 5] = gt;
            equal[i >> 5] = eq;
        }
    }
    __syncthreads();
    unsigned gt0 = tid * 2 < groups ? greater[tid * 2] : 0;
    unsigned eq0 = tid * 2 < groups ? equal[tid * 2] : 0;
    unsigned gt1 = tid * 2 + 1 < groups ? greater[tid * 2 + 1] : 0;
    unsigned eq1 = tid * 2 + 1 < groups ? equal[tid * 2 + 1] : 0;
    int unused;
    unsigned gt = block_scan(__popc(gt0) + __popc(gt1), &unused);
    unsigned eq = block_scan(__popc(eq0) + __popc(eq1), &unused);
    for (int j = 0; j < 2; j++) {
        unsigned a = j ? gt1 : gt0, b = j ? eq1 : eq0;
        for (unsigned v = a | b; v; v &= v - 1) {
            int i = __ffs(v) - 1;
            int o = gt + min(eq, (unsigned)kk);
            if ((a >> i) & 1u) gt++;
            else if (eq++ >= kk) continue;
            int base = 4 * (64 * tid + 32 * j + i);
            for (int m = 0; m < 4; m++) sel[1 + 4 * o + m] = base + m;
        }
    }
    if (4 * nb + tid <= pos) sel[1 + 4 * top + tid] = 4 * nb + tid;
    if (tid == 0) sel[0] = 4 * top + pos + 1 - 4 * nb;
}

// Convert the 16 keys x 8 heads score fragment into the right operand of V^T P.
__device__ __forceinline__ unsigned qsa_transpose(u32 p, int lane) {
    int a = (lane % 4) * 8 + lane / 8;
    unsigned lo = __shfl_sync(0xffffffff, p, a), hi = __shfl_sync(0xffffffff, p, a + 4);
    return __byte_perm(lo, hi, (lane & 4) ? 0x7632 : 0x5410);
}
// One warp per query row and KV head. Reuse each selected K and V over all
// eight query heads. A lane owns two heads and 32 output features. The entire
// online softmax, including the output accumulators, stays in registers.
extern "C" __global__ void attn_gather_tc(const float* q, const u16* kc, const u16* vc, const float* qg, float* out,
                                          const int* step, int nh, int nkv, float scale, const int* sel, int sst) {
    int row = blockIdx.x, kvh = blockIdx.y;
    int lane = threadIdx.x & 31, g = lane / 4, t = lane % 4;
    int h0 = row * nh + kvh * 8;
    const int* list = sel + (size_t)row * sst;
    bool dense = list[0] < 0;
    int n = dense ? step[0] + row + 1 : list[0];
    // Permute the contracting dimension identically in K and Q so each load
    // dequantizes eight neighboring elements in one KV quantization block.
    // Use a second MMA for the low half of Q and of the softmax probabilities.
    unsigned b[32], br[32];
#pragma unroll
    for (int j = 0; j < 32; j++) {
        float2 x = *(const float2*)(q + (h0 + g) * 256 + j / 4 * 32 + 8 * t + (j % 4) * 2);
        b[j] = qsa_half2(x.x, x.y);
        br[j] = qsa_half2(x.x - h2f(b[j]), x.y - h2f(b[j] >> 16));
    }
    float acc[16][4] = {};
    float mx[2] = {-INFINITY, -INFINITY}, sum[2] = {0, 0};
    for (int start = 0; start < n; start += 16) {
        int p0 = start + g < n ? (dense ? start + g : list[start + g + 1]) : 0;
        int p1 = start + g + 8 < n ? (dense ? start + g + 8 : list[start + g + 9]) : 0;
        float s[4] = {};
#pragma unroll
        for (int j = 0; j < 8; j++) {
            unsigned k0[4], k1[4];
            ldkv<K_MODE, 8, TQ_KBITS>(kc, ((size_t)p0 * nkv + kvh) * 256 + j * 32 + t * 8, 256, k0);
            ldkv<K_MODE, 8, TQ_KBITS>(kc, ((size_t)p1 * nkv + kvh) * 256 + j * 32 + t * 8, 256, k1);
#pragma unroll
            for (int a = 0; a < 4; a += 2) {
                mma16816(s, k0[a], k1[a], k0[a + 1], k1[a + 1], b[4 * j + a], b[4 * j + a + 1]);
                mma16816(s, k0[a], k1[a], k0[a + 1], k1[a + 1], br[4 * j + a], br[4 * j + a + 1]);
            }
        }
        // The V operand needs pairs of keys per lane. Load natural rows then
        // interleave their halves, avoiding a shared memory transpose.
        int pv[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int u = start + t * 2 + i % 2 + i / 2 * 8;
            pv[i] = u < n ? (dense ? u : list[1 + u]) : 0;
        }
        // Mask padded keys before reducing the maximum. Sum across the
        // eight lanes for each head just once, after processing all tiles.
        float resc[2];
#pragma unroll
        for (int i = 0; i < 2; i++) {
            float a = start + g < n ? s[i] * scale : -INFINITY;
            float b0 = start + g + 8 < n ? s[i + 2] * scale : -INFINITY;
            float m = fmaxf(mx[i], fmaxf(a, b0));
#pragma unroll
            for (int j = 16; j >= 4; j /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, j));
            resc[i] = __expf(mx[i] - m);
            s[i] = __expf(a - m);
            s[i + 2] = __expf(b0 - m);
            sum[i] = sum[i] * resc[i] + (s[i] + s[i + 2]);
            mx[i] = m;
        }
        unsigned pr0 = qsa_half2(s[0], s[1]), pr1 = qsa_half2(s[2], s[3]);
        unsigned lo = qsa_transpose(pr0, lane), hi = qsa_transpose(pr1, lane);
        unsigned lo2, hi2;
        lo2 = qsa_transpose(qsa_half2(s[0] - h2f(pr0), s[1] - h2f(pr0 >> 16)), lane);
        hi2 = qsa_transpose(qsa_half2(s[2] - h2f(pr1), s[3] - h2f(pr1 >> 16)), lane);

#pragma unroll
        for (int j = 0; j < 4; j++) {
            unsigned v[4][4];
#pragma unroll
            for (int i = 0; i < 4; i++)
                ldkv<V_MODE, 8, TQ_VBITS>(vc, ((size_t)pv[i] * nkv + kvh) * 256 + j * 64 + g * 8, 256, v[i]);
#pragma unroll
            for (int a = 0; a < 4; a++) {
                unsigned v0 = __byte_perm(v[0][a], v[1][a], 0x5410);
                unsigned v1 = __byte_perm(v[0][a], v[1][a], 0x7632);
                unsigned v2 = __byte_perm(v[2][a], v[3][a], 0x5410);
                unsigned v3 = __byte_perm(v[2][a], v[3][a], 0x7632);
                // Accumulating into a large running sum inside MMA truncates small
                // updates. Compute a tile locally and fold it in with fp32 FMA.
                float tile[4] = {};
                mma16816(tile, v0, v1, v2, v3, lo, hi);
                mma16816(tile, v0, v1, v2, v3, lo2, hi2);
                for (int i = 0; i < 4; i++) acc[j * 4 + a][i] = fmaf(acc[j * 4 + a][i], resc[i & 1], tile[i]);
            }
        }
    }
#pragma unroll
    for (int j = 16; j >= 4; j /= 2)
        for (int i = 0; i < 2; i++) sum[i] += __shfl_xor_sync(0xffffffff, sum[i], j);
#pragma unroll
    for (int h = 0; h < 2; h++) {
        int hh = h0 + 2 * t + h;
        float inv = 1.0f / sum[h];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int d = j * 64 + g * 8;
            for (int i = 0; i < 8; i++) {
                float gate = qg ? sigmoid(qg[hh * 512 + 256 + d + i]) : 1.f;
                out[hh * 256 + d + i] = gate * acc[j * 4 + i / 2][(i % 2) * 2 + h] * inv;
            }
        }
    }
}

#endif
