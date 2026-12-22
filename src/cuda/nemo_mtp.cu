// Compiled separately on first use of the CUDA NemoChonk prediction head.
typedef unsigned short halfbits;
__device__ float unpack(halfbits a) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(a));
    return x;
}
__device__ halfbits pack(float x) {
    halfbits a;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(a) : "f"(x));
    return a;
}

// Fit a symmetric four-level approximation per Q8_0 block. The two
// words contain four planes of four byte lanes for signed dp4a.
extern "C" __global__ void fit_head(const unsigned char *head, uint2 *codes,
                                    halfbits *scales, int groups) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= groups) return;
    const unsigned char *b = head + 34*i;
    float d = unpack(*(const halfbits*)b);
    const signed char *q = (const signed char*)(b+2);
    float peak = 0.f;
    for (int j=0; j<32; ++j) peak = fmaxf(peak, fabsf((float)q[j]));
    // Lloyd iterations for levels {-3,-1,1,3} in integer weight units.
    float s = fmaxf(peak*0.25f, 1.e-8f);
    for (int it=0; it<4; ++it) {
        float cross=0.f, norm=0.f;
        for (int j=0; j<32; ++j) {
            float a = fabsf((float)q[j]);
            float v = a > 2*s ? 3.f : 1.f;
            cross += a*v;
            norm += v*v;
        }
        s = cross/norm;
    }
    unsigned a=0, b2=0;
    for (int j=0; j<32; ++j) {
        unsigned z = q[j] < -2*s ? 0 : q[j]<0 ? 1 : q[j] <= 2*s ? 2 : 3;
        z <<= (j%4)*8 + (j%16/4)*2;
        if (j<16) a |= z; else b2 |= z;
    }
    codes[i] = make_uint2(a,b2);
    scales[i] = pack(d*s);
}

extern "C" __global__ void screen_head(const uint2 *codes, const halfbits *scales,
                                      const int *xq, float *scores, int rows) {
    const int row = blockIdx.x*4 + threadIdx.x/32, lane = threadIdx.x%32;
    if (row>=rows) return;
    const float *dx = (const float*)(xq+768);
    float sum=0;
    for (int g=lane; g<96; g+=32) {
        int i = row*96+g;
        uint2 w = codes[i];
        int dot=0;
        #pragma unroll
        for (int j=0;j<8;++j) {
            unsigned word = j<4 ? w.x : w.y;
            unsigned z = (word >> (2*(j%4))) & 0x03030303u;
            // Expand each level to a signed byte without cross-byte borrows.
            int v = (int)(((z*2 + 0x7d7d7d7du) ^ 0x80808080u));
            dot = __dp4a(v, xq[g*8+j], dot);
        }
        sum += dot * unpack(scales[i]) * dx[g];
    }
    for (int i=16;i;i/=2) sum += __shfl_down_sync(0xffffffff,sum,i);
    if (!lane) scores[row]=sum;
}

// Batched metadata for unique active experts (up to 4 token pairs per group)
// and per-pair token/weight bindings. The staged blob for each unique expert
// contains both trellises, then up input/output and down input/output f16 scales.
struct Group { unsigned offset, ku, kd, first, count, pad; };
struct Pair { unsigned group, tok; float weight; };
constexpr int LAT=768, FF=4096;
__device__ const halfbits *factors(const unsigned char *base, Group g) {
    return (const halfbits*)(base + g.offset + (LAT*FF/16)*(g.ku+g.kd));
}
__device__ float hadamard(float v, float *tmp) {
    int i=threadIdx.x;
    for (int s=1;s<32;s*=2) {
        float other=__shfl_xor_sync(0xffffffff,v,s);
        v=(i&s)?other-v:v+other;
    }
    for (int s=32;s<128;s*=2) {
        tmp[i]=v;
        __syncthreads();
        float other=tmp[i^s];
        __syncthreads();
        v=(i&s)?other-v:v+other;
    }
    return v*0.08838834764831845f;
}

extern "C" __global__ void exl_input(const unsigned char *base, const Group *groups,
                                     const Pair *pairs, const float *latent, float *x) {
    __shared__ float tmp[128];
    int q=blockIdx.y, i=blockIdx.x*128+threadIdx.x;
    Pair pr=pairs[q];
    Group g=groups[pr.group];
    float v=latent[pr.tok*LAT+i]*unpack(factors(base,g)[i]);
    x[q*LAT+i]=hadamard(v,tmp);
}

__device__ __forceinline__ float decode_fast(unsigned w_hi, unsigned w_lo, int sh) {
    unsigned state=__funnelshift_r(w_hi,w_lo,sh)&65535u;
    unsigned v=state*0x83dcd12du;
    int sum=__dp4a(v,0x01010101u,1024u);
    return unpack(pack(fmaf((float)sum,0.00676727294921875f,-10.3828125f)));
}

// One block per (output tile, unique expert group). Loads each 16x16 trellis tile
// and up to 4 input vectors into shared memory, decoding each weight once and
// reusing it across all token pairs assigned to that expert.
extern "C" __global__ void exl_project(const unsigned char *base, const Group *groups,
                                       const float *x, float *y, int down) {
    __shared__ unsigned s_tile[64];
    __shared__ float s_x[4][16];
    int g_idx=blockIdx.y, ot=blockIdx.x, tid=threadIdx.x;
    int c=tid/8, lane=tid%8;
    Group g=groups[g_idx];
    int k=down?g.kd:g.ku;
    int nw=4*k;
    int cols=down?FF:LAT, rows=down?LAT:FF;
    int p0=g.first, cnt=g.count;
    const unsigned *w=(const unsigned*)(base+g.offset+(down?(LAT*FF/16)*g.ku:0));
    int pair=(c%8)*16+(lane%4)*4+(c/8)*2+lane/4;
    int end0=pair*k+(k>>1);
    int end1=(pair+1)*k;
    int hi0=(end0-1)>>5, lo0=hi0?hi0-1:nw-1, sh0=(-end0)&31;
    int hi1=(end1-1)>>5, lo1=hi1?hi1-1:nw-1, sh1=(-end1)&31;
    float sum0=0.f, sum1=0.f, sum2=0.f, sum3=0.f;
    int n_it=cols>>4;
    const unsigned *row_w=w+(size_t)ot*n_it*nw;
    for (int it=0;it<n_it;++it) {
        const unsigned *tile=row_w+(size_t)it*nw;
        if (tid<nw) s_tile[tid]=tile[tid];
        if (tid<cnt*16) {
            int m=tid>>4, j=tid&15;
            s_x[m][j]=x[(size_t)(p0+m)*cols+it*16+j];
        }
        __syncthreads();
        float w0=decode_fast(s_tile[hi0],s_tile[lo0],sh0);
        float w1=decode_fast(s_tile[hi1],s_tile[lo1],sh1);
        int x0=2*lane, x1=x0+1;
        sum0=fmaf(s_x[0][x0],w0,fmaf(s_x[0][x1],w1,sum0));
        if (cnt>1) sum1=fmaf(s_x[1][x0],w0,fmaf(s_x[1][x1],w1,sum1));
        if (cnt>2) sum2=fmaf(s_x[2][x0],w0,fmaf(s_x[2][x1],w1,sum2));
        if (cnt>3) sum3=fmaf(s_x[3][x0],w0,fmaf(s_x[3][x1],w1,sum3));
        __syncthreads();
    }
    for (int s=4;s;s/=2) {
        sum0+=__shfl_down_sync(0xffffffff,sum0,s,8);
        if (cnt>1) sum1+=__shfl_down_sync(0xffffffff,sum1,s,8);
        if (cnt>2) sum2+=__shfl_down_sync(0xffffffff,sum2,s,8);
        if (cnt>3) sum3+=__shfl_down_sync(0xffffffff,sum3,s,8);
    }
    if (!lane) {
        y[(size_t)p0*rows+ot*16+c]=sum0;
        if (cnt>1) y[(size_t)(p0+1)*rows+ot*16+c]=sum1;
        if (cnt>2) y[(size_t)(p0+2)*rows+ot*16+c]=sum2;
        if (cnt>3) y[(size_t)(p0+3)*rows+ot*16+c]=sum3;
    }
}

extern "C" __global__ void exl_mid(const unsigned char *base, const Group *groups,
                                   const Pair *pairs, float *a) {
    __shared__ float tmp[128];
    int q=blockIdx.y, i=blockIdx.x*128+threadIdx.x;
    const halfbits *s=factors(base,groups[pairs[q].group])+LAT;
    float v=hadamard(a[q*FF+i],tmp)*unpack(s[i]);
    float t=16.f*tanhf(fmaxf(v,0.f)/16.f);
    a[q*FF+i]=hadamard(t*t*unpack(s[FF+i]),tmp);
}

extern "C" __global__ void exl_reduce(const unsigned char *base, const Group *groups,
                                      const Pair *pairs, const float *y, float *out,
                                      int n_pairs) {
    __shared__ float tmp[128];
    int t=blockIdx.y, i=blockIdx.x*128+threadIdx.x;
    float sum=0.f;
    for (int q=0;q<n_pairs;++q) {
        Pair pr=pairs[q];
        if ((int)pr.tok==t) {
            Group g=groups[pr.group];
            float v=hadamard(y[q*LAT+i],tmp)*unpack(factors(base,g)[LAT+2*FF+i]);
            sum=fmaf(v,pr.weight,sum);
        }
    }
    out[t*LAT+i]=sum;
}
