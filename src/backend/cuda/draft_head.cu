// A model's output layer in 2 bits, to pick drafts quickly. Compiled separately on first use, with GROUPS, the groups of 32
// columns, in front.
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
    const float *dx = (const float*)(xq+8*GROUPS);
    float sum=0;
    for (int g=lane; g<GROUPS; g+=32) {
        int i = row*GROUPS+g;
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
