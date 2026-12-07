#include <cuda_fp16.h>
#include <cstdint>

template <int N> struct alignas(2 * N) V {
    __half h[N];
};

__device__ __forceinline__ float sig(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float rh(float x) { return __half2float(__float2half(x)); }
__device__ __forceinline__ float sat(float x) { return fminf(fmaxf(x, -65504.f), 65504.f); }
__device__ __forceinline__ float rescale(unsigned bits) {
    return bits >= 0x7c00u ? 1.f / 16 : fminf(2.f, exp2f(13.f - floorf(log2f(__half2float(__ushort_as_half((unsigned short)bits))))));
}

template <int D> __global__ void rms_fwd_k(const __half* a, const __half* b, __half* sum, const __half* w, __half* y, int ldy, float* rstd, int rows, int act) {
    constexpr int N = D / 32;
    int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    size_t o = (size_t)row * D + lane * N;
    V<N> av = *(const V<N>*)(a + o), bv, sv, wv = *(const V<N>*)(w + lane * N), yv;
    if (b) bv = *(const V<N>*)(b + o);
    float v[N], ss = 0;
    for (int i = 0; i < N; i++) {
        float x = __half2float(av.h[i]);
        if (b) sv.h[i] = __float2half(x + __half2float(bv.h[i])), x = __half2float(sv.h[i]);
        if (act) x = rh(x * sig(x));
        v[i] = x, ss += x * x;
    }
    if (b) *(V<N>*)(sum + o) = sv;
    for (int k = 16; k; k /= 2) ss += __shfl_xor_sync(~0u, ss, k);
    float r = rsqrtf(ss / D + 1e-6f);
    if (!lane) rstd[row] = r;
    for (int i = 0; i < N; i++) yv.h[i] = __float2half(v[i] * r * __half2float(wv.h[i]));
    *(V<N>*)(y + (size_t)row * ldy + lane * N) = yv;
}

template <int D> __global__ void rms_bwd_k(const __half* dy, const __half* x, const float* rstd, const __half* w, const __half* res, __half* dx, float* gw, int rows, int act) {
    constexpr int N = D / 32;
    __shared__ float sg[D];
    for (int i = threadIdx.x; i < D; i += blockDim.x) sg[i] = 0;
    __syncthreads();
    int lane = threadIdx.x % 32;
    V<N> wv = *(const V<N>*)(w + lane * N);
    float acc[N] = {};
    for (int row = blockIdx.x * 8 + threadIdx.x / 32; row < rows; row += gridDim.x * 8) {
        size_t o = (size_t)row * D + lane * N;
        V<N> xv = *(const V<N>*)(x + o), gv = *(const V<N>*)(dy + o), rv, ov;
        if (res) rv = *(const V<N>*)(res + o);
        float r = rstd[row], z[N], xh[N], g[N], dot = 0;
        for (int i = 0; i < N; i++) {
            z[i] = __half2float(xv.h[i]);
            xh[i] = (act ? rh(z[i] * sig(z[i])) : z[i]) * r;
            g[i] = __half2float(gv.h[i]);
            acc[i] += g[i] * xh[i];
            g[i] *= __half2float(wv.h[i]);
            dot += g[i] * xh[i];
        }
        for (int k = 16; k; k /= 2) dot += __shfl_xor_sync(~0u, dot, k);
        dot /= D;
        for (int i = 0; i < N; i++) {
            float d = r * (g[i] - xh[i] * dot);
            if (act) {
                float s = sig(z[i]);
                d *= s * (1 + z[i] * (1 - s));
            }
            if (res) d += __half2float(rv.h[i]);
            ov.h[i] = __float2half(d);
        }
        *(V<N>*)(dx + o) = ov;
    }
    for (int i = 0; i < N; i++) atomicAdd(&sg[lane * N + i], acc[i]);
    __syncthreads();
    for (int i = threadIdx.x; i < D; i += blockDim.x) atomicAdd(gw + i, sg[i]);
}

__global__ void swiglu_k(const __half* gu, __half* out, int64_t n, int f) {
    int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    int64_t row = i / (f / 8), c = i % (f / 8) * 8;
    V<8> g = *(const V<8>*)(gu + row * 2 * f + c), u = *(const V<8>*)(gu + row * 2 * f + f + c), o;
    for (int k = 0; k < 8; k++) {
        float x = __half2float(g.h[k]);
        o.h[k] = __float2half(rh(x * sig(x)) * __half2float(u.h[k]));
    }
    *(V<8>*)(out + row * f + c) = o;
}

__global__ void swiglu_bwd_k(const __half* d, const __half* gu, __half* dgu, int64_t n, int f) {
    int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    int64_t row = i / (f / 8), c = i % (f / 8) * 8;
    V<8> g = *(const V<8>*)(gu + row * 2 * f + c), u = *(const V<8>*)(gu + row * 2 * f + f + c), dv = *(const V<8>*)(d + row * f + c), dg, du;
    for (int k = 0; k < 8; k++) {
        float x = __half2float(g.h[k]), s = sig(x), y = __half2float(dv.h[k]);
        dg.h[k] = __float2half(rh(y * __half2float(u.h[k])) * s * (1 + x * (1 - s)));
        du.h[k] = __float2half(y * rh(x * s));
    }
    *(V<8>*)(dgu + row * 2 * f + c) = dg;
    *(V<8>*)(dgu + row * 2 * f + f + c) = du;
}

__global__ void amax_k(const uint4* g, int64_t n, float* st) {
    unsigned m = 0;
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        uint4 v = g[i];
        unsigned w[4] = {v.x, v.y, v.z, v.w};
        for (int k = 0; k < 4; k++) m = max(m, max(w[k] & 0x7fffu, (w[k] >> 16) & 0x7fffu));
    }
    for (int k = 16; k; k /= 2) m = max(m, __shfl_xor_sync(~0u, m, k));
    if (threadIdx.x % 32 == 0) atomicMax((unsigned*)st + 2, m);
}

__device__ __forceinline__ void update(float g, float& m, float& r, float& p, float& c, float dec, float bc1, float sb2, float lr, float scale, float f) {
    m += 0.1f * (g - m);
    r = sqrtf(r * r * 0.95f + g * g * 0.05f);
    float u = m / bc1 / (r / sb2 + 1e-8f * scale) * -lr - dec * p * (lr * 0.1f) + c;
    float n = rh(p + u);
    c = u - (n - p), p = n, m = sat(m * f), r = sat(r * f);
}

__global__ void adamw_k(__half2* p, const __half2* g, __half2* m, __half2* r, __half2* c, const uchar2* decay, int64_t n, const float* st) {
    unsigned bits = __float_as_uint(st[2]);
    float scale = st[0], lr = st[3], t = st[1] + 1, f = rescale(bits), bc1 = 1 - powf(0.9f, t), sb2 = sqrtf(1 - powf(0.95f, t));
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        float2 mf = __half22float2(m[i]), rf = __half22float2(r[i]);
        if (bits < 0x7c00u) {
            float2 gf = __half22float2(g[i]), pf = __half22float2(p[i]), cf = __half22float2(c[i]);
            uchar2 d = decay[i];
            update(gf.x, mf.x, rf.x, pf.x, cf.x, d.x, bc1, sb2, lr, scale, f);
            update(gf.y, mf.y, rf.y, pf.y, cf.y, d.y, bc1, sb2, lr, scale, f);
            p[i] = __float22half2_rn(pf), c[i] = __float22half2_rn(cf);
        } else {
            mf.x = sat(mf.x * f), mf.y = sat(mf.y * f), rf.x = sat(rf.x * f), rf.y = sat(rf.y * f);
        }
        m[i] = __float22half2_rn(mf), r[i] = __float22half2_rn(rf);
    }
}

__global__ void finish_k(float* st) {
    unsigned bits = __float_as_uint(st[2]);
    st[0] *= rescale(bits);
    if (bits < 0x7c00u) st[1] += 1;
    st[2] = 0;
}

extern "C" {
void rms_fwd(const void* a, const void* b, void* sum, const void* w, void* y, int ldy, float* rstd, int rows, int dim, int act, cudaStream_t s) {
    auto k = dim == 256 ? rms_fwd_k<256> : rms_fwd_k<128>;
    k<<<(rows + 7) / 8, 256, 0, s>>>((const __half*)a, (const __half*)b, (__half*)sum, (const __half*)w, (__half*)y, ldy, rstd, rows, act);
}

void rms_bwd(const void* dy, const void* x, const float* rstd, const void* w, const void* res, void* dx, float* gw, int rows, int dim, int act, cudaStream_t s) {
    auto k = dim == 256 ? rms_bwd_k<256> : rms_bwd_k<128>;
    int blocks = (rows + 7) / 8;
    k<<<blocks < 336 ? blocks : 336, 256, 0, s>>>((const __half*)dy, (const __half*)x, rstd, (const __half*)w, (const __half*)res, (__half*)dx, gw, rows, act);
}

void swiglu(const void* gu, void* out, int rows, int f, cudaStream_t s) {
    int64_t n = (int64_t)rows * f / 8;
    swiglu_k<<<(n + 255) / 256, 256, 0, s>>>((const __half*)gu, (__half*)out, n, f);
}

void swiglu_bwd(const void* d, const void* gu, void* dgu, int rows, int f, cudaStream_t s) {
    int64_t n = (int64_t)rows * f / 8;
    swiglu_bwd_k<<<(n + 255) / 256, 256, 0, s>>>((const __half*)d, (const __half*)gu, (__half*)dgu, n, f);
}

void adamw(void* p, const void* g, void* m, void* r, void* c, const void* decay, int64_t n, float* st, cudaStream_t s) {
    amax_k<<<672, 256, 0, s>>>((const uint4*)g, n / 8, st);
    adamw_k<<<672, 256, 0, s>>>((__half2*)p, (const __half2*)g, (__half2*)m, (__half2*)r, (__half2*)c, (const uchar2*)decay, n / 2, st);
    finish_k<<<1, 1, 0, s>>>(st);
}
}
