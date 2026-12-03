#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {


__device__ __forceinline__ void ldsm4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}

__device__ __forceinline__ void mma_h(uint32_t& d0, uint32_t& d1, const uint32_t* a, const uint32_t b0, const uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(d0), "+r"(d1) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp16(void* smem, const void* gmem) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem) : "memory");
}

__device__ __forceinline__ float h2f(const uint32_t bits) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits & 0xffffu)));
}

template <int BK, int FLUSH, int BN, int BM>
__global__ void f16_gemm_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                uint16_t* __restrict__ y, const float* __restrict__ scale, const int64_t M,
                                const int N, const int K) {
    constexpr int NT = BM * 2;                         // threads: 8 warps per 128 rows
    constexpr int WN = BN / 64, WM = NT / 32 / WN;     // warps along N and M: a warp covers 64 columns
    constexpr int MI = BM / WM / 16, NI = 8;           // m16 and n8 atoms per warp
    constexpr int G = BK / 8;                          // 16-byte groups per row
    constexpr int ROW = BK * 2;                        // bytes per shared-memory row
    constexpr int XT = BM * ROW, WT = BN * ROW;        // bytes per operand tile
    extern __shared__ __align__(16) char smem[];       // [buffer]{x tile, w tile}
    static_assert((BN == 64 || BN == 128) && (BM == 128 || BM == 256) && (BK == 32 || BK == 64) && (FLUSH == 0 || FLUSH % BK == 0));
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / WN, wn = warp % WN;
    const int64_t m0 = static_cast<int64_t>(blockIdx.y) * BM;
    const int n0 = blockIdx.x * BN;
    const uint16_t* xg = x + m0 * K;
    const uint16_t* wg = w + static_cast<int64_t>(n0) * K;
    // the group a row's channels k..k+7 go to: 8 consecutive rows land in different banks
    auto swz = [](const int row, const int g) { return g ^ (BK == 64 ? (row & 7) : ((row >> 1) & 3)); };

    auto load = [&](const int kb, const int buf) {     // stage kb of both operands into buffer buf
        char* sx = smem + buf * (XT + WT);
        char* sw = sx + XT;
        #pragma unroll
        for (int i = 0; i < BM * G / NT; ++i) {
            const int u = tid + i * NT, row = u / G, g = u % G;
            cp16(sx + row * ROW + swz(row, g) * 16, xg + static_cast<int64_t>(row) * K + kb * BK + g * 8);
        }
        #pragma unroll
        for (int u = tid; u < BN * G; u += NT) {
            const int row = u / G, g = u % G;
            cp16(sw + row * ROW + swz(row, g) * 16, wg + static_cast<int64_t>(row) * K + kb * BK + g * 8);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float acc[MI][NI][4];
    uint32_t part[MI][NI][2];
    #pragma unroll
    for (int i = 0; i < MI * NI * 4; ++i) { (&acc[0][0][0])[i] = 0.f; }
    #pragma unroll
    for (int i = 0; i < MI * NI * 2; ++i) { (&part[0][0][0])[i] = 0u; }

    const int stages = K / BK;
    load(0, 0);
    for (int kb = 0; kb < stages; ++kb) {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();                               // stage kb is here; everyone is done with the other buffer
        if (kb + 1 < stages) { load(kb + 1, (kb + 1) & 1); }
        const char* sx = smem + (kb & 1) * (XT + WT);
        const char* sw = sx + XT;
        #pragma unroll
        for (int ks = 0; ks < BK / 16; ++ks) {
            uint32_t a[MI][4];
            #pragma unroll
            for (int mi = 0; mi < MI; ++mi) {          // 16 rows x 16 channels: lanes 0-15 the rows, +16 the second 8 channels
                const int row = wm * (BM / WM) + mi * 16 + (lane & 15), g = 2 * ks + (lane >> 4);
                ldsm4(a[mi][0], a[mi][1], a[mi][2], a[mi][3], sx + row * ROW + swz(row, g) * 16);
            }
            #pragma unroll
            for (int nj = 0; nj < NI / 2; ++nj) {      // 16 columns x 16 channels: lanes 0-7 columns 0-7 channels 0-7, 8-15 channels 8-15, 16-31 columns 8-15
                const int row = wn * 64 + nj * 16 + (lane & 7) + ((lane >> 4) << 3), g = 2 * ks + ((lane >> 3) & 1);
                uint32_t b[4];                         // loaded where they are used: few registers alive
                ldsm4(b[0], b[1], b[2], b[3], sw + row * ROW + swz(row, g) * 16);
                #pragma unroll
                for (int mi = 0; mi < MI; ++mi) {
                    mma_h(part[mi][2 * nj][0], part[mi][2 * nj][1], a[mi], b[0], b[1]);
                    mma_h(part[mi][2 * nj + 1][0], part[mi][2 * nj + 1][1], a[mi], b[2], b[3]);
                }
            }
        }
        if (FLUSH > 0 && (((kb + 1) * BK) % FLUSH == 0 || kb + 1 == stages)) {
            #pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < NI; ++ni) {
                    acc[mi][ni][0] += h2f(part[mi][ni][0]); acc[mi][ni][1] += h2f(part[mi][ni][0] >> 16);
                    acc[mi][ni][2] += h2f(part[mi][ni][1]); acc[mi][ni][3] += h2f(part[mi][ni][1] >> 16);
                    part[mi][ni][0] = part[mi][ni][1] = 0u;
                }
            }
        }
    }

    const float sc = scale ? *scale : 1.f;             // read on the device: the caller never syncs for it
    // a lane holds columns 2t, 2t+1 of rows g and g+8 of each atom
    const int g = lane >> 2, t = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int64_t row = m0 + wm * (BM / WM) + mi * 16 + g + 8 * r;
                const int col = n0 + wn * 64 + ni * 8 + 2 * t;
                const float v0 = sc * (FLUSH > 0 ? acc[mi][ni][2 * r] : h2f(part[mi][ni][r]));
                const float v1 = sc * (FLUSH > 0 ? acc[mi][ni][2 * r + 1] : h2f(part[mi][ni][r] >> 16));
                const uint32_t v = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(v0)))
                    | (static_cast<uint32_t>(__half_as_ushort(__float2half_rn(v1))) << 16);
                *reinterpret_cast<uint32_t*>(y + row * N + col) = v;
            }
        }
    }
}

#ifndef F16_BK          // experiments: the tile configuration of this build
#define F16_BK 64
#endif
#ifndef F16_FLUSH       // 0: fp16 accumulation over all of K
#define F16_FLUSH 64
#endif
#ifndef F16_BN
#define F16_BN 64
#endif
#ifndef F16_BM
#define F16_BM 128
#endif
constexpr int SMEM = 2 * (F16_BM + F16_BN) * F16_BK * 2;

}  // namespace

extern "C" {

// Device pointers, 16-byte aligned, dense row-major; default stream. `scale`: one float on the device that
// multiplies the result, or null.
int lmt_f16_gemm_scaled(const void* x, const void* w, void* y, const void* scale, long long M, int N, int K) {
    if (M % F16_BM || N % F16_BN || K % F16_BK || K < 2 * F16_BK) return -1;
    auto kernel = f16_gemm_kernel<F16_BK, F16_FLUSH, F16_BN, F16_BM>;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    kernel<<<dim3(N / F16_BN, static_cast<unsigned>(M / F16_BM)), F16_BM * 2, SMEM>>>(
        static_cast<const uint16_t*>(x), static_cast<const uint16_t*>(w), static_cast<uint16_t*>(y),
        static_cast<const float*>(scale), M, N, K);
    return static_cast<int>(cudaPeekAtLastError());
}

}  // extern "C"
