#include "occamy-hcup.cuh"
#include <cstdint>
#include <cstdlib>

bool ggml_cuda_occamy_hcup_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_OCCAMY_HC_UP_FUSE"); return e && atoi(e) != 0; }();
    return on;
}

bool ggml_cuda_occamy_hcup_supported(const ggml_tensor * mm, const ggml_tensor * pre) {
    if (mm->op != GGML_OP_MUL_MAT || pre->op != GGML_OP_DSV4_HC_PRE) {
        return false;
    }
    const ggml_tensor * w  = mm->src[0];
    const ggml_tensor * lo = mm->src[1];
    const ggml_tensor * x  = pre->src[0];
    const ggml_tensor * g  = pre->src[1];
    if (ggml_get_op_params_i32(pre, 1) == 0) {
        return false; // plain HC_PRE takes per-stream weights, not a gate
    }
    if (w->type != GGML_TYPE_Q8_0 || lo->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 ||
        x->type != GGML_TYPE_F32 || pre->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t K  = w->ne[0];
    const int64_t nt = lo->ne[1];
    if (K % QK8_0 != 0 || K > 1024 || nt < 1 || nt > 8 ||
        lo->ne[0] != K || lo->ne[2] != 1 || lo->ne[3] != 1 || !ggml_is_contiguous(lo) ||
        w->ne[2] != 1 || w->ne[3] != 1 || mm->ne[1] != nt || mm->ne[2] != 1 || mm->ne[3] != 1) {
        return false;
    }
    if (nt > 1 && ((K / QK8_0) % 2 != 0 || (w->nb[1] % 4) != 0 || ((uintptr_t) w->data % 4) != 0)) {
        return false;
    }
    // gate must be a contiguous [n_embd, hc, nt] view of mm
    const int64_t n_embd = x->ne[0], hc = x->ne[1];
    if (x->ne[2] != nt || x->ne[3] != 1 ||
        g->ne[0] != n_embd || g->ne[1] != hc || g->ne[2] != nt || g->ne[3] != 1 || !ggml_is_contiguous(g) ||
        !ggml_is_contiguous(mm) || mm->ne[0] != n_embd*hc || w->ne[1] != n_embd*hc) {
        return false;
    }
    if (lo->data == pre->data) {
        return false;
    }
    return true;
}

// nt == 1 fast path: zero weight smem staging, preserves exact stock dot/acc order
template <int hc_max>
static __global__ void occamy_hcup_pre_kernel_nt1(
        const char * __restrict__ w, const float * __restrict__ lo, const float * __restrict__ x,
        float * __restrict__ dst, const int K, const int n_embd, const int hc,
        const size_t w_nb1, const int64_t sx0, const int64_t sx1, const int64_t sd0, const float scale) {
    extern __shared__ float s_lo[];
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        s_lo[k] = lo[k];
    }
    __syncthreads();

    const int lane = threadIdx.x % WARP_SIZE;
    const int j    = blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE;
    if (j >= n_embd) {
        return;
    }

    float sum = 0.0f;
#pragma unroll
    for (int c = 0; c < hc_max; ++c) {
        if (c >= hc) {
            break;
        }
        const block_q8_0 * row = (const block_q8_0 *) (w + (size_t) (c*n_embd + j) * w_nb1);
        float acc = 0.0f;
        for (int k0 = lane*8; k0 < K; k0 += WARP_SIZE*8) {
            const block_q8_0 * b = row + k0 / QK8_0;
            const float d = __half2float(b->d);
            const int   o = k0 % QK8_0;
            float part = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                part = fmaf((float) b->qs[o + e], s_lo[k0 + e], part);
            }
            acc = fmaf(d, part, acc);
        }
        const float a = warp_reduce_sum(acc);
        const float sg = 1.0f / (1.0f + expf(-a));
        sum += x[j*sx0 + c*sx1] * sg;
    }
    if (lane == 0) {
        dst[j*sd0] = sum * scale;
    }
}

// nt >= 2 path: coalesced uint32 weight stage + conflict-free smem reads across nt tokens
template <int hc_max, int nt_cap>
static __global__ void occamy_hcup_pre_kernel(
        const char * __restrict__ w, const float * __restrict__ lo, const float * __restrict__ x,
        float * __restrict__ dst, const int K, const int nt, const int n_embd, const int hc,
        const size_t w_nb1, const int64_t slo1,
        const int64_t sx0, const int64_t sx1, const int64_t sx2,
        const int64_t sd0, const int64_t sd1, const float scale) {
    extern __shared__ float smem[];
    float * s_lo = smem;
    for (int t = 0; t < nt; ++t) {
        for (int k = threadIdx.x; k < K; k += blockDim.x) {
            s_lo[t * K + k] = lo[t * slo1 + k];
        }
    }
    __syncthreads();

    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int j    = blockIdx.x * (blockDim.x / WARP_SIZE) + warp;
    if (j >= n_embd) {
        return;
    }

    const int nb = K / QK8_0;
    const int row_u32 = (nb * (int) sizeof(block_q8_0)) / 4;
    const int row_u32_pad = (row_u32 + 3) & ~3;
    uint32_t * s_w_all = (uint32_t *) (s_lo + nt * K);
    uint32_t * sw = s_w_all + warp * row_u32_pad;
    const uint8_t * sb = (const uint8_t *) sw;

    float sum[nt_cap];
#pragma unroll
    for (int t = 0; t < nt_cap; ++t) {
        sum[t] = 0.0f;
    }

#pragma unroll
    for (int c = 0; c < hc_max; ++c) {
        if (c >= hc) {
            break;
        }
        const uint32_t * w32 = (const uint32_t *) (w + (size_t) (c * n_embd + j) * w_nb1);
        for (int i = lane; i < row_u32; i += WARP_SIZE) {
            sw[i] = __ldg(w32 + i);
        }
        __syncwarp();

        float acc[nt_cap];
#pragma unroll
        for (int t = 0; t < nt_cap; ++t) {
            acc[t] = 0.0f;
        }
        for (int b = 0; b < nb; ++b) {
            const uint8_t * blk = sb + b * (int) sizeof(block_q8_0);
            const float d = __half2float(*(const half *) blk);
            const float dq = d * (float) ((const int8_t *) (blk + sizeof(half)))[lane];
#pragma unroll
            for (int t = 0; t < nt_cap; ++t) {
                if (t >= nt) {
                    break;
                }
                acc[t] = fmaf(dq, s_lo[t * K + b * QK8_0 + lane], acc[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < nt_cap; ++t) {
            if (t >= nt) {
                break;
            }
            const float a = warp_reduce_sum(acc[t]);
            if (lane == 0) {
                const float sg = 1.0f / (1.0f + expf(-a));
                sum[t] += x[j * sx0 + c * sx1 + t * sx2] * sg;
            }
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < nt_cap; ++t) {
            if (t >= nt) {
                break;
            }
            dst[j * sd0 + t * sd1] = sum[t] * scale;
        }
    }
}

void ggml_cuda_occamy_hcup(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * pre) {
    const ggml_tensor * w  = mm->src[0];
    const ggml_tensor * lo = mm->src[1];
    const ggml_tensor * x  = pre->src[0];

    const int   K      = (int) w->ne[0];
    const int   nt     = (int) lo->ne[1];
    const int   n_embd = (int) x->ne[0];
    const int   hc     = (int) x->ne[1];
    const float scale  = ggml_get_op_params_f32(pre, 0);

    const int warps = 8;
    const dim3 block(warps*WARP_SIZE, 1, 1);
    const dim3 grid((n_embd + warps - 1) / warps, 1, 1);
    GGML_ASSERT(hc <= 16);
    GGML_ASSERT(nt >= 1 && nt <= 8);
    if (nt == 1) {
        const size_t smem_nt1 = (size_t) K * sizeof(float);
        auto launch_nt1 = [&](auto fn) {
            fn<<<grid, block, smem_nt1, ctx.stream()>>>(
                    (const char *) w->data, (const float *) lo->data, (const float *) x->data, (float *) pre->data,
                    K, n_embd, hc, w->nb[1],
                    x->nb[0] / sizeof(float), x->nb[1] / sizeof(float),
                    pre->nb[0] / sizeof(float), scale);
        };
        if (hc <= 4) { launch_nt1(occamy_hcup_pre_kernel_nt1<4>); }
        else          { launch_nt1(occamy_hcup_pre_kernel_nt1<16>); }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const int nb = K / QK8_0;
    const int row_u32 = (nb * (int) sizeof(block_q8_0)) / 4;
    const int row_u32_pad = (row_u32 + 3) & ~3;
    const size_t smem = (size_t) nt * (size_t) K * sizeof(float) + (size_t) warps * (size_t) row_u32_pad * sizeof(uint32_t);
    auto launch = [&](auto fn) {
        fn<<<grid, block, smem, ctx.stream()>>>(
                (const char *) w->data, (const float *) lo->data, (const float *) x->data, (float *) pre->data,
                K, nt, n_embd, hc, w->nb[1], lo->nb[1] / sizeof(float),
                x->nb[0] / sizeof(float), x->nb[1] / sizeof(float), x->nb[2] / sizeof(float),
                pre->nb[0] / sizeof(float), pre->nb[1] / sizeof(float), scale);
    };
    if (hc <= 4) {
        if      (nt == 2) { launch(occamy_hcup_pre_kernel<4, 2>); }
        else if (nt <= 4) { launch(occamy_hcup_pre_kernel<4, 4>); }
        else              { launch(occamy_hcup_pre_kernel<4, 8>); }
    } else {
        launch(occamy_hcup_pre_kernel<16, 8>);
    }
    CUDA_CHECK(cudaGetLastError());
}
