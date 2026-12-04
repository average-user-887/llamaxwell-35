#include "occamy-hcup.cuh"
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
    const int64_t K = w->ne[0];
    if (K % QK8_0 != 0 || K > 1024 || lo->ne[0] != K || lo->ne[1] != 1 || lo->ne[2] != 1 || lo->ne[3] != 1 ||
        lo->nb[0] != sizeof(float) || w->ne[2] != 1 || w->ne[3] != 1 || mm->ne[1] != 1) {
        return false;
    }
    // gate must be a contiguous [n_embd, hc, 1] view of mm
    const int64_t n_embd = x->ne[0], hc = x->ne[1];
    if (x->ne[2] != 1 || g->ne[0] != n_embd || g->ne[1] != hc || g->ne[2] != 1 || !ggml_is_contiguous(g) ||
        !ggml_is_contiguous(mm) || mm->ne[0] != n_embd*hc || w->ne[1] != n_embd*hc) {
        return false;
    }
    return true;
}

// one warp per output column j; each lane covers 8 consecutive K elements per 256-wide K chunk
template <int hc_max>
static __global__ void occamy_hcup_pre_kernel(
        const char * __restrict__ w, const float * __restrict__ lo, const float * __restrict__ x,
        float * __restrict__ dst, const int K, const int n_embd, const int hc, const size_t w_nb1,
        const int64_t sx0, const int64_t sx1, const int64_t sd0, const float scale) {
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
                part += (float) b->qs[o + e] * s_lo[k0 + e];
            }
            acc += d * part;
        }
        acc = warp_reduce_sum(acc);
        const float sg = 1.0f / (1.0f + expf(-acc));
        sum += x[j*sx0 + c*sx1] * sg;
    }
    if (lane == 0) {
        dst[j*sd0] = sum * scale;
    }
}

void ggml_cuda_occamy_hcup(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * pre) {
    const ggml_tensor * w  = mm->src[0];
    const ggml_tensor * lo = mm->src[1];
    const ggml_tensor * x  = pre->src[0];

    const int   K      = (int) w->ne[0];
    const int   n_embd = (int) x->ne[0];
    const int   hc     = (int) x->ne[1];
    const float scale  = ggml_get_op_params_f32(pre, 0);

    const int warps = 8;
    const dim3 block(warps*WARP_SIZE, 1, 1);
    const dim3 grid((n_embd + warps - 1) / warps, 1, 1);
    const size_t smem = (size_t) K * sizeof(float);

    auto kernel = hc <= 4 ? occamy_hcup_pre_kernel<4> : occamy_hcup_pre_kernel<16>;
    GGML_ASSERT(hc <= 16);
    kernel<<<grid, block, smem, ctx.stream()>>>(
            (const char *) w->data, (const float *) lo->data, (const float *) x->data, (float *) pre->data,
            K, n_embd, hc, w->nb[1],
            x->nb[0] / sizeof(float), x->nb[1] / sizeof(float), pre->nb[0] / sizeof(float), scale);
    CUDA_CHECK(cudaGetLastError());
}
