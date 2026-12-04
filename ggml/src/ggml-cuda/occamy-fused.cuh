#pragma once
// native-occamy Track D (12 Oct 2026): fused qwen35moe MoE-block decode kernel for sm_52.
// Env-gated: GGML_CUDA_OCCAMY_FUSED=1 (default off). n_tokens == 1 only; any mismatch falls back to the normal path.
//   GGML_CUDA_OCCAMY_3L=1     use the 3-launch variant (no grid barrier) instead of the persistent single launch
//   GGML_CUDA_OCCAMY_DEBUG=1  log the first fused window and the first reason a candidate window was rejected
//   GGML_CUDA_OCCAMY_MOE_HC=1 enables the HC pre-mixed input and HC_POST consumer pattern
//   GGML_CUDA_OCCAMY_MOE_HC_Q8=1 (with HC and MOE_V3) matches unfused Q8_1 activation quantization
//   GGML_CUDA_OCCAMY_MOE_HC_ONLY_ROUTER filters HC fusion by exact router tensor name
//   GGML_CUDA_OCCAMY_CHECK=N  on the first N fused windows also run the unfused path and print max abs/rel diff
//   GGML_CUDA_MOE_V3=1        WP4 occupancy rework (512-thr blocks, 32 warps/SM), bit-identical target to moe_v2<0, 61>
//   GGML_CUDA_MOE_V3_CHECK=N  with MOE_V3: first N launches also run the moe_v2 dispatch and print the bitwise-diff count
#include "common.cuh"

struct ggml_cuda_occamy_moe_match {
    int n_nodes = 0;
    const ggml_tensor * h = nullptr; // input [2048], already mixed for HC
    const ggml_tensor * norm_w = nullptr;
    float eps = 1e-6f;
    const ggml_tensor * gate_inp = nullptr, * gate_inp_sh = nullptr;
    const ggml_tensor * gate_exps = nullptr, * up_exps = nullptr, * down_exps = nullptr;
    const ggml_tensor * gate_sh = nullptr, * up_sh = nullptr, * down_sh = nullptr;
    ggml_tensor * out = nullptr;
    bool hc = false;                 // Q4-C5: HC window (no residual ADD, last = ffn_out); kernel adds zeros instead of h
    int nt = 1;                      // D1b: tokens in the window (2 only with GGML_CUDA_OCCAMY_N2SPLIT=1; launched once per row)
};

bool ggml_cuda_occamy_enabled();
bool ggml_cuda_occamy_moe_hc_enabled();
int  ggml_cuda_occamy_check_budget();   // remaining CHECK windows (decrements)
bool ggml_cuda_occamy_moe_match_window(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, ggml_cuda_occamy_moe_match & m);
void ggml_cuda_occamy_moe_launch(ggml_backend_cuda_context & ctx, const ggml_cuda_occamy_moe_match & m, float * out_override, int row = 0);
bool ggml_cuda_occamy_n2split();   // D1b: GGML_CUDA_OCCAMY_N2SPLIT=1 (default off) splits two-token MoE/GDN windows into per-row fused launches
