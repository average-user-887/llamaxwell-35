#pragma once
#include "common.cuh"

// GGML_CUDA_OCCAMY_HC_UP_FUSE=1: batch-1 fusion of
//   gate = MUL_MAT(w_up Q8_0 [K, hc*n_embd], lo F32 [K, 1]) -> RESHAPE -> DSV4_HC_PRE(gated, x, gate)
// into one kernel. The activation stays F32 (no Q8_1 requant); gate is never written.
bool ggml_cuda_occamy_hcup_enabled();
// mm: the MUL_MAT node, pre: the DSV4_HC_PRE node. Returns false if the shapes are not supported.
bool ggml_cuda_occamy_hcup_supported(const ggml_tensor * mm, const ggml_tensor * pre);
void ggml_cuda_occamy_hcup(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * pre);
