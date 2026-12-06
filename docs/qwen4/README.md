# Qwen4-35B-A3B on Maxwell (sm_52)

Support for the Qwen4-35B-A3B MoE model (`qwen4exp` architecture, hyper-connection residual stream, GDN + attention hybrid, per-layer engram table, MTP head) in this fork, tuned for Maxwell sm_52 GPUs.

| item | value |
|---|---|
| model | Qwen4-35B-A3B, GGUF (UD-Q4_K_M loads as is; Q4_0 head-q40 requant is the fast path) |
| supported GPU | NVIDIA Maxwell sm_52 (Quadro M6000 class), 24 GB |
| build | CUDA 12.8, `-DCMAKE_CUDA_ARCHITECTURES=52-real` (`scripts/qwen4/build.sh`) |
| base | upstream PR 33626 backport (`qwen4exp`), plus this fork's sm_52 kernels |
| weights | not shipped; see `scripts/qwen4/requant.sh` |

## Status

| area | state |
|---|---|
| load, tokenizer, coherent text | PASS (UD-Q4_K_M and Q4_0 requant; 2 graph splits; engram table stays on CPU via mmap) |
| Qwen3.6 on the same build | PASS, parity with the previous build with new flags off |
| GDN Q4 fused window | default ON in this branch; +11% tg single request, +11-13% per sequence with 2 concurrent requests (fires for 1-4 sequences); `GGML_CUDA_OCCAMY_GDN_Q4=0` opts out |
| FA GEMM sparse prefill (`GGML_CUDA_FA_MAXWELL_GEMM_SPARSE`) | opt-in (default off), pp +14.6% at 32k, flat below 4k keys; FP64 check passes |
| top-k mask (`LLAMA_QSA_TOP_K_MASK`) | opt-in, +3-4% tg, within noise floor; grows VRAM with context |
| MTP draft head | opt-in, draft-n-max 1, single request only |
| hyper-connection MoE fusion (`GGML_CUDA_OCCAMY_MOE_HC`) | opt-in, NOT recommended: +10-12% tg but KL 0.059-0.066 vs unfused |
| certification | PASS on build qwen4-cert 45efaf9, see CERT below |

## Recommended launch

Weights: Q4_0 head-q40 requant (`scripts/qwen4/requant.sh`), engram table kept on CPU.

```
scripts/qwen4/run-server.sh <model.gguf>                 # -np 2, 96k per slot, K cache q8_0, GDN Q4 on
MTP=1 scripts/qwen4/run-server.sh <model.gguf>           # optional draft head, single-request use only
FA_SPARSE=1 scripts/qwen4/run-server.sh <model.gguf>     # optional prefill speed-up
```

| flag | value | why |
|---|---|---|
| `-ub` | 2048 | prefill batch |
| `--mixed-batch-size` | 1024 | |
| `--prefill-single-stream` | on | |
| `-ot per_layer_token_embd=CPU` | on | engram table lives in host memory (mmap, ~0.2 GB read per request) |
| `-fa on -ngl 999` | | |
| `--spec-type draft-mtp --spec-draft-n-max 1` | optional | do not use 2: slower than 1 |
| `-np` / `-c` | 2 / 196608 (96k per slot) | certified: fits in 24 GB (peak 24.3 GiB), two 90k needle prompts answered correctly, 30 min soak with no errors |
| `-ctk` / `-ctv` | q8_0 / f16 | q8_0 K also with q8_0 V passes; f16 K at 96k per slot and q8_0 K at 128k per slot run out of memory at load |
| power limit | 225 W for long context | sustained long-context prefill reaches 80 C on the reference card at 250 W; certification ran capped at 225 W |

Env flags set by `run-server.sh` (sm_52 fused paths) include `GGML_CUDA_MOE_V3`, `GGML_CUDA_OCCAMY_GDN`, `GGML_CUDA_OCCAMY_FA`, `GGML_CUDA_MMQ_XMAD_SM52`, `GGML_CUDA_MOE_KQ_BLAS_SM52=64`, `GGML_CUDA_GETROWS_SMALL=1`; the full list is in the script. Callers can override any of them.

## Measured speeds

Q4_0 head-q40 requant, one Maxwell sm_52 24 GB GPU, greedy, `-ub 2048`. Source rows: RESULTS.md.

| config | pp t/s (2.9k) | tg t/s short / 2.9k | VRAM GiB | source |
|---|---|---|---|---|
| baseline (flags off) | 470-490 | 37-38 / 37 | 19.8 | RESULTS R1 |
| + GDN Q4 matcher (cert default) | 467-484 | 42-43 / 41-42 | ~19.8 | RESULTS R4, R8 |
| + MTP draft 1 (on baseline) | 415-434 | 45-48 / 44-45 | 20.9-21.2 | RESULTS R2 |
| 32k depth, 1 request, no MTP | 338 | 32.3 | 21.5 (2 slots, c69632) | RESULTS R2 |
| 32k depth, 2 concurrent, no MTP | 167 each | 23-25 each | 21.6 | RESULTS R2 |
| 2 concurrent, 2.9k, GDN Q4 (cert) | - | 31.8-31.9 each (28.0-28.1 off) | ~21.8 | RESULTS R8 |
| 2 concurrent, 32k, GDN Q4 (cert, 225 W) | 163 each | 26.0 each (23.4 off) | ~21.8 | RESULTS R8 |
| Qwen3.6-35B-A3B same build (reference) | ~457-586 | 87 | 18.8 | RESULTS R1 |

The GDN Q4 gain and the MTP gain are not additive: with MTP draft 1 the cert build decodes at the same speed as the baseline with MTP and produces identical tokens (see Known limits).

## Known limits

| limit | detail |
|---|---|
| MTP at depth | at 32k: +5% single slot, -2 to -5% with 2 concurrent requests, pp -13%, +1.3 GiB VRAM. Use only for single short/medium requests. |
| MTP parity | greedy tokens differ from no-MTP (first divergence within 2-11 tokens); outputs coherent. Likely verify-batch numerics; not proven. |
| GDN Q4 | KL vs unfused 0.011-0.012 (above the exact-repeat floor, but the fused GEMV is ~3 orders closer to FP64 than stock, checked at 1-4 sequences). UNVERIFIED: with MTP draft 1 tokens and speed equal the baseline, so GDN Q4 probably does not engage on draft-verify batches. |
| long-prefill nondeterminism | Qwen4 only: prompts of more than 2 ubatches (about 6.9k tokens at `-ub 2048`) can give different greedy output per request and per process. Isolated to the MoE fusion group plus the graph-optimize reordering; fix pending. `GGML_CUDA_DISABLE_FUSION=1` (tg -11%) or `-ub 512` make it deterministic. |
| thermal | long-context prefill reaches 80 C on the reference card; use a 225 W power limit. |
| topk mask | +1.15 GiB VRAM at ~69k context (+0.24 GiB at 8k); default off. |
| run-to-run noise | at 32k depth greedy output is not reproducible across server restarts (KL floor 0.011). Judge speed-ups by KL vs FP64/reference, not token parity. |
| requant | Q4_0 head-q40 here is double-quantized from UD-Q4_K_M: speed fixture, not a quality reference. |
| decode ceiling | tg ~38-43 vs Qwen3.6 87: Qwen4 has 1.46x graph nodes and quant types outside the Q4_0 fast paths (hc_* Q8_0 matmuls). |

## Env flag reference

| flag | default | effect | opt-out / note |
|---|---|---|---|
| `GGML_CUDA_OCCAMY_GDN_Q4` | ON (this branch) | Qwen4 GDN Q4 fused window, single sequence | `=0` |
| `LLAMA_QSA_TOP_K_MASK` | off | fused top-k mask in QSA selection | `=1` to enable |
| `GGML_CUDA_MOE_KQ_BLAS_SM52` | off | BLAS path for non-Q4_0/Q8_0 MoE (value = size threshold) | recommended 64 |
| `GGML_CUDA_GETROWS_SMALL` | off | small-row get_rows kernel | `=1` |
| `GGML_CUDA_OCCAMY_MOE_HC` (+`_Q8`) | off | HC MoE fusion | fails KL gate, keep off |
| `GGML_CUDA_OP_PROF` | off | per-op profiler | diagnostics |
| `GGML_CUDA_OCCAMY_DEBUG` | off | prints fused-window fire counts | diagnostics |
| other `GGML_CUDA_*` in `run-server.sh` | set by script | Maxwell fused kernels shared with Qwen3.6 | override in the environment |

## CERT (build qwen4-cert 45efaf9)

Weights: Q4_0 head-q40 requant. G5, G6 and G7 ran on the parent build c8e5b5c; 45efaf9 differs only by the opt-in FA GEMM sparse code and its check mode (both default off), so those results carry over. Details: RESULTS.md R8.

| gate | verdict | key numbers | power limit |
|---|---|---|---|
| G1 load + coherent text | PASS | Q4_0 requant 19.7 GiB, tg 40-43, pp 457-469; UD-Q4_K_M 22.5 GiB, tg 32 | 225 W |
| G2 GDN Q4 off equals reference | PASS single request; np2 inconclusive at depth | single request tokens identical; np2 2.9k identical at 250 W; long-prefill off-vs-off floor is nonzero (known issue) | 250 W / 225 W |
| G3 speed | PASS | single +11% tg; np2 per sequence 31.8 vs 28.1 (2.9k), 26.0 vs 23.4 (32k) | 250 W / 225 W |
| MTP draft 1 | PASS (parity) | tokens identical to reference, tg 44-46 | 225 W |
| G4 numerics | PASS | KL vs CPU 0.0378 (cert) vs 0.0359 (reference); top-1 94.2 / 91.0% | 225 W |
| G5 2 x 96k | PASS with q8_0 K (also q8_0 K + q8_0 V) | two 90k needles correct, 24.3 GiB peak; f16 96k and q8_0 K 128k run out of memory | 225 W |
| G6 soak | PASS | 30 min, 252 requests, 0 errors, max 78 C | 225 W |
| G7 Qwen3.6 non-regression | PASS | within 1% of the previous build, tokens identical | 250 W |
| test-backend-ops (GDN, SSM_CONV, MUL_MAT q4_0, FLASH_ATTN_EXT) | PASS | 540/540, 393/393, 4027/4027 | n/a |

See also: [KERNEL-FIT.md](KERNEL-FIT.md) (per-kernel status), [RESULTS.md](RESULTS.md) (measurements).
