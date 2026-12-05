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
| GDN Q4 fused window (single sequence) | default ON in this branch; +11-12% tg; `GGML_CUDA_OCCAMY_GDN_Q4=0` opts out |
| GDN Q4 with 2 or more sequences | stock path unless the N8 work lands (TODO: confirm) |
| top-k mask (`LLAMA_QSA_TOP_K_MASK`) | opt-in, +3-4% tg, within noise floor; grows VRAM with context |
| MTP draft head | opt-in, draft-n-max 1, single request only |
| hyper-connection MoE fusion (`GGML_CUDA_OCCAMY_MOE_HC`) | opt-in, NOT recommended: +10-12% tg but KL 0.059-0.066 vs unfused |
| certification | pending, see CERT below |

## Recommended launch

Weights: Q4_0 head-q40 requant (`scripts/qwen4/requant.sh`), engram table kept on CPU.

```
scripts/qwen4/run-server.sh /path/to/Qwen4-35B-A3B-Q4_0-headq40-00001-of-00002.gguf
MTP=1 scripts/qwen4/run-server.sh <model>        # single-request use only
```

| flag | value | why |
|---|---|---|
| `-ub` | 2048 | prefill batch |
| `--mixed-batch-size` | 1024 | |
| `--prefill-single-stream` | on | |
| `-ot per_layer_token_embd=CPU` | on | engram table lives in host memory (mmap, ~0.2 GB read per request) |
| `-fa on -ngl 999` | | |
| `--spec-type draft-mtp --spec-draft-n-max 1` | optional | do not use 2: slower than 1 |
| `-np` / `-c` | 1 / 8192 or 2 / 69632 | 2 slots at 32k each fit in 24 GB without MTP |

Env flags set by `run-server.sh` (sm_52 fused paths) include `GGML_CUDA_MOE_V3`, `GGML_CUDA_OCCAMY_GDN`, `GGML_CUDA_OCCAMY_FA`, `GGML_CUDA_MMQ_XMAD_SM52`, `GGML_CUDA_MOE_KQ_BLAS_SM52=64`, `GGML_CUDA_GETROWS_SMALL=1`; the full list is in the script. Callers can override any of them.

## Measured speeds

Q4_0 head-q40 requant, one Maxwell sm_52 24 GB GPU, greedy, `-ub 2048`. Source rows: RESULTS.md.

| config | pp t/s (2.9k) | tg t/s short / 2.9k | VRAM GiB | source |
|---|---|---|---|---|
| baseline (flags off) | 470-490 | 37-38 / 37 | 19.8 | RESULTS R1 |
| + GDN Q4 matcher (cert default) | 481-484 | 42-43 / 41-42 | ~19.8 | RESULTS R4 |
| + MTP draft 1 (on baseline) | 415-434 | 45-48 / 44-45 | 20.9-21.2 | RESULTS R2 |
| 32k depth, 1 request, no MTP | 338 | 32.3 | 21.5 (2 slots, c69632) | RESULTS R2 |
| 32k depth, 2 concurrent, no MTP | 167 each | 23-25 each | 21.6 | RESULTS R2 |
| Qwen3.6-35B-A3B same build (reference) | ~457-586 | 87 | 18.8 | RESULTS R1 |

TODO: re-measure the full cert stack (GDN Q4 + MTP) once certification runs.

## Known limits

| limit | detail |
|---|---|
| MTP at depth | at 32k: +5% single slot, -2 to -5% with 2 concurrent requests, pp -13%, +1.3 GiB VRAM. Use only for single short/medium requests. |
| MTP parity | greedy tokens differ from no-MTP (first divergence within 2-11 tokens); outputs coherent. Likely verify-batch numerics; not proven. |
| GDN Q4 | single sequence only; 2-slot decode uses the stock path until N8 lands. KL vs unfused 0.011 (above the exact-repeat floor, but the fused GEMV is ~3 orders closer to FP64 than stock). |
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

## CERT (pending)

| check | result |
|---|---|
| load + coherent text, cert build | TODO |
| speed vs table above | TODO |
| GDN Q4 on/off KL vs FP64 reference | TODO |
| MTP single request | TODO |
| Qwen3.6 parity | TODO |
| test-backend-ops (GDN, SSM_CONV, MUL_MAT q4_0) | TODO |

See also: [KERNEL-FIT.md](KERNEL-FIT.md) (per-kernel status), [RESULTS.md](RESULTS.md) (measurements).
