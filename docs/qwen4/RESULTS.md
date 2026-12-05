# Qwen4-35B-A3B measurements

Setup unless stated: Quadro M6000-class sm_52 24 GB, CUDA 12.8 build, Q4_0 head-q40 requant (double-quantized from UD-Q4_K_M, speed fixture), greedy temp 0, single run per cell unless noted. pp = prompt tokens/s, tg = generated tokens/s.

## R1 Port baseline and reference

| item | result |
|---|---|
| load / tokenizer / text | PASS, `qwen4` pre-tokenizer, coherent 64-token and 2.9k-prompt outputs |
| graph | 2 splits, no CPU ops besides the engram get_rows |
| VRAM, UD-Q4_K_M | 22.1 GiB loaded (-np 1 -c 4k); 22.5 (-np 2 -c 16k) |
| VRAM, Q4_0 requant | 19.7-19.8 GiB |
| first port, UD-Q4_K_M | pp 135, tg 32.5 |
| + MoE KQ-BLAS, getrows-small, -ub 2048 | pp 317, tg 31.8 |
| Q4_0 requant | pp 425-472, tg 37.6 (36.6 at 2.9k) |
| Qwen3.6-35B reference | pp 457, tg 87; identical output with new flags off |
| why Qwen4 is slower | UD K-quants miss Q4_0-only paths; 1.46x graph nodes; decode time: MUL_MAT 37%, MUL_MAT_ID 13%, RMS_NORM 5% |

## R2 MTP draft head (baseline build)

| arm | prompt | pp | tg | acceptance |
|---|---|---|---|---|
| no MTP | short / 2.9k | - / 474-488 | 37.4-38.2 / 36.4-37.1 | - |
| MTP n-max 1 | short / 2.9k | - / 415-434 | 45.4-47.6 / 43.9-44.5 (+20-25%) | 0.69-0.75 |
| MTP n-max 2 | short / 2.9k | - / 414-421 | 41.9-43.0 / 41.5-41.6 | 0.48-0.50 per drafted token |
| 32k, 2 slots, no MTP, 1 req | 32028 tok | 338 | 32.3 | - |
| 32k, 2 slots, no MTP, 2 concurrent | 32028 tok each | 167-169 | 22.9-24.7 | - |
| 32k, MTP 1, 1 req | 32028 tok | 295 | 33.8 (+5%) | 0.70 |
| 32k, MTP 1, 2 concurrent | 32028 tok each | 146-150 | 21.8-24.1 (-5% / -2%) | 0.69-0.78 |

VRAM: no MTP 19.8 GiB (-np 1 -c 8k); MTP 20.9-21.2; 32k x2 slots no MTP 21.5, MTP 23.0-23.3 GiB.
Parity: greedy token IDs differ MTP vs no-MTP (first divergence at index 2-11); each config is self-deterministic. Divergence is consistent with generic Qwen4 GPU numeric noise (decode and prefill both differ from a CPU reference to a similar degree; Qwen4 about 1.6x Qwen3.6), not an MTP bug.

## R3 Optional branches, flag off/on (full builds)

| branch / flag | tg short / 2.9k | tokens | verdict |
|---|---|---|---|
| reference | 38.2-38.7 / 37.1-37.7 | - | |
| hc_post gated fold | 38.4-38.6 / 37.4-37.5 | = off | noise |
| Q8 XMAD dot (`GGML_CUDA_MMVQ_Q8_XMAD_SM52`) | 38.7 / 37.6 | = off | noise |
| top-k mask | 39.6-39.7 / 38.5-38.7 (+2.6-3.2%) | = off | candidate |
| HC MoE fusion, all layers | 42.1 / 40.6 (+10-12%) | diverge | FAILS KL (0.059-0.066 vs unfused) |
| HC MoE fusion, final layer only | ~no gain | 128/128 parity | no use |

## R4 GDN Q4 fused window

| arm | short tg | 2.9k pp | 2.9k tg | tokens |
|---|---|---|---|---|
| off | 37.8-38.6 | 470-486 | 36.9-37.4 | identical to reference |
| on | 42.2-43.0 | 481-484 | 41.2-41.7 (+11-12%) | diverge |
| Qwen3.6 off / on | 80-89 | ~586 | ~86.7 | identical, 0 fires |

| numerics (3 prompts x 63 positions) | mean KL | p95 | top-1 |
|---|---|---|---|
| off vs off (floor) | 0 | 0 | 100% |
| on vs off | 0.0109 | 0.038 | 95.8% |
| off vs CPU reference | 0.0359 | 0.160 | 91.0% |
| on vs CPU reference | 0.0378 | 0.180 | 94.2% |

FP64 check of the qkv GEMV (4 layers): fused rel. error 1.3-1.9e-6, stock 4.2-8.1e-3. The shift on/off is stock quantization noise; the CPU reference also quantizes activations, so it is not an exact judge. All 30 GDN windows (of 40 layers; 10 are attention) fuse. test-backend-ops: GATED_DELTA_NET / SSM_CONV / CONCAT / GET_ROWS / RMS_NORM 540/540, MUL_MAT q4_0 x f32 393/393. Single sequence only.

## R5 Top-k mask at depth (-np 2 -c 69632, no MTP)

| arm | tg off | tg on | gain |
|---|---|---|---|
| single 32k | 32.75 | 33.74 | +3.0% |
| 2 concurrent 32k (mean) | 24.23 | 25.12 | +3.7% |
| short x4 | 35.6-37.9 | 36.9-39.2 | +3.7% |
| 2.9k x4 | 37.0-37.5 | 38.3-38.7 | +3.4% |
| VRAM loaded (MiB) | 21535 | 22686 | +1151 |

pp unchanged. Short and 2.9k tokens identical on/off. At 32k the baseline itself is not reproducible across restarts, so on/off token equality cannot be judged there.

| KL at 32k (64 positions) | mean | p95 | top-1 |
|---|---|---|---|
| off vs off (floor) | 0.0115 | 0.0437 | 96.9% |
| on vs off (4 pairs) | 0.0063-0.0131 | 0.026-0.047 | 95.3% |

Verdict: on vs off is within the baseline's own run-to-run noise.

## R6 Dense decode matmul candidates

| item | result |
|---|---|
| top decode matmuls | qkv_gate Q4_0 2.2 ms/token, hc_*_up Q8_0 2.0 ms, head 1.2 ms, ssm_out 1.0 ms |
| small-K MMVQ rows variant | +0.3-0.6%, noise, off |
| engram mmap vs no-mmap | tg 38.0/37.5 vs 38.3/37.0; decode is not drive-bound (<0.2 GB read per request) |

## R7 Certification stack build

| item | value |
|---|---|
| contents | GDN Q4 default on, top-k mask off by default |
| link check | all 35 undefined ggml symbols in the CUDA backend resolve |
| run results | TODO (pending certification) |
