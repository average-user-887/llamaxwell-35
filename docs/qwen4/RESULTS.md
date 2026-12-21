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
| run results | see R8 |
| final cert build | 45efaf9 = c8e5b5c (N8 merge) + opt-in FA GEMM sparse + its FP64 check mode |

## R8 Certification results (build 45efaf9; G5-G7 on parent c8e5b5c)

Power limit is stated per row: 225 W rows are capped and not comparable to 250 W rows.

| gate | result | numbers | power |
|---|---|---|---|
| G1 | PASS | Q4_0 requant 19.7 GiB, tg 40-43, pp 457-469; UD-Q4_K_M 22.5 GiB, tg 32, pp 310-316 | 225 W |
| G2/G3 single request | PASS | reference tg 38.1-38.6 / 37.0-37.6 (short / 2.9k); cert GDN Q4 42.9-43.0 / 41.4-41.6 (+11%); GDN Q4 off equals reference tokens | 250 W (parent), 225 W repeat matches |
| G3 np2 -c 69632, per sequence | PASS | 2.9k: 31.8 vs 28.1 off (250 W); on 45efaf9, 2.9k 31.9 vs 28.0 and 32k 26.0 vs 23.4 (225 W); aggregate at 32k 48.5 vs 43.9 t/s | 250 W / 225 W |
| MTP draft 1 | tokens identical to reference | tg 46.2 short / 44.5-44.9 at 2.9k, acceptance 53/73 and 49/71, speed equal to reference | 225 W |
| G4 KL vs CPU (3 prompts x 63 positions) | PASS | decode: cert 0.0378, reference 0.0359 (top-1 94.2 / 91.0%); prefill 0.0370 vs 0.0368. Perplexity 3.3362, KLD < 5e-7 (that fixture does not fire GDN Q4) | 225 W |
| G5 -np 2, 2 x 90k needles | PASS | K q8_0 / V f16 and K q8_0 / V q8_0 fit (peak 24.3 GiB) and retrieve both needles; f16 96k and q8_0 K 128k out of memory at load | 225 W |
| G6 soak | PASS | 30 min, K q8_0, 2 x 98k slots, 252 requests, 0 errors, max 78 C | 225 W |
| G7 Qwen3.6 | PASS | within 1%: tg short 88.1 / 89.5 vs 87.5 / 89.2, 2.9k 85.8 vs 86.8-87.3, np2 54.4 per sequence both; tokens identical | 250 W |

Notes: the early certification attempts at 250 W were stopped by the 80 C thermal guard; the 225 W cap fixed that. Long-prefill nondeterminism (N14/N15/N18): the 6.9k prompt varies per request and per process on Qwen4 only; with the MoE fusion group plus graph-optimize reordering disabled 9/9 runs are identical, with the GDN group and reordering disabled they are not. Fix pending.

## R9 FA GEMM sparse (opt-in)

| item | result |
|---|---|
| why it did not engage | Qwen4 QSA attention passes a sparse key-count hint (`n_kv_max`) that the GEMM path guard rejected; `GGML_CUDA_FA_MAXWELL_GEMM_SPARSE=1` accepts it (the mask stays authoritative) |
| speed | pp 32k 336-338 -> 385-388 (+14.6%); 6.9k +0.3% (noise); 2.9k flat; tg flat |
| FP64 check (40 real Qwen4 nodes) | mean relative error GEMM 1.13e-7, stock 1.07e-7, reorder floor 1.25e-7; within the floor on 39 of 40 nodes |
| synthetic check (test-backend-ops shapes) | GEMM 1.15x-1.27x stock mean error, all at FP32 rounding scale (1e-7 to 5e-7) |
| Qwen3.6 | tokens identical on vs off, 0 sparse calls |
| not tested | sparse flag at 2 x 96k |

## R10 GDN Q4 multi-sequence

| arm | result |
|---|---|
| fires | 30 windows per decode step at 1, 2, 3 and 4 sequences |
| np2 per-sequence tg | +12.1% at 2.9k (28.2 -> 31.5), +11.3% at 32k (23.3 -> 25.9) |
| KL on vs off (2 sequences) | mean 1.2e-2, floor 0 |
| FP64 qkv GEMV, 2 / 3 / 4 sequences | fused 0.6-6.1e-6 vs stock 2.7e-3 to 2.65e-2 |

## R11 2026-12-11 Maxwell Performance & Speculative Pack (RC)

Stacked config (`BEST_ENV` = `ENVF + GGML_CUDA_OCCAMY_HC_UP_FUSE=1 + LLAMA_ENGRAM_HOST_GATHER=1 + LLAMA_QSA_TOP_K_MASK=1`, plus `GGML_CUDA_MAXWELL_GRAPHS=1` for single-slot `-np 1`):

- **CUDA / graph optimizations:**
  - `GGML_CUDA_OCCAMY_HC_UP_FUSE=1`: hybrid zero-smem `nt==1` kernel (+3.4% isolated `s4a` delta `40.76 -> 42.15 t/s`; stacked `BEST_ENV` gives `44.19 t/s` `off`, +9.95% over `45efaf9` `40.19 t/s`) + coalesced `uint32_t` staged `2<=nt<=8` verify kernel (lifted `MTP-K3` `avg4` from `45.74` -> `49.36 t/s`).
  - `SIGMOID -> SCALE -> DSV4_HC_POST` fusion in `dsv4-hc.cu` (unconditional match).
  - `LLAMA_ENGRAM_HOST_GATHER=1` host dequant of SSD/CPU PLE rows (eliminates CPU `GET_ROWS` split sync).
  - MTP 1207 fixes (`nextn.hnorm` 1D reshape per PR #33778, `eh_proj` fused 2D matmul per PR #33702) + opt-in `LLAMA_MTP_SHARE_TARGET_HEAD=1` (`-273 MiB` Q4_0 / `-515 MiB` Q8_0 VRAM; validates `arch`, `vocab`, `n_embd`, `dsv4_hc_mult`, `tok_embd`, `output` with strict `std::runtime_error` on mismatch or missing target context for headless models).
  - DFlash2 support via `LLAMA_LAYER_INPUT_ATTN_MIX` checkpoint fallback port (PR #33695).
  - `occamy-gdn.cu` `ggml_cuda_occamy_gdn_split2` capture guard prevents `-np >= 2` crash if `GGML_CUDA_MAXWELL_GRAPHS=1` is active.
- **Scope:** Certifies Qwen4-35B-A3B inference (`target-only`, `MTP-1207`, `DFlash2`, `-np 2`) and Qwen3.6 non-regression on Linux x86-64 / CUDA 12.8 / `sm_52`. Distillation teacher-logit / `prompt_progress` capture is explicitly outside this RC scope.

| Arm (`libs-perf` RC1, `-c 8192`) | Loaded VRAM | `en_short` / `pl_short` / `code_py` / `ctx_2k` (t/s) | **`avg4`** | vs `45efaf9 off` |
|---|---:|---|---:|---:|
| `base-off` (`45efaf9`) | 19,725 MiB | 41.33 / 41.13 / 41.42 / 36.87 | **40.19** | baseline |
| `final-off` (`BEST_ENV`) | 19,965 MiB | 44.87 / 44.71 / 45.13 / 42.06 | **44.19** | **+9.95%** |
| `final-mtp1207-q4-k1` | 21,532 MiB | 48.43 / 43.75 / 55.34 / 44.85 | **48.09** | **+19.7%** |
| `final-mtp1207-q4-k2` | 21,595 MiB | 43.87 / 42.57 / 61.55 / 48.41 | **49.10** | **+22.2%** |
| `final-mtp1207-q4-k3` | 21,658 MiB | 44.48 / 36.58 / **71.66** (96.5% acc) / 43.25 | **48.99** | **+21.9%** |
| `final-mtp1207-q8-k2` | **21,987 MiB** | **46.89** / **42.61** / 61.44 / **51.01** | **50.49** | **+25.6%** |
| `final-mtp1207-q8-k3` | 22,050 MiB | 45.14 / 35.57 / 71.40 / 42.53 | **48.66** | **+21.1%** |
| `final-dflash2-k3` | 22,441 MiB | 41.12 / 29.81 / **71.49** (93.9% acc) / 38.21 | **45.16** | +12.4% |

- **32k context (`-c 32768`, 31,528 prompt tokens):** `base-ctx32k-off` `26.24 t/s` -> `final-ctx32k-off` **`27.34 t/s`** (+4.2%, 21,381 MiB) -> `final-ctx32k-mtp-k2` **`29.27 t/s`** (+11.5%, 23,175 MiB loaded).
- **Multi-slot `-np 2` (`MAXWELL_GRAPHS` off):** `53.51 t/s` shared-wall aggregate decode (256 committed tokens / 4.78 s; per-slot eval 34.28 + 34.27 t/s, 19,868 MiB).
- **Quality & KLD (`kld/fixture.txt`, `-c 512 -b 512`):** `noenv` (incl. `SIGMOID->SCALE->DSV4_HC_POST`), `TOP_K_MASK`, `ENGRAM_HOST_GATHER`, `MAXWELL_GRAPHS` match `45efaf9` at `Mean KLD = -0.000000`, `Same top p = 100.000%`. Adding `HC_UP_FUSE=1` improves PPL (`3.0989 -> 3.0670`) and reduces KLD vs CPU-ref by 18% (`0.0673 -> 0.0551`, `Same top p = 95.686%` vs `93.725%`) by dropping `Q8_1` activation requantization. Direct `ub=4` vs `ub=1` measures `Same top p = 98.039%`. `GGML_CUDA_OCCAMY_MOE_HC=1` remains off (+4.21% FP32 / +5.68% Q8 PPL regression vs CPU-ref).
- **Qwen3.6-35B-A3B non-regression:** `88.99 -> 88.87 t/s` on dev build `429e64d` (-0.13%, 4/4 exact greedy parity against `45efaf9`); RC1 clean build measured `89.33 t/s` `avg4` (4/4 parity).
- **Bandwidth efficiency (317.4 GB/s M6000):** `139.2 tok/s per TB/s` (`off`), `159.1` (`mtp1207-q8-k2`), `225.8` (code peak), matching/exceeding modern RTX 4090 / 5090 / Apple M4-M5 Max bandwidth efficiency.
