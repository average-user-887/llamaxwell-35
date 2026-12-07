# LlamaXwell-35

**120+ generated tokens per second on Maxwell, with a 35B-A3B model.** We built LlamaXwell for our 24 GB Quadro M6000, writing our own **FlashAttention, fused MoE and Gated DeltaNet CUDA kernels** for `sm_52`. Now we’re sharing it so other Maxwell owners can see what carries over. Linux x86-64, CUDA 12.8; bring your own GGUF.

| Start here | What's available | Where to go |
| --- | --- | --- |
| **Stable: Occamy / Qwen3.6 35B-A3B** | R3 v5 x86-64 binary, runtime libraries, installer and checksums; measured on M6000 24 GB | [Download R3 v5](https://github.com/average-user-887/llamaxwell-35/releases/tag/r3-v5-20261126) · [Install](#install-stable-occamy--qwen36) |
| **Qwen4-35B-A3B source preview** | Pinned build, two-shard Q4 candidate, smoke test and M6000 receipts. No Qwen4 binary release | [Build and reproduce](docs/preview/QWEN4-MAXWELL-PREVIEW.md) |
| **Latest prerelease: Dec 4 warm replay review** | Experimental Occamy R3 CUDA overlays requiring the matching R3 host; not a standalone installer or a Qwen4 build | [Warm replay review](https://github.com/average-user-887/llamaxwell-35/releases/tag/warm-replay-review-20261204) |

## What we built for Maxwell

**Yes, FlashAttention on Maxwell.** We wrote a grouped-query FlashAttention decode kernel for `sm_52`, the architecture of the M6000 and GTX 980. It streams cached keys and values and splits work across query heads to reduce register pressure. It runs on Maxwell CUDA cores, not Tensor Cores. These paths are shape-gated, not a promise that every model uses them.

| Area | What we changed | Code |
| --- | --- | --- |
| **FlashAttention decode** | GQA-aware split-K; head-split scheduling; two-query verification for MTP; fixed-stride sparse attention, indexed KV-tail trimming and a top-16 selector on eligible paths | [`fattn-occamy.cu`](ggml/src/ggml-cuda/fattn-occamy.cu) |
| **FlashAttention prefill** | A separate tiled GEMM path for eligible prompt shapes. Experimental variants are not all enabled by the stable launcher | [`fattn-maxwell-gemm.cuh`](ggml/src/ggml-cuda/fattn-maxwell-gemm.cuh) |
| **Fused MoE decode** | Maxwell XMAD-based quantized expert matmul and matvec, with specialized expert tail tiles | [`occamy-fused.cu`](ggml/src/ggml-cuda/occamy-fused.cu) |
| **Fused Gated DeltaNet** | Single-row decode and two-row MTP verification, with direct state access and Q/K reuse | [`occamy-gdn.cu`](ggml/src/ggml-cuda/occamy-gdn.cu) |
| **Token selection and serving** | GPU greedy argmax with a 16-byte result on the eligible path, CUDA graph replay and chunked MTP draft batches | [`compact-cuda.cu`](ggml/src/ggml-cuda/compact-cuda.cu) · [Launcher](packaging/llamaxwell-serve.sh) |

## What we have measured

| Workload on a 24 GB Quadro M6000 | Measured throughput | Setup |
| --- | ---: | --- |
| Occamy / Qwen3.6 35B-A3B | **120.08 generated tok/s** | Original R3, MTP1, warm 2K prompt. [R3 results](https://github.com/average-user-887/llamaxwell-35/blob/14040bb400239647bbeff2531298d519e7119de6/docs/DEPLOY.md) |
| Occamy / Qwen3.6 35B-A3B | **122.69–122.86 generated tok/s** | v14 review build, MTP1, warm 2K prompt. [v14 receipts](https://github.com/average-user-887/llamaxwell-35/blob/14040bb400239647bbeff2531298d519e7119de6/benches/llamaxwell-35/r3-v14/README.md) |
| Occamy / Qwen3.6 35B-A3B | **104.71 generated tok/s** warm; **96.82 generated tok/s** unscripted | Original R3, MTP1 at 80K. [R3 results](docs/DEPLOY.md) |
| Occamy / Qwen3.6 35B-A3B | **474.53 prompt tok/s** | Original R3, 16K prefill, `-ub 1024`. [R3 results](docs/DEPLOY.md) |
| Qwen4-35B-A3B | **~32 generated tok/s** | UD-Q4_K_M source preview, one slot at 4K, 22.1 GiB loaded. [Qwen4 receipts](https://github.com/average-user-887/llamaxwell-35/blob/3b88f68111a2723af781302c503c8775d89175c9/docs/qwen4/RESULTS.md) |

These are whole-runtime measurements, not isolated FlashAttention gains or speedup claims against upstream llama.cpp. Occamy and Qwen4 use different models and settings. Warm-prefix decode is not cold prompt processing.

### What “fits” means for Qwen4

On the measured 24 GB setup, the **decoder blocks and MoE experts run on CUDA**. The per-layer Engram table is mapped in host memory for sparse reads. This is **no CPU decoder/expert offload**, not an all-tensors-in-VRAM claim. Smaller-card CPU decoder/expert offload, cold storage performance, and 35B fit on cards below 24 GB are not established by these measurements.

## Install: stable Occamy / Qwen3.6

Download the archive and `SHA256SUMS` into the same directory. The commands below install as your current user and bind the server to `127.0.0.1:8080`. [R3 v5 release](https://github.com/average-user-887/llamaxwell-35/releases/tag/r3-v5-20261126)

```bash
sha256sum -c SHA256SUMS
tar -xzf llamaxwell-35-r3-v5-linux-x86_64-sm52-cuda12.tar.gz
cd llamaxwell-35-r3-v5-linux-x86_64-sm52-cuda12
./install.sh --prefix "$HOME/.local/llamaxwell-35"
"$HOME/.local/llamaxwell-35/llamaxwell-serve.sh" --model /path/to/occamy-1.0-Q4_0-headq40b-mtp.gguf
```

See the deployment guide for runtime dependencies, Docker, kernel verification, source builds, and rollback. [Deployment guide](https://github.com/average-user-887/llamaxwell-35/blob/r3-v5-20261126/docs/DEPLOY.md)

## Help test another Maxwell card

Have a GTX 980/980 Ti, Maxwell Titan X, M6000 12 GB, M5000, M40, M60, or GTX 970? The useful question is **whether the optimization still helps on your card when the tested workload fits**. Report absolute speed first. If you also test stock llama.cpp, pin its commit and use the same GPU, GGUF, prompt, context, warm/cold state, MTP settings and tensor placement. Label any setting that cannot be matched.

1. **Any compatible card:** build and check CUDA device detection. No model download needed for this.
2. **Smaller card:** try the [optional pinned 4B smoke](docs/preview/QWEN4-MAXWELL-PREVIEW.md#4-optional-smaller-card-smoke-not-qwen4) or a known local GGUF that fits. Share device/load results and measured throughput. That does not establish Qwen4 35B support.
3. **24 GB M6000 or an independently eligible rig:** use the pinned Qwen4 smoke and report VRAM, host placement, prefill and decode separately. A failure is useful; do not lower context or move experts to CPU without labeling the change as another setup.

[Tester guide](docs/preview/QWEN4-MAXWELL-PREVIEW.md) · [Report template](docs/preview/QWEN4-MAXWELL-REPORT.md) · [Open a testing issue](https://github.com/average-user-887/llamaxwell-35/issues/new)

Share sanitized excerpts or the public-prompt smoke JSON only. No weights, private prompts, credentials, serials, hostnames, user paths, or raw environment dumps.

<details>
<summary>Kernel details and earlier R3 benchmarks</summary>

[Development benchmark chart](docs/assets/maxwell-benchmarks.svg) · [Matched selector receipts](https://github.com/average-user-887/llamaxwell-35/blob/r3-v5-20261126/benches/llamaxwell-35/r3-v5/README.md)

### R3 v5 internals

- The default `mtp` launcher uses native MTP1, one slot, 84,224 context cells, F16 cache, and `-ub 1024`. The Linux x86-64 package uses CUDA 12.8 and ships the exact host and CUDA libraries used in the matched v5 benchmarks.
- Seven switches enable dense KQ masks, indexed KV tail trimming, Gate Q8X2, GDN TILE8, 48-column MoE tail tiles, fixed-stride sparse attention, and top-16 selection. Each accepts `0` as a rollback. The attention changes use two guarded padded-width bands of 16,640–19,456 and 40,192–43,264.
- **R3 fixes**
  - Rate-limited `occamy-sf2` debug logging (T1)
  - Chunked MTP draft sub-batching at `llama_n_batch(ctx_dft)` (T2, fixes 2050-token overflow)
  - Mid-stream and end-of-stream SSE UTF-8 flush fix (T3)
  - Draft last-query compact argmax + D1b 2-slot CUDA graph safety guard

On the Quadro M6000 24 GB, the v5 selector raised 16K warm decode from 108.16 / 108.12 to **110.27 / 110.23 tok/s** and 40K from 107.20 / 107.21 to **109.55 / 109.54 tok/s**. The two matched comparisons toggled the selector against the v4 configuration and preserved all 6,336 generated token IDs, streamed text, cache counts, and MTP counts per arm. A separate 16,512-token held-out prompt matched 768 output IDs per arm. [R3 v5 benchmark receipts](https://github.com/average-user-887/llamaxwell-35/blob/r3-v5-20261126/benches/llamaxwell-35/r3-v5/README.md)

### Historical R3 performance and quality (Nov 25)

The original R3 release reported the following figures on the Quadro M6000 24 GB. These historical workloads and quality evaluations use their original artifact and profile settings. [Historical R3 source and receipts](https://github.com/average-user-887/llamaxwell-35/tree/receipts/r3-20261125)

| Profile | 2K Warm (`fast2k`) | 80K Warm (`warm80k`) | 80K Unscripted (`ordinary80`) | 16K Prefill (`ub=1024`) | IFEval (541) Strict Prompt | BFCL (160) Multi-Turn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mtp` (original R3 MTP1, `ctx-checkpoints 8`) | 120.08 tok/s | 104.71 tok/s | 96.82 tok/s | 474.53 tok/s | 79.67% (431/541) | 66/160 (ckpt2) / 69/160 (ckpt8) |
| `serial` (`--spec-type none`) | 87.94 tok/s | 80.88 tok/s | 80.43 tok/s | 488.40 tok/s | 81.52% (441/541) | 71/160 (44.38%) |
| `mtp-q8c` (`GGML_CUDA_OCCAMY_GDN_T2_Q8C=1`) | 121.32 tok/s | 108.79 tok/s | 98.59 tok/s | - | 80.96% (438/541) | partial (thermal stop) |

The original R3 two-slot test at `-ub 2048` passed up to `-c 155648` on 24 GB VRAM, with 24,415 MiB peak usage. At `-c 147456` it used 24,207 MiB. At `-c 157696` it ran out of memory. Use `-ub 1024` for `2 x 84224`.

</details>

This is an experimental, community-maintained fork, not an official NVIDIA or Qwen release. Model weights are not included.
