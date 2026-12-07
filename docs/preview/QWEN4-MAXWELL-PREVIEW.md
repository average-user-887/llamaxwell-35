# Qwen4-35B-A3B on Maxwell: community test preview

**Experimental, source-only.** This is a separate Qwen4 test track, not a replacement for the [stable Occamy/Qwen3.6 release](https://github.com/average-user-887/llamaxwell-35/releases/tag/r3-v5-20261126). No weights, installer, or new prebuilt binary is included for Qwen4. The stable R3 package has an installer for Occamy/Qwen3.6; it is not the Qwen4 package.

We want independent load, memory, output and speed reports, especially from cards other than our Quadro M6000 24 GB. Negative results count. If a smaller card cannot load the model, a device-detection or load-limit report is useful; do not download 35B weights just to test device detection.

| Hardware | What we know |
| --- | --- |
| Quadro M6000 24 GB, Linux/CUDA 12.8 | Maintainer-reported runs and caveats in [pinned R1/R2/R8 results](https://github.com/average-user-887/llamaxwell-35/blob/3b88f68111a2723af781302c503c8775d89175c9/docs/qwen4/RESULTS.md). Independent reproduction pending. |
| M6000 12 GB, Maxwell Titan X, M5000/M40/M60, GTX 980 Ti/980/970 | Candidates for validation, not claims of support or all-GPU fit. Report actual VRAM per GPU; dual-GPU board memory is not one pool. |
| GTX 750 Ti and other sm_50 devices | Out of scope for this sm_52 source-build recipe. Confirm your card in [NVIDIA's legacy compute capability table](https://developer.nvidia.com/cuda/gpus/legacy). |

### What the published measurements do and don't say

**Placement on the tested 24 GB M6000:** the transformer blocks (including the MoE layers) run on CUDA. The launcher explicitly keeps the separate per-layer Engram embedding table host-mapped; its lookup runs on the CPU. Input-class tensors are placed on CPU by the pinned loader. This is **not** an all-tensors-in-VRAM or zero-CPU-offload claim. `-ngl 999` alone does not establish tensor placement. See the [launcher](https://github.com/average-user-887/llamaxwell-35/blob/3b88f68111a2723af781302c503c8775d89175c9/scripts/qwen4/run-server.sh#L29-L35), [loader](https://github.com/average-user-887/llamaxwell-35/blob/3b88f68111a2723af781302c503c8775d89175c9/src/llama-model.cpp#L1661-L1672), and the R1 graph receipt.

- The M6000 report shows roughly **32 generated tokens/s** on the **UD-Q4_K_M** artifact. The receipt reports about **22.1 GiB** loaded at 1 slot / 4k and **22.5 GiB** at 2 slots / 16k, excluding host memory. Its approximately **43 vs 38 generated tokens/s** short single-request GDN on/off comparison is from a **separate Q4_0 head-q40 double-quantized speed fixture**, not the UD weight or an IFEval/BFCL result.
- GDN fusion changes some greedy output. MTP depth 1 improved short decode in its own comparison but changed greedy tokens vs MTP off; at 32K with two concurrent requests it did not provide a throughput win in the reported baseline. Do not add the two speedups together.
- Long-prefill output has varied between identical greedy requests. Do not use the test preview as a production upgrade, quality-match claim, or VRAM guarantee. Report prefill and decode separately; matching emitted tokens isn't a quality benchmark.
- The checkout below is the public source/docs pin. Published benchmark notes also name local build IDs; this guide does not assert that a fresh build has the same binary hash.

### 1. Build or report device detection

Use Linux x86-64, a driver compatible with your Maxwell card and CUDA 12.8, Docker, Git, and Python 3 for the smoke script. The build helper uses the CUDA 12.8.1 Ubuntu 24.04 image and GCC 14. Prefer a compatible Ubuntu 24.04 host or userspace for the first reproduction; Docker building the binary does not supply the host's runtime dependencies. Review the source and build helper before running them. The Python smoke script below needs only the standard library. Work in a fresh checkout so build output cannot mix with another revision.

```bash
git clone https://github.com/average-user-887/llamaxwell-35.git
cd llamaxwell-35
git checkout --detach 3b88f68111a2723af781302c503c8775d89175c9
git rev-parse HEAD
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
bash scripts/qwen4/build.sh
LD_LIBRARY_PATH="$PWD/out-qwen4${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  ./out-qwen4/llama-server --list-devices
sha256sum out-qwen4/llama-server out-qwen4/libggml-cuda.so
LD_LIBRARY_PATH="$PWD/out-qwen4${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  ldd out-qwen4/llama-server out-qwen4/libggml-cuda.so
```

If detection fails, report the first relevant error and toolchain. Require a CUDA entry for the exact NVIDIA GPU you expect to test: exit code 0 alone is not proof. M6000 24 GB is the reference device, not a requirement for device detection. Confirm that there are no unresolved shared libraries. A successful device list confirms backend/device discovery only, not GGUF loading or kernel parity. If the binary reports a missing GLIBC, GLIBCXX, CUDA, or OpenSSL library, record that failure; do not use the stable Occamy binary as a substitute. Don't expose the server outside your own machine, alter GPU power limits, or make driver/firmware changes just for this test.

### 2. Short baseline, then change one switch

Bring a compatible Qwen4 GGUF split containing the Engram weights and every required shard; pass the first model shard to the launcher. For a repeatable public **candidate**, use [Unsloth UD-Q4_K_M at `9bf1758`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/9bf175881f7277a5721b020e78d42b0983b07cb1/UD-Q4_K_M) (both files, about 35.2 GB on disk). We cannot identify this revision as byte-identical to the maintainer's earlier speed run. Keep both shards together; **do not** pass an upstream-only `--ple` argument to this pinned launcher. If you have the Hugging Face CLI:

```bash
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --revision 9bf175881f7277a5721b020e78d42b0983b07cb1 \
  --include 'UD-Q4_K_M/*.gguf' --local-dir ./weights
sha256sum ./weights/UD-Q4_K_M/*.gguf
```

Record the exact quant, artifact revision and every shard hash. Start with one slot and a short context. The command keeps the launcher's shared Maxwell defaults and turns off the listed experimental toggles. The intended placement is GPU transformer blocks and host-mapped Engram. For lower-VRAM cards, device detection alone is enough; partial-offload runs should be reported separately.

```bash
MODEL=./weights/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
ENGRAM_CPU=1 NP=1 CTX=4096 HOST_ADDR=127.0.0.1 PORT=8080 MTP=0 FA_SPARSE=0 \
GGML_CUDA_FA_MAXWELL_GEMM_SPARSE=0 GGML_CUDA_OCCAMY_GDN_Q4=0 \
GGML_CUDA_OCCAMY_MOE_HC=0 GGML_CUDA_OCCAMY_MOE_HC_Q8=0 LLAMA_QSA_TOP_K_MASK=0 \
  bash scripts/qwen4/run-server.sh "$MODEL" --spec-type none
```

Check the local startup log for CUDA device/architecture, offloaded layers versus total layers, and CPU/GPU model buffers. Record the CPU Engram lookup separately from decoder and expert placement. Record peak device VRAM and host memory separately with units and measurement method. If transformer layers or experts fell back to the CPU, classify it as a different arm. Keep full logs local and share only sanitized excerpts.

From another terminal, download the checked smoke script at its exact public commit. It is not in the older source-build checkout.

```bash
curl --fail --show-error --silent --location \
  https://raw.githubusercontent.com/average-user-887/llamaxwell-35/0655a7db682973832130d7f305810dd4c0a5dc12/docs/preview/qwen4-smoke.py \
  --output qwen4-smoke.py
python3 qwen4-smoke.py > baseline.json
```

The script generates three uncached greedy responses on one fixed, public prompt. Compare the three output token hashes within each arm first. If you have the **Q4_0 speed fixture** and want the GDN comparison, restart with only `GGML_CUDA_OCCAMY_GDN_Q4=1` changed and save `gdn-on.json`. Report if the fused path actually dispatched; if you cannot verify dispatch, label it “flag on, dispatch unknown.” For MTP, use a separate arm, with GDN still off and the same model/slot/context; set `MTP=1` and remove the explicit `--spec-type none`. These comparisons measure a short smoke workload, not the longer prompts in the maintainer’s tables. If fewer than 64 tokens were emitted, report that rather than silently dropping the sample.

### 3. Compare two runs on the same card before comparing cards

For speed comparisons, change one flag at a time. Use the same binary, file hashes, context, slots, KV types, batch, prompt, and warm/cold state. Record at least three repeats and both prefill and decode. If greedy token hashes differ, report the change; the smoke does not establish quality equivalence. If a smaller card cannot keep the same model's decoder and experts on the GPU, it can still give a useful device/load report. A smaller full-fit model is a separate workload, never a Qwen4 35B speed datapoint.

### 4. Optional smaller-card smoke (not Qwen4)

If you want one common smaller workload after device discovery, the [Qwen3.5-4B Q4_K_M candidate](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/blob/9b57f22a6a894e8db976ae8cc55f794b3ad18b94/Qwen3.5-4B-Q4_K_M.gguf) is 2.74 GB on disk. This is a proposed test, not a released GTX 970 benchmark. Skip it if you're only reporting device discovery. Start with one visible card, the same source pin as above, and no experimental toggles. The sample below disables system auto-fitting: record an OOM if it occurs instead of silently shifting placement. Check the startup log anyway.

```bash
hf download unsloth/Qwen3.5-4B-GGUF Qwen3.5-4B-Q4_K_M.gguf \
  --revision 9b57f22a6a894e8db976ae8cc55f794b3ad18b94 --local-dir ./weights/4b
echo '00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4  ./weights/4b/Qwen3.5-4B-Q4_K_M.gguf' | sha256sum -c
LD_LIBRARY_PATH="$PWD/out-qwen4${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  ./out-qwen4/llama-server -m ./weights/4b/Qwen3.5-4B-Q4_K_M.gguf \
  -ngl 999 --fit off -np 1 -c 1024 -b 128 -ub 128 -fa on --spec-type none \
  --host 127.0.0.1 --port 8080
```

With only that server on port 8080, run the same loopback smoke script. This checks build/load/generation on a different architecture, not Qwen4 MoE or Qwen4 GDN speed. For cross-card comparisons, report the device, runtime revision, exact file, and actual placement; keep this workload separate from the 35B tests.

### 5. Report one machine per result

Open a [GitHub issue](https://github.com/average-user-887/llamaxwell-35/issues/new) using the [report checklist](QWEN4-MAXWELL-REPORT.md). If reporting an OOM, distinguish build, device detection, model load, prefill and generation. Include the first relevant error and GPU memory at that point. Post sanitized measurements or public-prompt JSON only; remove hostnames, file paths containing names, environment dumps, serial numbers, credentials and private prompts. Do not upload weights.

### Draft GitHub release notes

**Title:** Qwen4-35B-A3B on Maxwell sm_52 — community test preview

**Summary:** Source-build instructions, three-request loopback smoke test, and a reporting checklist for Maxwell hardware. The existing stable release is unchanged. Current performance is maintainer-reported for a 24 GB M6000; smaller cards and other environments are validation targets. No quality equivalence, all-tensor CUDA residency, or prebuilt Qwen4 artifact is claimed. If packaging binaries later, require a clean rebuild, exact source and dependency pins, executable/library SHA-256, and an independent GPU smoke receipt. Keep any future Qwen4 release marked pre-release until those checks pass. A GTX 970 load or speed test with a different model is not a Qwen4 35B fit, speed, or parity receipt.
