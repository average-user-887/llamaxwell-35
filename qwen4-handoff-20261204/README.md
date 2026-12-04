# Qwen4-35B-A3B Maxwell port and C5 handoff

The cumulative [source patch](qwen4-port.patch) applies to `d4c13eb607188e09d2dc4feba9202ec7b7c31db8`, the head of the public branch [night14-stack-moe3](https://github.com/average-user-887/llamaxwell-35/tree/night14-stack-moe3) at capture. It includes the Qwen4 model-side backport from [llama.cpp PR 33626](https://github.com/ggml-org/llama.cpp/pull/33626) at `74e7f44`, HC_PRE shape checks, prefill experiments, the HC decode matcher, and the Q8_1-compatible expert projection. The handoff branch holds this package on main. Apply the patch to the pinned source base in a separate worktree.

```bash
git fetch origin refs/heads/night14-stack-moe3
git worktree add --detach ../qwen4-source d4c13eb607188e09d2dc4feba9202ec7b7c31db8
git -C ../qwen4-source apply --index "$(pwd)/qwen4-handoff-20261204/qwen4-port.patch"
git -C ../qwen4-source write-tree
```

From the handoff checkout root, those commands should print tree `c0c582c8db8a3119b798b9b45395b057de4f38b7`. An independent index replay matched that tree byte-for-byte to tested source `ce3f4d9c5160dfcf5e682200e36a35c3049616a3`. Patch SHA-256 is `0cb87e9b1b221a4007178e33a4de864d44622a71dacf0c72bb0768e7641b367e`.

## Build and matched runs

The reference build used CUDA 12.8.1 on Ubuntu 24.04 with GCC 14. From the patched checkout:

```bash
CC=gcc-14 CXX=g++-14 CUDAHOSTCXX=g++-14 cmake -S . -B build \
  -DGGML_NATIVE=OFF -DGGML_CUDA=ON -DGGML_BACKEND_DL=ON \
  -DGGML_CPU_ALL_VARIANTS=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_USE_PREBUILT_UI=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=52-real \
  -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j6 --target llama-server test-backend-ops ggml-cuda
```

Use a compatible local GGUF. The measured fixture was Q4_0-headq40 requantized from a UD-Q4_K_M release, with its original secondary engram shard mapped to CPU. It is a double-quantized speed and debugging fixture. Exact replay requires the original fixture and token inputs, which are external to this package. The measurements provide neither original-weights quality coverage nor broad model equivalence.

The C5 comparisons used one slot, context 4096, batch and ubatch 2048, flash attention, all GPU layers, `-ot per_layer_token_embd=CPU`, temperature 0, seed 1234 and 64 generated tokens. `GGML_CUDA_OCCAMY_FUSED=1` and `GGML_CUDA_MOE_V3=1` were common to all arms. Vary `GGML_CUDA_OCCAMY_MOE_HC` and `GGML_CUDA_OCCAMY_MOE_HC_Q8` as 0/0 (unfused), 1/0 (original FP32), 1/1 (Q8_1-compatible). Keep CHECK and op profiling off for timings.

## Claude continuation

Read [C5 evidence](c5-evidence.md), including the layer-4 amplification result, diagnostic overlay and final-layer-only parity experiment. Keep HC fusion opt-in while parity is open. Start at the first decode graph (generated position 2), where layer-1 FFN inputs agree and layer-2 inputs first differ. Compare same-input layer-1 output, then the HC_POST, residual and intervening path into layer 2 to find the earliest arithmetic divergence. Preserve normal dispatch and retained outputs while testing one intervention at a time. Use the layer-4 block-42 sum transition as a downstream diagnostic. If a candidate fix removes the first difference, check token-2 pre-sampling probabilities and repeat the two greedy completions. Preserve any remaining mismatch as open and keep the speed and correctness receipts scoped to their fixtures.

For the recorded timing configuration, source [c5-common.env](c5-common.env) with automatic export enabled and run the patched server. Set `HANDOFF_DIR` to this directory and `MODEL_GGUF` to the first shard of your fixture. The command below selects the Q8_1 arm.

```bash
set -a
. "$HANDOFF_DIR/c5-common.env"
set +a
unset GGML_CUDA_OCCAMY_CHECK GGML_CUDA_OP_PROF
GGML_CUDA_OCCAMY_MOE_HC=1 GGML_CUDA_OCCAMY_MOE_HC_Q8=1 \
LD_LIBRARY_PATH="$PWD/build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  build/bin/llama-server -m "$MODEL_GGUF" -ot per_layer_token_embd=CPU \
  -ngl 999 -np 1 -c 4096 -b 2048 -ub 2048 -fa on \
  --mixed-batch-size 1024 --prefill-single-stream --jinja --metrics -lv 4
```

Record timings after warmup and keep the model, prompt token IDs, decoding settings, caches and number of repeats matched across arms. The reference fixture's first-shard SHA-256 was `dd171437aa210d8caa587107634d2204b21713675d4d70af33061c7733147b18`.
