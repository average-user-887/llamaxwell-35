# C5 decode evidence

Maxwell Quadro M6000, same build `ce3f4d9`. Mean tok/s across two 64-token runs per arm. Dispatch counters reached 8,192 in each enabled fast path.

| Input | Unfused | Original FP32 v3 | Q8_1-compatible v3 | Q8 vs unfused |
|---|---:|---:|---:|---:|
| 23 tokens | 38.41 | 43.23 | 42.91 | +11.74% |
| 2,938 tokens | 37.49 | 42.09 | 41.51 | +10.72% |

- Original FP32 run found same-input layer-35 max absolute error first in routed gate/up (0.0670 / 0.0680) and shared gate/up (0.0814 / 0.0805). The eight selected IDs agreed. Router logits and weights differed by at most 9.54e-7 and 5.96e-8, respectively.
- Q8_1 scale, activation rounding and sum correction reduced the reproduced layer-35 routed-down error from 0.7072 to 1.55e-6 and final output max error from 0.09309 to 1.79e-7. The trace matched the uninstrumented kernel bitwise in six checked events per mode.
- Across 256 paired FFN windows from layers 1–39, median and worst max element error normalized by maximum reference magnitude fell from 2.3565% and 9.444% to 0.000023215% and 0.07449%. A separate 256-window normal-dispatch reference replay measured 0.00002369% median and 0.1436% worst. No non-finite elements observed.
- Each arm reproduced its own token IDs. Against normal unfused decoding the Q8 arm first differed at generated token 16 (777 → 2218) and 56 (30152 → 6343). Pre-sampling probability drift was visible at token 2. The original FP32 path diverged at positions 16 and 56 as well.
- Preserving normal-dispatch outputs under shadow checks reproduced the unfused 17-token short prefix and top-10 logprobs exactly. Keeping Q8 outputs and using a temporary output buffer reproduced the Q8 result. Disabling Q8 reuse, norm-Q8 and HOSTGAP together preserved the mismatch.
- On the first decode graph (generated position 2), layer-1 FFN inputs matched, layer-2 input first differed by 1.19e-7, and layer-4 input differed by 2.38e-7 with retained output differing by 4.64e-4. FFN input divergence reached 1.248% at layer 5 and 17.45% at layer 34. These are trajectory comparisons.
- With HC off, Qwen3.6 on `498585b` and `a9b021c` matched all 128 generated IDs and both full outputs for two greedy completions. CUDA vs CPU backend-op checks on `a9b021c` passed 1,997 supported cases across 13 ops, with 38 skips.

Measured CUDA module SHA-256 `a0beff15009236aa8e641b1fb43fd90575fd187f966fc0cf66d8ca6df485e57a` (`ce3f4d9`) and `4d9aaa84ad7e88c6ce58d17f1a3ebd3de13fcf8f9024cfc0ace9dc28c56a204e` (`a9b021c`).

## Layer-4 error amplification

A staged CUDA replay compared the first-decode layer-4 FFN using the same per-node reference math on the inputs from the two trajectories. The maximum difference between the FP32 inputs was 2.38e-7. The input Q8_1 scales and all 2,048 int8 codes agreed. One FP16 original-input sum changed in block 42 (zero-based), from 1.7919921875 to 1.791015625. Router top-nine expert IDs agreed, with a rank-8/9 logit margin around 0.015513.

| Stage | Cross-trajectory difference |
|---|---|
| Routed gate / up | 3.18e-4 / 2.30e-4 max absolute |
| Requantized SwiGLU | 31 routed and 4 shared int8 code changes |
| Routed / shared down | 1.177e-3 / 3.604e-3 max absolute |
| Retained per-node FFN result | Fused-trajectory input minus stock input was −4.63583e-4 at index 1157, the largest difference |

[Stage metrics](layer4-evidence.json) list the measured maxima. The change enters the Q4_0 dot product through the input-sum correction `-8 * d4[42] * delta_sum`, where `d4[42]` is the row's weight-block scale. An independent CPU reconstruction using the fixture's exact weights and that single-sum correction produced −4.64018e-4 at index 1157 and a worst elementwise reconstruction error of 1.27e-6 against the observed GPU delta. This explains the measured layer-4 amplification on this input pair. The source of the earlier trajectory difference remains open.

The [layer-4 diagnostic overlay](layer4-diagnostic.patch) applies after the cumulative source patch. Its CUDA module SHA-256 was `2fddf5c8dd107839f55574c5dbce10cd2c1330b9a3021b1cad33abb9551c9332`. Patch SHA-256 is `9fc66f928579f09b9cd720e87bae0ba20101912b0fc024176e4b12e2741823af`. Use both HC switches at 1, set `GGML_CUDA_OCCAMY_CHECK=80`, `GGML_CUDA_OCCAMY_HC_CHECK_DISPATCH=1` and `GGML_CUDA_OCCAMY_HC_CROSS_SNAPSHOT=44`, and generate two tokens for the short fixture. Set `GGML_CUDA_OCCAMY_HC_CHECK_KEEP_FUSED=1` in the fused trajectory only, and leave the variable unset in the stock trajectory. The overlay executes per-node CUDA for the layer-4 reference and dumps intermediate activations for local comparison. Keep these experimental runs separate from timed runs.

Using captured Q8 bytes and the down-projection weights, a separate CPU decomposition reconstructed the GPU difference across the output with 2.65e-8 maximum residual. At index 1157, the code, scale, sum and routing contributions were −4.711270e-4, +2.034555e-5, −1.280641e-5 and −5.435774e-9, respectively.

## Final-layer-only parity experiment

The independent [router-filter patch](final-layer-experiment.patch) applies after the cumulative source patch. With the two HC switches at 1, set `GGML_CUDA_OCCAMY_MOE_HC_ONLY_ROUTER=ffn_moe_logits-39` to fuse the final routed FFN only. Patch SHA-256 is `f6c79716c5dcb06c5c8accc9af45110aa7e22b4f3e4a75f25707ea61deb76247`.

Tested source `5ad473354a6f46834a213532ef65cabb1b783145` is based on `ce3f4d9`. The tested CUDA module SHA-256 was `02e99fbf2c7702e186811d0bde285377b7ce35d1214923bfc05e2dfa14338260`.

Both candidate runs matched all 64 generated token IDs and the full response text from their respective unfused controls. The HC_Q8 launch counter reached 128. Full HC fusion diverged at positions 16 and 56 on the same fixtures.

| Input | Unfused tok/s | Full HC Q8 tok/s | Final-layer-only tok/s |
|---|---:|---:|---:|
| 23 tokens | 38.17 | 42.09 | 38.37 |
| 2,938 tokens | 37.01 | 40.55 | 37.67 |

Each entry is one observation. The final-layer-only candidate passed these two greedy parity checks. Its speed benefit and broader parity remain unestablished.
