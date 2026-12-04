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

## Layer-4 follow-up in progress

A CPU replay of the archived layer-4 input pair found identical activation scales in all 64 Q8 blocks and identical int8 codes. The FP16 original-input sum in zero-based block 42 changed from 1.7919921875 to 1.791015625. Across those inputs, the same FFN implementation showed 4.64e-4 max absolute output difference. This localizes a candidate amplification mechanism for intervention.
