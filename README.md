# llamaxwell-35

Audit repo for the **Occamy 35B MoE** (`qwen36-35b-moe`) llama.cpp build on the Quadro M6000 (sm_52). Private; for independent verification only. Models and weights are not included.

Start with [`audit/PROVENANCE.md`](audit/PROVENANCE.md). The upstream base is `ggml-org/llama.cpp` tag **b11552** (commit `23b0202a189c44a54625aadcb37a946dd1d6278d`); every local change is a separate commit on top, so `git log -p` is the full diff.

## Qwen4-35B-A3B support (Maxwell sm_52)

Qwen4-35B-A3B runs on this fork with sm_52 kernels (GDN Q4 fused window, optional MTP and top-k mask). Docs, measured speeds, build/requant/run scripts: [`docs/qwen4/`](docs/qwen4/README.md) and `scripts/qwen4/`. Weights are not included.
