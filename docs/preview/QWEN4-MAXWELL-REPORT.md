# Maxwell Qwen4 test report

Title: `[Qwen4 preview] GPU model / VRAM — detected, loaded, generated, or failed at <stage>`

- GPU(s), compute capability, dedicated VRAM **per device**, and driver:
- OS, CPU, RAM, toolkit/container tag, and build result:
- Public source SHA and SHA-256 of server and CUDA backend:
- Exact model family/quant, source revision if known, SHA-256 for each GGUF shard:
- Reported GPU decoder layers vs total, MoE-expert placement, output head if verified, CPU/GPU model buffers, Engram storage/lookup backend, context **total** and slots, batch/ubatch, KV types:
- GDN / MTP / sparse FA / top-k flags and actual dispatch if known:
- First error or status: build / devices / model load / prefill / generation:
- Peak dedicated VRAM per card and host RAM separately, with measurement method and units:
- Per run: prompt tokens + prefill tok/s; emitted tokens + decode tok/s; elapsed wall time:
- Repeated greedy token hashes and whether output differed across runs. If sharing a comparison, identify the **only** changed variable:
- Optional: measured power/temperature and any throttling:
- Attach redacted smoke JSON or a short excerpt. Do not include private prompts, credentials, personal paths, full environment dumps or weights.

Treat an unverified flag as a setting, not proof that its kernel ran. Don't mix cold and cached requests or compare different quants as an A/B. A smaller-card OOM or device-only report is valuable.
