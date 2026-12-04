# Occamy 35B R3 warm-context review bundle

Archived Opt-in SM52 CUDA overlays for the Quadro M6000, tested with the original R3 Q8C host and an Occamy 35B-A3B Q4_0-headq40b MTP GGUF. This prerelease includes the two measured CUDA libraries byte for byte, their retained source slices and deltas, and sanitized benchmark receipts. The original host package and a matching compatible GGUF are external inputs.

| Native warm replay | Archived control | Archived candidate |
| --- | --- | --- |
| 54,614 positions, shipped R3 to 4015 build | 254.115 prefill tok/s, 20.194 s wall | 267.193 prefill tok/s, 19.224 s wall |
| 54,614 positions, f841 vector OFF to ON | 265.844 prefill tok/s, 19.317398 s wall | 268.195 prefill tok/s, 19.152709 s wall |
| 52,715 positions, shipped R3 to 4015 build | 246.317 prefill and 100.062 generation tok/s, 13.884 s wall | 260.495 prefill and 104.071 generation tok/s, 13.082 s wall |

The 54K replays reused 49,581 positions, evaluated 5,033 fresh positions, and matched 166 visible bytes, 32 completion tokens, 16 of 16 MTP drafts, and normal stop. The 52K replays reused the same size prefix, evaluated 3,134 fresh positions, and matched 518 visible bytes, 102 completions, 51 of 51 MTP drafts, and normal stop. The SSE transport did not expose ordered generated token IDs. The 4015 comparisons describe whole-build observations from separate leases. The f841 pair held its CUDA library fixed and ran ON before OFF. It raised prefill throughput while generation changed from 99.503 to 99.136 tok/s.

## Verify and inspect

Extract the archive into a fresh directory, then run:

    sha256sum --strict -c SHA256SUMS

Use the [original R3 host package](https://github.com/average-user-887/llamaxwell-35/releases/tag/prod-r3-20261125). profiles.json pins the original host library hashes, model identity, recorded CUDA controls and argv template. Bind the selected bin/ profile library over libggml-cuda.so in an isolated copy of the matching host package, and use the original Q8C launcher environment with the profile controls. The record uses one 84,224-position slot, batch 2,048, ubatch 1,024 and a one-token MTP draft. The profile argv templates use local model and checkpoint directory placeholders. The benchmark payloads and private caches stay private.

The f841 vector uses GGML_CUDA_R3_DENSE_Q4_F32_VECTOR_SM52=1. The archived control set it to 0. Four N1024 sites took the vector path and the N891 tail kept stock behavior. The separately tested R54,784 fixed-stride attention variant reduced native generation to 97.217 tok/s from 99.312 tok/s and stayed held. These runs qualify the named fixtures only. The archive uses existing test records and static integrity and privacy checks.

## Review artifacts

[Download the review archive and outer checksum](https://github.com/average-user-887/llamaxwell-35/releases/tag/warm-replay-review-20261204).
The source of the review branch is `14040bb400239647bbeff2531298d519e7119de6`. The [sanitized receipts](receipts.json) and [per-profile manifest](profiles.json) index the archived measured binary identities. Additional archived source slices are in the release archive.

2026-12-04 · Experimental review prerelease · Archived warm-context measurements, sanitized source deltas and binary overlays. Independent review pending.
