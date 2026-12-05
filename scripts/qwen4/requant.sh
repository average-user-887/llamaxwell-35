#!/usr/bin/env bash
# Produce the "Q4_0 head-q40" requant of Qwen4-35B-A3B from an UD-Q4_K_M GGUF. Weights are not shipped.
# NOTE: this requantizes an already quantized model (double quantization). Use it as a speed fixture;
# for quality work requant from BF16/Q8_0 instead (set SRC_FILE to that file).
# Usage: scripts/qwen4/requant.sh [--dry-run]
# Env (required): SRC_FILE  first shard of the source GGUF (e.g. .../Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf)
#                 DST_FILE  output first-shard path (a -00001-of-0000N suffix is added by --keep-split)
# Env (optional): QUANTIZE  path to llama-quantize (default: ./out-qwen4/llama-quantize), THREADS (default 6)
# After quantizing, copy/hardlink the unchanged engram shard (per_layer_token_embd, IQ4_NL) next to the output.
set -euo pipefail
: "${SRC_FILE:?set SRC_FILE}" "${DST_FILE:?set DST_FILE}"
QUANTIZE=${QUANTIZE:-./out-qwen4/llama-quantize}
THREADS=${THREADS:-6}
mkdir -p "$(dirname "$DST_FILE")"
# Tensor map: everything Q4_0 (--pure) except:
#   per_layer_token_embd IQ4_NL, indexer q/k proj BF16, ple_key/value BF16, ple_conv1d F16,
#   blk.40 (MTP/nextn layer) Q5_K, hc_* and output_hc_* Q8_0. output.weight and token_embd Q4_0.
"$QUANTIZE" "$@" --allow-requantize --pure --keep-split \
  --output-tensor-type q4_0 --token-embedding-type q4_0 \
  --tensor-type per_layer_token_embd=iq4_nl \
  --tensor-type 'indexer\.[kq]_proj=bf16' --tensor-type 'ple_(key|value)=bf16' \
  --tensor-type ple_conv1d=f16 --tensor-type 'blk\.40\.=q5_k' \
  --tensor-type 'hc_(attn|ffn)_(up|down_inject)=q8_0' --tensor-type 'output_hc_(up|down)=q8_0' \
  "$SRC_FILE" "$DST_FILE" Q4_0 "$THREADS"
