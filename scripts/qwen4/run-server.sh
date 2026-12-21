#!/usr/bin/env bash
# Start llama-server with the recommended Qwen4-35B-A3B flags on a Maxwell sm_52 24 GB GPU.
# Usage: scripts/qwen4/run-server.sh /path/to/Qwen4-35B-A3B-...-00001-of-00002.gguf [extra llama-server args]
# Defaults are the certified config (docs/qwen4/README.md): 2 slots, 96k per slot, K cache q8_0, GDN Q4 on.
# Env: BIN (dir with llama-server + libs, default ./out-qwen4)  PORT (8080)  NP (2)  CTX (196608 total, = 96k per slot at NP=2)
#      KV_K (q8_0) / KV_V (f16) cache types; f16 K at 96k per slot and q8_0 K at 128k per slot do not fit in 24 GB
#      MTP=1 enables the built-in MTP draft head (--spec-draft-n-max ${MTP_N_MAX:-1}; single-request use only)
#      MTP_DRAFT=/path/to/mtp.gguf enables an external MTP sidecar (default --spec-draft-n-max ${MTP_N_MAX:-2}; Q8_0 k=2 best balanced, Q4_0 k=3 peak code)
#      DFLASH_DRAFT=/path/to/dflash.gguf enables DFlash2 draft decoding (default --spec-draft-n-max ${DFLASH_N_MAX:-3})
#      FA_SPARSE=1 sets GGML_CUDA_FA_MAXWELL_GEMM_SPARSE=1 (optional prefill speed-up, +15% at 32k; default off)
#      HC_UP_FUSE=1 sets GGML_CUDA_OCCAMY_HC_UP_FUSE=1 (hybrid Q8_0 hc_*_up fusion, +3.4% decode & 18% lower KLD vs CPU-ref)
#      ENGRAM_HOST_GATHER=1 sets LLAMA_ENGRAM_HOST_GATHER=1 (host dequant of PLE rows, removes CPU split sync)
#      TOP_K_MASK=1 sets LLAMA_QSA_TOP_K_MASK=1 (fused QSA top-k mask)
#      MAXWELL_GRAPHS=1 sets GGML_CUDA_MAXWELL_GRAPHS=1 (single-slot NP=1 only; skipped with warning if NP>1)
#      GDN Q4 is on by default in this build; export GGML_CUDA_OCCAMY_GDN_Q4=0 to opt out
#      ENGRAM_CPU=1 (default) keeps per_layer_token_embd on the CPU (mmap)  CUDA_VISIBLE_DEVICES as usual
#      HOST_ADDR (localhost) listen address
# Long-context use reaches 80 C on this card; the certification ran with a 225 W power limit (set it outside this script).
set -euo pipefail
MODEL=${1:?model path (first shard)}; shift || true
BIN=${BIN:-./out-qwen4}; PORT=${PORT:-8080}; NP=${NP:-2}; CTX=${CTX:-196608}
HOST_ADDR=${HOST_ADDR:-localhost}; KV_K=${KV_K:-q8_0}; KV_V=${KV_V:-f16}
export LD_LIBRARY_PATH="$BIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# Fused-kernel env set used for the measurements in docs/qwen4/RESULTS.md (Maxwell sm_52 paths).
for kv in GGML_CUDA_MOE_DOWNX=1 GGML_CUDA_MOE_DOWNH=2 GGML_CUDA_OCCAMY_GDN_QKREUSE=1 GGML_CUDA_OCCAMY_GDN_PCSHARE=1 \
  GGML_CUDA_MMVQ_SM52=1 GGML_CUDA_RMS_WARP=0 GGML_CUDA_HEAD_ROWPACK_SM52=1 GGML_CUDA_MMQ_COMPACT_SM52=1 \
  GGML_CUDA_Q8_REUSE=1 GGML_CUDA_NORM_Q8=1 GGML_CUDA_CONCAT_T=1 GGML_CUDA_OCCAMY_GDN_STATE_DIRECT=1 \
  GGML_CUDA_GATE_COPY=1 GGML_CUDA_OCCAMY_GDN=1 GGML_CUDA_MMQ_XMAD_SM52=1 GGML_CUDA_GDN_COLS=2,4 \
  GGML_CUDA_OCCAMY_FA=1 GGML_CUDA_OCCAMY_FUSED=1 GGML_CUDA_OCCAMY_FA_PIPE=3 GGML_CUDA_MOE_LOP3=1 \
  GGML_CUDA_MOE_TAILBAL=1 GGML_CUDA_OCCAMY_GDN_PREF=1 GGML_CUDA_OCCAMY_HOSTGAP=1 GGML_CUDA_OCCAMY_SMALLFUSE=2 \
  GGML_CUDA_MMQ_TAIL_SM52=1 GGML_CUDA_OCCAMY_GDN_REPACK=1 GGML_CUDA_OCCAMY_N2SPLIT=1 GGML_CUDA_OCCAMY_FA_ADDR=1 \
  GGML_CUDA_OCCAMY_N2GDN=1 GGML_CUDA_FA_MAXWELL_GEMM=1 GGML_CUDA_FA_MAXWELL_GEMM_FUSED=1 GGML_CUDA_MOE_V3=1 \
  GGML_CUDA_MOE_KQ_BLAS_SM52=64 GGML_CUDA_GETROWS_SMALL=1; do
  k=${kv%%=*}; [ -n "${!k+x}" ] || export "${kv?}"   # caller overrides win
done
ARGS=(-m "$MODEL" -ngl 999 -np "$NP" -c "$CTX" -b 2048 -ub 2048 --mixed-batch-size 1024 --prefill-single-stream
      -fa on -ctk "$KV_K" -ctv "$KV_V" --host "$HOST_ADDR" --port "$PORT" --jinja --metrics)
[ "${ENGRAM_CPU:-1}" = 1 ] && ARGS+=(-ot per_layer_token_embd=CPU)
[ "${FA_SPARSE:-0}" = 1 ] && export GGML_CUDA_FA_MAXWELL_GEMM_SPARSE=1
[ "${HC_UP_FUSE:-0}" = 1 ] && export GGML_CUDA_OCCAMY_HC_UP_FUSE=1
[ "${ENGRAM_HOST_GATHER:-0}" = 1 ] && export LLAMA_ENGRAM_HOST_GATHER=1
[ "${TOP_K_MASK:-0}" = 1 ] && export LLAMA_QSA_TOP_K_MASK=1
[ "${MTP_SHARE_TARGET_HEAD:-0}" = 1 ] && export LLAMA_MTP_SHARE_TARGET_HEAD=1
if [ "${MAXWELL_GRAPHS:-0}" = 1 ]; then
  if [ "$NP" -le 1 ]; then
    export GGML_CUDA_MAXWELL_GRAPHS=1
  else
    echo "warn: MAXWELL_GRAPHS=1 is single-slot (NP=1) only; skipping for NP=$NP" >&2
  fi
fi
if [ -n "${DFLASH_DRAFT:-}" ]; then
  ARGS+=(-md "$DFLASH_DRAFT" -ngld 999 -ctkd "$KV_K" -ctvd "$KV_V" --spec-type draft-dflash --spec-draft-p-min 0 --spec-draft-n-max "${DFLASH_N_MAX:-3}")
elif [ -n "${MTP_DRAFT:-}" ]; then
  ARGS+=(-md "$MTP_DRAFT" -ngld 999 -ctkd "$KV_K" -ctvd "$KV_V" --spec-type draft-mtp --spec-draft-n-max "${MTP_N_MAX:-2}")
elif [ "${MTP:-0}" = 1 ]; then
  ARGS+=(--spec-type draft-mtp --spec-draft-n-max "${MTP_N_MAX:-1}")
fi
exec "$BIN/llama-server" "${ARGS[@]}" "$@"
