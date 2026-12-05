#!/usr/bin/env bash
# Health check + one short and one longer generation against a running llama-server; prints tok/s.
# Usage: scripts/qwen4/smoke.sh [base_url]    (default http://127.0.0.1:8080)
# Env: N_PREDICT (64), LONG_FILE (any text file, ~9500 chars are used as a longer prompt; optional)
set -euo pipefail
URL=${1:-http://127.0.0.1:8080}
curl -fsS -m 10 "$URL/health" | grep -q '"ok"' || { echo "FAIL: /health not ok"; exit 1; }
echo "health ok"
req() {  # $1 = prompt text
  python3 -I -c 'import json,sys;print(json.dumps({"prompt":sys.argv[1],"n_predict":int(sys.argv[2]),"temperature":0,"cache_prompt":False}))' "$1" "${N_PREDICT:-64}" \
  | curl -fsS -m 600 "$URL/completion" -H 'Content-Type: application/json' -d @- \
  | python3 -I -c '
import json,sys
r=json.load(sys.stdin); t=r.get("timings",{})
print("pp %d tok %.1f t/s | tg %d tok %.2f t/s" % (t.get("prompt_n",0),t.get("prompt_per_second",0),t.get("predicted_n",0),t.get("predicted_per_second",0)))
print("text:", repr(r.get("content","")[:300]))
sys.exit(0 if r.get("content","").strip() else 2)'
}
echo "== short"
req $'<|im_start|>user\nExplain in three sentences why the sky is blue.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
if [ -n "${LONG_FILE:-}" ]; then
  echo "== longer prompt"
  req "<|im_start|>user
Here is a file:

$(head -c 9500 "$LONG_FILE")

In two sentences, what is it?<|im_end|>
<|im_start|>assistant
<think>

</think>

"
fi
echo "smoke ok"
