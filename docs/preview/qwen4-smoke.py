#!/usr/bin/env python3
"""Three fixed, uncached requests against a local llama-server; no GPU required to parse."""
import hashlib
import json
import math
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

PROMPT = "Write a numbered checklist for diagnosing why a small home server boots but has no network connection. Explain each step in one sentence."
URL = "http://127.0.0.1:8080/completion"
SETTINGS = dict(prompt=PROMPT, n_predict=64, temperature=0, seed=7,
                cache_prompt=False, return_tokens=True, stream=False)
KEYS = ("prompt_n", "prompt_per_second", "predicted_n", "predicted_per_second")


def report(response, elapsed):
    tokens = response.get("tokens")
    timings = response.get("timings")
    if (not isinstance(tokens, list) or not tokens
            or any(type(t) is not int or t < 0 for t in tokens)):
        raise ValueError("server did not return valid generated token IDs")
    if not isinstance(timings, dict):
        raise ValueError("server did not return timings")
    selected = {k: timings[k] for k in KEYS}
    if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0
           for x in selected.values()):
        raise ValueError("server returned invalid timings")
    result = dict(selected)
    result["elapsed_seconds"] = round(elapsed, 6)
    result["returned_tokens"] = len(tokens)
    result["token_list_sha256"] = hashlib.sha256(
        json.dumps(tokens, separators=(",", ":")).encode("ascii")
    ).hexdigest()
    result["stop_type"] = response.get("stop_type")
    return result


def main():
    opener = build_opener(ProxyHandler({}))
    body = json.dumps(SETTINGS).encode("utf-8")
    runs = []
    for _ in range(3):
        start = time.monotonic()
        request = Request(URL, data=body, headers={"Content-Type": "application/json"})
        with opener.open(request, timeout=180) as result:
            response = json.load(result)
        runs.append(report(response, time.monotonic() - start))
    print(json.dumps({"schema": 1, "settings": SETTINGS, "runs": runs}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (HTTPError, URLError, TimeoutError, ValueError, KeyError) as exc:
        sys.exit(f"Smoke failed: {exc}")
