#!/usr/bin/env python3
"""Query the Gemma 4 model served by the remote vLLM instance."""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request


DEFAULT_BASE_URL = "http://10.10.30.151:18000/v1"
DEFAULT_MODEL = "google/gemma-4-E4B-it"


def request_json(url, method="GET", payload=None, api_key=None):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Cannot connect to {url}: {exc.reason}") from exc


def main():
    parser = argparse.ArgumentParser(description="Send a chat prompt to remote vLLM Gemma 4.")
    parser.add_argument(
        "prompt",
        nargs="?",
        default="당신은 네트워크 보안 전문가입니다. 한국어로 간단히 답하세요."
  "방화벽과 IDS의 차이는 무엇인가요?",
    )
    parser.add_argument("--base-url", default=os.getenv("VLLM_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--model", default=os.getenv("VLLM_MODEL", DEFAULT_MODEL))
    parser.add_argument("--api-key", default=os.getenv("VLLM_API_KEY"))
    parser.add_argument("--system", default="You are a helpful assistant. Reply in Korean.")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.2)
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    models = request_json(f"{base_url}/models", api_key=args.api_key)
    available_models = [model["id"] for model in models.get("data", [])]
    if args.model not in available_models:
        raise RuntimeError(
            f"Model {args.model!r} is not served. Available models: {available_models}"
        )

    payload = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": args.system},
            {"role": "user", "content": args.prompt},
        ],
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
    }
    result = request_json(
        f"{base_url}/chat/completions",
        method="POST",
        payload=payload,
        api_key=args.api_key,
    )
    print(result["choices"][0]["message"]["content"])


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
