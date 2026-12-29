"""Minimal OpenAI-compatible chat client (works with most hosted APIs,
vLLM, Ollama and LM Studio). No extra packages needed.

Set per model in configs/models.json: base_url, model, and the name of the
environment variable that holds the key. Keys never go in files.
"""
import json
import os
import urllib.request


def chat(base_url, model, messages, api_key_env=None, max_tokens=300, temperature=0.0, timeout=120):
    headers = {"Content-Type": "application/json"}
    if api_key_env and os.environ.get(api_key_env):
        headers["Authorization"] = "Bearer " + os.environ[api_key_env]
    body = json.dumps({"model": model, "messages": messages,
                       "max_tokens": max_tokens, "temperature": temperature}).encode()
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=body, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read())
    text = out["choices"][0]["message"]["content"]
    usage = out.get("usage", {})
    return text, usage.get("prompt_tokens", len(json.dumps(messages)) // 4), \
        usage.get("completion_tokens", len(text) // 4)
