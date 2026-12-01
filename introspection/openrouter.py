"""Minimal OpenRouter chat client used by all API-side scripts (judges, hosted-model generations).

Set OPENROUTER_API_KEY. Retries with exponential backoff; returns (text, cost_usd) or raises after the last attempt.
"""
import os
import time

import requests

URL = "https://openrouter.ai/api/v1/chat/completions"


def api_key() -> str:
    k = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENROUTER_KEY")
    if not k:
        raise RuntimeError("Set OPENROUTER_API_KEY")
    return k


def chat(model: str, messages: list[dict], *, temperature: float = 0.0, max_tokens: int = 1500, attempts: int = 6,
         timeout: int = 300, **extra) -> tuple[str, float]:
    """One chat completion. `extra` is merged into the request body (e.g. reasoning={"enabled": False})."""
    body = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens,
            "usage": {"include": True}, **extra}
    err = None
    for i in range(attempts):
        if i:
            time.sleep(min(2 ** i, 60))
        try:
            j = requests.post(URL, json=body, timeout=timeout, headers={"Authorization": f"Bearer {api_key()}"}).json()
            if "choices" in j:
                return j["choices"][0]["message"].get("content") or "", (j.get("usage") or {}).get("cost") or 0.0
            err = str(j)[:300]
        except Exception as e:  # noqa: BLE001 - network errors are retried
            err = repr(e)
    raise RuntimeError(f"OpenRouter call failed after {attempts} attempts: {err}")
