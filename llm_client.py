"""Reliable chat client. Offline mock by default; real endpoint with LLM_MODE=live."""
import os, sys, time
import mock_llm

MODEL = "openai/gpt-4o-mini"
BASE_DELAY = 0.05
MAX_RETRIES = 3
LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"
stats = {"rate_limited": 0, "length": 0}
ROLE = {"system": "system", "human": "user", "ai": "assistant"}


class LLMError(Exception):
    """Raised for non-retryable HTTP errors (400, 401, 404) or when retries are exhausted."""


def reset_stats():
    """Zero the counters of recovered rate limits and truncated replies."""
    stats["rate_limited"] = 0
    stats["length"] = 0


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Send messages to the chat API and return the reply text.
    Retries only on 429 (up to 3 times, waiting BASE_DELAY * 2**n before retry n); raises LLMError on 400/401/404."""
    if os.environ.get("LLM_MODE", "").lower() == "live":
        import requests
        key = os.environ["LLM_API_KEY"]                      # never hard-code a key
        url, poster = os.environ.get("LLM_URL", LIVE_URL), requests.post
        model = os.environ.get("LLM_MODEL", MODEL)
    else:
        key, url, poster, model = "mock-key", mock_llm.URL, mock_llm.post, MODEL
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    payload = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    for n in range(MAX_RETRIES + 1):
        resp = poster(url, headers=headers, json=payload, timeout=30)
        if resp.status_code == 200:
            choice = resp.json()["choices"][0]
            if choice.get("finish_reason") == "length":
                stats["length"] += 1
                print("[llm_client] finish_reason=length: reply was truncated", file=sys.stderr)
            return choice["message"]["content"]
        if resp.status_code == 429:
            if n < MAX_RETRIES:
                stats["rate_limited"] += 1
                time.sleep(BASE_DELAY * 2 ** n)
                continue
            raise LLMError("rate limited: retries exhausted")
        if resp.status_code in (400, 401, 404):
            raise LLMError(f"HTTP {resp.status_code}: {resp.text}")
        raise LLMError(f"unexpected HTTP {resp.status_code}: {resp.text}")
    raise LLMError("unreachable")


def to_messages(prompt_value):
    """Convert a LangChain prompt value into the dict messages the API expects."""
    return [{"role": ROLE[m.type], "content": m.content} for m in prompt_value.to_messages()]


def llm_from_prompt(prompt_value, max_tokens=300):
    """Plain function used inside `prompt | llm_from_prompt | parser` chains."""
    return call_llm(to_messages(prompt_value), max_tokens=max_tokens)