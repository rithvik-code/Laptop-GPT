"""Optional Groq provider -- the free plan serves large open models fast.

Groq's free tier (no card) lists ``openai/gpt-oss-120b`` and
``qwen/qwen3.8-27b`` with 200,000 tokens a day, which is far beyond the 0.8B
checkpoint running on this CPU. When a key is present the chat and research
agents ask gpt-oss-120b and the code agent asks qwen3.8-27b; when no key is set,
or Groq returns an error or a 429, ``gpt.cloud`` drops to the next provider and
finally to the local models in ``gpt.models``.

The key is read from ``GROQ_API_KEY`` in the environment or in ``.env``::

    GROQ_API_KEY=your-key-here

The endpoint is OpenAI-compatible and only stdlib HTTP is used, so this adds no
dependency. Model overrides: ``GROQ_MODEL`` and ``GROQ_CODE_MODEL``.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Iterator

from .envfile import setting

NAME = "groq"
VENDOR = "Groq"
BASE = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-120b"
DEFAULT_CODE_MODEL = "qwen/qwen3.8-27b"
KEY_NAMES = ("GROQ_API_KEY",)


def key() -> str | None:
    for name in KEY_NAMES:
        value = setting(name)
        if value:
            return value
    return None


def model_name(agent: str = "chat") -> str:
    if agent == "code":
        return setting("GROQ_CODE_MODEL") or DEFAULT_CODE_MODEL
    return setting("GROQ_MODEL") or DEFAULT_MODEL


def available() -> bool:
    """True when a key is configured, so callers may try Groq first."""
    return key() is not None


def label(agent: str = "chat") -> str:
    """Short engine name for the console's engine line, e.g. ``gpt-oss-120b · Groq``."""
    return f"{model_name(agent)} · {VENDOR}"


def status() -> dict[str, object]:
    return {
        "available": available(),
        "vendor": VENDOR,
        "model": model_name("chat") if available() else None,
        "code_model": model_name("code") if available() else None,
    }


def _body(
    agent: str, system: str, messages: list[dict[str, str]], max_tokens: int, temperature: float
) -> dict[str, object]:
    turns = []
    if system.strip():
        turns.append({"role": "system", "content": system.strip()})
    for message in messages:
        text = (message.get("content") or "").strip()
        if not text:
            continue
        role = "assistant" if message.get("role") == "assistant" else "user"
        turns.append({"role": role, "content": text})
    return {
        "model": model_name(agent),
        "messages": turns,
        "stream": True,
        "max_completion_tokens": max_tokens,
        "temperature": max(0.0, min(temperature, 2.0)),
        "top_p": 0.95,
    }


def stream(
    agent: str,
    system: str,
    messages: list[dict[str, str]],
    max_tokens: int = 2048,
    temperature: float = 0.6,
    timeout: float = 60.0,
) -> Iterator[str]:
    """Yield answer text from Groq, skipping any private reasoning field."""
    token = key()
    if token is None:
        raise RuntimeError("no GROQ_API_KEY configured")
    request = urllib.request.Request(
        BASE,
        data=json.dumps(_body(agent, system, messages, max_tokens, temperature)).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
        method="POST",
    )
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:400]
        raise RuntimeError(f"groq HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"groq unreachable: {exc.reason}") from exc

    with response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError:
                continue
            error = chunk.get("error")
            if error:
                raise RuntimeError(f"groq error: {error}")
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                text = delta.get("content")
                if text:
                    yield text


def complete(
    agent: str,
    system: str,
    messages: list[dict[str, str]],
    max_tokens: int = 2048,
    temperature: float = 0.4,
    timeout: float = 60.0,
) -> str:
    return "".join(
        stream(
            agent,
            system,
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=timeout,
        )
    ).strip()
