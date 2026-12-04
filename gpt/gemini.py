"""Optional Google Gemini provider for the text agents.

Gemini's developer tier is free of charge for text models (``gemini-3.8-flash``
at the time of writing), so when an API key is present the chat, code and
research agents can answer with Gemini instead of the small local checkpoints.
When no key is configured -- or Google returns an error -- ``gpt.cloud`` moves
on to the next provider and finally the on-device models in ``gpt.models``; the
page keeps working offline.

The key is read from ``GEMINI_API_KEY`` (or ``GOOGLE_API_KEY``) in the
environment, or from a ``.env`` file next to ``server.py``::

    GEMINI_API_KEY=your-key-here

Only stdlib HTTP is used, so this adds no dependency. No image calls are made:
image generation is not part of Gemini's free tier, so the Image agent stays on
the local SD-Turbo pipeline.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Iterator

from .envfile import setting

NAME = "gemini"
VENDOR = "Google"
BASE = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_MODEL = "gemini-3.8-flash"
KEY_NAMES = ("GEMINI_API_KEY", "GOOGLE_API_KEY")


def key() -> str | None:
    for name in KEY_NAMES:
        value = setting(name)
        if value:
            return value
    return None


def model_name() -> str:
    return setting("GEMINI_MODEL") or DEFAULT_MODEL


def available() -> bool:
    """True when a key is configured, so callers may try Gemini."""
    return key() is not None


def label(agent: str = "chat") -> str:
    """Short engine name for the console's engine line, e.g. ``Gemini 3.8 Flash · Google``."""
    name = model_name()
    pretty = name.replace("gemini-", "Gemini ").replace("-", " ").title()
    return f"{pretty} · {VENDOR}"


def status() -> dict[str, object]:
    return {
        "available": available(),
        "vendor": VENDOR,
        "model": model_name() if available() else None,
    }


def _body(system: str, messages: list[dict[str, str]], max_tokens: int, temperature: float):
    contents = []
    for message in messages:
        text = (message.get("content") or "").strip()
        if not text:
            continue
        role = "model" if message.get("role") == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": text}]})
    body: dict[str, object] = {
        "contents": contents,
        "generationConfig": {
            "temperature": max(0.0, min(temperature, 2.0)),
            "maxOutputTokens": max_tokens,
            "topP": 0.95,
        },
    }
    if system.strip():
        body["systemInstruction"] = {"parts": [{"text": system.strip()}]}
    return body


def stream(
    agent: str,
    system: str,
    messages: list[dict[str, str]],
    max_tokens: int = 2048,
    temperature: float = 0.6,
    timeout: float = 90.0,
) -> Iterator[str]:
    """Yield answer text from Gemini, skipping its private thinking parts."""
    token = key()
    if token is None:
        raise RuntimeError("no GEMINI_API_KEY configured")
    model = model_name()
    url = f"{BASE}/models/{model}:streamGenerateContent?alt=sse"
    request = urllib.request.Request(
        url,
        data=json.dumps(_body(system, messages, max_tokens, temperature)).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": token},
        method="POST",
    )
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:400]
        raise RuntimeError(f"gemini HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"gemini unreachable: {exc.reason}") from exc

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
            if chunk.get("promptFeedback", {}).get("blockReason"):
                raise RuntimeError(
                    f"gemini blocked the prompt: {chunk['promptFeedback']['blockReason']}"
                )
            for candidate in chunk.get("candidates", []):
                for part in (candidate.get("content") or {}).get("parts", []):
                    if part.get("thought"):
                        continue
                    text = part.get("text")
                    if text:
                        yield text


def complete(
    agent: str,
    system: str,
    messages: list[dict[str, str]],
    max_tokens: int = 2048,
    temperature: float = 0.4,
    timeout: float = 90.0,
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


def vision_available() -> bool:
    return available()


def describe_image(
    image_base64: str,
    question: str = "What is on this screen?",
    timeout: float = 45.0,
) -> str:
    """Ask Gemini about one PNG. Only called after an explicit capture."""
    token = key()
    if token is None:
        raise RuntimeError(
            "no GEMINI_API_KEY configured, and this machine has no local vision model"
        )
    body = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": (question or "Describe what is on this screen.").strip()},
                    {"inline_data": {"mime_type": "image/png", "data": image_base64}},
                ],
            }
        ],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 600, "topP": 0.9},
    }
    url = f"{BASE}/models/{model_name()}:generateContent"
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": token},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:400]
        raise RuntimeError(f"gemini vision HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"gemini unreachable: {exc.reason}") from exc

    texts = []
    for candidate in payload.get("candidates", []):
        for part in (candidate.get("content") or {}).get("parts", []):
            if part.get("thought"):
                continue
            if part.get("text"):
                texts.append(part["text"])
    if not texts:
        blocked = payload.get("promptFeedback", {}).get("blockReason")
        raise RuntimeError(f"gemini returned no description{f' ({blocked})' if blocked else ''}")
    return "".join(texts).strip()
