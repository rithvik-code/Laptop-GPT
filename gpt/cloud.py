"""The chain of free cloud providers that sits in front of the local models.

Groq's free plan serves 27B-120B open models and comes first; Google's Gemini
free tier is next. Whichever provider is keyed answers; if it errors, returns a
429, or is blank the chain moves on, and ``gpt.models`` ends at the on-device
checkpoints. Order is fixed (not configurable) so the console's engine line
always names the provider that actually answered first.
"""

from __future__ import annotations

from typing import Iterator

from . import gemini, groq

PROVIDERS = (groq, gemini)


def providers() -> tuple:
    """Providers that have a key configured, in priority order."""
    return tuple(provider for provider in PROVIDERS if provider.available())


def available() -> bool:
    return bool(providers())


def label(agent: str = "chat") -> str | None:
    """Engine line for the first provider that would answer, e.g. ``gpt-oss-120b · Groq``."""
    chain = providers()
    return chain[0].label(agent) if chain else None


def status() -> dict[str, object]:
    return {
        "available": available(),
        "engine": label(),
        "providers": {name: provider.status() for name, provider in _named()},
    }


def _named():
    for provider in PROVIDERS:
        yield getattr(provider, "NAME", provider.__name__.rsplit(".", 1)[-1]), provider


def stream(
    agent: str,
    system: str,
    messages: list[dict[str, str]],
    max_tokens: int = 2048,
    temperature: float = 0.6,
) -> Iterator[str]:
    """Yield from the first keyed provider that produces text.

    A provider that fails before emitting anything hands over to the next one;
    one that fails mid-answer raises, so the caller can decide instead of
    splicing two different answers together.
    """
    for provider in providers():
        name = getattr(provider, "NAME", "cloud")
        sent = 0
        try:
            for piece in provider.stream(
                agent,
                system,
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
            ):
                sent += 1
                yield piece
        except Exception as exc:  # noqa: BLE001
            print(f"{name} {agent} unavailable: {exc}", flush=True)
            if sent:
                raise
            continue
        if sent:
            return


def complete(
    agent: str,
    system: str,
    messages: list[dict[str, str]],
    max_tokens: int = 2048,
    temperature: float = 0.4,
) -> str:
    return "".join(
        stream(agent, system, messages, max_tokens=max_tokens, temperature=temperature)
    ).strip()
