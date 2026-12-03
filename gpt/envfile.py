"""Settings from the process environment, or from a ``.env`` file.

Both cloud providers read their keys this way, so a key can be exported in the
shell or dropped in ``.env`` next to ``server.py``; the file is read on each
lookup, so editing it only needs a server restart.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT / ".env"


def values() -> dict[str, str]:
    parsed: dict[str, str] = {}
    if not ENV_FILE.exists():
        return parsed
    try:
        lines = ENV_FILE.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return parsed
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.strip()
        if name.startswith("export "):
            name = name[len("export ") :].strip()
        parsed[name] = value.strip().strip('"').strip("'")
    return parsed


def setting(name: str) -> str | None:
    """The environment's value for ``name``, else the .env value, else None."""
    value = (os.environ.get(name) or "").strip()
    if value:
        return value
    return (values().get(name) or "").strip() or None
