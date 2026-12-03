"""Download the local model stack into ./models (Apache-2.0 / MIT weights)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

from huggingface_hub import snapshot_download

MODELS = Path("models")
MODELS.mkdir(exist_ok=True)


def fetch(label: str, repo: str, folder: str, patterns: list[str] | None = None) -> None:
    target = MODELS / folder
    marker = target / ".complete"
    if marker.exists():
        print(f"skip {label}: already downloaded", flush=True)
        return
    started = time.time()
    print(f"start {label} ({repo})", flush=True)
    snapshot_download(
        repo_id=repo,
        local_dir=str(target),
        allow_patterns=patterns,
        ignore_patterns=["*.md", "*.png", "*.jpg", "*.jpeg", "*.gif", "*.mp4", "*.pdf"],
    )
    marker.write_text(repo, encoding="utf-8")
    print(f"done {label} in {time.time() - started:.0f}s", flush=True)


def whisper() -> None:
    target = MODELS / "whisper-small"
    if (target / ".complete").exists():
        print("skip whisper: already downloaded", flush=True)
        return
    print("start whisper small", flush=True)
    from faster_whisper.utils import download_model

    path = download_model("small", cache_dir=str(target), local_files_only=False)
    (target / ".complete").write_text(str(path), encoding="utf-8")
    print("done whisper", flush=True)


def piper_voice() -> None:
    target = MODELS / "piper"
    target.mkdir(exist_ok=True)
    onnx = target / "en_US-lessac-medium.onnx"
    if onnx.exists():
        print("skip piper voice", flush=True)
        return
    print("start piper voice", flush=True)
    from piper.download_voices import download_voice

    download_voice("en_US-lessac-medium", target)
    print("done piper voice", flush=True)


def main() -> None:
    steps = [
        ("text qwen3.5-0.8b", "Qwen/Qwen3.5-0.8B", "qwen3.5-0.8b", None),
        (
            "code coder-0.5b",
            "Qwen/Qwen2.5-Coder-0.5B-Instruct",
            "qwen2.5-coder-0.5b",
            None,
        ),
        (
            "text qwen3-0.6b",
            "Qwen/Qwen3-0.6B",
            "qwen3-0.6b",
            None,
        ),
        (
            "embeddings bge-small",
            "BAAI/bge-small-en-v1.5",
            "bge-small",
            None,
        ),
        ("image sd-turbo", "stabilityai/sd-turbo", "sd-turbo", None),
    ]
    only = set(sys.argv[1:])
    for label, repo, folder, patterns in steps:
        if only and label.split()[0] not in only and folder not in only:
            continue
        try:
            fetch(label, repo, folder, patterns)
        except Exception as exc:  # noqa: BLE001
            print(f"FAIL {label}: {exc}", flush=True)
    if not only or "whisper" in only:
        try:
            whisper()
        except Exception as exc:  # noqa: BLE001
            print(f"FAIL whisper: {exc}", flush=True)
    if not only or "piper" in only:
        try:
            piper_voice()
        except Exception as exc:  # noqa: BLE001
            print(f"FAIL piper: {exc}", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
