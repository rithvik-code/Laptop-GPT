"""Build a chat SFT dataset from TinyStories.

Each story becomes a (prompt, response) pair using one of several story-request
templates.  This gives the small base model a chance to learn the chat format
while staying inside the data distribution it was pretrained on.

Usage:
    python make_sft_data.py --source data/tinystories_train.txt --num 1000
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

TEMPLATES = [
    "Tell me a story.",
    "Write a short story.",
    "Can you tell me a story?",
    "I want to hear a story.",
    "Please tell me a story.",
    "Tell me a story about a child.",
    "Tell me a story about an animal.",
    "Write a story for me.",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Create SFT data from TinyStories")
    parser.add_argument("--source", default="data/tinystories_train.txt")
    parser.add_argument("--out", default="data/sft_tinystories.jsonl")
    parser.add_argument("--num", type=int, default=1000)
    parser.add_argument("--min-chars", type=int, default=150)
    parser.add_argument("--max-chars", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    source = Path(args.source)
    if not source.exists():
        raise SystemExit(f"source not found: {source}")

    text = source.read_text(encoding="utf-8", errors="ignore")
    stories = [s.strip() for s in text.split("<|endoftext|>")]
    stories = [s for s in stories if args.min_chars <= len(s) <= args.max_chars]
    if not stories:
        raise SystemExit("no stories matched the length filter")

    rng = random.Random(args.seed)
    rng.shuffle(stories)
    chosen = stories[: args.num]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as handle:
        for story in chosen:
            record = {
                "system": "You are a helpful assistant that tells short stories.",
                "prompt": rng.choice(TEMPLATES),
                "response": story,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"wrote {len(chosen)} examples to {out}")


if __name__ == "__main__":
    main()
