"""Prepare tokenizer + binary token files for training.

Usage examples:
    python prepare_data.py --dataset shakespeare
    python prepare_data.py --dataset tinystories --max-bytes 200000000
    python prepare_data.py --dataset text --input my_corpus.txt --name mycorpus
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

from gpt.tokenizer import load_tokenizer, train_tokenizer

TINYSTORIES_BASE = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main"
SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


def download(url: str, out: Path, max_bytes: int | None = None) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_size > 0:
        print(f"  already present: {out} ({out.stat().st_size / 1e6:.1f} MB)")
        return out

    headers = {}
    if max_bytes:
        headers["Range"] = f"bytes=0-{max_bytes - 1}"
    request = Request(url, headers=headers)
    total = 0
    print(f"  downloading {url}")
    with urlopen(request, timeout=120) as response, open(out, "wb") as handle:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            handle.write(chunk)
            total += len(chunk)
            if max_bytes and total >= max_bytes:
                break
    print(f"  saved {out} ({total / 1e6:.1f} MB)")
    return out


def split_file(src: Path, train_path: Path, val_path: Path, val_fraction: float) -> None:
    """Split a text file by bytes, keeping line boundaries approximately."""
    total = src.stat().st_size
    boundary = int(total * (1.0 - val_fraction))
    written = 0
    with open(src, "rb") as source, open(train_path, "wb") as train_out, open(
        val_path, "wb"
    ) as val_out:
        while True:
            chunk = source.read(1 << 20)
            if not chunk:
                break
            if written + len(chunk) <= boundary:
                train_out.write(chunk)
            elif written >= boundary:
                val_out.write(chunk)
            else:
                cut = boundary - written
                train_out.write(chunk[:cut])
                val_out.write(chunk[cut:])
            written += len(chunk)


def limit_file(src: Path, dst: Path, max_bytes: int) -> None:
    """Copy at most `max_bytes` from src to dst."""
    with open(src, "rb") as source, open(dst, "wb") as out:
        remaining = max_bytes
        while remaining > 0:
            chunk = source.read(min(1 << 20, remaining))
            if not chunk:
                break
            out.write(chunk)
            remaining -= len(chunk)


def iter_text_chunks(path: Path, chunk_bytes: int = 8_000_000):
    buffer: list[str] = []
    size = 0
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            buffer.append(line)
            size += len(line)
            if size >= chunk_bytes:
                yield "".join(buffer)
                buffer = []
                size = 0
    if buffer:
        yield "".join(buffer)


def encode_to_bin(
    tokenizer,
    in_path: Path,
    out_path: Path,
    dtype: np.dtype,
    eos_id: int | None = None,
) -> int:
    total = 0
    chunks = 0
    with open(out_path, "wb") as out:
        for chunk in iter_text_chunks(in_path):
            ids = tokenizer.encode(chunk).ids
            np.asarray(ids, dtype=dtype).tofile(out)
            total += len(ids)
            chunks += 1
            print(f"  encoded {chunks} chunk(s), {total / 1e6:.1f}M tokens", end="\r")
        if eos_id is not None:
            np.asarray([eos_id], dtype=dtype).tofile(out)
            total += 1
    print()
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare data for GPT training")
    parser.add_argument(
        "--dataset",
        default="shakespeare",
        choices=["shakespeare", "tinystories", "text"],
    )
    parser.add_argument("--input", default=None, help="input file for --dataset text")
    parser.add_argument("--name", default=None, help="output name (defaults to dataset)")
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=None,
        help="limit corpus size (useful for a laptop-sized TinyStories subset)",
    )
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--tokenizer-sample-bytes", type=int, default=50_000_000)
    parser.add_argument("--force", action="store_true", help="overwrite existing files")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset == "shakespeare":
        name = args.name or "shakespeare"
        raw = out_dir / "tinyshakespeare.txt"
        if not raw.exists():
            download(SHAKESPEARE_URL, raw)
        train_raw = out_dir / f"{name}_train.txt"
        val_raw = out_dir / f"{name}_val.txt"
        if args.force or not (train_raw.exists() and val_raw.exists()):
            split_file(raw, train_raw, val_raw, args.val_fraction)
    elif args.dataset == "tinystories":
        name = args.name or "tinystories"
        train_raw = out_dir / "tinystories_train.txt"
        val_raw = out_dir / "tinystories_val.txt"
        if not train_raw.exists() or args.force:
            download(
                f"{TINYSTORIES_BASE}/TinyStories-train.txt",
                train_raw,
                max_bytes=args.max_bytes,
            )
        if not val_raw.exists() or args.force:
            download(f"{TINYSTORIES_BASE}/TinyStories-valid.txt", val_raw)
    else:
        if not args.input:
            parser.error("--input is required for --dataset text")
        name = args.name or Path(args.input).stem
        raw = Path(args.input)
        if not raw.exists():
            parser.error(f"input file not found: {raw}")
        train_raw = out_dir / f"{name}_train.txt"
        val_raw = out_dir / f"{name}_val.txt"
        if args.force or not (train_raw.exists() and val_raw.exists()):
            split_file(raw, train_raw, val_raw, args.val_fraction)

    if args.max_bytes and args.dataset != "tinystories":
        limited = out_dir / f"{name}_train_limited.txt"
        limit_file(train_raw, limited, args.max_bytes)
        train_raw = limited

    tokenizer_path = out_dir / f"{name}_tokenizer.json"
    print(f"training BPE tokenizer (vocab={args.vocab_size}) on {train_raw}")
    tokenizer = train_tokenizer(
        train_raw,
        tokenizer_path,
        vocab_size=args.vocab_size,
        sample_bytes=args.tokenizer_sample_bytes,
    )
    vocab_size = tokenizer.get_vocab_size()
    print(f"  tokenizer vocab size: {vocab_size}")

    dtype = np.uint16 if vocab_size <= 65535 else np.uint32
    eos_id = tokenizer.get_vocab().get("<|endoftext|>")

    train_bin = out_dir / f"{name}_train.bin"
    val_bin = out_dir / f"{name}_val.bin"
    print(f"encoding {train_raw} -> {train_bin}")
    train_tokens = encode_to_bin(tokenizer, train_raw, train_bin, dtype, eos_id=eos_id)
    print(f"encoding {val_raw} -> {val_bin}")
    val_tokens = encode_to_bin(tokenizer, val_raw, val_bin, dtype, eos_id=eos_id)

    meta = {
        "dataset": name,
        "tokenizer": str(tokenizer_path),
        "train": str(train_bin),
        "val": str(val_bin),
        "dtype": np.dtype(dtype).name,
        "vocab_size": vocab_size,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "special_tokens": {
            tok: idx for tok, idx in tokenizer.get_vocab().items() if tok.startswith("<|")
        },
    }
    meta_path = out_dir / f"{name}_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\nDone.")
    print(f"  meta:   {meta_path}")
    print(f"  train:  {train_tokens:,} tokens ({train_bin.stat().st_size / 1e6:.1f} MB)")
    print(f"  val:    {val_tokens:,} tokens ({val_bin.stat().st_size / 1e6:.1f} MB)")
    print(f"\nNext: python -m gpt.train --dataset {name}")


if __name__ == "__main__":
    main()
