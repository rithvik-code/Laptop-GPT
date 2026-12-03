"""BPE tokenizer training and encoding utilities."""

from __future__ import annotations

import os
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|unk|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
]


def train_tokenizer(
    text_path: str | Path,
    out_path: str | Path,
    vocab_size: int = 8192,
    sample_bytes: int = 50_000_000,
) -> Tokenizer:
    """Train a byte-level BPE tokenizer on a sample of a text file."""
    text_path = Path(text_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sample_path = out_path.with_suffix(".sample.txt")
    with open(text_path, "r", encoding="utf-8", errors="ignore") as src, open(
        sample_path, "w", encoding="utf-8"
    ) as dst:
        remaining = sample_bytes
        while remaining > 0:
            chunk = src.read(min(1_000_000, remaining))
            if not chunk:
                break
            dst.write(chunk)
            remaining -= len(chunk)

    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tokenizer.train([str(sample_path)], trainer)
    tokenizer.save(str(out_path))

    try:
        os.remove(sample_path)
    except OSError:
        pass

    return tokenizer


def load_tokenizer(path: str | Path) -> Tokenizer:
    return Tokenizer.from_file(str(path))


def encode_text(tokenizer: Tokenizer, text: str, add_special_tokens: bool = False) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=add_special_tokens).ids


def decode_ids(tokenizer: Tokenizer, ids: list[int]) -> str:
    return tokenizer.decode(ids, skip_special_tokens=False)


def special_token_ids(tokenizer: Tokenizer) -> dict[str, int]:
    """Map special-token strings to ids (missing tokens are omitted)."""
    vocab = tokenizer.get_vocab()
    return {tok: vocab[tok] for tok in SPECIAL_TOKENS if tok in vocab}
