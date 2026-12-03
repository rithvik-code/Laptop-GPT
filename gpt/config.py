"""Configuration objects and size presets."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class GPTConfig:
    """Architecture hyper-parameters."""

    vocab_size: int = 8192
    block_size: int = 512
    n_layer: int = 6
    n_head: int = 6
    n_kv_head: int = 6
    n_embd: int = 384
    dropout: float = 0.0
    bias: bool = False
    tie_weights: bool = True

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrainConfig:
    """Training-loop hyper-parameters."""

    dataset: str = "shakespeare"
    data_dir: str = "data"
    out_dir: str = "checkpoints"

    batch_size: int = 8
    grad_accum: int = 4
    max_steps: int = 4000
    warmup_steps: int = 100

    lr: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    eval_interval: int = 250
    eval_iters: int = 50
    log_interval: int = 10
    checkpoint_interval: int = 250
    sample_interval: int = 500

    seed: int = 1337
    device: str = "cpu"
    num_threads: int = 10
    max_minutes: float = 0.0
    resume: bool = True
    compile: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Each preset only lists what it overrides; everything else uses the defaults
# above.  `vocab_size` is always taken from the prepared dataset.
PRESETS: dict[str, dict[str, dict[str, Any]]] = {
    # Seconds-long smoke test for the whole pipeline.
    "debug": {
        "model": dict(n_layer=2, n_head=2, n_kv_head=2, n_embd=64, block_size=128),
        "train": dict(
            batch_size=8,
            grad_accum=1,
            max_steps=50,
            warmup_steps=5,
            eval_interval=25,
            eval_iters=10,
            log_interval=5,
            checkpoint_interval=50,
            sample_interval=50,
        ),
    },
    # A small model that fits a short laptop session (~6.5M params).
    "shakespeare": {
        "model": dict(n_layer=6, n_head=8, n_kv_head=4, n_embd=256, block_size=256),
        "train": dict(
            batch_size=16,
            grad_accum=2,
            max_steps=1500,
            lr=6e-4,
            min_lr=6e-5,
            eval_interval=250,
            checkpoint_interval=250,
        ),
    },
    # Default laptop model (~14M params, 256-token context).
    "laptop": {
        "model": dict(n_layer=6, n_head=6, n_kv_head=6, n_embd=384, block_size=256),
        "train": dict(
            batch_size=8,
            grad_accum=4,
            max_steps=3000,
            lr=4e-4,
            min_lr=4e-5,
            eval_interval=250,
            checkpoint_interval=250,
        ),
    },
}


def build_configs(
    preset: str = "laptop",
    model_overrides: dict[str, Any] | None = None,
    train_overrides: dict[str, Any] | None = None,
) -> tuple[GPTConfig, TrainConfig]:
    """Merge a preset with explicit overrides."""
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}")

    p = PRESETS[preset]
    model_kwargs = dict(p["model"])
    train_kwargs = dict(p["train"])
    if model_overrides:
        model_kwargs.update({k: v for k, v in model_overrides.items() if v is not None})
    if train_overrides:
        train_kwargs.update({k: v for k, v in train_overrides.items() if v is not None})

    return GPTConfig(**model_kwargs), TrainConfig(**train_kwargs)
