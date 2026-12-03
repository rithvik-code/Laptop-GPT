"""Optional supervised fine-tuning (SFT) for chat behavior.

Takes a pretrained checkpoint and a JSONL file of examples, then trains the
model to follow the chat template used by `gpt.sample --chat`.

Example JSONL line:
    {"system": "You are a helpful assistant.", "prompt": "Hello", "response": "Hi!"}

or:
    {"messages": [{"role": "user", "content": "Hello"},
                  {"role": "assistant", "content": "Hi!"}]}

Usage:
    python -m gpt.sft --checkpoint checkpoints/final.pt --data data/sft_demo.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import GPTConfig, TrainConfig
from .model import GPT
from .tokenizer import load_tokenizer

DEFAULT_SYSTEM = "You are a helpful assistant."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Supervised fine-tuning for chat")
    parser.add_argument("--checkpoint", default="checkpoints/final.pt")
    parser.add_argument("--data", default="data/sft_demo.jsonl")
    parser.add_argument("--out", default="checkpoints/sft.pt")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-fraction", type=float, default=0.05)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--num-threads", type=int, default=10)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def load_examples(
    path: Path, tokenizer, block_size: int
) -> list[tuple[list[int], list[int]]]:
    examples: list[tuple[list[int], list[int]]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "messages" in obj:
                messages = obj["messages"]
                system = next(
                    (m["content"] for m in messages if m["role"] == "system"),
                    DEFAULT_SYSTEM,
                )
                user = next(m["content"] for m in messages if m["role"] == "user")
                assistant = next(m["content"] for m in messages if m["role"] == "assistant")
            else:
                system = obj.get("system", DEFAULT_SYSTEM)
                user = obj["prompt"]
                assistant = obj["response"]

            prefix = f"<|system|>\n{system}\n<|user|>\n{user}\n<|assistant|>\n"
            prompt_ids = tokenizer.encode(prefix).ids
            response_ids = tokenizer.encode(assistant + "<|endoftext|>").ids
            ids = (prompt_ids + response_ids)[:block_size]
            labels = ([-100] * len(prompt_ids) + response_ids)[:block_size]
            if len(ids) < 2:
                continue
            examples.append((ids, labels))
    if not examples:
        raise SystemExit(f"no usable examples in {path}")
    return examples


class SFTDataset:
    def __init__(self, examples, block_size: int, pad_id: int):
        self.examples = examples
        self.block_size = block_size
        self.pad_id = pad_id

    def __len__(self) -> int:
        return len(self.examples)

    def get_batch(self, batch_size: int, device: str = "cpu"):
        indices = np.random.randint(0, len(self.examples), size=batch_size)
        x = np.full((batch_size, self.block_size), self.pad_id, dtype=np.int64)
        y = np.full((batch_size, self.block_size), -100, dtype=np.int64)
        for row, idx in enumerate(indices):
            ids, labels = self.examples[idx]
            x[row, : len(ids)] = ids
            y[row, : len(labels)] = labels
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def get_lr(step: int, total_steps: int, base_lr: float, min_lr: float, warmup: int) -> float:
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total_steps - warmup)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * progress)) * (base_lr - min_lr)


@torch.no_grad()
def evaluate(model, dataset: SFTDataset, batch_size: int, iters: int, device: str) -> float:
    model.eval()
    losses = []
    for _ in range(iters):
        x, y = dataset.get_batch(batch_size, device)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def main() -> None:
    args = parse_args()
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise SystemExit(f"checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    gpt_cfg = GPTConfig(**ckpt["gpt_config"])
    base_train_cfg = TrainConfig(**ckpt.get("train_config", {}))

    tokenizer = load_tokenizer(ckpt["tokenizer"])
    pad_id = tokenizer.get_vocab()["<|endoftext|>"]

    torch.set_num_threads(args.num_threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model = GPT(gpt_cfg)
    model.load_state_dict(ckpt["model"])
    model.to(args.device)

    examples = load_examples(Path(args.data), tokenizer, gpt_cfg.block_size)
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(examples))
    n_eval = max(1, int(len(examples) * args.eval_fraction))
    eval_examples = [examples[i] for i in order[:n_eval]]
    train_examples = [examples[i] for i in order[n_eval:]]
    train_ds = SFTDataset(train_examples, gpt_cfg.block_size, pad_id)
    eval_ds = SFTDataset(eval_examples, gpt_cfg.block_size, pad_id)

    steps_per_epoch = max(1, len(train_ds) // args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    optimizer = model.configure_optimizers(
        args.weight_decay, args.lr, (0.9, 0.95)
    )

    print("=" * 72)
    print(f"SFT: {len(train_ds)} train / {len(eval_ds)} eval examples")
    print(f"steps: {total_steps} ({steps_per_epoch}/epoch x {args.epochs})")
    print(f"block size: {gpt_cfg.block_size} | batch: {args.batch_size}")
    print("=" * 72)

    model.train()
    t0 = time.time()
    step = 0
    for epoch in range(args.epochs):
        for _ in range(steps_per_epoch):
            lr = get_lr(step, total_steps, args.lr, args.min_lr, args.warmup_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr
            x, y = train_ds.get_batch(args.batch_size, args.device)
            _, loss = model(x, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            if step % args.log_interval == 0:
                print(
                    f"epoch {epoch + 1} step {step:5d} | loss {loss.item():7.4f} | "
                    f"lr {lr:.2e} | {time.time() - t0:5.1f}s"
                )
            step += 1

        val_loss = evaluate(model, eval_ds, args.batch_size, max(5, len(eval_ds)), args.device)
        print(f"  end of epoch {epoch + 1}: eval loss {val_loss:.4f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "gpt_config": asdict(gpt_cfg),
            "train_config": asdict(base_train_cfg),
            "step": step,
            "best_val_loss": float("nan"),
            "tokenizer": ckpt["tokenizer"],
            "sft": True,
        },
        out,
    )
    print(f"saved SFT checkpoint: {out}")
    print(f"chat: python -m gpt.sample --checkpoint {out} --chat")


if __name__ == "__main__":
    main()
