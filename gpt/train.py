"""Pretraining loop for the laptop GPT.

Examples:
    python -m gpt.train --preset debug --dataset shakespeare
    python -m gpt.train --preset shakespeare --dataset shakespeare
    python -m gpt.train --preset laptop --dataset tinystories --max-minutes 120
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .config import PRESETS, GPTConfig, TrainConfig, build_configs
from .data import TokenDataset
from .model import GPT
from .tokenizer import load_tokenizer

SAMPLE_PROMPTS = {
    "shakespeare": "ROMEO:",
    "tinystories": "Once upon a time",
    "text": "The",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a small GPT from scratch")
    parser.add_argument("--preset", default="laptop", choices=sorted(PRESETS))
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", default="checkpoints")

    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--min-lr", type=float, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--grad-clip", type=float, default=None)

    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--n-layer", type=int, default=None)
    parser.add_argument("--n-head", type=int, default=None)
    parser.add_argument("--n-kv-head", type=int, default=None)
    parser.add_argument("--n-embd", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--no-tie-weights", action="store_true")

    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--eval-iters", type=int, default=None)
    parser.add_argument("--log-interval", type=int, default=None)
    parser.add_argument("--checkpoint-interval", type=int, default=None)
    parser.add_argument("--sample-interval", type=int, default=None)

    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num-threads", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def get_lr(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / max(1, cfg.warmup_steps)
    if step >= cfg.max_steps:
        return cfg.min_lr
    progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    return cfg.min_lr + 0.5 * (1.0 + math.cos(math.pi * progress)) * (cfg.lr - cfg.min_lr)


def unwrap(model: torch.nn.Module) -> torch.nn.Module:
    return getattr(model, "_orig_mod", model)


@torch.no_grad()
def estimate_loss(
    model: torch.nn.Module,
    datasets: dict[str, TokenDataset],
    cfg: TrainConfig,
) -> dict[str, float]:
    model.eval()
    out: dict[str, float] = {}
    for split, dataset in datasets.items():
        losses = torch.zeros(cfg.eval_iters)
        for i in range(cfg.eval_iters):
            x, y = dataset.get_batch(cfg.batch_size, cfg.device)
            _, loss = model(x, y)
            losses[i] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    gpt_cfg: GPTConfig,
    train_cfg: TrainConfig,
    step: int,
    best_val: float,
    tokenizer_path: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": unwrap(model).state_dict(),
            "optimizer": optimizer.state_dict(),
            "gpt_config": asdict(gpt_cfg),
            "train_config": asdict(train_cfg),
            "step": step,
            "best_val_loss": best_val,
            "tokenizer": tokenizer_path,
        },
        path,
    )


def main() -> None:
    args = parse_args()

    model_overrides = {
        "block_size": args.block_size,
        "n_layer": args.n_layer,
        "n_head": args.n_head,
        "n_kv_head": args.n_kv_head,
        "n_embd": args.n_embd,
        "dropout": args.dropout,
        "tie_weights": False if args.no_tie_weights else None,
    }
    train_overrides = {
        "dataset": args.dataset,
        "data_dir": args.data_dir,
        "out_dir": args.out_dir,
        "max_steps": args.max_steps,
        "max_minutes": args.max_minutes,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "min_lr": args.min_lr,
        "warmup_steps": args.warmup_steps,
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "eval_interval": args.eval_interval,
        "eval_iters": args.eval_iters,
        "log_interval": args.log_interval,
        "checkpoint_interval": args.checkpoint_interval,
        "sample_interval": args.sample_interval,
        "seed": args.seed,
        "num_threads": args.num_threads,
        "device": args.device,
        "compile": True if args.compile else None,
        "resume": False if args.no_resume else None,
    }
    gpt_cfg, train_cfg = build_configs(args.preset, model_overrides, train_overrides)

    meta_path = Path(train_cfg.data_dir) / f"{train_cfg.dataset}_meta.json"
    if not meta_path.exists():
        raise SystemExit(
            f"missing dataset metadata: {meta_path}\n"
            f"run: python prepare_data.py --dataset {train_cfg.dataset}"
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    gpt_cfg.vocab_size = int(meta["vocab_size"])

    dtype = np.dtype(meta["dtype"])
    train_ds = TokenDataset(meta["train"], gpt_cfg.block_size, dtype)
    val_ds = TokenDataset(meta["val"], gpt_cfg.block_size, dtype)
    datasets = {"train": train_ds, "val": val_ds}

    tokenizer = load_tokenizer(meta["tokenizer"])
    eos_id = tokenizer.get_vocab().get("<|endoftext|>")

    torch.set_num_threads(train_cfg.num_threads)
    torch.manual_seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)

    device = torch.device(train_cfg.device)
    model = GPT(gpt_cfg).to(device)
    optimizer = model.configure_optimizers(
        train_cfg.weight_decay, train_cfg.lr, (train_cfg.beta1, train_cfg.beta2)
    )

    out_dir = Path(train_cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(
        json.dumps(
            {"model": asdict(gpt_cfg), "train": asdict(train_cfg)},
            indent=2,
        ),
        encoding="utf-8",
    )

    ckpt_path = out_dir / "ckpt.pt"
    start_step = 0
    best_val = float("inf")
    if train_cfg.resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        saved_model = ckpt["gpt_config"]
        if saved_model.get("vocab_size") != gpt_cfg.vocab_size:
            raise SystemExit(
                "checkpoint vocabulary does not match the dataset; "
                "use --no-resume or a fresh --out-dir"
            )
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt["step"]) + 1
        best_val = float(ckpt.get("best_val_loss", float("inf")))
        print(f"resumed from {ckpt_path} at step {start_step}")

    if train_cfg.compile:
        print("compiling model with torch.compile (first step will be slow)...")
        model = torch.compile(model)

    tokens_per_step = (
        train_cfg.batch_size * train_cfg.grad_accum * gpt_cfg.block_size
    )
    total_params = sum(p.numel() for p in unwrap(model).parameters())
    print("=" * 72)
    print(f"device            : {train_cfg.device} ({train_cfg.num_threads} threads)")
    print(f"parameters        : {total_params / 1e6:.2f}M total")
    print(f"layers/heads/embd : {gpt_cfg.n_layer}/{gpt_cfg.n_head}/{gpt_cfg.n_embd}")
    print(f"context           : {gpt_cfg.block_size} tokens")
    print(f"vocab             : {gpt_cfg.vocab_size}")
    print(f"dataset           : {train_cfg.dataset}")
    print(f"train / val tokens: {len(train_ds):,} / {len(val_ds):,}")
    print(f"tokens per step   : {tokens_per_step:,}")
    print(f"steps             : {start_step} -> {train_cfg.max_steps}")
    print("=" * 72)

    metrics_path = out_dir / "metrics.csv"
    new_metrics = not metrics_path.exists()
    metrics_file = open(metrics_path, "a", newline="", encoding="utf-8")
    writer = csv.writer(metrics_file)
    if new_metrics:
        writer.writerow(["step", "elapsed_s", "lr", "train_loss", "val_loss", "tok_per_s"])

    model.train()
    t_start = time.time()
    t_last = t_start
    tokens_last = 0
    tok_per_s = 0.0
    step = start_step
    prompt = SAMPLE_PROMPTS.get(train_cfg.dataset, "The")
    last_val = float("nan")

    try:
        for step in range(start_step, train_cfg.max_steps):
            lr = get_lr(step, train_cfg)
            for group in optimizer.param_groups:
                group["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(train_cfg.grad_accum):
                x, y = train_ds.get_batch(train_cfg.batch_size, device)
                _, loss = model(x, y)
                (loss / train_cfg.grad_accum).backward()
                step_loss += loss.item() / train_cfg.grad_accum

            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            optimizer.step()

            if step % train_cfg.log_interval == 0:
                now = time.time()
                elapsed = now - t_start
                dt = now - t_last
                tokens_now = (step + 1 - start_step) * tokens_per_step
                tok_per_s = (tokens_now - tokens_last) / max(dt, 1e-9)
                t_last = now
                tokens_last = tokens_now
                eta_min = (
                    (train_cfg.max_steps - step - 1)
                    * (elapsed / max(step + 1 - start_step, 1))
                    / 60.0
                )
                print(
                    f"step {step:6d} | loss {step_loss:7.4f} | lr {lr:.2e} | "
                    f"{tok_per_s:7.0f} tok/s | {elapsed / 60:6.1f} min | eta {eta_min:6.1f} min"
                )

            if train_cfg.eval_interval > 0 and (
                step % train_cfg.eval_interval == 0 or step == train_cfg.max_steps - 1
            ):
                losses = estimate_loss(model, datasets, train_cfg)
                last_val = losses["val"]
                print(
                    f"  eval step {step}: train {losses['train']:.4f} | "
                    f"val {losses['val']:.4f} | ppl {math.exp(min(losses['val'], 20)):.1f}"
                )
                writer.writerow(
                    [
                        step,
                        round(time.time() - t_start, 2),
                        f"{lr:.6e}",
                        f"{losses['train']:.5f}",
                        f"{losses['val']:.5f}",
                        round(tok_per_s, 1),
                    ]
                )
                metrics_file.flush()
                if losses["val"] < best_val:
                    best_val = losses["val"]
                    save_checkpoint(
                        out_dir / "best.pt",
                        model,
                        optimizer,
                        gpt_cfg,
                        train_cfg,
                        step,
                        best_val,
                        meta["tokenizer"],
                    )

            if (
                train_cfg.sample_interval > 0
                and step > 0
                and step % train_cfg.sample_interval == 0
            ):
                ids = tokenizer.encode(prompt).ids
                sample = unwrap(model).generate(
                    torch.tensor([ids], device=device),
                    max_new_tokens=80,
                    temperature=0.8,
                    top_k=50,
                    eos_token_id=eos_id,
                )
                text = tokenizer.decode(sample[0].tolist())
                print("  sample:", text.replace("\n", " ")[:300])

            if (
                train_cfg.checkpoint_interval > 0
                and step > 0
                and step % train_cfg.checkpoint_interval == 0
            ):
                save_checkpoint(
                    ckpt_path,
                    model,
                    optimizer,
                    gpt_cfg,
                    train_cfg,
                    step,
                    best_val,
                    meta["tokenizer"],
                )

            if train_cfg.max_minutes > 0 and (time.time() - t_start) / 60 >= train_cfg.max_minutes:
                print(f"time budget reached at step {step}")
                save_checkpoint(
                    ckpt_path,
                    model,
                    optimizer,
                    gpt_cfg,
                    train_cfg,
                    step,
                    best_val,
                    meta["tokenizer"],
                )
                break
    except KeyboardInterrupt:
        print("\ninterrupted; saving checkpoint")
        save_checkpoint(
            ckpt_path,
            model,
            optimizer,
            gpt_cfg,
            train_cfg,
            step,
            best_val,
            meta["tokenizer"],
        )
    finally:
        metrics_file.close()

    save_checkpoint(
        ckpt_path,
        model,
        optimizer,
        gpt_cfg,
        train_cfg,
        step,
        best_val,
        meta["tokenizer"],
    )
    save_checkpoint(
        out_dir / "final.pt",
        model,
        optimizer,
        gpt_cfg,
        train_cfg,
        step,
        best_val,
        meta["tokenizer"],
    )
    elapsed = (time.time() - t_start) / 60
    print("=" * 72)
    print(f"done: {step + 1} steps in {elapsed:.1f} min | best val {best_val:.4f}")
    print(f"checkpoints: {out_dir}")
    print(f"sample: python -m gpt.sample --checkpoint {out_dir / 'final.pt'}")
    print("=" * 72)


if __name__ == "__main__":
    main()
