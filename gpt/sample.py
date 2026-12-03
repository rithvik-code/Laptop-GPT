"""Generate text from a trained checkpoint.

Examples:
    python -m gpt.sample --checkpoint checkpoints/final.pt --prompt "ROMEO:"
    python -m gpt.sample --checkpoint checkpoints/final.pt --chat
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .config import GPTConfig
from .model import GPT
from .tokenizer import load_tokenizer

DEFAULT_PROMPTS = {
    "shakespeare": "ROMEO:",
    "tinystories": "Once upon a time",
    "text": "The",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sample from a trained GPT")
    parser.add_argument("--checkpoint", default="checkpoints/final.pt")
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--chat", action="store_true", help="interactive chat mode")
    parser.add_argument("--system", default="You are a helpful assistant.")
    return parser.parse_args()


def load_model(checkpoint: str, device: str = "cpu") -> tuple[GPT, object, dict]:
    path = Path(checkpoint)
    if not path.exists():
        raise SystemExit(f"checkpoint not found: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**ckpt["gpt_config"])
    model = GPT(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()

    tokenizer_path = ckpt.get("tokenizer")
    if tokenizer_path is None:
        dataset = ckpt.get("train_config", {}).get("dataset", "shakespeare")
        meta_path = Path("data") / f"{dataset}_meta.json"
        if meta_path.exists():
            tokenizer_path = json.loads(meta_path.read_text(encoding="utf-8"))["tokenizer"]
    if tokenizer_path is None:
        raise SystemExit("could not determine tokenizer path; pass --tokenizer")
    tokenizer = load_tokenizer(tokenizer_path)
    return model, tokenizer, ckpt


def generate_text(
    model: GPT,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    device: str,
    stop_ids: list[int] | None = None,
) -> str:
    ids = tokenizer.encode(prompt).ids
    if not ids:
        ids = [tokenizer.get_vocab()["<|endoftext|>"]]
    x = torch.tensor([ids], device=device)
    eos_id = tokenizer.get_vocab().get("<|endoftext|>")
    out = model.generate(
        x,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        eos_token_id=eos_id,
    )
    text = tokenizer.decode(out[0].tolist())
    if stop_ids:
        for stop in stop_ids:
            marker = tokenizer.decode([stop])
            text = text.split(marker)[0]
    return text


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    model, tokenizer, ckpt = load_model(args.checkpoint, args.device)
    dataset = ckpt.get("train_config", {}).get("dataset", "shakespeare")
    vocab = tokenizer.get_vocab()

    if args.chat:
        user_id = vocab.get("<|user|>")
        assistant_id = vocab.get("<|assistant|>")
        system_id = vocab.get("<|system|>")
        eos_id = vocab.get("<|endoftext|>")
        print("Chat mode. Type 'exit' or 'quit' to stop.")
        print("(This is a small base model; for good chat behavior run sft.py first.)")
        while True:
            try:
                message = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if message.lower() in {"exit", "quit"}:
                break
            prompt = (
                f"<|system|>\n{args.system}\n"
                f"<|user|>\n{message}\n"
                f"<|assistant|>\n"
            )
            text = generate_text(
                model,
                tokenizer,
                prompt,
                args.max_new_tokens,
                args.temperature,
                args.top_k,
                args.top_p,
                args.device,
                stop_ids=[i for i in (user_id, system_id, eos_id) if i is not None],
            )
            response = text[len(prompt) :] if text.startswith(prompt) else text
            print(f"\nAssistant: {response.strip()}")
        return

    prompt = args.prompt
    if prompt is None:
        prompt = DEFAULT_PROMPTS.get(dataset, "The")
    text = generate_text(
        model,
        tokenizer,
        prompt,
        args.max_new_tokens,
        args.temperature,
        args.top_k,
        args.top_p,
        args.device,
    )
    print(text)


if __name__ == "__main__":
    main()
