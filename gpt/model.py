"""A compact decoder-only transformer.

Design choices (matching modern open models such as Llama / Qwen):
    * pre-norm RMSNorm
    * rotary positional embeddings (RoPE)
    * grouped-query attention (GQA) via PyTorch SDPA
    * SwiGLU feed-forward network
    * optional tied input/output embeddings

The model is small enough to train on a CPU, but the code paths are the same
ones used at larger scales, so it is a faithful starting point.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import GPTConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def build_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cos/sin tables of shape (seq_len, head_dim // 2)."""
    inv_freq = 1.0 / (
        theta
        ** (
            torch.arange(0, head_dim, 2, device=device, dtype=torch.float32)
            / head_dim
        )
    )
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Rotate pairs of features. x: (B, H, T, D); cos/sin: (T, D/2)."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    o1 = x1 * cos - x2 * sin
    o2 = x1 * sin + x2 * cos
    return torch.stack((o1, o2), dim=-1).flatten(-2)


# Set while `capture_attention` runs: one 2-D attention matrix per layer, real
# softmax weights from this forward pass (not a reconstruction).
_CAPTURE: list | None = None


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        if cfg.n_embd % cfg.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if cfg.n_head % cfg.n_kv_head != 0:
            raise ValueError("n_head must be divisible by n_kv_head")

        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.dropout = cfg.dropout

        self.q_proj = nn.Linear(cfg.n_embd, cfg.n_head * self.head_dim, bias=cfg.bias)
        self.k_proj = nn.Linear(cfg.n_embd, cfg.n_kv_head * self.head_dim, bias=cfg.bias)
        self.v_proj = nn.Linear(cfg.n_embd, cfg.n_kv_head * self.head_dim, bias=cfg.bias)
        self.o_proj = nn.Linear(cfg.n_head * self.head_dim, cfg.n_embd, bias=cfg.bias)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        b, t, c = x.shape
        q = self.q_proj(x).view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv_head, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if self.n_kv_head != self.n_head:
            repeat = self.n_head // self.n_kv_head
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)

        if _CAPTURE is not None:
            # Same math as F.scaled_dot_product_attention above, kept eager only
            # so the weights exist to look at. Averages over the query heads.
            with torch.no_grad():
                scores = (q @ k.transpose(-2, -1)) * (self.head_dim**-0.5)
                size = scores.shape[-1]
                mask = torch.ones(size, size, dtype=torch.bool, device=scores.device).tril()
                scores = scores.masked_fill(~mask, float("-inf"))
                _CAPTURE.append(scores.softmax(dim=-1).mean(dim=1)[0].to(torch.float32))

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.o_proj(y)


class SwiGLU(nn.Module):
    """Gated feed-forward network used by Llama-style models."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        hidden = int(8 * cfg.n_embd / 3)
        hidden = 64 * ((hidden + 63) // 64)
        self.w1 = nn.Linear(cfg.n_embd, hidden, bias=cfg.bias)  # gate
        self.w3 = nn.Linear(cfg.n_embd, hidden, bias=cfg.bias)  # up
        self.w2 = nn.Linear(hidden, cfg.n_embd, bias=cfg.bias)  # down

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.n_embd)
        self.mlp = SwiGLU(cfg)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        x = x + self.dropout(self.attn(self.norm1(x), cos, sin))
        x = x + self.dropout(self.mlp(self.norm2(x)))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.norm_f = RMSNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        # Non-persistent buffers: rebuilt on load, never saved in checkpoints.
        self.register_buffer(
            "rope_cos", torch.zeros(cfg.block_size, cfg.head_dim // 2), persistent=False
        )
        self.register_buffer(
            "rope_sin", torch.zeros(cfg.block_size, cfg.head_dim // 2), persistent=False
        )
        cos, sin = build_rope_cache(cfg.block_size, cfg.head_dim)
        self.rope_cos.copy_(cos)
        self.rope_sin.copy_(sin)

        self.apply(self._init_weights)
        # GPT-2 style scaled init for residual projections.
        for name, param in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("w2.weight"):
                nn.init.normal_(param, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        b, t = idx.shape
        if t > self.cfg.block_size:
            raise ValueError(f"sequence length {t} exceeds block size {self.cfg.block_size}")

        cos = self.rope_cos[:t]
        sin = self.rope_sin[:t]

        x = self.drop(self.tok_emb(idx))
        for block in self.blocks:
            x = block(x, cos, sin)
        x = self.norm_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,
            )
        return logits, loss

    def num_params(self, non_embedding: bool = True) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.tok_emb.weight.numel()
        return n

    def configure_optimizers(
        self, weight_decay: float, lr: float, betas: tuple[float, float]
    ) -> torch.optim.Optimizer:
        decay: list[nn.Parameter] = []
        no_decay: list[nn.Parameter] = []
        for _, param in self.named_parameters():
            if not param.requires_grad:
                continue
            (decay if param.dim() >= 2 else no_decay).append(param)
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(groups, lr=lr, betas=betas)

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int | None = 50,
        top_p: float | None = 0.95,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        """Autoregressive sampling. idx: (B, T) token ids."""
        was_training = self.training
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-6)

            if top_k is not None and top_k > 0:
                k = min(top_k, logits.size(-1))
                values, _ = torch.topk(logits, k)
                logits = torch.where(
                    logits < values[:, [-1]], torch.full_like(logits, -float("inf")), logits
                )

            if top_p is not None and 0.0 < top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                probs = F.softmax(sorted_logits, dim=-1)
                cumulative = probs.cumsum(dim=-1)
                remove = cumulative - probs > top_p
                sorted_logits = sorted_logits.masked_fill(remove, -float("inf"))
                logits = torch.full_like(logits, -float("inf")).scatter(
                    1, sorted_indices, sorted_logits
                )

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
            if eos_token_id is not None and bool((next_id == eos_token_id).all()):
                break

        if was_training:
            self.train()
        return idx

    def generate_stream(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int | None = 50,
        top_p: float | None = 0.95,
        eos_token_id: int | None = None,
    ):
        """Yield one sampled token id at a time (batch size 1)."""
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                for _ in range(max_new_tokens):
                    idx_cond = idx[:, -self.cfg.block_size :]
                    logits, _ = self(idx_cond)
                    logits = logits[:, -1, :] / max(temperature, 1e-6)

                    if top_k is not None and top_k > 0:
                        k = min(top_k, logits.size(-1))
                        values, _ = torch.topk(logits, k)
                        logits = torch.where(
                            logits < values[:, [-1]],
                            torch.full_like(logits, -float("inf")),
                            logits,
                        )

                    if top_p is not None and 0.0 < top_p < 1.0:
                        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                        probs = F.softmax(sorted_logits, dim=-1)
                        cumulative = probs.cumsum(dim=-1)
                        remove = cumulative - probs > top_p
                        sorted_logits = sorted_logits.masked_fill(remove, -float("inf"))
                        logits = torch.full_like(logits, -float("inf")).scatter(
                            1, sorted_indices, sorted_logits
                        )

                    probs = F.softmax(logits, dim=-1)
                    next_id = torch.multinomial(probs, num_samples=1)
                    idx = torch.cat((idx, next_id), dim=1)
                    token = int(next_id.item())
                    yield token
                    if eos_token_id is not None and token == eos_token_id:
                        break
        finally:
            if was_training:
                self.train()


def capture_attention(model: "GPT", ids: list[int]) -> list:
    """Return real attention weights: one (t, t) matrix per layer, mean over heads.

    Runs a single forward pass with the capture list armed, so the matrices are
    the model's own softmax outputs rather than a reconstruction after the fact.
    """
    global _CAPTURE
    _CAPTURE = []
    try:
        with torch.no_grad():
            model(torch.tensor([ids], dtype=torch.long))
        return list(_CAPTURE)
    finally:
        _CAPTURE = None
