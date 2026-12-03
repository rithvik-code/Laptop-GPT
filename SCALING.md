# Scaling beyond the laptop

This document is the bridge from Track A (this repo, CPU, ~14M params) to
Track B (a GPT-2-class model) and Track D (a 2026-style mixture-of-experts
model). It is a practical recipe, not a promise that a small team can match a
frontier lab.

## What changes and what doesn't

The model code in `gpt/model.py` already uses the modern building blocks:
RMSNorm, RoPE, grouped-query attention, SwiGLU, tied embeddings. Scaling up is
mostly a matter of:

1. **Size** — more layers, wider residual stream, longer context.
2. **Data** — billions of tokens instead of millions, with deduplication and
   quality filtering.
3. **Parallelism** — FSDP/ZeRO sharding, mixed precision, FlashAttention.
4. **Post-training** — SFT, preference optimization, and RL with verifiable
   rewards.

## Compute arithmetic

Training compute is approximately:

```
FLOPs ≈ 6 × N × D
```

where `N` is parameters and `D` is training tokens. GPU-hours are:

```
GPU-hours = FLOPs / (peak_FLOPs_per_GPU × MFU × 3600)
```

Use 30–40% MFU for planning. On an H100 (989 TFLOPS dense BF16), that is about
`1.1–1.4 × 10^18` useful FLOPs per GPU-hour.

| Model | Tokens | H100-hours | Approx. cost at $2–4/hr |
|---|---|---|---|
| 125M | 2.5B | ~1.3 | $5–$10 |
| 350M | 30B | ~44 | $100–$180 |
| 1B | 20B | ~85–112 | $250–$450 |
| 3B | 60B | ~758 | $2,000–$3,500 |
| 7B | 140B | ~4,100 | $10,000–$18,000 |
| 7B | 1T | ~29,000 | $60,000–$115,000 |
| 70B | 1.4T | ~413,000–550,000 | $1.4M–$2.2M |

Real budgets add 1.5–3× for ablations, restarts, evaluation, and data work.
Frontier models are in the $100M–$1B+ range and are not reproducible by an
individual.

Current rental prices (late 2026) are roughly: RTX 4090 $0.34/hr, A100 80GB
$0.87/hr, H100 $1.74–$2.16/hr on marketplaces, with spot discounts of 30–80%.

## Track B — GPT-2 class in the cloud (~$50–$400)

**Target:** 124M–350M dense parameters, 2.5B–10B tokens, 1024-token context.

**Model config (example):**

```python
GPTConfig(
    vocab_size=50304,
    block_size=1024,
    n_layer=12,
    n_head=12,
    n_kv_head=12,
    n_embd=768,
    tie_weights=True,
)
```

**Data:**
- [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
- [DCLM](https://huggingface.co/datasets/mlfoundations/dclm-baseline-1.0)
- [ClimbMix](https://huggingface.co/datasets/nvidia/ClimbMix) (used by nanochat)
- [Dolma](https://huggingface.co/datasets/allenai/dolma) for a mixed corpus

**Stack:**
- PyTorch + FSDP2 (or DeepSpeed ZeRO-3) for multi-GPU
- `torch.compile`, FlashAttention-2/3, BF16 (FP8 on Hopper/Blackwell)
- AdamW or Muon; WSD (warmup–stable–decay) LR schedule
- Gradient checkpointing for long context

**Reference:** Karpathy's [nanochat](https://github.com/karpathy/nanochat)
trains a GPT-2-grade model in ~2 hours on 8×H100 (~$48 on demand, ~$15 spot)
and includes tokenizer, pretraining, SFT, and a chat CLI.

## Track D — 2026-style MoE (~$1K–$20K)

**Target:** 0.5–2B total parameters, 100–300M active per token, 20–100B
tokens. This mirrors the design language of DeepSeek-V3/V4, Qwen3.x, Llama 4,
and Kimi, not their scale.

**Architecture changes:**

| Component | Dense (Track B) | MoE (Track D) |
|---|---|---|
| Feed-forward | one SwiGLU | shared expert + `E` routed experts, top-`k` |
| Routing | none | learned router, load balancing |
| Attention | GQA | GQA or MLA / compressed attention |
| Objective | next token | next token + optional multi-token prediction |
| Precision | BF16 | BF16/FP8 |

**MoE notes:**
- Use a shared expert plus 8–64 routed experts; top-2 routing is a good start.
- Prefer auxiliary-loss-free balancing (per-expert bias adjusted each step) to
  avoid hurting the language-modeling objective.
- Group experts to limit all-to-all communication during training.
- Total parameters set memory; active parameters set compute. Budget VRAM for
  the total, FLOPs for the active set.

**Data and post-training:**
- Pretrain on a filtered web mix (FineWeb-Edu/DCLM/ClimbMix) plus code and math.
- SFT on Tulu 3 / OpenHermes-style instruction data.
- DPO/ORPO on preference pairs (UltraFeedback and similar).
- RLVR with GRPO on math and code tasks with automatic verifiers.
- Evaluate on MMLU, GSM8K, HumanEval, ARC, HellaSwag, and a held-out loss.

**Serving:**
- vLLM or SGLang for throughput; llama.cpp/GGUF for local quantized inference.
- MoE models need all experts resident, so size the GPU pool by total
  parameters, not active parameters.

## Full pipeline checklist

- [ ] Corpus selection and licensing review
- [ ] Deduplication (MinHash/SimHash) and quality filtering
- [ ] PII scrubbing and safety filtering
- [ ] Tokenizer training and evaluation (fertility, coverage)
- [ ] Small-scale ablations (100M–300M params) before the big run
- [ ] Pretraining with resumable checkpoints and frequent validation
- [ ] SFT, then preference optimization, then RLVR
- [ ] Held-out evaluation and decontamination
- [ ] Safety evaluation and red-teaming
- [ ] Serving, monitoring, and rollback plan

## Honest expectations

- A 1B model trained on 20B tokens is a useful research artifact, not a
  frontier assistant.
- Most of the quality gap at small scale comes from **data** and
  **post-training**, not architecture tweaks.
- The gap to Opus/Fable-class systems is roughly 3–4 orders of magnitude in
  compute, plus proprietary data and alignment work.
