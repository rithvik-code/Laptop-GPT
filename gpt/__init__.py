"""A minimal GPT trained from scratch on a laptop CPU.

The package is intentionally small and readable:
    config.py     - model / training configuration and presets
    tokenizer.py  - BPE tokenizer training and encoding helpers
    data.py       - memory-mapped token dataset and batching
    model.py      - decoder-only transformer (RMSNorm, RoPE, GQA, SwiGLU)
    train.py      - pretraining loop with checkpointing and evaluation
    sample.py     - text generation / chat CLI
    sft.py        - optional supervised fine-tuning for chat
"""

__version__ = "0.1.0"
