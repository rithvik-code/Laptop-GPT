"""Memory-mapped token datasets and batch sampling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


class TokenDataset:
    """A flat array of token ids backed by a memmap.

    Each sample is `block_size` consecutive tokens; the target is the same
    window shifted by one.  This is the standard next-token-prediction setup.
    """

    def __init__(self, path: str | Path, block_size: int, dtype: np.dtype = np.uint16):
        self.path = Path(path)
        self.block_size = block_size
        self.data = np.memmap(self.path, dtype=dtype, mode="r")
        if len(self.data) <= block_size + 1:
            raise ValueError(
                f"{self.path} has {len(self.data)} tokens, need more than {block_size + 1}"
            )

    def __len__(self) -> int:
        return len(self.data)

    def get_batch(
        self, batch_size: int, device: str | torch.device = "cpu"
    ) -> tuple[torch.Tensor, torch.Tensor]:
        max_start = len(self.data) - self.block_size - 1
        starts = np.random.randint(0, max_start, size=batch_size)
        x = np.stack([self.data[i : i + self.block_size] for i in starts])
        y = np.stack([self.data[i + 1 : i + 1 + self.block_size] for i in starts])
        x_t = torch.from_numpy(x.astype(np.int64))
        y_t = torch.from_numpy(y.astype(np.int64))
        return x_t.to(device), y_t.to(device)
