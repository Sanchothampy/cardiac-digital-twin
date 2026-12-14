from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


def load_npz(path: str) -> dict:
    """`path` may be an .npz file or a folder holding exactly one."""
    p = Path(path)
    if p.is_dir():
        files = sorted(p.glob("*.npz"))
        if not files:
            raise FileNotFoundError(f"No .npz in {p}. Run src.prepare_ptbxl or src.make_synthetic first.")
        p = files[0]
    d = np.load(p, allow_pickle=False)
    return {k: d[k] for k in d.files}


def split(d: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """PTB-XL convention: folds 1-8 train, 9 validation, 10 test."""
    f = d["fold"]
    return f <= 8, f == 9, f == 10


class EcgDataset(Dataset):
    def __init__(self, X: np.ndarray, Y: np.ndarray, augment: bool = False):
        self.X, self.Y, self.augment = X, Y, augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = self.X[i].copy()
        if self.augment:
            x = x * np.random.uniform(0.8, 1.2)                  # amplitude
            x = np.roll(x, np.random.randint(-250, 250))        # time shift
            x = x + np.random.normal(0, 0.03, x.shape)          # sensor noise
            n = len(x)
            t = np.arange(n) / 250
            x = x + 0.1 * np.sin(2 * np.pi * np.random.uniform(0.1, 0.4) * t + np.random.uniform(0, 6.28))  # wander
        return torch.from_numpy(x.astype(np.float32))[None], torch.from_numpy(self.Y[i].astype(np.float32))
