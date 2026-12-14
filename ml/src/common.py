"""Training, prediction, metrics and checkpoints shared by centralised and federated code."""
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from .dataset import EcgDataset

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
CKPT = Path(__file__).resolve().parents[1] / "checkpoints" / "resnet1d.pt"


def pos_weight(Y: np.ndarray) -> torch.Tensor:
    pos = Y.sum(0).clip(min=1)
    return torch.tensor(np.clip((len(Y) - pos) / pos, 1, 20), dtype=torch.float32)


def train_epochs(model: nn.Module, X, Y, epochs: int, lr: float = 1e-3, bs: int = 64, prox_mu: float = 0.0,
                 weights: Optional[torch.Tensor] = None, clip: Optional[float] = None) -> float:
    """Train on (X, Y). `prox_mu` > 0 adds the FedProx term toward the starting weights."""
    model.to(DEVICE).train()
    dl = DataLoader(EcgDataset(X, Y, augment=True), batch_size=bs, shuffle=True, drop_last=len(X) > bs)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(pos_weight(Y) if weights is None else weights).to(DEVICE))
    start = [p.detach().clone() for p in model.parameters()] if prox_mu else None
    last = 0.0
    for _ in range(epochs):
        tot, n = 0.0, 0
        for xb, yb in dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            loss = loss_fn(model(xb), yb)
            if start is not None:
                loss = loss + prox_mu / 2 * sum(((p - s) ** 2).sum() for p, s in zip(model.parameters(), start))
            opt.zero_grad()
            loss.backward()
            if clip:
                nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            tot, n = tot + loss.item() * len(xb), n + len(xb)
        last = tot / max(n, 1)
    return last


@torch.no_grad()
def predict(model: nn.Module, X, bs: int = 128) -> np.ndarray:
    model.to(DEVICE).eval()
    out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i: i + bs].astype(np.float32))[:, None].to(DEVICE)
        out.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0))


def best_thresholds(Y: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Per-class threshold that maximises F1 on the validation set."""
    ts = []
    for k in range(Y.shape[1]):
        grid = np.linspace(0.05, 0.95, 19)
        f = [f1_score(Y[:, k], P[:, k] >= t, zero_division=0) for t in grid]
        ts.append(grid[int(np.argmax(f))])
    return np.array(ts)


def metrics(Y: np.ndarray, P: np.ndarray, classes: List[str], thr: Optional[np.ndarray] = None) -> Dict:
    thr = np.full(Y.shape[1], 0.5) if thr is None else thr
    per, aucs = {}, []
    for k, c in enumerate(classes):
        if Y[:, k].min() == Y[:, k].max():
            per[c] = {"n_pos": int(Y[:, k].sum()), "auroc": None, "auprc": None, "f1": None}
            continue
        auc = float(roc_auc_score(Y[:, k], P[:, k]))
        aucs.append(auc)
        per[c] = {"n_pos": int(Y[:, k].sum()), "auroc": round(auc, 4),
                  "auprc": round(float(average_precision_score(Y[:, k], P[:, k])), 4),
                  "f1": round(float(f1_score(Y[:, k], P[:, k] >= thr[k], zero_division=0)), 4)}
    return {"macro_auroc": round(float(np.mean(aucs)), 4) if aucs else None, "per_class": per}


def save_ckpt(model: nn.Module, classes, width: int, how: str, extra: Optional[dict] = None, path: Path = CKPT):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "classes": list(map(str, classes)),
                "width": width, "trained": how, **(extra or {})}, path)
