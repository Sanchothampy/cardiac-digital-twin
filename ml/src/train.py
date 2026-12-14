"""Centralised training baseline.

    python -m src.train --data data/processed --epochs 30
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np

from .common import CKPT, best_thresholds, metrics, predict, save_ckpt, train_epochs
from .dataset import load_npz, split
from .model import ResNet1D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default=str(CKPT))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    d = load_npz(args.data)
    classes = [str(c) for c in d["classes"]]
    tr, va, te = split(d)
    X, Y = d["X"], d["Y"]
    print(f"train {tr.sum()}  val {va.sum()}  test {te.sum()}  classes {classes}")

    model = ResNet1D(len(classes), args.width)
    best, best_state = -1.0, None
    for ep in range(1, args.epochs + 1):
        loss = train_epochs(model, X[tr], Y[tr], epochs=1, lr=args.lr)
        m = metrics(Y[va], predict(model, X[va]), classes)
        score = m["macro_auroc"] or 0.0
        print(f"epoch {ep:3d}  loss {loss:.4f}  val macro-AUROC {score:.4f}")
        if score > best:
            best, best_state = score, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)

    thr = best_thresholds(Y[va], predict(model, X[va]))
    test = metrics(Y[te], predict(model, X[te]), classes, thr)
    print("TEST macro-AUROC", test["macro_auroc"])
    save_ckpt(model, classes, args.width, "centralised", {"thresholds": thr.tolist()}, Path(args.out))
    rep = Path("reports")
    rep.mkdir(exist_ok=True)
    (rep / "centralised_test.json").write_text(json.dumps(test, indent=2))
    print("Saved", args.out)


if __name__ == "__main__":
    main()
