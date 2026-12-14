"""Test-set metrics, confusion counts and ROC curves for the saved checkpoint.

    python -m src.evaluate --data data/processed [--ckpt checkpoints/resnet1d.pt]
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
from sklearn.metrics import roc_curve

from .common import CKPT, metrics, predict
from .dataset import load_npz, split
from .model import ResNet1D

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--ckpt", default=str(CKPT))
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    classes = ck["classes"]
    model = ResNet1D(len(classes), ck["width"])
    model.load_state_dict(ck["state_dict"])
    d = load_npz(args.data)
    te = split(d)[2]
    Y, P = d["Y"][te], predict(model, d["X"][te])
    thr = np.array(ck.get("thresholds", [0.5] * len(classes)))
    m = metrics(Y, P, classes, thr)

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    (out / "evaluation.json").write_text(json.dumps(m, indent=2))
    print(f"macro-AUROC {m['macro_auroc']}")
    for c, v in m["per_class"].items():
        print(f"  {c:7s} n+={v['n_pos']:5d}  AUROC {v['auroc']}  AUPRC {v['auprc']}  F1 {v['f1']}")
    print("\nConfusion counts per class (threshold from validation):")
    for k, c in enumerate(classes):
        pred = P[:, k] >= thr[k]
        tp, fp = int((pred & (Y[:, k] == 1)).sum()), int((pred & (Y[:, k] == 0)).sum())
        fn, tn = int((~pred & (Y[:, k] == 1)).sum()), int((~pred & (Y[:, k] == 0)).sum())
        print(f"  {c:7s} TP {tp:5d}  FP {fp:5d}  FN {fn:5d}  TN {tn:5d}")

    fig, ax = plt.subplots(figsize=(5.5, 5))
    for k, c in enumerate(classes):
        if Y[:, k].min() != Y[:, k].max():
            fpr, tpr, _ = roc_curve(Y[:, k], P[:, k])
            ax.plot(fpr, tpr, label=f"{c} (AUROC {m['per_class'][c]['auroc']:.2f})")
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC, test set")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "roc.png", dpi=160)
    print("Saved", out / "roc.png")


if __name__ == "__main__":
    main()
