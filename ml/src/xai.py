"""Grad-CAM for 1-D ECG models.

gradcam() is also imported by the backend to shade the live ECG strip.
CLI: save a report figure of test examples with the attribution overlaid.

    python -m src.xai --data data/processed --cls af --n 4
"""
import argparse
from pathlib import Path

import numpy as np
import torch


def gradcam(model, x: torch.Tensor, target: int) -> np.ndarray:
    """x: (1, 1, T). Returns attribution in [0, 1] with one value per feature-map step
    (callers interpolate it to the signal length)."""
    model.eval()
    acts = []
    h = model.layers.register_forward_hook(lambda m, i, o: acts.append(o))
    try:
        with torch.enable_grad():
            x = x.clone().requires_grad_(True)
            logits = model(x)
            a = acts[0]
            grad = torch.autograd.grad(logits[0, target], a)[0]
    finally:
        h.remove()
    w = grad.mean(-1, keepdim=True)                      # channel importance
    cam = torch.relu((w * a).sum(1))[0].detach().numpy()  # (L,)
    cam = cam - cam.min()
    return cam / (cam.max() + 1e-8)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .common import CKPT, predict
    from .dataset import load_npz, split
    from .model import ResNet1D

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--ckpt", default=str(CKPT))
    ap.add_argument("--cls", default="af")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    classes = ck["classes"]
    k = classes.index(args.cls)
    model = ResNet1D(len(classes), ck["width"])
    model.load_state_dict(ck["state_dict"])
    d = load_npz(args.data)
    te = np.where(split(d)[2] & (d["Y"][:, k] == 1))[0]
    if len(te) == 0:
        raise SystemExit(f"No test examples of class {args.cls}")
    te = te[: args.n]
    P = predict(model, d["X"][te])

    fig, axes = plt.subplots(len(te), 1, figsize=(10, 2.2 * len(te)), squeeze=False)
    t = np.arange(d["X"].shape[1]) / 250
    for ax, i, p in zip(axes[:, 0], te, P):
        x = d["X"][i]
        cam = gradcam(model, torch.from_numpy(x)[None, None], k)
        cam = np.interp(np.linspace(0, 1, len(x)), np.linspace(0, 1, len(cam)), cam)
        ax.plot(t, x, "k", lw=0.8)
        ax.fill_between(t, x.min(), x.max(), where=cam > 0.5, color="red", alpha=0.25 * 1, lw=0)
        ax.imshow(cam[None], extent=[0, t[-1], x.min(), x.max()], aspect="auto", cmap="Reds", alpha=0.35)
        ax.set_title(f"{args.cls}: model probability {p[k]:.2f}", fontsize=9, loc="left")
        ax.set_yticks([])
    axes[-1, 0].set_xlabel("seconds")
    fig.tight_layout()
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    fig.savefig(out / f"gradcam_{args.cls}.png", dpi=160)
    print("Saved", out / f"gradcam_{args.cls}.png")


if __name__ == "__main__":
    main()
