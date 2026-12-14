"""FedAvg simulation: N hospitals, one process. Raw ECG never leaves a client's index set; only weights are averaged.

    python -m federated.fedavg_sim --data data/processed --clients 4 --rounds 20
    python -m federated.fedavg_sim --alpha 0.3                         # non-IID hospitals
    python -m federated.fedavg_sim --dp-clip 1.0 --dp-noise 0.5        # clipped + noised updates
    python -m federated.fedavg_sim --prox-mu 0.01                      # FedProx

The DP option clips each client's weight update to L2 norm `dp-clip` and adds Gaussian noise
to the average. It illustrates the accuracy/privacy trade-off; it does NOT give a formal
(epsilon, delta) guarantee, because no privacy accountant is run. For a real guarantee use
Opacus (DP-SGD) or Flower's differential-privacy wrappers.
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from src.common import CKPT, best_thresholds, metrics, predict, save_ckpt, train_epochs
from src.dataset import load_npz, split
from src.model import ResNet1D

from .partition import describe, dirichlet, iid


def flat(model):
    return torch.cat([p.detach().flatten().cpu() for p in model.state_dict().values() if p.dtype.is_floating_point])


def average(states, sizes, global_state, clip=None, noise=0.0, rng=None):
    """Weighted mean of client states, optionally with clipped deltas and Gaussian noise."""
    w = np.array(sizes, dtype=float) / sum(sizes)
    new = copy.deepcopy(global_state)
    for k, v in new.items():
        if not v.dtype.is_floating_point:
            continue
        delta = [s[k].cpu() - global_state[k].cpu() for s in states]
        new[k] = global_state[k].cpu() + sum(float(wi) * d for wi, d in zip(w, delta))
    if clip is None:
        return new
    # clip whole-model deltas
    deltas = []
    for s in states:
        d = {k: s[k].cpu() - global_state[k].cpu() for k in s if s[k].dtype.is_floating_point}
        norm = torch.sqrt(sum((x ** 2).sum() for x in d.values()))
        f = min(1.0, clip / (float(norm) + 1e-12))
        deltas.append({k: x * f for k, x in d.items()})
    for k in deltas[0]:
        agg = sum(float(wi) * d[k] for wi, d in zip(w, deltas))
        sigma = noise * clip / len(states)
        agg = agg + torch.randn_like(agg, generator=rng) * sigma if noise > 0 else agg
        new[k] = global_state[k].cpu() + agg
    return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--clients", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--alpha", type=float, default=0.0, help="Dirichlet alpha for non-IID split; 0 = IID")
    ap.add_argument("--prox-mu", type=float, default=0.0)
    ap.add_argument("--dp-clip", type=float, default=0.0)
    ap.add_argument("--dp-noise", type=float, default=0.0)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", action="store_true", help="also write the final model to checkpoints/resnet1d.pt")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed)
    d = load_npz(args.data)
    classes = [str(c) for c in d["classes"]]
    tr, va, te = split(d)
    X, Y, pat = d["X"], d["Y"], d["patient"]

    idx_tr = np.where(tr)[0]
    local = iid(pat[idx_tr], args.clients, args.seed) if args.alpha <= 0 else dirichlet(pat[idx_tr], Y[idx_tr], args.clients, args.alpha, args.seed)
    parts = [idx_tr[p] for p in local]
    print(f"{args.clients} simulated hospitals ({'IID' if args.alpha <= 0 else f'non-IID alpha={args.alpha}'}):")
    print(describe(Y, parts, classes))

    g = ResNet1D(len(classes), args.width)
    best, best_state, hist = -1.0, None, []
    for r in range(1, args.rounds + 1):
        gs = copy.deepcopy(g.state_dict())
        states, sizes = [], []
        for p in parts:
            if len(p) == 0:
                continue
            m = ResNet1D(len(classes), args.width)
            m.load_state_dict(gs)
            train_epochs(m, X[p], Y[p], epochs=args.local_epochs, prox_mu=args.prox_mu)
            states.append({k: v.detach().cpu() for k, v in m.state_dict().items()})
            sizes.append(len(p))
        g.load_state_dict(average(states, sizes, gs, args.dp_clip or None, args.dp_noise, rng))
        score = metrics(Y[va], predict(g, X[va]), classes)["macro_auroc"] or 0.0
        hist.append(score)
        print(f"round {r:3d}  val macro-AUROC {score:.4f}")
        if score > best:
            best, best_state = score, copy.deepcopy(g.state_dict())
    g.load_state_dict(best_state)

    thr = best_thresholds(Y[va], predict(g, X[va]))
    test = metrics(Y[te], predict(g, X[te]), classes, thr)
    name = args.tag or f"fedavg_c{args.clients}" + (f"_a{args.alpha}" if args.alpha > 0 else "_iid") \
        + (f"_dp{args.dp_noise}" if args.dp_clip else "") + (f"_prox{args.prox_mu}" if args.prox_mu else "")
    rep = Path("reports")
    rep.mkdir(exist_ok=True)
    (rep / f"{name}.json").write_text(json.dumps({"args": vars(args), "val_curve": hist, "test": test}, indent=2))
    print(f"\nTEST macro-AUROC ({name}): {test['macro_auroc']}   (saved reports/{name}.json)")
    if args.save:
        save_ckpt(g, classes, args.width, f"federated ({name})", {"thresholds": thr.tolist()}, CKPT)
        print("Saved", CKPT)


if __name__ == "__main__":
    main()
