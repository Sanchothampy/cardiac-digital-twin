"""Flower server: FedAvg with a global validation score each round.

    python -m federated.flower_server --data data/processed --rounds 10 --clients 4
Start the clients with flower_client.py (or run_flower.sh to launch everything).
"""
import argparse
from collections import OrderedDict

import flwr as fl
import numpy as np
import torch

from src.common import CKPT, metrics, predict, save_ckpt
from src.dataset import load_npz, split
from src.model import ResNet1D


def get_params(model):
    return [v.cpu().numpy() for v in model.state_dict().values()]


def set_params(model, params):
    keys = model.state_dict().keys()
    model.load_state_dict(OrderedDict({k: torch.tensor(v) for k, v in zip(keys, params)}), strict=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--clients", type=int, default=4)
    ap.add_argument("--address", default="0.0.0.0:8080")
    ap.add_argument("--width", type=int, default=32)
    args = ap.parse_args()

    d = load_npz(args.data)
    classes = [str(c) for c in d["classes"]]
    va = split(d)[1]
    Xv, Yv = d["X"][va], d["Y"][va]
    model = ResNet1D(len(classes), args.width)
    best = {"auc": -1.0}

    def evaluate(rnd, parameters, config):
        set_params(model, parameters)
        auc = metrics(Yv, predict(model, Xv), classes)["macro_auroc"] or 0.0
        print(f"[server] round {rnd}: val macro-AUROC {auc:.4f}")
        if auc > best["auc"]:
            best["auc"] = auc
            save_ckpt(model, classes, args.width, "federated (Flower FedAvg)", path=CKPT)
        return 1 - auc, {"macro_auroc": auc}

    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0, fraction_evaluate=0.0, min_fit_clients=args.clients, min_available_clients=args.clients,
        initial_parameters=fl.common.ndarrays_to_parameters(get_params(model)), evaluate_fn=evaluate)
    fl.server.start_server(server_address=args.address, config=fl.server.ServerConfig(num_rounds=args.rounds),
                           strategy=strategy)
    print(f"Done. Best val macro-AUROC {best['auc']:.4f}. Checkpoint: {CKPT}")


if __name__ == "__main__":
    main()
