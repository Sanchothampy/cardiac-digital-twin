"""Flower client = one hospital. Loads only its own share of the data.

    python -m federated.flower_client --cid 0 --clients 4 --data data/processed
In a real deployment each hospital runs this on its own machine with its own data folder.
"""
import argparse

import flwr as fl
import numpy as np

from src.common import train_epochs
from src.dataset import load_npz, split
from src.model import ResNet1D

from .flower_server import get_params, set_params
from .partition import dirichlet, iid


class Hospital(fl.client.NumPyClient):
    def __init__(self, X, Y, n_classes, width, epochs):
        self.X, self.Y, self.epochs = X, Y, epochs
        self.model = ResNet1D(n_classes, width)

    def get_parameters(self, config):
        return get_params(self.model)

    def fit(self, parameters, config):
        set_params(self.model, parameters)
        train_epochs(self.model, self.X, self.Y, epochs=self.epochs)
        return get_params(self.model), len(self.X), {}

    def evaluate(self, parameters, config):
        return 0.0, len(self.X), {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cid", type=int, required=True)
    ap.add_argument("--clients", type=int, default=4)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--server", default="127.0.0.1:8080")
    ap.add_argument("--alpha", type=float, default=0.0)
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--width", type=int, default=32)
    args = ap.parse_args()

    d = load_npz(args.data)
    tr = split(d)[0]
    idx = np.where(tr)[0]
    parts = iid(d["patient"][idx], args.clients) if args.alpha <= 0 else dirichlet(d["patient"][idx], d["Y"][idx], args.clients, args.alpha)
    mine = idx[parts[args.cid]]
    print(f"[hospital {args.cid}] {len(mine)} local records")
    c = Hospital(d["X"][mine], d["Y"][mine], len(d["classes"]), args.width, args.local_epochs)
    fl.client.start_numpy_client(server_address=args.server, client=c)


if __name__ == "__main__":
    main()
