"""Small synthetic dataset in the same format as prepare_ptbxl, to test the pipeline offline.

    python -m src.make_synthetic --n 1500
The numbers it gives are meaningless for your report: use PTB-XL for real results.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))
from app.synthetic import EcgGenerator  # noqa: E402

from .preprocess import to_model_input  # noqa: E402

CLASSES = ["normal", "af", "pvc", "brady", "lqt"]
HR_RANGE = {"normal": (55, 100), "af": (80, 150), "pvc": (55, 100), "brady": (36, 49), "lqt": (55, 90)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500, help="windows in total")
    ap.add_argument("--out", default="data/synthetic")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    X, Y, fold, patient = [], [], [], []
    for i in range(args.n):
        c = CLASSES[i % len(CLASSES)]
        lo, hi = HR_RANGE[c]
        g = EcgGenerator(c, float(rng.uniform(lo, hi)), fs=250, seed=i, noise=float(rng.uniform(0.005, 0.05)))
        g.chunk(2.0)
        X.append(to_model_input(g.chunk(10.0), 250))
        y = np.zeros(len(CLASSES), np.float32)
        y[CLASSES.index(c)] = 1
        Y.append(y)
        fold.append(i // len(CLASSES) % 10 + 1)  # folds independent of class
        patient.append(i)  # every window is its own "patient" here
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "synthetic.npz", X=np.stack(X), Y=np.stack(Y), fold=np.array(fold),
                        patient=np.array(patient), classes=np.array(CLASSES))
    print("Saved", out / "synthetic.npz")


if __name__ == "__main__":
    main()
