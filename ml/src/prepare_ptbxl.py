"""PTB-XL -> single-lead (II) 250 Hz 10 s windows with 5 rhythm labels.

    python -m src.prepare_ptbxl --ptbxl data/ptb-xl-1.0.3 --out data/processed
"""
import argparse
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from tqdm import tqdm

from .preprocess import to_model_input

CLASSES = ["normal", "af", "pvc", "brady", "lqt"]
CODE_TO_CLASS = {"NORM": "normal", "AFIB": "af", "AFLT": "af", "PVC": "pvc", "SBRAD": "brady", "LNGQT": "lqt"}
MIN_LIKELIHOOD = 50  # SCP likelihood (0-100) required for a code to count


def labels_for(scp: dict) -> np.ndarray:
    y = np.zeros(len(CLASSES), dtype=np.float32)
    for code, lik in scp.items():
        c = CODE_TO_CLASS.get(code)
        if c and lik >= MIN_LIKELIHOOD:
            y[CLASSES.index(c)] = 1
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ptbxl", required=True, help="PTB-XL folder containing ptbxl_database.csv")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--hz", type=int, choices=[100, 500], default=500, help="which PTB-XL copy to read")
    ap.add_argument("--limit", type=int, default=0, help="only process N records (quick test)")
    args = ap.parse_args()

    root = Path(args.ptbxl)
    df = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id")
    df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)
    Y = np.stack([labels_for(s) for s in df["scp_codes"]])
    keep = Y.sum(1) > 0  # drop records with none of our five labels
    df, Y = df[keep], Y[keep]
    if args.limit:
        df, Y = df.iloc[: args.limit], Y[: args.limit]
    print(f"{len(df)} records kept. Class counts:", dict(zip(CLASSES, Y.sum(0).astype(int))))

    col = "filename_hr" if args.hz == 500 else "filename_lr"
    X, ok = [], []
    for i, rel in enumerate(tqdm(df[col])):
        try:
            rec = wfdb.rdrecord(str(root / rel))
            lead = rec.sig_name.index("II")
            X.append(to_model_input(rec.p_signal[:, lead], rec.fs))
            ok.append(i)
        except Exception as e:
            print("skip", rel, e)
    ok = np.array(ok)
    X, Y, df = np.stack(X), Y[ok], df.iloc[ok]

    fold = df["strat_fold"].to_numpy()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "ptbxl_leadII.npz", X=X, Y=Y, fold=fold, patient=df["patient_id"].to_numpy(),
                        classes=np.array(CLASSES))
    print("Saved", out / "ptbxl_leadII.npz", X.shape)


if __name__ == "__main__":
    main()
