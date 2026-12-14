"""Split a dataset across simulated hospitals. Splits by PATIENT so no patient appears at two sites."""
from typing import List

import numpy as np


def iid(patients: np.ndarray, n_clients: int, seed: int = 0) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    uniq = rng.permutation(np.unique(patients))
    groups = np.array_split(uniq, n_clients)
    return [np.where(np.isin(patients, g))[0] for g in groups]


def dirichlet(patients: np.ndarray, Y: np.ndarray, n_clients: int, alpha: float, seed: int = 0) -> List[np.ndarray]:
    """Label-skewed (non-IID) split. Small alpha (0.1-0.5) = each hospital sees mostly a few conditions."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(patients)
    first = {p: np.where(patients == p)[0] for p in uniq}
    main_class = np.array([Y[first[p][0]].argmax() for p in uniq])
    buckets: List[list] = [[] for _ in range(n_clients)]
    for c in np.unique(main_class):
        pats = rng.permutation(uniq[main_class == c])
        share = rng.dirichlet([alpha] * n_clients)
        cuts = (np.cumsum(share) * len(pats)).astype(int)[:-1]
        for i, chunk in enumerate(np.split(pats, cuts)):
            buckets[i].extend(chunk.tolist())
    return [np.where(np.isin(patients, b))[0] for b in buckets]


def describe(Y: np.ndarray, parts: List[np.ndarray], classes: List[str]) -> str:
    rows = [f"  site {i}: n={len(p):5d}  " + "  ".join(f"{c}={int(Y[p][:, k].sum())}" for k, c in enumerate(classes))
            for i, p in enumerate(parts)]
    return "\n".join(rows)
