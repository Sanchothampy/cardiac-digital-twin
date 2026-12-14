"""Synthetic single-lead ECG (Gaussian P-QRS-T model) for demos and tests.

Rhythms: normal, af (irregular R-R, no P, fibrillatory baseline), pvc (early wide
beats + compensatory pause), brady (slow sinus), lqt (late T wave).
Not a physiological simulator: use real data (PTB-XL, MIT-BIH) for evaluation.
"""
import math
from typing import List, Tuple

import numpy as np


def _g(t, c, w, a):
    return a * np.exp(-((t - c) ** 2) / (2 * w * w))


class EcgGenerator:
    def __init__(self, rhythm: str = "normal", hr: float = 70, fs: int = 250, seed: int = 0, noise: float = 0.01):
        self.rhythm, self.hr, self.fs, self.noise = rhythm, hr, fs, noise
        self.rng = np.random.default_rng(seed)
        self.t = 0.0
        self.beats: List[Tuple[float, float, str]] = []  # (time of R, preceding RR, type)
        self._since_pvc = 0

    def _next_rr(self) -> Tuple[float, str]:
        rr0 = 60.0 / max(30.0, self.hr)
        last_t = self.beats[-1][0] if self.beats else 0.0
        rr = rr0 * (1 + 0.03 * math.sin(last_t / 4) + (self.rng.random() - 0.5) * 0.03)
        typ = "n"
        if self.rhythm == "af":
            rr = rr0 * (0.62 + self.rng.random() * 0.76)
        prev = self.beats[-1][2] if self.beats else "n"
        if self.rhythm == "pvc" and prev != "v" and self._since_pvc >= 3 and self.rng.random() < 0.33:
            typ, rr, self._since_pvc = "v", rr0 * 0.62, 0
        else:
            self._since_pvc += 1
        if prev == "v":
            rr = rr0 * 1.38
        return rr, typ

    def _schedule(self, until: float):
        while not self.beats or self.beats[-1][0] < until + 1.0:
            rr, typ = self._next_rr()
            last = self.beats[-1][0] if self.beats else 0.0
            self.beats.append((last + rr, rr, typ))

    def _wave(self, dt, rr, typ):
        if typ == "v":
            return _g(dt, 0, 0.045, 1.35) + _g(dt, 0.09, 0.035, -0.5) + _g(dt, 0.32, 0.08, -0.4)
        lqt = self.rhythm == "lqt"
        t_c = 0.28 if lqt else 0.25 * math.sqrt(min(rr, 1.3))
        p = 0 if self.rhythm == "af" else _g(dt, -0.17, 0.025, 0.13)
        return (p + _g(dt, -0.03, 0.01, -0.12) + _g(dt, 0, 0.012, 1.1) + _g(dt, 0.03, 0.012, -0.26)
                + _g(dt, t_c, 0.06 if lqt else 0.05, 0.3))

    def chunk(self, seconds: float = 1.0) -> np.ndarray:
        """Next `seconds` of ECG in millivolts."""
        n = int(round(self.fs * seconds))
        ts = self.t + np.arange(n) / self.fs
        self._schedule(ts[-1])
        v = np.zeros(n)
        for bt, rr, typ in self.beats:
            if ts[0] - 1 <= bt <= ts[-1] + 1:
                v += self._wave(ts - bt, rr, typ)
        if self.rhythm == "af":
            v += 0.045 * np.sin(2 * np.pi * 6.3 * ts) + 0.025 * np.sin(2 * np.pi * 8.9 * ts)
        v += 0.05 * np.sin(2 * np.pi * 0.25 * ts)  # breathing baseline wander
        v += self.rng.normal(0, self.noise, n)
        self.beats = [b for b in self.beats if b[0] > ts[-1] - 1.5]
        self.t += n / self.fs
        return v
