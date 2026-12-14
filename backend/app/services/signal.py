"""ECG preprocessing and feature extraction (numpy/scipy only, no Python-version constraints).

Keep clean()/zscore() identical to ml/src/preprocess.py so the model sees the
same input in training and in production.
"""
from typing import Optional

import numpy as np
from scipy import signal as sps


def bandpass(x: np.ndarray, fs: int, lo: float = 0.5, hi: float = 40.0, order: int = 3) -> np.ndarray:
    b, a = sps.butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return sps.filtfilt(b, a, x)


def notch(x: np.ndarray, fs: int, f0: float = 50.0, q: float = 30.0) -> np.ndarray:
    """Removes mains hum (50 Hz in India/Europe; use 60 Hz in the Americas)."""
    b, a = sps.iirnotch(f0, q, fs)
    return sps.filtfilt(b, a, x)


def clean(x, fs: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x - np.median(x)
    if fs > 110:
        x = notch(x, fs)
    return bandpass(x, fs)


def zscore(x: np.ndarray) -> np.ndarray:
    return np.clip((x - x.mean()) / (x.std() + 1e-6), -10, 10)


def quality(x, fs: int) -> str:
    """Rough signal-quality index: share of power inside the ECG band."""
    x = np.asarray(x, dtype=float)
    if len(x) < fs or np.ptp(x) < 0.05:
        return "None"
    f, pxx = sps.welch(x - x.mean(), fs=fs, nperseg=min(len(x), 2 * fs))
    band = pxx[(f >= 0.5) & (f <= 40)].sum()
    ratio = band / (pxx.sum() + 1e-12)
    if np.mean(np.abs(x) > 4.5) > 0.02:  # saturated amplifier
        return "Poor"
    return "Good" if ratio > 0.8 else "Fair" if ratio > 0.5 else "Poor"


def r_peaks(x: np.ndarray, fs: int) -> np.ndarray:
    """Simplified Pan-Tompkins: derivative energy, moving-window integration, peak picking, refinement."""
    e = np.diff(x, prepend=x[0]) ** 2
    w = max(1, int(0.12 * fs))
    m = np.convolve(e, np.ones(w) / w, mode="same")
    if m.max() <= 0:
        return np.array([], dtype=int)
    peaks, _ = sps.find_peaks(m, height=0.3 * np.percentile(m, 99), distance=int(0.25 * fs))
    r = int(0.05 * fs)
    refined = [max(0, p - r) + int(np.argmax(np.abs(x[max(0, p - r): p + r]))) for p in peaks]
    return np.unique(np.asarray(refined, dtype=int))


def features(x_raw, fs: int) -> dict:
    """Heart rate, HRV, rhythm regularity, P-wave presence and QTc for one window."""
    x = clean(x_raw, fs)
    rp = r_peaks(x, fs)
    out = {
        "clean": x, "r_peaks": rp, "hr": None, "rmssd": None, "rr_cv": None,
        "qtc": None, "p_ratio": None, "premature": 0, "quality": quality(x_raw, fs),
    }
    if len(rp) < 3:
        return out
    rr = np.diff(rp) / fs
    rr = rr[(rr > 0.25) & (rr < 2.5)]
    if len(rr) < 2:
        return out
    med = float(np.median(rr))
    out["hr"] = 60.0 / med
    out["rmssd"] = float(np.sqrt(np.mean(np.diff(rr) ** 2)) * 1000)
    out["rr_cv"] = float(np.std(rr) / np.mean(rr))
    # premature beat followed by a compensatory pause (typical of PVCs)
    out["premature"] = int(np.sum((rr[:-1] < 0.8 * med) & (rr[1:] > 1.15 * med)))
    out["p_ratio"] = p_consistency(x, rp, fs)
    out["qtc"] = qtc_bazett(x, rp, fs, med)
    return out


def p_consistency(x: np.ndarray, rp: np.ndarray, fs: int) -> Optional[float]:
    """How alike the pre-QRS segments of different beats are (0..1).

    A real P wave repeats at the same shape before every beat (about 0.8-1.0); the
    fibrillatory waves of atrial fibrillation are random from beat to beat (near 0).
    The median over beats keeps a few ectopic beats from changing the answer.
    """
    a, b = int(0.30 * fs), int(0.06 * fs)
    segs = []
    for r in rp:
        if r - a < 0:
            continue
        seg = x[r - a: r - b]
        segs.append(seg - np.linspace(seg[0], seg[-1], len(seg)))
    if len(segs) < 4:
        return None
    m = np.asarray(segs)
    ref = np.median(m, axis=0)
    if ref.std() < 1e-9:
        return None
    cors = [np.corrcoef(row, ref)[0, 1] for row in m if row.std() > 1e-9]
    return float(np.clip(np.median(cors), 0, 1)) if cors else None


def qtc_bazett(x: np.ndarray, rp: np.ndarray, fs: int, rr_median: float) -> Optional[float]:
    """QT from the QRS onset (R - 40 ms) to the end of the T wave (tangent method), corrected with Bazett.

    Needs a clean signal; returns None when fewer than 3 beats give a plausible T wave.
    """
    k = max(1, int(0.02 * fs))
    xs = np.convolve(x, np.ones(k) / k, mode="same")
    qts = []
    for i, r in enumerate(rp[:-1]):
        rr = (rp[i + 1] - r) / fs
        if rr < 0.8 * rr_median or rr > 1.3 * rr_median:  # skip premature / pause beats
            continue
        lo, hi = r + int(0.12 * fs), r + int(min(0.55, 0.7 * rr) * fs)
        if hi + int(0.2 * fs) >= len(xs) or hi - lo < 5:
            continue
        base = np.median(xs[r - int(0.05 * fs): r - int(0.02 * fs)]) if r - int(0.05 * fs) >= 0 else 0.0
        seg = xs[lo:hi] - base
        pk = int(np.argmax(np.abs(seg)))
        sgn = 1.0 if seg[pk] >= 0 else -1.0
        if abs(seg[pk]) < 0.05:  # no visible T wave
            continue
        start = lo + pk
        stop = min(len(xs) - 2, start + int(0.2 * fs))
        slope = np.gradient(xs[start:stop]) * -sgn  # positive where the wave falls back to baseline
        j = int(np.argmax(slope))
        if slope[j] <= 0:
            continue
        y, t = (xs[start + j] - base) * sgn, start + j
        t_end = t + y / (slope[j])  # tangent meets the baseline
        qt = (t_end - (r - 0.04 * fs)) / fs
        if 0.25 < qt < 0.7:
            qts.append(qt)
    if len(qts) < 3:
        return None
    return float(np.median(qts) / np.sqrt(rr_median) * 1000)
