"""Same filtering as backend/app/services/signal.py. Keep the two in sync."""
import numpy as np
from scipy import signal as sps


def clean(x, fs: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x - np.median(x)
    if fs > 110:
        b, a = sps.iirnotch(50.0, 30.0, fs)
        x = sps.filtfilt(b, a, x)
    b, a = sps.butter(3, [0.5 / (fs / 2), 40.0 / (fs / 2)], btype="band")
    return sps.filtfilt(b, a, x)


def zscore(x: np.ndarray) -> np.ndarray:
    return np.clip((x - x.mean()) / (x.std() + 1e-6), -10, 10)


def to_model_input(x, fs: int, target_fs: int = 250, length: int = 2500) -> np.ndarray:
    """Raw single-lead ECG in mV -> float32 array of `length` samples at `target_fs`, filtered and z-scored."""
    x = clean(x, fs)
    if fs != target_fs:
        x = sps.resample(x, int(round(len(x) * target_fs / fs)))
    x = x[:length] if len(x) >= length else np.pad(x, (0, length - len(x)))
    return zscore(x).astype(np.float32)
