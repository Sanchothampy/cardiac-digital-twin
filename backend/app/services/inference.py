"""Rhythm classification with explanation.

Uses the trained ResNet1D (ml/checkpoints/resnet1d.pt) when it exists and torch
is installed. Otherwise falls back to transparent rules on the ECG features, so
the system runs end to end before any model is trained.
"""
import logging
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from scipy import signal as sps

from ..config import settings
from . import signal as sig

log = logging.getLogger("cardiotwin.inference")

CLASSES = ["normal", "af", "pvc", "brady", "lqt"]
LABELS = {
    "normal": "Normal sinus",
    "af": "Atrial fibrillation",
    "pvc": "Ventricular ectopics (PVC)",
    "brady": "Sinus bradycardia",
    "lqt": "Prolonged QT",
}
MODEL_FS, MODEL_LEN = 250, 2500


def _sigmoid(z: float) -> float:
    return float(1 / (1 + np.exp(-z)))


class Analyzer:
    def __init__(self, model_path: Optional[Path] = settings.model_path):
        self.model = None
        self.classes = CLASSES
        self.source = "Rule-based fallback (no trained model found)"
        if model_path and Path(model_path).exists():
            self._load(Path(model_path))

    def _load(self, path: Path):
        try:
            import torch

            if str(settings.ml_dir) not in sys.path:
                sys.path.insert(0, str(settings.ml_dir))
            from src.model import ResNet1D
            from src.xai import gradcam

            ck = torch.load(path, map_location="cpu", weights_only=False)
            model = ResNet1D(n_classes=len(ck["classes"]), width=ck.get("width", 32))
            model.load_state_dict(ck["state_dict"])
            model.eval()
            self.model, self.torch, self.gradcam = model, torch, gradcam
            self.classes = ck["classes"]
            how = ck.get("trained", "centralised")
            self.source = f"ResNet1D ({path.name}, {how})"
            log.info("Loaded model %s", path)
        except Exception as e:  # keep serving with rules
            log.warning("Could not load model %s: %s. Using rules.", path, e)

    # ------------------------------------------------------------------
    def analyse(self, ecg_mv: np.ndarray, fs: int) -> dict:
        f = sig.features(ecg_mv, fs)
        if self.model is not None:
            probs, cam = self._predict_model(f["clean"], fs)
        else:
            probs, cam = self._predict_rules(f, fs)
        top = max(probs, key=probs.get)
        return {"probs": probs, "top": top, "cam": cam, "features": f, "why": explain(top, f, self.source)}

    def _predict_model(self, x: np.ndarray, fs: int) -> Tuple[Dict[str, float], np.ndarray]:
        torch = self.torch
        n_in = len(x)
        if fs != MODEL_FS:
            x = sps.resample(x, int(round(len(x) * MODEL_FS / fs)))
        x = x[-MODEL_LEN:] if len(x) >= MODEL_LEN else np.pad(x, (MODEL_LEN - len(x), 0))
        xt = torch.tensor(sig.zscore(x), dtype=torch.float32)[None, None]
        with torch.no_grad():
            p = torch.sigmoid(self.model(xt))[0].numpy()
        k = int(p.argmax())
        cam = self.gradcam(self.model, xt, k)
        cam = np.interp(np.linspace(0, 1, n_in), np.linspace(0, 1, len(cam)), cam)
        return {c: float(v) for c, v in zip(self.classes, p)}, cam

    def _predict_rules(self, f: dict, fs: int) -> Tuple[Dict[str, float], np.ndarray]:
        hr, cv, pr = f["hr"] or 0.0, f["rr_cv"] or 0.0, f["p_ratio"]
        qtc, prem = f["qtc"] or 0.0, f["premature"]
        # AF needs BOTH irregular R-R intervals and no consistent P wave (PVCs are irregular too, but keep their P waves)
        irregular = _sigmoid((cv - 0.10) * 45)
        no_p = 0.5 if pr is None else _sigmoid((0.6 - pr) * 10)
        af = irregular * no_p
        pvc = _sigmoid((prem - 1.0) * 3) * (1 - af)
        brady = _sigmoid((50 - hr) / 2.5) if hr else 0.0
        lqt = _sigmoid((qtc - 470) / 10) * (1 - irregular) if qtc else 0.0  # QTc is unreliable in irregular rhythms
        normal = max(0.0, 1 - max(af, pvc, brady, lqt))
        probs = {"normal": normal, "af": af, "pvc": pvc, "brady": brady, "lqt": lqt}
        top = max(probs, key=probs.get)
        return probs, rule_attention(top, f, fs)


def rule_attention(top: str, f: dict, fs: int) -> np.ndarray:
    """Marks the ECG regions each rule looked at (analogue of Grad-CAM for the fallback)."""
    n = len(f["clean"])
    cam = np.zeros(n)
    rp = f["r_peaks"]
    if top == "normal" or len(rp) < 2:
        return cam
    rr = np.diff(rp)
    med = np.median(rr)

    def mark(a, b, w):
        a, b = max(0, int(a)), min(n, int(b))
        if b > a:
            cam[a:b] = np.maximum(cam[a:b], w)

    for i, r in enumerate(rp):
        prev = rr[i - 1] if i > 0 else med
        if top == "af":  # where P waves should be, weighted by R-R irregularity
            mark(r - 0.28 * fs, r + 0.05 * fs, min(1.0, 0.35 + abs(prev - med) / med * 2.2))
        elif top == "pvc" and prev < 0.8 * med:
            mark(r - 0.08 * fs, r + 0.4 * fs, 1.0)
        elif top == "brady" and i > 0:
            mark(rp[i - 1] + 0.45 * fs, r - 0.22 * fs, 0.6)
        elif top == "lqt":
            mark(r + 0.12 * fs, r + 0.6 * fs, 0.7)
    k = int(0.04 * fs) or 1
    return np.convolve(cam, np.ones(k) / k, mode="same")


def explain(top: str, f: dict, source: str) -> str:
    hr, cv, pr, qtc = f["hr"], f["rr_cv"], f["p_ratio"], f["qtc"]
    if hr is None:
        return "Too few clear beats in this window to analyse. Check electrode contact."
    parts = {
        "af": f"Irregular R–R intervals (variation {cv * 100:.0f}%)"
        + (f" and no repeating P wave (P-wave consistency {pr:.2f}, sinus rhythm is above 0.7)" if pr is not None else ""),
        "pvc": f"{f['premature']} premature beats followed by a compensatory pause in 10 s",
        "brady": f"Regular but slow rhythm, R–R {60 / hr:.2f} s ({hr:.0f} bpm)",
        "lqt": f"QTc {qtc:.0f} ms (Bazett)" if qtc else "Late T-wave end",
        "normal": f"Regular rhythm at {hr:.0f} bpm"
        + (f", repeating P wave (consistency {pr:.2f})" if pr is not None else ""),
    }
    return f"{parts.get(top, top)}. Shaded regions show what drove the call. Source: {source}."


_analyzer: Optional[Analyzer] = None


def get_analyzer() -> Analyzer:
    global _analyzer
    if _analyzer is None:
        _analyzer = Analyzer()
    return _analyzer
