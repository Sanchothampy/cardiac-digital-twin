"""The digital twin: a personal baseline per patient, and deviations from it.

The baseline is learnt only from windows the classifier calls normal sinus
rhythm with usable signal, so an arrhythmia never becomes the patient's "normal".
During warm-up it is a running mean; afterwards an exponentially weighted mean
(alpha = 0.05, so it mostly reflects the last ~20 normal windows). For a real
study use a slower alpha or daily aggregates so the baseline tracks weeks, not minutes.
"""
from typing import Dict, List, Optional, Tuple

ALPHA = 0.05
WARMUP = 12
KEYS = ("hr", "hrv", "spo2", "qtc")


def update_baseline(baseline: dict, reading: dict) -> dict:
    b = dict(baseline)
    n = int(b.get("n", 0))
    for k in KEYS:
        v = reading.get(k)
        if v is None:
            continue
        old = b.get(k)
        if old is None:
            b[k] = float(v)
        elif n < WARMUP:
            b[k] = old + (v - old) / (n + 1)
        else:
            b[k] = old + ALPHA * (v - old)
    b["n"] = n + 1
    return b


Finding = Tuple[str, str, str]  # (code, level, text)


def assess(reading: dict, probs: Dict[str, float], baseline: dict) -> Tuple[str, List[Finding]]:
    """Returns overall status ('crit' | 'warn' | 'ok') and the findings behind it."""
    out: List[Finding] = []
    hr: Optional[float] = reading.get("hr")
    spo2, qtc = reading.get("spo2"), reading.get("qtc")
    bhr, bqtc = baseline.get("hr"), baseline.get("qtc")

    if probs.get("af", 0) >= 0.8:
        out.append(("af", "crit", f"Possible atrial fibrillation, HR {hr:.0f}" if hr else "Possible atrial fibrillation"))
    if hr is not None:
        if hr >= 130 or (bhr and hr - bhr >= 40):
            out.append(("tachy", "crit", f"HR {hr:.0f}, twin baseline {bhr:.0f}" if bhr else f"HR {hr:.0f}"))
        elif bhr and hr - bhr >= 20:
            out.append(("hr_high", "warn", f"HR {hr:.0f} above twin baseline {bhr:.0f}"))
        if hr < 40:
            out.append(("brady", "crit", f"HR {hr:.0f}"))
        elif hr < 50:
            out.append(("brady", "warn", f"HR {hr:.0f}" + (f", twin baseline {bhr:.0f}" if bhr else "")))
    if probs.get("pvc", 0) >= 0.7:
        out.append(("pvc", "warn", "Frequent ventricular ectopics (PVCs)"))
    if qtc and probs.get("af", 0) < 0.5:  # QTc is unreliable in irregular rhythms
        if qtc >= 500:
            out.append(("qtc", "crit", f"QTc {qtc:.0f} ms"))
        elif qtc >= 470 or (bqtc and qtc - bqtc >= 40):
            out.append(("qtc", "warn", f"QTc {qtc:.0f} ms" + (f", +{qtc - bqtc:.0f} ms over baseline" if bqtc else "")))
    if spo2 is not None:
        if spo2 < 90:
            out.append(("spo2", "crit", f"SpO₂ {spo2:.0f}%"))
        elif spo2 < 93:
            out.append(("spo2", "warn", f"SpO₂ {spo2:.0f}%"))

    levels = {lvl for _, lvl, _ in out}
    status = "crit" if "crit" in levels else "warn" if "warn" in levels else "ok"
    return status, out
