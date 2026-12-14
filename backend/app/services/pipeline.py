"""Turns one analysis result into a stored reading, twin update and alerts."""
import math
from datetime import timedelta
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import Alert, Patient, Reading, utcnow
from .twin import assess, update_baseline

ALERT_REPEAT_MIN = 30  # do not repeat the same alert code within this window
SMOOTH_N = 6           # windows (of 5 s) used to decide the displayed rhythm
SEVERITY = ["ok", "warn", "crit"]


def _num(v) -> Optional[float]:
    if v is None:
        return None
    v = float(v)
    return None if math.isnan(v) else round(v, 1)


def record_analysis(db: Session, p: Patient, result: dict) -> dict:
    f = result["features"]
    now = utcnow()
    state = dict(p.state or {})
    base = dict(p.baseline or {})
    reading = {"hr": _num(f["hr"]), "hrv": _num(f["rmssd"]), "qtc": _num(f["qtc"]), "spo2": _num(state.get("spo2"))}
    if (f["rr_cv"] or 0) > 0.10:  # QT cannot be measured reliably when the rhythm is irregular
        reading["qtc"] = None
    probs = {k: round(float(v), 4) for k, v in result["probs"].items()}
    top = result["top"]

    db.add(Reading(patient_id=p.id, ts=now, rhythm=top, probs=probs, signal_quality=f["quality"], **reading))

    status, findings = assess(reading, probs, base)
    since = now - timedelta(minutes=ALERT_REPEAT_MIN)
    for code, level, text in findings:
        q = select(Alert).where(Alert.patient_id == p.id, Alert.code == code, Alert.ts >= since)
        if db.scalars(q).first() is None:
            db.add(Alert(patient_id=p.id, ts=now, level=level, code=code, text=text))

    # Report burden over ~30 s, not window by window: a PVC-free 10 s window should not flip the display
    recent = (list(state.get("recent", [])) + [top])[-SMOOTH_N:]
    nonnormal = [r for r in recent if r != "normal"]
    best = max(set(nonnormal), key=nonnormal.count) if nonnormal else "normal"
    shown = best if nonnormal.count(best) >= (1 if len(recent) < 3 else 2) else "normal"
    recent_status = (list(state.get("recent_status", [])) + [status])[-3:]
    shown_status = max(recent_status, key=SEVERITY.index)
    if state.get("rhythm") != shown:
        state["rhythm"], state["rhythm_since"] = shown, now.isoformat()
    state.update(recent=recent, recent_status=recent_status, status=shown_status, quality=f["quality"])
    if top == shown:  # keep the explanation and probabilities of a window that matches the displayed rhythm
        state.update(why=result["why"], probs=probs)

    if top == "normal" and status != "crit" and f["quality"] in ("Good", "Fair"):
        p.baseline = update_baseline(base, reading)
    p.state = state
    db.commit()
    return {"rhythm": shown, "status": shown_status, **reading}
