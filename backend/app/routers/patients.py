"""Clinician endpoints. Responses use the shape the dashboard renders."""
from datetime import datetime, timedelta
from typing import Dict, Optional

from fastapi import APIRouter, Body, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..auth import current_user
from ..config import settings
from ..database import get_db
from ..models import Alert, Patient, Reading, utcnow
from ..services.inference import LABELS
from ..services.risk import EHR_POINTS, cha2ds2_vasc

router = APIRouter(prefix="/api", tags=["clinician"])


def _parse(ts: Optional[str]) -> Optional[datetime]:
    return datetime.fromisoformat(ts) if ts else None


def _mins(now: datetime, ts: datetime) -> int:
    return max(0, int((now - ts).total_seconds() // 60))


def _r(v, nd=0):
    return None if v is None else (int(round(v)) if nd == 0 else round(v, nd))


def view(db: Session, p: Patient) -> dict:
    now = utcnow()
    st, b = p.state or {}, p.baseline or {}
    last = db.scalars(select(Reading).where(Reading.patient_id == p.id).order_by(Reading.ts.desc()).limit(1)).first()
    seen = _parse(st.get("last_seen"))
    offline = seen is None or (now - seen).total_seconds() > settings.offline_after_s
    rhythm = st.get("rhythm") or (last.rhythm if last else "normal")
    since = _parse(st.get("rhythm_since"))
    probs = st.get("probs") or (last.probs if last else {}) or {}
    alerts = db.scalars(select(Alert).where(Alert.patient_id == p.id, Alert.ts >= now - timedelta(hours=24))
                        .order_by(Alert.ts.desc())).all()
    battery = st.get("battery")
    return {
        "id": p.id, "name": p.name, "age": p.age, "sex": p.sex, "where": p.location, "cond": p.condition,
        "device": f"{p.device_label} · battery {battery}%" if battery is not None else p.device_label,
        "sig": "None" if offline else st.get("quality", "Good"),
        "status": "off" if offline else st.get("status", "ok"),
        "rhythm": rhythm,
        "hr": _r(last.hr) if last else None,
        "hrv": _r(last.hrv) if last else None,
        "spo2": _r(last.spo2 if last and last.spo2 is not None else st.get("spo2")),
        "qtc": _r(last.qtc) if last else None,
        "bp": p.bp or "–",
        "base": {k: _r(b.get(k)) for k in ("hr", "hrv", "spo2", "qtc")},
        "onset": _mins(now, since) if rhythm != "normal" and since else None,
        "lost": _mins(now, seen) if offline and seen else None,
        "probs": [[LABELS.get(k, k), round(v, 3)] for k, v in sorted(probs.items(), key=lambda kv: -kv[1])][:4],
        "why": st.get("why", "Waiting for the first 10 seconds of ECG from the device."),
        "ehr": p.ehr or {},
        "alerts": [{"id": a.id, "m": _mins(now, a.ts), "l": a.level, "t": a.text, "acked": a.acked_at is not None}
                   for a in alerts],
    }


def _get(db: Session, pid: str) -> Patient:
    p = db.get(Patient, pid)
    if p is None:
        raise HTTPException(404, "Patient not found")
    return p


@router.get("/patients")
def list_patients(db: Session = Depends(get_db), user=Depends(current_user)):
    return [view(db, p) for p in db.scalars(select(Patient)).all()]


@router.get("/patients/{pid}")
def get_patient(pid: str, db: Session = Depends(get_db), user=Depends(current_user)):
    return view(db, _get(db, pid))


@router.get("/patients/{pid}/trend")
def trend(pid: str, hours: int = 24, db: Session = Depends(get_db), user=Depends(current_user)):
    """Heart rate in 10-minute bins: [{m: minutes ago, v: bpm or null}], oldest first."""
    _get(db, pid)
    now = utcnow()
    rows = db.execute(select(Reading.ts, Reading.hr).where(
        Reading.patient_id == pid, Reading.ts >= now - timedelta(hours=hours), Reading.hr.is_not(None))).all()
    bins: Dict[int, list] = {}
    for ts, hr in rows:
        bins.setdefault(_mins(now, ts) // 10 * 10, []).append(hr)
    return [{"m": m, "v": round(sum(bins[m]) / len(bins[m]), 1) if m in bins else None}
            for m in range(hours * 60, -1, -10)]


@router.patch("/patients/{pid}/ehr")
def patch_ehr(pid: str, changes: Dict[str, int] = Body(...), db: Session = Depends(get_db), user=Depends(current_user)):
    p = _get(db, pid)
    bad = set(changes) - set(EHR_POINTS)
    if bad:
        raise HTTPException(422, f"Unknown EHR fields: {sorted(bad)}")
    p.ehr = {**(p.ehr or {}), **{k: 1 if v else 0 for k, v in changes.items()}}
    db.commit()
    return p.ehr


@router.get("/patients/{pid}/risk")
def risk(pid: str, db: Session = Depends(get_db), user=Depends(current_user)):
    p = _get(db, pid)
    return cha2ds2_vasc(p.age, p.sex, p.ehr or {})


@router.post("/alerts/{alert_id}/ack")
def ack(alert_id: int, db: Session = Depends(get_db), user=Depends(current_user)):
    a = db.get(Alert, alert_id)
    if a is None:
        raise HTTPException(404, "Alert not found")
    if a.acked_at is None:
        a.acked_at, a.acked_by = utcnow(), user.get("sub")
    else:  # toggle back (undo)
        a.acked_at, a.acked_by = None, None
    db.commit()
    return {"id": a.id, "acked": a.acked_at is not None}
