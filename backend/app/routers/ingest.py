"""Device endpoint: wearables POST one batch of ECG samples (normally 1 s)."""
from fastapi import APIRouter, Depends, Header, HTTPException
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from ..auth import device_ok
from ..config import settings
from ..database import get_db
from ..models import Patient, utcnow
from ..schemas import IngestIn
from ..services.inference import get_analyzer
from ..services.live import hub
from ..services.pipeline import record_analysis

router = APIRouter(prefix="/api", tags=["devices"])


@router.post("/ingest")
async def ingest(data: IngestIn, x_device_key: str = Header(default=""), db: Session = Depends(get_db)):
    p = db.get(Patient, data.patient_id)
    if p is None or not device_ok(p, x_device_key):
        raise HTTPException(401, "Unknown patient or wrong device key")

    st = hub.stream(p.id, data.fs)
    start = st.push(data.ecg)

    state = dict(p.state or {})
    state.update(last_seen=utcnow().isoformat(), leads_off=data.leads_off)
    if data.battery is not None:
        state["battery"] = data.battery
    if data.spo2 is not None:
        state["spo2"] = float(data.spo2)
    if data.leads_off:
        state["quality"] = "None"
    p.state = state
    db.commit()

    await hub.publish(p.id, {"type": "ecg", "start": start, "fs": data.fs,
                             "samples": [round(float(v), 3) for v in data.ecg]})

    analysed = False
    if not data.leads_off and st.due(settings.analyse_every_s, settings.window_s):
        window = st.window(settings.window_s)
        result = await run_in_threadpool(get_analyzer().analyse, window, data.fs)
        summary = record_analysis(db, p, result)
        await hub.publish(p.id, {"type": "analysis", "end": st.index, "fs": data.fs,
                                 "cam": [round(float(c), 2) for c in result["cam"]], **summary})
        analysed = True
    return {"ok": True, "analysed": analysed}
