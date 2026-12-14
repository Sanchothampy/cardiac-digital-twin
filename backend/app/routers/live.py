"""WebSocket: live ECG samples and analysis results for one patient."""
from typing import Optional

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect

from ..auth import decode_token
from ..services.live import hub

router = APIRouter()


@router.websocket("/ws/patients/{pid}")
async def patient_stream(ws: WebSocket, pid: str, token: Optional[str] = None):
    try:
        decode_token(token)
    except HTTPException:
        await ws.close(code=4401)
        return
    await ws.accept()
    s = hub.streams.get(pid)
    if s is not None:  # send the last few seconds so the strip is full at once
        start, data = s.recent(8)
        await ws.send_json({"type": "ecg", "start": start, "fs": s.fs, "samples": [round(v, 3) for v in data]})
    hub.subscribe(pid, ws)
    try:
        while True:
            await ws.receive_text()  # keeps the connection open; client messages are ignored
    except WebSocketDisconnect:
        pass
    finally:
        hub.unsubscribe(pid, ws)
