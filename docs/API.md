# API reference

Base URL `http://localhost:8000`. Interactive docs: `/docs` (Swagger UI).

Auth is off by default. With `CT_AUTH_ENABLED=true`, clinician endpoints need `Authorization: Bearer <token>` and the WebSocket needs `?token=<token>`. Device calls always need `X-Device-Key`.

| Method and path | Who | Purpose |
|---|---|---|
| `GET /api/health` | anyone | status, which model is loaded, whether auth is on |
| `POST /api/auth/login` | anyone | `{username, password}` → `{token, role}` |
| `POST /api/ingest` | device | one batch of ECG samples (see below) |
| `GET /api/patients` | clinician | all patients in the dashboard shape |
| `GET /api/patients/{id}` | clinician | one patient |
| `GET /api/patients/{id}/trend?hours=24` | clinician | heart rate in 10-min bins `[{m, v}]`, `m` = minutes ago |
| `PATCH /api/patients/{id}/ehr` | clinician | e.g. `{"dm": 1}` (fields chf, htn, dm, stroke, vasc) |
| `GET /api/patients/{id}/risk` | clinician | CHA₂DS₂-VASc score, annual stroke risk, threshold |
| `POST /api/alerts/{id}/ack` | clinician | acknowledge, or undo if already acknowledged |
| `WS /ws/patients/{id}` | clinician | live stream (below) |

## POST /api/ingest
Header `X-Device-Key: <key>`.
```json
{ "patient_id": "rm", "fs": 250, "ecg": [0.01, 0.02, ...], "spo2": 96.0, "battery": 82, "leads_off": false }
```
`ecg` is in millivolts, up to 10 000 samples (1 s at 250 Hz is typical). The server keeps a 60 s ring buffer per patient and analyses the last 10 s every 5 s of new signal. Response: `{"ok": true, "analysed": true|false}`.

## WebSocket messages
```json
{"type":"ecg","start":12500,"fs":250,"samples":[...]}                      // every ingest batch
{"type":"analysis","end":15000,"fs":250,"cam":[0..1 per sample of the window],
 "rhythm":"af","status":"crit","hr":118.2,"hrv":96.1,"qtc":null,"spo2":93.0}  // every ~5 s
```
`start` and `end` are absolute sample indices since the server started; `cam` covers the 10 s window ending at `end` and drives the red attribution shading on the strip.

## Data flow inside the backend
`ingest` → ring buffer → (every 5 s) `signal.features` (filter, R-peaks, HR, HRV, QTc, P-wave ratio) → `inference.analyse` (ResNet1D or rules, + Grad-CAM) → `twin.assess` (compare to the patient's baseline, raise alerts) → `twin.update_baseline` (only from normal-rhythm windows) → database → WebSocket.

## Tables
`users`, `patients` (EHR, baseline and live state as JSON), `readings` (one per analysed window), `alerts`.
