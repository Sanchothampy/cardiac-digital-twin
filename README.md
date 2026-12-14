# CardioTwin: AI-Driven Cardiac Digital Twin

Final-year B.Tech project. A patient-specific virtual model of the heart that combines live single-lead ECG from a wearable, a deep-learning rhythm classifier with explainable AI, a personal baseline ("the twin") learned for each patient, EHR risk factors, and privacy-preserving federated learning. Built for remote monitoring of elderly, bedridden and low-mobility patients.

> Decision-support prototype for research and education. Not a medical device.

## Architecture

```
 ESP32 + AD8232 (+ MAX30102)          Simulator (no hardware needed)
        │  HTTP POST /api/ingest  (1 s of ECG @ 250 Hz, X-Device-Key)
        ▼
 ┌────────────────────── FastAPI backend ───────────────────────┐
 │ signal.py    filter 0.5–40 Hz + 50 Hz notch, R-peaks, HR,    │
 │              HRV (RMSSD), QTc, P-wave consistency, quality  │
 │ inference.py ResNet1D (if trained) or rule-based fallback    │
 │              + Grad-CAM attribution per sample               │
 │ twin.py      personal baseline (EWMA, learnt only from       │
 │              normal rhythm) → deviation → status + alerts    │
 │ risk.py      CHA₂DS₂-VASc from EHR                           │
 │ SQLite: patients, readings, alerts, users                    │
 └──────┬──────────────────────────────┬────────────────────────┘
        │ REST /api/*                  │ WebSocket /ws/patients/{id}
        ▼                              ▼
             Clinician dashboard (dashboard/index.html)

 ml/  PTB-XL → ResNet1D training → evaluation → Grad-CAM figures
      federated/  FedAvg simulation (+ DP-style clipping/noise) and Flower server/clients
```

## Folder structure

```
cardiac-digital-twin/
├── .vscode/                 launch configs, tasks, settings, recommended extensions
├── backend/
│   ├── app/
│   │   ├── main.py          FastAPI app, serves the dashboard at /
│   │   ├── config.py        settings (env vars prefixed CT_)
│   │   ├── database.py      SQLAlchemy engine/session
│   │   ├── models.py        User, Patient, Reading, Alert
│   │   ├── schemas.py       request bodies
│   │   ├── auth.py          password hashing, JWT, device keys
│   │   ├── demo_data.py     sample patients shared by seed + simulator
│   │   ├── synthetic.py     synthetic ECG generator (normal, AF, PVC, brady, long QT)
│   │   ├── routers/         auth, ingest (devices), patients, live (WebSocket)
│   │   └── services/        signal, inference, twin, risk, live hub, pipeline
│   ├── scripts/
│   │   ├── seed.py              create DB, demo users, patients, 24 h history
│   │   └── simulate_devices.py  stream synthetic ECG as if from 5 wearables
│   ├── tests/               pytest: signal features, rules classifier, risk score
│   ├── requirements.txt
│   └── .env.example
├── ml/
│   ├── src/
│   │   ├── preprocess.py    same filters as the backend
│   │   ├── prepare_ptbxl.py PTB-XL → lead II, 250 Hz, 10 s windows, 5 labels
│   │   ├── make_synthetic.py  small fake dataset to test the pipeline without downloading
│   │   ├── dataset.py       Dataset + augmentation
│   │   ├── model.py         ResNet1D
│   │   ├── common.py        train/predict/metrics/threshold tuning/checkpoints
│   │   ├── train.py         centralised training
│   │   ├── evaluate.py      test-set metrics + ROC figure
│   │   └── xai.py           Grad-CAM-1D + report figure
│   ├── federated/
│   │   ├── partition.py     split by patient: IID or Dirichlet label-skew (non-IID)
│   │   ├── fedavg_sim.py    FedAvg simulation in one process (+ DP-style option)
│   │   ├── flower_server.py / flower_client.py / run_flower.sh   real multi-process FL
│   ├── data/README.md       how to download PTB-XL
│   ├── checkpoints/         trained models (resnet1d.pt is picked up by the backend)
│   └── reports/             metrics, ROC curves, Grad-CAM figures for your report
├── firmware/esp32_ecg/      Arduino sketch for ESP32 + AD8232 (+ wiring guide)
├── dashboard/
│   ├── index.html           clinician console (live with backend, demo without)
│   ├── heart3d.js           3D heart twin: healthy reference beside the patient's rhythm
│   ├── models/              textured heart + cutaway heart (CC BY 4.0, see ATTRIBUTION.md)
│   └── vendor/              Three.js
└── docs/                    API reference and team plan
```

## Quick start (no hardware, no training)

Open the folder in VS Code (`code cardiac-digital-twin`), accept the recommended extensions, and pick the `.venv` interpreter. Python 3.9+ works (3.11 recommended).

```bash
cd cardiac-digital-twin
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r backend/requirements.txt

cd backend
python scripts/seed.py --reset      # DB + 6 demo patients + 24 h of history
uvicorn app.main:app --reload       # http://localhost:8000
# second terminal (venv active, in backend/):
python scripts/simulate_devices.py  # streams ECG for 5 patients
```

Open http://localhost:8000. Within ~10 s the strips go live. After 90 s Rajan Menon's simulated rhythm switches to atrial fibrillation: watch the AI call, the twin deviation and the alert fire.

In VS Code you can do the same from **Run and Debug → "Backend + Simulator"** (run the "Seed database" config once first).

Run the tests: `cd backend && pytest -q`

Demo accounts (used only when `CT_AUTH_ENABLED=true`): `doctor / doctor123`, `caregiver / care123`. Change them before any real use.

What the dashboard shows when the backend is running: the top bar says **Live** and the strip is the real ECG streamed over WebSocket. Opened as a plain file (or without the backend) it falls back to built-in demo data and says **Demo data**.

## Known limits of the starter code
- Without a trained model, rhythm calls come from transparent rules on R-R irregularity, P-wave consistency, heart rate and QTc. They are tuned on synthetic ECG; real recordings need real thresholds, which is what the trained model is for.
- The R-peak detector is a simplified Pan-Tompkins. On noisy real data consider `neurokit2` or `wfdb.processing` (neurokit2 needs Python 3.10+).
- The twin baseline adapts within minutes (fast, so the demo reacts). For a real study use a slower rate or daily aggregates.
- The Flower server/client scripts (`ml/federated/flower_*.py`) were written against Flower 1.x and not run here; the FedAvg simulation is the tested path.
- Notes typed in the dashboard are kept in the browser only.
- The 3D heart is a reference anatomy animated from the rhythm call and beat times. It does not show the patient's own heart, and the PVC origin is illustrative. It needs the backend (the model does not load when the page is opened as a file).

## Training the model

```bash
pip install -r ml/requirements.txt
# Download PTB-XL (see ml/data/README.md), then from ml/:
python -m src.prepare_ptbxl --ptbxl data/ptb-xl-1.0.3 --out data/processed
python -m src.train --data data/processed --epochs 30
python -m src.evaluate --data data/processed
python -m src.xai --data data/processed --cls af
```

The best model is saved to `ml/checkpoints/resnet1d.pt`; restart the backend and it switches from rules to the model (shown in the dashboard footer and at `/api/health`).

To test the whole pipeline in two minutes without downloading anything:
`python -m src.make_synthetic --n 1500 && python -m src.train --data data/synthetic --epochs 3`

## Federated learning

```bash
cd ml
python -m federated.fedavg_sim --clients 4 --rounds 20                   # IID hospitals
python -m federated.fedavg_sim --clients 4 --rounds 20 --alpha 0.3       # non-IID
python -m federated.fedavg_sim --clients 4 --rounds 20 --dp-clip 1.0 --dp-noise 0.5
bash federated/run_flower.sh 4 10                                        # real Flower processes
```

Compare the final test macro-AUROC of centralised vs FedAvg (IID, non-IID, with DP noise). That table is the core result of the privacy chapter.

## Hardware

See [firmware/esp32_ecg/README.md](firmware/esp32_ecg/README.md) for parts, wiring and safety. Set the device's patient ID and key to match `scripts/seed.py` output.

## Security

- Devices authenticate with a per-patient key (`X-Device-Key`), compared in constant time.
- Clinician login with PBKDF2-hashed passwords and JWT; switch on with `CT_AUTH_ENABLED=true` in `backend/.env`.
- Federated learning keeps raw ECG on each hospital's machine; only model weights move.
- For deployment: HTTPS/WSS (reverse proxy), WiFiClientSecure on the ESP32, an encrypted database volume, and a secret `CT_JWT_SECRET`.

See [docs/API.md](docs/API.md) and [docs/TEAM_PLAN.md](docs/TEAM_PLAN.md).
