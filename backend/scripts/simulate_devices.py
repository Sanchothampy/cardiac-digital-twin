"""Stream synthetic ECG for the demo patients, exactly like the ESP32 firmware does.

    python scripts/simulate_devices.py                       # from backend/
    python scripts/simulate_devices.py --patients rm,ak --af-after 30
"""
import argparse
import asyncio
import sys
import time
from pathlib import Path

import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.demo_data import PATIENTS, demo_key  # noqa: E402
from app.synthetic import EcgGenerator  # noqa: E402


async def run_device(client: httpx.AsyncClient, url: str, p: dict, fs: int, switch_after: float, seed: int):
    sim = p["sim"]
    gen = EcgGenerator(sim["rhythm"], sim["hr"], fs=fs, seed=seed)
    spo2 = sim["spo2"]
    rng = np.random.default_rng(seed)
    battery = int(rng.integers(55, 95))
    t0, k = time.monotonic(), 0
    while True:
        if "switch_to" in sim and switch_after >= 0 and gen.t >= switch_after and gen.rhythm != sim["switch_to"][0]:
            gen.rhythm, gen.hr, spo2 = sim["switch_to"]
            print(f"[{p['id']}] rhythm switched to {gen.rhythm} at {gen.hr} bpm")
        body = {"patient_id": p["id"], "fs": fs, "ecg": [round(float(v), 4) for v in gen.chunk(1.0)],
                "spo2": round(float(spo2 + rng.normal(0, 0.4)), 1), "battery": battery, "leads_off": False}
        try:
            r = await client.post(f"{url}/api/ingest", json=body, headers={"X-Device-Key": demo_key(p["id"])})
            if r.status_code != 200:
                print(f"[{p['id']}] HTTP {r.status_code}: {r.text[:120]}")
        except httpx.HTTPError as e:
            print(f"[{p['id']}] cannot reach backend: {e!r}")
        k += 1
        await asyncio.sleep(max(0.0, t0 + k - time.monotonic()))


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--patients", default="", help="comma-separated ids (default: all streamed demo patients)")
    ap.add_argument("--fs", type=int, default=250)
    ap.add_argument("--af-after", type=float, default=90, help="seconds before Rajan Menon goes into AF (-1 = never)")
    args = ap.parse_args()
    wanted = set(filter(None, args.patients.split(",")))
    chosen = [p for p in PATIENTS if p["sim"] and (not wanted or p["id"] in wanted)]
    print(f"Streaming {len(chosen)} devices to {args.url} (Ctrl+C to stop)")
    async with httpx.AsyncClient(timeout=10) as client:
        await asyncio.gather(*(run_device(client, args.url, p, args.fs, args.af_after, i) for i, p in enumerate(chosen)))


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
