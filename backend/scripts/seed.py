"""Create the database with demo users, patients and 24 h of heart-rate history.

    python scripts/seed.py --reset            # from backend/
    python scripts/seed.py --reset --random-keys
"""
import argparse
import math
import secrets
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.auth import hash_password  # noqa: E402
from app.database import Base, SessionLocal, engine  # noqa: E402
from app.demo_data import PATIENTS, demo_key  # noqa: E402
from app.models import Patient, Reading, User, utcnow  # noqa: E402

USERS = [("doctor", "doctor123", "doctor"), ("caregiver", "care123", "caregiver")]


def history(db, p: dict, rng):
    """One reading every 10 min for 24 h, normal sinus around the baseline with a day/night rhythm."""
    now = utcnow()
    b = p["baseline"]
    stop_min = 205 if p["sim"] is None else 0  # offline patient: data stops 3 h 25 min ago
    for m in range(1440, stop_min - 1, -10):
        ts = now - timedelta(minutes=m)
        hour = ts.hour + ts.minute / 60 + 5.5  # rough IST shift for the day/night curve
        hr = b["hr"] + 5 * math.sin((hour - 9) / 24 * 2 * math.pi) + rng.normal(0, 2.5)
        db.add(Reading(patient_id=p["id"], ts=ts, hr=round(hr, 1), hrv=round(b["hrv"] + rng.normal(0, 3), 1),
                       spo2=b["spo2"], qtc=b["qtc"], rhythm="normal", probs={"normal": 0.95}, signal_quality="Good"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true", help="drop and recreate all tables")
    ap.add_argument("--random-keys", action="store_true", help="generate random device keys instead of demo keys")
    args = ap.parse_args()

    if args.reset:
        Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    rng = np.random.default_rng(7)
    with SessionLocal() as db:
        for username, pw, role in USERS:
            if not db.query(User).filter_by(username=username).first():
                db.add(User(username=username, password_hash=hash_password(pw), role=role))
        print("Device keys (put these in the firmware secrets.h / simulator):")
        for p in PATIENTS:
            if db.get(Patient, p["id"]):
                continue
            key = secrets.token_urlsafe(24) if args.random_keys else demo_key(p["id"])
            state = {}
            if p["sim"] is None:
                state = {"last_seen": (utcnow() - timedelta(minutes=205)).isoformat(), "status": "ok",
                         "why": "Last strip before the band went offline was sinus rhythm.", "quality": "Good"}
            db.add(Patient(id=p["id"], name=p["name"], age=p["age"], sex=p["sex"], condition=p["condition"],
                           location=p["location"], device_label=p["device_label"], device_key=key, bp=p["bp"],
                           ehr=p["ehr"], baseline=p["baseline"], state=state))
            db.flush()
            history(db, p, rng)
            print(f"  {p['id']:3s} {p['name']:18s} {key}")
        db.commit()
    print("Users: doctor / doctor123, caregiver / care123 (demo only; change before any real use)")


if __name__ == "__main__":
    main()
