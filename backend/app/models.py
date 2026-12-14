from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from .database import Base


def utcnow() -> datetime:
    """Naive UTC timestamp (SQLite does not keep time zones)."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True)
    password_hash: Mapped[str] = mapped_column(String(256))
    role: Mapped[str] = mapped_column(String(16), default="doctor")  # doctor | caregiver | admin


class Patient(Base):
    __tablename__ = "patients"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    name: Mapped[str] = mapped_column(String(128))
    age: Mapped[int] = mapped_column(Integer)
    sex: Mapped[str] = mapped_column(String(1))  # "M" | "F"
    condition: Mapped[str] = mapped_column(String(256), default="")
    location: Mapped[str] = mapped_column(String(128), default="")
    device_label: Mapped[str] = mapped_column(String(128), default="")
    device_key: Mapped[str] = mapped_column(String(128))
    bp: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)  # last cuff reading, e.g. "128/76"
    # EHR risk factors: {"chf":0,"htn":1,"dm":0,"stroke":0,"vasc":0}
    ehr: Mapped[dict] = mapped_column(JSON, default=dict)
    # Digital-twin baseline: {"hr":72,"hrv":34,"spo2":96,"qtc":440,"n":120}
    baseline: Mapped[dict] = mapped_column(JSON, default=dict)
    # Live state: last_seen, battery, spo2, rhythm, rhythm_since, status, why, quality
    state: Mapped[dict] = mapped_column(JSON, default=dict)


class Reading(Base):
    """One analysed 10-second window."""

    __tablename__ = "readings"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    patient_id: Mapped[str] = mapped_column(ForeignKey("patients.id"), index=True)
    ts: Mapped[datetime] = mapped_column(DateTime, index=True, default=utcnow)
    hr: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    hrv: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    spo2: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    qtc: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    rhythm: Mapped[str] = mapped_column(String(16), default="normal")
    probs: Mapped[dict] = mapped_column(JSON, default=dict)
    signal_quality: Mapped[str] = mapped_column(String(8), default="Good")


class Alert(Base):
    __tablename__ = "alerts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    patient_id: Mapped[str] = mapped_column(ForeignKey("patients.id"), index=True)
    ts: Mapped[datetime] = mapped_column(DateTime, index=True, default=utcnow)
    level: Mapped[str] = mapped_column(String(8))  # crit | warn | info
    code: Mapped[str] = mapped_column(String(32))
    text: Mapped[str] = mapped_column(String(256))
    acked_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    acked_by: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
