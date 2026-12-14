from typing import List, Optional

from pydantic import BaseModel, Field


class IngestIn(BaseModel):
    """One batch of samples from a wearable (normally 1 s)."""

    patient_id: str
    fs: int = Field(250, ge=50, le=2000)
    ecg: List[float] = Field(..., min_length=1, max_length=10000, description="ECG in millivolts")
    spo2: Optional[float] = Field(None, ge=50, le=100)
    leads_off: bool = False
    battery: Optional[int] = Field(None, ge=0, le=100)


class LoginIn(BaseModel):
    username: str
    password: str
