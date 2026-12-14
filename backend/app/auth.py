"""Password hashing (PBKDF2), JWT for clinicians, per-patient keys for devices."""
import base64
import hashlib
import hmac
import os
from datetime import datetime, timedelta, timezone
from typing import Optional

import jwt
from fastapi import Header, HTTPException

from .config import settings

_ITER = 200_000


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, _ITER)
    return base64.b64encode(salt + dk).decode()


def verify_password(password: str, stored: str) -> bool:
    raw = base64.b64decode(stored)
    salt, dk = raw[:16], raw[16:]
    return hmac.compare_digest(dk, hashlib.pbkdf2_hmac("sha256", password.encode(), salt, _ITER))


def create_token(username: str, role: str) -> str:
    exp = datetime.now(timezone.utc) + timedelta(hours=settings.jwt_hours)
    return jwt.encode({"sub": username, "role": role, "exp": exp}, settings.jwt_secret, algorithm="HS256")


def decode_token(token: Optional[str]) -> dict:
    if not settings.auth_enabled:
        return {"sub": "dev", "role": "doctor"}
    if not token:
        raise HTTPException(401, "Login required")
    try:
        return jwt.decode(token, settings.jwt_secret, algorithms=["HS256"])
    except jwt.PyJWTError:
        raise HTTPException(401, "Invalid or expired token")


def current_user(authorization: Optional[str] = Header(default=None)) -> dict:
    """FastAPI dependency for clinician endpoints."""
    token = authorization[7:] if authorization and authorization.startswith("Bearer ") else None
    return decode_token(token)


def device_ok(patient, key: str) -> bool:
    return bool(key) and hmac.compare_digest(patient.device_key.encode(), key.encode())
