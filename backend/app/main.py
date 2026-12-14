"""CardioTwin API.  Run from backend/:  uvicorn app.main:app --reload"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .config import settings
from .database import Base, engine
from .routers import auth, ingest, live, patients
from .services.inference import get_analyzer

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(engine)
    get_analyzer()  # load the model once at start-up
    yield


app = FastAPI(title="CardioTwin API", version="0.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])



@app.middleware("http")
async def revalidate_dashboard(request, call_next):
    """Make browsers check for a newer dashboard file instead of silently reusing a cached one."""
    response = await call_next(request)
    if not request.url.path.startswith("/api"):
        response.headers["Cache-Control"] = "no-cache"
    return response


app.include_router(auth.router)
app.include_router(ingest.router)
app.include_router(patients.router)
app.include_router(live.router)


@app.get("/api/health")
def health():
    return {"ok": True, "model": get_analyzer().source, "auth": settings.auth_enabled}


# The dashboard is served at / (mounted last so /api and /ws routes win)
app.mount("/", StaticFiles(directory=settings.dashboard_dir, html=True), name="dashboard")
