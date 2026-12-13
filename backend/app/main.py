"""FastAPI application entry point.

Run (from the backend/ folder):
    uvicorn app.main:app --reload --port 8000
API docs: http://localhost:8000/docs
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from . import __version__
from .anatomy import structure_catalog
from .api import routes_analysis, routes_cases, routes_conference
from .api.deps import get_store
from .config import REPO_ROOT, get_settings

log = logging.getLogger("cardiovision")

DEMO_CASES = [
    ("demo-tof", "tof", "Demo — Tetralogy of Fallot phantom"),
    ("demo-vsd", "vsd", "Demo — Perimembranous VSD phantom"),
    ("demo-normal", "normal", "Demo — Normal heart phantom"),
]


def ensure_demo_cases() -> None:
    from .services.phantom import PhantomParams, generate_phantom
    store = get_store()
    for case_id, variant, name in DEMO_CASES:
        if store.exists(case_id):
            continue
        params = PhantomParams.preset(variant, spacing_mm=get_settings().working_spacing_mm)
        store.create(generate_phantom(params), name=name, source="phantom",
                     age_years=params.age_years, case_id=case_id)
        store.process(case_id)
        log.info("Created demo case %s", case_id)


@asynccontextmanager
async def lifespan(_: FastAPI):
    if get_settings().create_demo_cases:
        ensure_demo_cases()
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="CardioVision AI", version=__version__, lifespan=lifespan,
                  description="Pediatric CHD 3D surgical rehearsal platform. Research and education use only.")
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=True,
                       allow_methods=["*"], allow_headers=["*"])

    @app.get("/api/health", tags=["meta"])
    def health():
        return {"status": "ok", "version": __version__,
                "intended_use": "Research, surgical rehearsal and education only. Not a medical device."}

    @app.get("/api/structures", tags=["meta"])
    def structures():
        return structure_catalog()

    app.include_router(routes_cases.router)
    app.include_router(routes_analysis.router)
    app.include_router(routes_conference.router)

    # Serve the built frontend (frontend/dist) if present, for single-process deploys.
    dist = REPO_ROOT / "frontend" / "dist"
    if Path(dist / "index.html").exists():
        app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
    return app


app = create_app()
