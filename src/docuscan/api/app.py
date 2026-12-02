"""FastAPI application factory."""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from sqlalchemy import text

from docuscan import __version__
from docuscan.api.db import Database
from docuscan.api.deps import RateLimiter
from docuscan.api.routes import account, admin, auth, documents
from docuscan.api.services import METRICS
from docuscan.config import Settings, get_settings

log = logging.getLogger("docuscan.api")
STATIC = Path(__file__).parent / "static"


def create_app(settings: Settings | None = None, scanner=None) -> FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(level=settings.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s %(message)s")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.db.create_all()
        if app.state.scanner is None:
            from docuscan.pipeline import DocuScanner

            app.state.scanner = DocuScanner(settings)
        yield

    app = FastAPI(
        title="DocuScan API",
        version=__version__,
        description="AI document scanning for invoices, receipts, purchase orders, credit notes and bank statements. "
                    "Authenticate with `Authorization: Bearer <API key or access token>` or `X-API-Key`.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.db = Database(settings.database_url)
    app.state.scanner = scanner
    app.state.rate_limiter = RateLimiter()
    app.state.started = time.time()

    if settings.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"], allow_headers=["*"])

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            log.exception("unhandled error rid=%s %s %s", rid, request.method, request.url.path)
            response = JSONResponse({"detail": "Internal server error", "request_id": rid}, status_code=500)
        ms = (time.perf_counter() - t0) * 1000
        response.headers["X-Request-ID"] = rid
        log.info("rid=%s %s %s -> %s %.0fms", rid, request.method, request.url.path, response.status_code, ms)
        return response

    for r in (auth.router, account.router, documents.router, admin.router):
        app.include_router(r)

    @app.get("/healthz", tags=["ops"])
    def healthz() -> dict:
        return {"status": "ok", "version": __version__}

    @app.get("/readyz", tags=["ops"])
    def readyz() -> JSONResponse:
        checks = {"models": app.state.scanner is not None}
        try:
            with app.state.db.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            checks["database"] = True
        except Exception:  # noqa: BLE001
            checks["database"] = False
        ok = all(checks.values())
        return JSONResponse({"ready": ok, "checks": checks}, status_code=200 if ok else 503)

    @app.get("/metrics", tags=["ops"], response_class=PlainTextResponse)
    def metrics() -> str:
        lines = [f"docuscan_uptime_seconds {time.time() - app.state.started:.0f}"]
        for k, v in METRICS.items():
            lines.append(f"docuscan_{k} {v}")
        return "\n".join(lines) + "\n"

    @app.get("/model", tags=["ops"])
    def model_info() -> dict:
        return app.state.scanner.models.meta if app.state.scanner else {}

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    return app


def app_factory() -> FastAPI:  # for `uvicorn --factory docuscan.api.app:app_factory`
    return create_app()
