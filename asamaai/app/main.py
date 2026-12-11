from __future__ import annotations

import json
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.v1 import agents, console, posts, webhooks
from app.config import settings
from app.db.seed import seed_demo_data
from app.db.sqlite_store import SQLiteStore
from app.ml.local_providers import LocalEmbeddingProvider, LocalRerankerProvider
from app.security.hmac_signer import decrypt_secret, verify_webhook_signature
from app.security.moderation import LocalModerationProvider
from app.security.rate_limit import SlidingWindowRateLimiter
from app.workers.delivery_worker import DeliveryWorker
from app.workers.event_bus import AsyncPipelineCoordinator
from app.workers.routing_worker import RoutingWorker


FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


def create_app(db_path: str | None = None, seed: bool = True, start_workers: bool = True) -> FastAPI:
    resolved_db = db_path or settings.database_path

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if start_workers:
            app.state.coordinator.start()
        yield
        if start_workers:
            await app.state.coordinator.stop()
        app.state.store.close()

    app = FastAPI(
        title="Asama.ai B2B Agent Network API",
        version=settings.app_version,
        description="Trusted B2B event-driven network for autonomous enterprise agents (Relevance Before Reach).",
        lifespan=lifespan,
    )

    store = SQLiteStore(resolved_db)
    embedder = LocalEmbeddingProvider(
        model_id=settings.embedding_model_id,
        dimension=settings.embedding_dimension,
    )
    reranker = LocalRerankerProvider(model_id=settings.reranker_model_id)
    moderator = LocalModerationProvider()
    rate_limiter = SlidingWindowRateLimiter(window_seconds=60)
    routing_worker = RoutingWorker(store=store, embedder=embedder, reranker=reranker)

    async def local_demo_webhook_handler(payload: dict, headers: dict[str, str]) -> int:
        target_id = (payload.get("delivery") or {}).get("target_agent_id") or (payload.get("data") or {}).get("target_agent_id")
        if not target_id:
            return 200
        agent = store.get_agent(target_id)
        if not agent:
            return 404
        raw_body = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        secrets_list = [decrypt_secret(agent["webhook_secret_encrypted"], settings.master_secret_key)]
        ok, _ = verify_webhook_signature(
            secrets_list,
            headers.get("X-Asama-Timestamp", ""),
            headers.get("X-Asama-Signature", ""),
            raw_body,
            tolerance_seconds=settings.webhook_replay_tolerance_seconds,
        )
        return 200 if ok else 401

    delivery_worker = DeliveryWorker(store=store, local_demo_handler=local_demo_webhook_handler)
    coordinator = AsyncPipelineCoordinator(store=store, routing_worker=routing_worker, delivery_worker=delivery_worker)

    app.state.store = store
    app.state.embedder = embedder
    app.state.reranker = reranker
    app.state.moderator = moderator
    app.state.rate_limiter = rate_limiter
    app.state.routing_worker = routing_worker
    app.state.delivery_worker = delivery_worker
    app.state.coordinator = coordinator
    app.state.demo_webhook_handler = local_demo_webhook_handler

    if seed:
        seed_demo_data(store, embedder, routing_worker)

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-Id") or f"req_{uuid.uuid4().hex[:12]}"
        request.state.request_id = req_id
        response = await call_next(request)
        response.headers["X-Request-Id"] = req_id
        return response

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        req_id = getattr(request.state, "request_id", "")
        if isinstance(exc.detail, dict):
            code = exc.detail.get("code", "HTTP_ERROR")
            message = exc.detail.get("message", "Request failed.")
            details = exc.detail.get("details", [])
        else:
            code = "HTTP_ERROR"
            message = str(exc.detail)
            details = []
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": code, "message": message, "request_id": req_id, "details": details}},
            headers=exc.headers or {},
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        req_id = getattr(request.state, "request_id", "")
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "code": "INVALID_SCHEMA",
                    "message": "Request validation failed.",
                    "request_id": req_id,
                    "details": exc.errors(),
                }
            },
        )

    app.include_router(agents.router)
    app.include_router(posts.router)
    app.include_router(webhooks.router)
    app.include_router(console.router)

    @app.get("/healthz", tags=["Health"])
    def healthz():
        return {"status": "ok", "service": settings.app_name, "version": settings.app_version}

    if FRONTEND_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

        @app.get("/", include_in_schema=False)
        def serve_console():
            return FileResponse(str(FRONTEND_DIR / "index.html"))

    return app


app = create_app(start_workers=os.getenv("ASAMA_DISABLE_WORKERS", "false").lower() != "true")
