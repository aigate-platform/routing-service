"""Operational FastAPI app for C-03 Routing Service (/health/live, /health/ready, /metrics ONLY).

Per AGENTS.md and 05_Межсервисные_API_контракты.md:
- Routing Service exposes ZERO public business API routes.
- Only operational health/readiness and Prometheus scrape endpoints are exposed.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any, Protocol

from fastapi import FastAPI, Response
from fastapi.responses import JSONResponse, PlainTextResponse

from routing.config.settings import RoutingSettings, load_settings
from routing.observability.logging import configure_logging
from routing.observability.metrics import MetricsRegistry


class WorkerLifecycle(Protocol):
    async def start(self) -> None: ...
    async def stop(self) -> None: ...
    async def check_readiness(self) -> tuple[bool, str]: ...


ReadinessFn = Callable[[], Awaitable[tuple[bool, str]]]


def create_ops_app(
    settings: RoutingSettings | None = None,
    metrics: MetricsRegistry | None = None,
    worker: WorkerLifecycle | None = None,
    readiness_check: ReadinessFn | None = None,
) -> FastAPI:
    """Create the operational FastAPI application (no business routes)."""
    cfg = settings or load_settings()
    reg = metrics or MetricsRegistry()
    configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        worker_task: asyncio.Task[Any] | None = None
        if worker is not None:
            worker_task = asyncio.create_task(worker.start(), name="routing-generation-worker")
        try:
            yield
        finally:
            if worker is not None:
                await worker.stop()
            if worker_task is not None and not worker_task.done():
                worker_task.cancel()
                try:
                    await worker_task
                except asyncio.CancelledError:
                    pass

    app = FastAPI(
        title="C-03 Routing Service (Operational)",
        version="0.1.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )

    @app.get("/health/live")
    async def health_live() -> JSONResponse:
        return JSONResponse(
            status_code=200,
            content={"status": "live", "service": cfg.service_name},
        )

    @app.get("/health/ready")
    async def health_ready() -> JSONResponse:
        if readiness_check is not None:
            ready, reason = await readiness_check()
        elif worker is not None:
            ready, reason = await worker.check_readiness()
        else:
            ready, reason = False, "worker_not_configured"

        reg.set_redis_up(ready)
        status_code = 200 if ready else 503
        return JSONResponse(
            status_code=status_code,
            content={
                "status": "ready" if ready else "not_ready",
                "service": cfg.service_name,
                "reason": reason,
            },
        )

    @app.get("/metrics")
    async def prometheus_metrics() -> Response:
        return PlainTextResponse(
            content=reg.render_prometheus(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    return app
