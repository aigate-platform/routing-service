"""Entry point for running C-03 Routing Service operational HTTP server + Redis worker."""

from __future__ import annotations

import logging

import uvicorn

from routing.app import create_ops_app
from routing.clients.downstream_http import HttpDLPClient, HttpFileClient, HttpMLClient
from routing.clients.http_clients import HttpBackendClient
from routing.clients.stubs import StubDLPClient, StubFileClient, StubLLMClient, StubMLClient
from routing.config.settings import load_settings
from routing.observability.logging import configure_logging, log_event
from routing.observability.metrics import MetricsRegistry
from routing.orchestration.orchestrator import GenerationOrchestrator
from routing.worker.generation_worker import GenerationWorker
from routing.worker.redis_transport import RedisStreamTransport


def build_application():
    """Assemble FastAPI operational app with configured Redis worker and client adapters."""
    settings = load_settings()
    logger = configure_logging(settings.log_level)
    metrics = MetricsRegistry()

    if not settings.redis_url:
        log_event(
            logger,
            logging.WARNING,
            "starting_without_redis_url",
            message="REDIS_URL is empty; readiness will report not_ready until configured.",
        )
        return create_ops_app(settings=settings, metrics=metrics, worker=None)

    transport = RedisStreamTransport(
        settings.redis_url,
        stream_key=settings.generation_stream_key,
        consumer_group=settings.generation_consumer_group,
        ack_delete_lua_path=settings.ack_delete_lua_path,
        read_block_ms=settings.redis_read_block_ms,
        tls_ca_file=settings.tls_ca_file,
        tls_cert_file=settings.tls_cert_file,
        tls_key_file=settings.tls_key_file,
    )
    backend = HttpBackendClient(
        base_url=settings.backend_base_url or "https://backend.internal:8443",
        service_token=settings.backend_service_token,
        timeout_seconds=settings.timeouts.internal_http,
        connect_timeout_seconds=settings.timeouts.connect,
        verify=settings.tls_ca_file or True,
    )
    # File / ML / DLP: реальный HTTP-клиент, если адрес задан в env, иначе заглушка каркаса.
    http_kwargs = {
        "timeout_seconds": settings.timeouts.internal_http,
        "connect_timeout_seconds": settings.timeouts.connect,
        "verify": settings.tls_ca_file or True,
    }
    files = (
        HttpFileClient(settings.file_base_url, settings.file_service_token, **http_kwargs)
        if settings.file_base_url
        else StubFileClient()
    )
    ml = (
        HttpMLClient(
            settings.ml_base_url,
            settings.ml_service_token,
            **{**http_kwargs, "timeout_seconds": max(settings.timeouts.rag, settings.timeouts.compression)},
        )
        if settings.ml_base_url
        else StubMLClient()
    )
    dlp = (
        HttpDLPClient(
            settings.dlp_base_url,
            settings.dlp_service_token,
            **{**http_kwargs, "timeout_seconds": max(settings.timeouts.mask, settings.timeouts.restore)},
        )
        if settings.dlp_base_url
        else StubDLPClient()
    )
    orchestrator = GenerationOrchestrator(
        backend=backend,
        files=files,
        ml=ml,
        dlp=dlp,
        llm=StubLLMClient(),
        settings=settings,
        metrics=metrics,
        logger=logger,
    )
    worker = GenerationWorker(
        transport=transport,
        executor=orchestrator,
        settings=settings,
        metrics=metrics,
        logger=logger,
    )
    return create_ops_app(settings=settings, metrics=metrics, worker=worker)


if __name__ == "__main__":
    cfg = load_settings()
    uvicorn.run(build_application(), host=cfg.ops_host, port=cfg.ops_port)
