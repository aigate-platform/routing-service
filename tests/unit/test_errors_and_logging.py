"""Unit tests for PII-safe logging, low-cardinality metrics, error mapping, and FastAPI ops endpoints."""

from __future__ import annotations

import json
import logging

from fastapi.testclient import TestClient

from routing.app import create_ops_app
from routing.clients.interfaces import ClientHttpError, ClientTransportError
from routing.config.settings import RoutingSettings
from routing.observability.logging import SafeJsonFormatter, log_event
from routing.observability.metrics import MetricsRegistry
from routing.orchestration.errors import (
    RoutingErrorCode,
    map_access_http_error,
    map_dispatch_error,
    map_dlp_mask_error,
    map_llm_error,
)


def test_safe_json_logger_blocks_pii_and_non_allowlisted_fields() -> None:
    records: list[str] = []

    class _CaptureHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(self.format(record))

    logger = logging.getLogger("routing.test.safe")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    handler = _CaptureHandler()
    handler.setFormatter(SafeJsonFormatter())
    logger.addHandler(handler)

    log_event(
        logger,
        logging.INFO,
        "test_event",
        message="Contact ivan@example.com or +7-999-123-45-67 using Bearer secret-token-123 and redis://user:pass@host:6379/0",
        request_id="req-42",
        stage="masking",
        # Disallowed fields that MUST be stripped:
        user_text="top secret text",
        api_key="sk-1234567890abcdef",
        replacement_map={"<EMAIL_1>": "ivan@example.com"},
        actor_id="user-1",
    )

    assert len(records) == 1
    parsed = json.loads(records[0])
    raw = records[0]
    assert parsed["request_id"] == "req-42"
    assert parsed["stage"] == "masking"
    assert "user_text" not in parsed
    assert "api_key" not in parsed
    assert "replacement_map" not in parsed
    assert "actor_id" not in parsed
    assert "ivan@example.com" not in raw
    assert "+7-999-123-45-67" not in raw
    assert "secret-token-123" not in raw
    assert "sk-1234567890abcdef" not in raw
    assert "redis://user:pass" not in raw


def test_metrics_render_has_no_high_cardinality_labels() -> None:
    reg = MetricsRegistry()
    reg.set_redis_up(True)
    reg.inc_worker_active()
    reg.observe_job_result("completed", 1.25)
    reg.inc_error("DLP_UNAVAILABLE")
    reg.inc_stage("masking")
    reg.dec_worker_active()

    text = reg.render_prometheus()
    assert 'gateway_redis_up{service="routing"} 1' in text
    assert 'gateway_generation_jobs_total{service="routing",queue="generation",result="completed"} 1' in text
    assert 'gateway_routing_errors_total{service="routing",reason="DLP_UNAVAILABLE"} 1' in text
    assert "request_id" not in text
    assert "user_id" not in text


def test_error_mappers_cover_required_failure_modes() -> None:
    assert map_access_http_error(ClientHttpError("backend", 403, "INCIDENT_READ_ONLY", "ro")).code == RoutingErrorCode.INCIDENT_READ_ONLY
    assert map_access_http_error(ClientHttpError("backend", 403, "FORBIDDEN", "no")).code == RoutingErrorCode.ACCESS_DENIED
    assert map_dispatch_error(ClientHttpError("backend", 409, "CONFIG_CHANGED", "chg")).code == RoutingErrorCode.CONFIG_CHANGED
    assert map_dispatch_error(ClientTransportError("backend", "lost")).code == RoutingErrorCode.DISPATCH_UNKNOWN
    assert map_dlp_mask_error(ClientHttpError("dlp", 503, "DOWN", "down")).code == RoutingErrorCode.DLP_UNAVAILABLE
    assert map_dlp_mask_error(ClientHttpError("dlp", 422, "BAD", "bad")).code == RoutingErrorCode.DLP_INCOMPLETE_RESULT
    assert map_llm_error(ClientTransportError("llm", "timeout", is_timeout=True)).code == RoutingErrorCode.LLM_TIMEOUT
    assert map_llm_error(ClientHttpError("llm", 500, "ERR", "err")).code == RoutingErrorCode.LLM_PROVIDER_ERROR


def test_ops_fastapi_exposes_only_operational_routes() -> None:
    ready_flag = {"ok": False}

    async def _check() -> tuple[bool, str]:
        return (True, "ok") if ready_flag["ok"] else (False, "missing_consumer_group")

    app = create_ops_app(settings=RoutingSettings(), metrics=MetricsRegistry(), readiness_check=_check)
    routes = {route.path for route in app.routes}
    assert {"/health/live", "/health/ready", "/metrics"}.issubset(routes)
    # Must NOT expose any public or internal business routes
    assert not any(p.startswith("/api/") or p.startswith("/internal/") for p in routes)

    client = TestClient(app)
    assert client.get("/health/live").status_code == 200
    assert client.get("/health/ready").status_code == 503

    ready_flag["ok"] = True
    r_ready = client.get("/health/ready")
    assert r_ready.status_code == 200
    assert r_ready.json()["status"] == "ready"

    r_metrics = client.get("/metrics")
    assert r_metrics.status_code == 200
    assert "gateway_redis_up" in r_metrics.text
