"""Runtime configuration for C-03 Routing Service (env + mvp-settings.json)."""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class TimeoutSettings:
    connect: float = 3.0
    internal_http: float = 10.0
    mask: float = 10.0
    restore: float = 10.0
    rag: float = 15.0
    compression: float = 30.0
    finalization_reserve: float = 15.0
    file_poll_interval: float = 0.5


@dataclass(frozen=True, slots=True)
class RoutingSettings:
    app_env: str = "development"
    service_name: str = "routing-worker"
    instance_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    log_level: str = "INFO"

    ops_host: str = "127.0.0.1"
    ops_port: int = 9101

    redis_url: str = ""
    generation_stream_key: str = "jobs:generation"
    generation_consumer_group: str = "routing-workers"
    generation_workers: int = 2
    redis_read_block_ms: int = 1000
    redis_max_payload_bytes: int = 4096
    ack_delete_lua_path: Path | None = None

    generation_deadline_seconds: int = 600
    rag_recent_messages: int = 6
    rag_max_fragments: int = 6
    rag_max_tokens: int = 2048  # верхняя граница max_tokens для M01; фактический бюджет считается по окну

    backend_base_url: str = ""
    backend_service_token: str = ""
    file_base_url: str = ""
    file_service_token: str = ""
    ml_base_url: str = ""
    ml_service_token: str = ""
    dlp_base_url: str = ""
    dlp_service_token: str = ""
    # Выбор реализаций (routing.clients.factory)
    file_client_mode: str = "auto"
    ml_client_mode: str = "auto"
    dlp_mode: str = "auto"
    dlp_interop_base_url: str = ""
    dlp_interop_service_token: str = ""
    dlp_interop_timeout: float = 30.0
    dlp_interop_poll_interval: float = 0.5

    llama_base_url: str = ""
    llama_service_token: str = ""

    tls_ca_file: str = ""
    tls_cert_file: str = ""
    tls_key_file: str = ""
    llm_provider_policy_path: str = ""

    timeouts: TimeoutSettings = field(default_factory=TimeoutSettings)

    def consumer_name(self, slot: int) -> str:
        """Return safe unique consumer name `<service>-<instance>-<slot>` (never PII/user_id)."""
        return f"{self.service_name}-{self.instance_id}-{slot}"


def _read_secret_file(path_str: str) -> str:
    if not path_str:
        return ""
    p = Path(path_str)
    if not p.is_file():
        return ""
    return p.read_text(encoding="utf-8").strip()


def _load_json_optional(path_str: str) -> dict[str, Any]:
    if not path_str:
        return {}
    p = Path(path_str)
    if not p.is_file():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def load_settings(env: dict[str, str] | None = None) -> RoutingSettings:
    """Load RoutingSettings from environment variables and mvp-settings.json without secrets in logs."""
    source = dict(os.environ) if env is None else dict(env)

    mvp_path = source.get(
        "MVP_SETTINGS_PATH",
        "Разбивка на микросервисы/Разбивка на микросервисы/C-03_Routing_Service/appendices/mvp-settings.json",
    )
    redis_params_path = source.get(
        "REDIS_PARAMETERS_PATH",
        "Разбивка на микросервисы/Разбивка на микросервисы/C-03_Routing_Service/appendices/redis/parameters.json",
    )
    ack_lua_str = source.get(
        "REDIS_ACK_DELETE_LUA_PATH",
        "Разбивка на микросервисы/Разбивка на микросервисы/C-03_Routing_Service/appendices/redis/ack_delete.lua",
    )

    mvp = _load_json_optional(mvp_path)
    redis_params = _load_json_optional(redis_params_path)

    timeouts_raw = mvp.get("timeouts_seconds", {})
    timeouts = TimeoutSettings(
        connect=float(timeouts_raw.get("connect", 3)),
        internal_http=float(timeouts_raw.get("internal_http", 10)),
        mask=float(timeouts_raw.get("mask", 10)),
        restore=float(timeouts_raw.get("restore", 10)),
        rag=float(timeouts_raw.get("rag", 15)),
        compression=float(timeouts_raw.get("compression", 30)),
        finalization_reserve=float(timeouts_raw.get("finalization_reserve", 15)),
    )

    q1_cfg = redis_params.get("queues", {}).get("jobs:generation", {})
    rag_cfg = mvp.get("rag", {})

    workers = int(source.get("GENERATION_WORKERS", q1_cfg.get("worker_slots_total", 2)))
    if workers < 1:
        raise ValueError("GENERATION_WORKERS must be >= 1")

    ack_lua_path = Path(ack_lua_str) if ack_lua_str and Path(ack_lua_str).is_file() else None

    return RoutingSettings(
        app_env=source.get("APP_ENV", "development"),
        service_name=source.get("SERVICE_NAME", "routing-worker"),
        log_level=source.get("LOG_LEVEL", "INFO"),
        ops_host=source.get("OPS_HOST", "127.0.0.1"),
        ops_port=int(source.get("OPS_PORT", "9101")),
        redis_url=source.get("REDIS_URL", ""),
        generation_stream_key=source.get("GENERATION_STREAM_KEY", "jobs:generation"),
        generation_consumer_group=source.get(
            "GENERATION_CONSUMER_GROUP", q1_cfg.get("group", "routing-workers")
        ),
        generation_workers=workers,
        redis_read_block_ms=int(redis_params.get("read_block_ms", 1000)),
        redis_max_payload_bytes=int(redis_params.get("max_payload_bytes", 4096)),
        ack_delete_lua_path=ack_lua_path,
        generation_deadline_seconds=int(mvp.get("generation_deadline_seconds", 600)),
        rag_recent_messages=int(rag_cfg.get("recent_messages", 6)),
        rag_max_fragments=int(rag_cfg.get("max_fragments", 6)),
        rag_max_tokens=int(source.get("RAG_MAX_TOKENS") or 2048),
        backend_base_url=source.get("BACKEND_BASE_URL", ""),
        backend_service_token=_read_secret_file(source.get("BACKEND_SERVICE_TOKEN_FILE", "")),
        file_base_url=source.get("FILE_BASE_URL", ""),
        file_service_token=_read_secret_file(source.get("FILE_SERVICE_TOKEN_FILE", "")),
        ml_base_url=source.get("ML_BASE_URL", ""),
        ml_service_token=_read_secret_file(source.get("ML_SERVICE_TOKEN_FILE", "")),
        dlp_base_url=source.get("DLP_BASE_URL", ""),
        dlp_service_token=_read_secret_file(source.get("DLP_SERVICE_TOKEN_FILE", "")),
        file_client_mode=source.get("FILE_CLIENT_MODE") or "auto",
        ml_client_mode=source.get("ML_CLIENT_MODE") or "auto",
        dlp_mode=source.get("DLP_MODE") or "auto",
        dlp_interop_base_url=source.get("DLP_INTEROP_BASE_URL", ""),
        dlp_interop_service_token=_read_secret_file(source.get("DLP_INTEROP_SERVICE_TOKEN_FILE", "")),
        dlp_interop_timeout=float(source.get("DLP_INTEROP_TIMEOUT_SECONDS") or 30),
        dlp_interop_poll_interval=float(source.get("DLP_INTEROP_POLL_INTERVAL_SECONDS") or 0.5),
        llama_base_url=source.get("LLAMA_BASE_URL", ""),
        llama_service_token=_read_secret_file(source.get("LLAMA_SERVICE_TOKEN_FILE", "")),
        tls_ca_file=source.get("TLS_CA_FILE", ""),
        tls_cert_file=source.get("TLS_CERT_FILE", ""),
        tls_key_file=source.get("TLS_KEY_FILE", ""),
        llm_provider_policy_path=source.get("LLM_PROVIDER_POLICY_PATH", ""),
        timeouts=timeouts,
    )
