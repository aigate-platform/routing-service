"""Structured JSON logging strictly excluding user text, PII, keys, and raw payloads."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from typing import Any

# Explicit allowlist of technical metadata fields permitted in structured logs.
# User text, prompts, answers, file contents, replacement maps, API keys, and headers are NEVER allowed.
ALLOWED_LOG_FIELDS: frozenset[str] = frozenset(
    {
        "event",
        "trace_id",
        "request_id",
        "execution_id",
        "dispatch_id",
        "check_id",
        "masking_id",
        "reservation_id",
        "worker_id",
        "consumer",
        "stream",
        "entry_id",
        "stage",
        "from_status",
        "to_status",
        "status",
        "delivery",
        "model_id",
        "model_selection",
        "error_code",
        "warning_code",
        "reason_code",
        "http_status",
        "duration_ms",
        "input_tokens",
        "output_tokens",
        "usage_kind",
        "replacement_count",
        "file_count",
        "skill_count",
        "rag_fragment_count",
        "acked",
        "deleted",
    }
)

_PII_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),  # email
    re.compile(r"\+?\d[\d\s\-()]{8,}\d"),  # phone-like sequences
    re.compile(r"Bearer\s+[A-Za-z0-9._\-]+", re.IGNORECASE),  # bearer tokens
    re.compile(r"sk-[A-Za-z0-9_\-]{8,}"),  # provider keys
    re.compile(r"redis[s]?://[^\s]+", re.IGNORECASE),  # redis URI with credentials
)


def sanitize_message(text: str) -> str:
    """Redact accidental PII/token patterns from free-form log messages."""
    redacted = text
    for pattern in _PII_PATTERNS:
        redacted = pattern.sub("[REDACTED]", redacted)
    return redacted


class SafeJsonFormatter(logging.Formatter):
    """JSON formatter enforcing the technical-field allowlist and redacting messages."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "level": record.levelname,
            "logger": record.name,
            "message": sanitize_message(record.getMessage()),
        }
        extra_fields = getattr(record, "safe_fields", None)
        if isinstance(extra_fields, dict):
            for key, value in extra_fields.items():
                if key in ALLOWED_LOG_FIELDS and value is not None:
                    if isinstance(value, str):
                        payload[key] = sanitize_message(value)
                    else:
                        payload[key] = value
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configure root routing logger with SafeJsonFormatter."""
    logger = logging.getLogger("routing")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(SafeJsonFormatter())
        logger.addHandler(handler)
    logger.propagate = False
    return logger


def log_event(
    logger: logging.Logger,
    level: int,
    event: str,
    message: str = "",
    **fields: Any,
) -> None:
    """Emit a structured log record keeping only allowlisted technical fields."""
    safe_fields = {"event": event}
    for key, value in fields.items():
        if key in ALLOWED_LOG_FIELDS and value is not None:
            safe_fields[key] = value
    logger.log(level, message or event, extra={"safe_fields": safe_fields})
