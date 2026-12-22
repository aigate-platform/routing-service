"""Strict transport payload validation for Redis Stream `jobs:generation`.

Rules from 07_Redis_и_структура_очередей.md:
- Exactly one field named `payload`.
- Valid UTF-8 JSON, <= 4096 bytes.
- No duplicate JSON keys.
- Strict GenerationJobDTO schema (`request_id`, timezone-aware RFC3339 `deadline_at`, no extra fields).
- Never log raw payload content on validation failure.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError

from routing.contracts.dto import GenerationJobDTO


class PayloadValidationError(ValueError):
    """Raised when a Redis stream entry violates the Q1 transport contract."""

    def __init__(self, reason_code: str) -> None:
        super().__init__(reason_code)
        self.reason_code = reason_code


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise PayloadValidationError("DUPLICATE_JSON_KEY")
        result[key] = value
    return result


def parse_generation_job_fields(
    fields: Mapping[str | bytes, str | bytes],
    *,
    max_payload_bytes: int = 4096,
) -> GenerationJobDTO:
    """Validate raw Redis stream fields and parse into GenerationJobDTO."""
    if len(fields) != 1:
        raise PayloadValidationError("INVALID_FIELD_COUNT")

    raw_key, raw_value = next(iter(fields.items()))
    key = raw_key.decode("utf-8", errors="strict") if isinstance(raw_key, bytes) else raw_key
    if key != "payload":
        raise PayloadValidationError("INVALID_FIELD_NAME")

    if isinstance(raw_value, bytes):
        raw_bytes = raw_value
        try:
            payload_str = raw_bytes.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise PayloadValidationError("INVALID_UTF8") from exc
    elif isinstance(raw_value, str):
        payload_str = raw_value
        raw_bytes = payload_str.encode("utf-8")
    else:
        raise PayloadValidationError("INVALID_PAYLOAD_TYPE")

    if len(raw_bytes) == 0 or len(raw_bytes) > max_payload_bytes:
        raise PayloadValidationError("PAYLOAD_SIZE_INVALID")

    try:
        parsed = json.loads(payload_str, object_pairs_hook=_reject_duplicate_keys)
    except PayloadValidationError:
        raise
    except json.JSONDecodeError as exc:
        raise PayloadValidationError("INVALID_JSON") from exc

    if not isinstance(parsed, dict):
        raise PayloadValidationError("PAYLOAD_NOT_OBJECT")

    try:
        return GenerationJobDTO.model_validate(parsed)
    except ValidationError as exc:
        raise PayloadValidationError("SCHEMA_VALIDATION_FAILED") from exc
