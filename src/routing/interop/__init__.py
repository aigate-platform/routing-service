"""Взаимозаменяемость DLP (R06): клиент общего профиля DLP Interop v1.0 (DRAFT)."""

from routing.interop.client import (
    InteropCheckRequest,
    InteropCheckResult,
    InteropDLPClient,
    InteropFragment,
    InteropIncident,
    InteropVerdict,
)

__all__ = [
    "InteropCheckRequest",
    "InteropCheckResult",
    "InteropDLPClient",
    "InteropFragment",
    "InteropIncident",
    "InteropVerdict",
]
