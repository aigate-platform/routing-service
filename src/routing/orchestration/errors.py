"""Canonical error codes, warning codes, and error mapping for Routing Service.

Rules:
- Fail-closed for every mandatory step prior to B13 dispatch (0 LLM calls).
- After B13 dispatch: no retries, no automatic model switching.
- RESTORE_INCOMPLETE after successful LLM response is a Warning on `completed`, NOT a failure.
- Error messages never leak raw texts, PII, API keys, or replacement maps.
"""

from __future__ import annotations

from enum import StrEnum

from routing.clients.interfaces import ClientHttpError, ClientTransportError
from routing.contracts.dto import ErrorDTO, WarningDTO


class RoutingErrorCode(StrEnum):
    ACCESS_DENIED = "ACCESS_DENIED"
    INCIDENT_READ_ONLY = "INCIDENT_READ_ONLY"
    USER_BLOCKED = "USER_BLOCKED"
    CHAT_BUSY = "CHAT_BUSY"
    IDEMPOTENCY_CONFLICT = "IDEMPOTENCY_CONFLICT"
    ATTACHMENT_NOT_READY = "ATTACHMENT_NOT_READY"
    ATTACHMENT_FAILED = "ATTACHMENT_FAILED"
    ATTACHMENT_TIMEOUT = "ATTACHMENT_TIMEOUT"
    SKILL_UNAVAILABLE = "SKILL_UNAVAILABLE"
    DLP_UNAVAILABLE = "DLP_UNAVAILABLE"
    DLP_INCOMPLETE_RESULT = "DLP_INCOMPLETE_RESULT"
    DLP_TTL_INSUFFICIENT = "DLP_TTL_INSUFFICIENT"
    DLP_BLOCKED = "DLP_BLOCKED"  # только режим Interop: чужой DLP вернул verdict=block
    NO_ELIGIBLE_MODEL = "NO_ELIGIBLE_MODEL"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
    QUOTA_EXCEEDED = "QUOTA_EXCEEDED"
    CONTEXT_TOO_LARGE = "CONTEXT_TOO_LARGE"
    SOURCE_UNAVAILABLE = "SOURCE_UNAVAILABLE"
    CONFIG_CHANGED = "CONFIG_CHANGED"
    DISPATCH_DENIED = "DISPATCH_DENIED"
    DISPATCH_UNKNOWN = "DISPATCH_UNKNOWN"
    LLM_PROVIDER_ERROR = "LLM_PROVIDER_ERROR"
    LLM_TIMEOUT = "LLM_TIMEOUT"
    LLM_INVALID_RESPONSE = "LLM_INVALID_RESPONSE"
    REQUEST_TIMEOUT = "REQUEST_TIMEOUT"
    INTERNAL_ERROR = "INTERNAL_ERROR"


class RoutingWarningCode(StrEnum):
    RAG_UNAVAILABLE = "RAG_UNAVAILABLE"
    COMPRESSION_SKIPPED = "COMPRESSION_SKIPPED"
    RESTORE_INCOMPLETE = "RESTORE_INCOMPLETE"


SAFE_ERROR_MESSAGES: dict[RoutingErrorCode, str] = {
    RoutingErrorCode.ACCESS_DENIED: "Access to chat or requested sources is denied.",
    RoutingErrorCode.INCIDENT_READ_ONLY: "Incident review access is read-only and cannot start generation.",
    RoutingErrorCode.USER_BLOCKED: "User account is blocked.",
    RoutingErrorCode.CHAT_BUSY: "Another generation request is already active in this chat.",
    RoutingErrorCode.IDEMPOTENCY_CONFLICT: "Idempotency-Key was already used with a different request payload.",
    RoutingErrorCode.ATTACHMENT_NOT_READY: "Mandatory attachment text is not ready.",
    RoutingErrorCode.ATTACHMENT_FAILED: "Mandatory attachment text extraction failed.",
    RoutingErrorCode.ATTACHMENT_TIMEOUT: "Timed out waiting for mandatory attachment extraction.",
    RoutingErrorCode.SKILL_UNAVAILABLE: "One or more selected skills are unavailable or forbidden.",
    RoutingErrorCode.DLP_UNAVAILABLE: "DLP service is unavailable; request blocked fail-closed.",
    RoutingErrorCode.DLP_INCOMPLETE_RESULT: "DLP returned an incomplete or mismatched masking result.",
    RoutingErrorCode.DLP_TTL_INSUFFICIENT: "DLP masking TTL does not cover the request deadline.",
    RoutingErrorCode.DLP_BLOCKED: "Request was blocked by the external DLP policy.",
    RoutingErrorCode.NO_ELIGIBLE_MODEL: "No eligible model satisfies availability, context window, and quota.",
    RoutingErrorCode.MODEL_UNAVAILABLE: "Selected model is disabled or unavailable.",
    RoutingErrorCode.QUOTA_EXCEEDED: "Personal token quota is insufficient for the requested model.",
    RoutingErrorCode.CONTEXT_TOO_LARGE: "Mandatory context exceeds the model input token limit.",
    RoutingErrorCode.SOURCE_UNAVAILABLE: "One or more included sources were deleted or revoked before dispatch.",
    RoutingErrorCode.CONFIG_CHANGED: "Model or system configuration changed before dispatch.",
    RoutingErrorCode.DISPATCH_DENIED: "Dispatch authorization was denied by Backend.",
    RoutingErrorCode.DISPATCH_UNKNOWN: "Dispatch authorization outcome is unknown; LLM was not called.",
    RoutingErrorCode.LLM_PROVIDER_ERROR: "LLM provider returned an error.",
    RoutingErrorCode.LLM_TIMEOUT: "LLM provider request timed out.",
    RoutingErrorCode.LLM_INVALID_RESPONSE: "LLM provider returned an invalid or unsupported response.",
    RoutingErrorCode.REQUEST_TIMEOUT: "Generation request exceeded its absolute deadline.",
    RoutingErrorCode.INTERNAL_ERROR: "Internal routing error.",
}


class OrchestrationError(Exception):
    """Domain error mapped to a terminal failed ErrorDTO."""

    def __init__(
        self,
        code: RoutingErrorCode,
        message: str | None = None,
        *,
        details: dict[str, object] | None = None,
    ) -> None:
        safe_msg = message or SAFE_ERROR_MESSAGES[code]
        super().__init__(f"{code.value}: {safe_msg}")
        self.code = code
        self.safe_message = safe_msg
        self.details = details

    def to_error_dto(self, *, trace_id: str, request_id: str) -> ErrorDTO:
        return ErrorDTO(
            code=self.code.value,
            message=self.safe_message,
            trace_id=trace_id,
            request_id=request_id,
            details=self.details,
        )


def make_warning(code: RoutingWarningCode, message: str) -> WarningDTO:
    return WarningDTO(code=code.value, message=message)


def map_access_http_error(exc: ClientHttpError) -> OrchestrationError:
    if exc.code == RoutingErrorCode.INCIDENT_READ_ONLY.value:
        return OrchestrationError(RoutingErrorCode.INCIDENT_READ_ONLY)
    if exc.code == RoutingErrorCode.USER_BLOCKED.value:
        return OrchestrationError(RoutingErrorCode.USER_BLOCKED)
    if exc.status_code in (401, 403, 404):
        return OrchestrationError(RoutingErrorCode.ACCESS_DENIED, details={"upstream_code": exc.code})
    return OrchestrationError(RoutingErrorCode.ACCESS_DENIED, details={"upstream_status": exc.status_code})


def map_dispatch_error(exc: Exception) -> OrchestrationError:
    if isinstance(exc, ClientHttpError):
        if exc.code == RoutingErrorCode.CONFIG_CHANGED.value:
            return OrchestrationError(RoutingErrorCode.CONFIG_CHANGED)
        if exc.status_code in (401, 403):
            return OrchestrationError(RoutingErrorCode.ACCESS_DENIED, details={"upstream_code": exc.code})
        if exc.status_code == 404:
            return OrchestrationError(RoutingErrorCode.SOURCE_UNAVAILABLE, details={"upstream_code": exc.code})
        if exc.status_code == 410:
            return OrchestrationError(RoutingErrorCode.REQUEST_TIMEOUT, details={"upstream_code": exc.code})
        return OrchestrationError(RoutingErrorCode.DISPATCH_DENIED, details={"upstream_code": exc.code})
    if isinstance(exc, ClientTransportError):
        return OrchestrationError(RoutingErrorCode.DISPATCH_UNKNOWN)
    return OrchestrationError(RoutingErrorCode.INTERNAL_ERROR)


def map_dlp_mask_error(exc: Exception) -> OrchestrationError:
    if isinstance(exc, OrchestrationError):
        return exc
    if isinstance(exc, ClientHttpError):
        if exc.code == RoutingErrorCode.DLP_BLOCKED.value:
            return OrchestrationError(RoutingErrorCode.DLP_BLOCKED)
        if exc.status_code in (400, 409, 422) or exc.code in ("CONTRACT_VIOLATION", "DLP_INCOMPLETE_RESULT"):
            return OrchestrationError(RoutingErrorCode.DLP_INCOMPLETE_RESULT, details={"upstream_code": exc.code})
        return OrchestrationError(RoutingErrorCode.DLP_UNAVAILABLE, details={"upstream_status": exc.status_code})
    if isinstance(exc, ClientTransportError):
        return OrchestrationError(RoutingErrorCode.DLP_UNAVAILABLE)
    return OrchestrationError(RoutingErrorCode.DLP_UNAVAILABLE)


def map_llm_error(exc: Exception) -> OrchestrationError:
    if isinstance(exc, OrchestrationError):
        return exc
    if isinstance(exc, ClientTransportError):
        if exc.is_timeout:
            return OrchestrationError(RoutingErrorCode.LLM_TIMEOUT)
        return OrchestrationError(RoutingErrorCode.LLM_PROVIDER_ERROR)
    if isinstance(exc, ClientHttpError):
        if exc.status_code == 504:
            return OrchestrationError(RoutingErrorCode.LLM_TIMEOUT)
        return OrchestrationError(
            RoutingErrorCode.LLM_PROVIDER_ERROR,
            details={"upstream_status": exc.status_code, "upstream_code": exc.code},
        )
    return OrchestrationError(RoutingErrorCode.LLM_PROVIDER_ERROR)
