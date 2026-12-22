"""Unified typed client interfaces for Backend, File, ML, DLP, and LLM.

Maria and Ilya implement concrete HTTP clients and mocks against these protocols
using the shared Pydantic DTOs in `routing.contracts.dto`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from routing.contracts.dto import (
    AccessCheckRequest,
    AccessResultDTO,
    AckDTO,
    ClaimRequest,
    ClaimResponse,
    CompressRequest,
    CompressResponse,
    DispatchObservationRequest,
    DispatchRequest,
    DispatchResponse,
    DlpEventRequest,
    FileInfoDTO,
    FilePrepareRequest,
    FinalizeRequest,
    FinalizeResponse,
    LLMGenerateRequest,
    LLMGenerateResponse,
    MaskRequest,
    MaskResultDTO,
    ModelAvailabilityRequest,
    ModelConnectionDTO,
    QuotaCheckRequest,
    QuotaResultDTO,
    RagSearchRequest,
    RagSearchResponse,
    ReadSourceRequest,
    RequestContextDTO,
    RestoreRequest,
    RestoreResultDTO,
    SettingsDTO,
    SkillsReadRequest,
    SkillsReadResponse,
    SourceTextDTO,
    StageUpdateRequest,
)


class ClientError(Exception):
    """Base error raised by downstream clients."""


class ClientHttpError(ClientError):
    """Structured HTTP error response from a downstream service."""

    def __init__(
        self,
        service: str,
        status_code: int,
        code: str,
        message: str,
        trace_id: str | None = None,
        details: dict[str, object] | None = None,
    ) -> None:
        super().__init__(f"{service} HTTP {status_code}: {code}")
        self.service = service
        self.status_code = status_code
        self.code = code
        self.error_message = message
        self.trace_id = trace_id
        self.details = details


class ClientTransportError(ClientError):
    """Network/timeout/connection error where downstream outcome may be unknown."""

    def __init__(
        self,
        service: str,
        reason: str,
        *,
        definitely_not_sent: bool = False,
        is_timeout: bool = False,
    ) -> None:
        super().__init__(f"{service} transport error: {reason}")
        self.service = service
        self.reason = reason
        self.definitely_not_sent = definitely_not_sent
        self.is_timeout = is_timeout


@dataclass(frozen=True, slots=True)
class FileTextPollResult:
    """Result of F06 GET /internal/v1/files/{id}/text (200 ready or 202 pending)."""

    ready: bool
    source_text: SourceTextDTO | None = None
    file_info: FileInfoDTO | None = None


class BackendClientProtocol(Protocol):
    """Consumed Backend internal API operations (B05, B11, B12, B13, B14, B15, B18)."""

    async def claim_request(
        self,
        request_id: str,
        body: ClaimRequest,
        *,
        trace_id: str,
    ) -> ClaimResponse: ...

    async def get_request_context(
        self,
        request_id: str,
        *,
        execution_id: str,
        trace_id: str,
    ) -> RequestContextDTO: ...

    async def update_stage(
        self,
        request_id: str,
        body: StageUpdateRequest,
        *,
        execution_id: str,
        trace_id: str,
    ) -> AckDTO: ...

    async def check_access(
        self,
        body: AccessCheckRequest,
        *,
        trace_id: str,
    ) -> AccessResultDTO: ...

    async def check_quota(
        self,
        body: QuotaCheckRequest,
        *,
        execution_id: str,
        trace_id: str,
    ) -> QuotaResultDTO: ...

    async def reserve_quota(
        self,
        body: QuotaCheckRequest,
        *,
        execution_id: str,
        trace_id: str,
    ) -> QuotaResultDTO: ...

    async def record_dlp_event(
        self,
        request_id: str,
        body: DlpEventRequest,
        *,
        execution_id: str,
        trace_id: str,
    ) -> AckDTO: ...

    async def authorize_dispatch(
        self,
        request_id: str,
        body: DispatchRequest,
        *,
        execution_id: str,
        trace_id: str,
    ) -> DispatchResponse: ...

    async def record_dispatch_observation(
        self,
        request_id: str,
        body: DispatchObservationRequest,
        *,
        execution_id: str,
        trace_id: str,
    ) -> AckDTO: ...

    async def finalize_request(
        self,
        request_id: str,
        body: FinalizeRequest,
        *,
        execution_id: str,
        trace_id: str,
    ) -> FinalizeResponse: ...

    async def get_settings(self, *, trace_id: str) -> SettingsDTO: ...

    async def get_model_connection(
        self,
        model_id: str,
        *,
        trace_id: str,
        request_id: str | None = None,
        execution_id: str | None = None,
    ) -> ModelConnectionDTO: ...

    async def report_model_availability(
        self,
        model_id: str,
        body: ModelAvailabilityRequest,
        *,
        trace_id: str,
    ) -> AckDTO: ...


class FileClientProtocol(Protocol):
    """Consumed File Service internal API operations (F04, F06, F07)."""

    async def read_skills(
        self,
        body: SkillsReadRequest,
        *,
        request_id: str,
        execution_id: str,
        trace_id: str,
    ) -> SkillsReadResponse: ...

    async def prepare_file(
        self,
        file_id: str,
        body: FilePrepareRequest,
        *,
        request_id: str,
        execution_id: str,
        trace_id: str,
    ) -> FileInfoDTO: ...

    async def get_file_text(
        self,
        file_id: str,
        *,
        request_id: str,
        execution_id: str,
        trace_id: str,
    ) -> FileTextPollResult: ...

    async def read_source_file(
        self,
        body: ReadSourceRequest,
        *,
        trace_id: str,
    ) -> SourceTextDTO: ...


class MLClientProtocol(Protocol):
    """Consumed ML Service internal API operations (M01, M02)."""

    async def rag_search(
        self,
        body: RagSearchRequest,
        *,
        request_id: str,
        execution_id: str,
        trace_id: str,
    ) -> RagSearchResponse: ...

    async def compress(
        self,
        body: CompressRequest,
        *,
        request_id: str,
        execution_id: str,
        trace_id: str,
    ) -> CompressResponse: ...


class DLPClientProtocol(Protocol):
    """Consumed DLP Adapter internal API operations (D01, D02)."""

    async def mask(
        self,
        body: MaskRequest,
        *,
        trace_id: str,
    ) -> MaskResultDTO: ...

    async def restore(
        self,
        body: RestoreRequest,
        *,
        trace_id: str,
    ) -> RestoreResultDTO: ...


class LLMClientProtocol(Protocol):
    """Unified single-shot OpenAI Chat Completions-compatible adapter (X01 / L01).

    Contract invariants:
    - stream=false, 0 automatic retries, follow_redirects=false, trust_env=false.
    - Sends exact immutable payload_bytes whose SHA-256 was authorized by B13 dispatch.
    """

    async def generate(
        self,
        request: LLMGenerateRequest,
        *,
        trace_id: str,
    ) -> LLMGenerateResponse: ...
