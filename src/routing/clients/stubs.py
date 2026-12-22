"""Explicit stub implementations for Backend, File, ML, DLP, and LLM clients.

Used for skeleton bootstrapping and verifying interface compliance before
real downstream services or team mocks are wired in. Never used as production fakes.
"""

from __future__ import annotations

from routing.clients.interfaces import (
    BackendClientProtocol,
    DLPClientProtocol,
    FileClientProtocol,
    FileTextPollResult,
    LLMClientProtocol,
    MLClientProtocol,
)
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


class StubBackendClient(BackendClientProtocol):
    async def claim_request(self, request_id: str, body: ClaimRequest, *, trace_id: str) -> ClaimResponse:
        raise NotImplementedError("BackendClient.claim_request stub")

    async def get_request_context(
        self, request_id: str, *, execution_id: str, trace_id: str
    ) -> RequestContextDTO:
        raise NotImplementedError("BackendClient.get_request_context stub")

    async def update_stage(
        self, request_id: str, body: StageUpdateRequest, *, execution_id: str, trace_id: str
    ) -> AckDTO:
        raise NotImplementedError("BackendClient.update_stage stub")

    async def check_access(self, body: AccessCheckRequest, *, trace_id: str) -> AccessResultDTO:
        raise NotImplementedError("BackendClient.check_access stub")

    async def check_quota(
        self, body: QuotaCheckRequest, *, execution_id: str, trace_id: str
    ) -> QuotaResultDTO:
        raise NotImplementedError("BackendClient.check_quota stub")

    async def reserve_quota(
        self, body: QuotaCheckRequest, *, execution_id: str, trace_id: str
    ) -> QuotaResultDTO:
        raise NotImplementedError("BackendClient.reserve_quota stub")

    async def record_dlp_event(
        self, request_id: str, body: DlpEventRequest, *, execution_id: str, trace_id: str
    ) -> AckDTO:
        raise NotImplementedError("BackendClient.record_dlp_event stub")

    async def authorize_dispatch(
        self, request_id: str, body: DispatchRequest, *, execution_id: str, trace_id: str
    ) -> DispatchResponse:
        raise NotImplementedError("BackendClient.authorize_dispatch stub")

    async def record_dispatch_observation(
        self, request_id: str, body: DispatchObservationRequest, *, execution_id: str, trace_id: str
    ) -> AckDTO:
        raise NotImplementedError("BackendClient.record_dispatch_observation stub")

    async def finalize_request(
        self, request_id: str, body: FinalizeRequest, *, execution_id: str, trace_id: str
    ) -> FinalizeResponse:
        raise NotImplementedError("BackendClient.finalize_request stub")

    async def get_settings(self, *, trace_id: str) -> SettingsDTO:
        raise NotImplementedError("BackendClient.get_settings stub")

    async def get_model_connection(
        self,
        model_id: str,
        *,
        trace_id: str,
        request_id: str | None = None,
        execution_id: str | None = None,
    ) -> ModelConnectionDTO:
        raise NotImplementedError("BackendClient.get_model_connection stub")

    async def report_model_availability(
        self, model_id: str, body: ModelAvailabilityRequest, *, trace_id: str
    ) -> AckDTO:
        raise NotImplementedError("BackendClient.report_model_availability stub")


class StubFileClient(FileClientProtocol):
    async def read_skills(
        self, body: SkillsReadRequest, *, request_id: str, execution_id: str, trace_id: str
    ) -> SkillsReadResponse:
        raise NotImplementedError("FileClient.read_skills stub")

    async def prepare_file(
        self,
        file_id: str,
        body: FilePrepareRequest,
        *,
        request_id: str,
        execution_id: str,
        trace_id: str,
    ) -> FileInfoDTO:
        raise NotImplementedError("FileClient.prepare_file stub")

    async def get_file_text(
        self, file_id: str, *, request_id: str, execution_id: str, trace_id: str
    ) -> FileTextPollResult:
        raise NotImplementedError("FileClient.get_file_text stub")

    async def read_source_file(self, body: ReadSourceRequest, *, trace_id: str) -> SourceTextDTO:
        raise NotImplementedError("FileClient.read_source_file stub")


class StubMLClient(MLClientProtocol):
    async def rag_search(
        self, body: RagSearchRequest, *, request_id: str, execution_id: str, trace_id: str
    ) -> RagSearchResponse:
        raise NotImplementedError("MLClient.rag_search stub")

    async def compress(
        self, body: CompressRequest, *, request_id: str, execution_id: str, trace_id: str
    ) -> CompressResponse:
        raise NotImplementedError("MLClient.compress stub")


class StubDLPClient(DLPClientProtocol):
    async def mask(self, body: MaskRequest, *, trace_id: str) -> MaskResultDTO:
        raise NotImplementedError("DLPClient.mask stub")

    async def restore(self, body: RestoreRequest, *, trace_id: str) -> RestoreResultDTO:
        raise NotImplementedError("DLPClient.restore stub")


class StubLLMClient(LLMClientProtocol):
    async def generate(self, request: LLMGenerateRequest, *, trace_id: str) -> LLMGenerateResponse:
        raise NotImplementedError("LLMClient.generate stub")
