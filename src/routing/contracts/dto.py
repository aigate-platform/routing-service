"""Strict Pydantic v2 DTOs aligned 1-to-1 with OpenAPI 3.1 contracts."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictDTO(BaseModel):
    """Base DTO enforcing additionalProperties: false and UTC-aware datetimes."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True, str_strip_whitespace=False)


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class ScopeKind(StrEnum):
    PERSONAL = "personal"
    PROJECT = "project"
    KNOWLEDGE = "knowledge"


class SourceKind(StrEnum):
    MESSAGE = "message"
    FILE = "file"


class AccessAction(StrEnum):
    READ = "read"
    WRITE = "write"
    DOWNLOAD = "download"
    UPLOAD = "upload"
    ATTACH = "attach"
    RETRIEVE = "retrieve"
    DISPATCH = "dispatch"
    INVESTIGATE = "investigate"
    MANAGE_FILE = "manage_file"
    MANAGE_KNOWLEDGE = "manage_knowledge"
    MANAGE_SKILL = "manage_skill"


class RequestStatus(StrEnum):
    QUEUED = "queued"
    PREPARING = "preparing"
    EXTRACTING = "extracting"
    RETRIEVING = "retrieving"
    COMPRESSING = "compressing"
    MASKING = "masking"
    CHECKING_QUOTA = "checking_quota"
    GENERATING = "generating"
    RESTORING = "restoring"
    COMPLETED = "completed"
    FAILED = "failed"


class RequestStage(StrEnum):
    PREPARING = "preparing"
    EXTRACTING = "extracting"
    RETRIEVING = "retrieving"
    COMPRESSING = "compressing"
    MASKING = "masking"
    CHECKING_QUOTA = "checking_quota"
    GENERATING = "generating"
    RESTORING = "restoring"


class FinalizeStatus(StrEnum):
    COMPLETED = "completed"
    FAILED = "failed"


class DeliveryStatus(StrEnum):
    NOT_SENT = "not_sent"
    ATTEMPTED_UNKNOWN = "attempted_unknown"
    PROVIDER_RESPONDED = "provider_responded"


class UsageKind(StrEnum):
    ACTUAL = "actual"
    ESTIMATED = "estimated"
    UNKNOWN = "unknown"


class QuotaPeriodKind(StrEnum):
    HOUR = "hour"
    DAY = "day"
    WEEK = "week"


class CompressionMode(StrEnum):
    GENTLE = "gentle"
    MEDIUM = "medium"
    STRONG = "strong"


class CavemanMode(StrEnum):
    OFF = "off"
    LITE = "lite"
    MEDIUM = "medium"
    STRONG = "strong"


class DeploymentType(StrEnum):
    EXTERNAL = "external"
    LOCAL = "local"


class OutputLimitField(StrEnum):
    MAX_TOKENS = "max_tokens"
    MAX_COMPLETION_TOKENS = "max_completion_tokens"


class DlpEventStatus(StrEnum):
    DONE = "done"
    FAILED = "failed"


class TextStatusKind(StrEnum):
    UPLOADED = "uploaded"
    QUEUED = "queued"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"


class TextStageKind(StrEnum):
    EXTRACTING = "extracting"
    OCR = "ocr"


class IndexStatusKind(StrEnum):
    NOT_STARTED = "not_started"
    QUEUED = "queued"
    PROCESSING = "processing"
    INDEXED = "indexed"
    FAILED = "failed"


class ReadSourcePurpose(StrEnum):
    INDEX = "index"
    RETRIEVAL = "retrieval"


# ---------------------------------------------------------------------------
# Common Shared DTOs
# ---------------------------------------------------------------------------


class AckDTO(StrictDTO):
    accepted: bool


class ErrorDTO(StrictDTO):
    code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    trace_id: str = Field(min_length=1)
    request_id: str | None = Field(default=None, min_length=1)
    details: dict[str, Any] | None = None


class WarningDTO(StrictDTO):
    code: str = Field(min_length=1)
    message: str = Field(min_length=1)


class ScopeDTO(StrictDTO):
    kind: ScopeKind
    chat_id: str | None = Field(default=None, min_length=1)
    project_id: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _validate_project_scope(self) -> ScopeDTO:
        if self.kind == ScopeKind.PROJECT and not self.project_id:
            raise ValueError("project_id is required when scope.kind == 'project'")
        return self


class LocatorDTO(StrictDTO):
    page: int | None = Field(default=None, ge=1)
    sheet: str | None = Field(default=None, min_length=1)
    section: str | None = Field(default=None, min_length=1)
    start_char: int | None = Field(default=None, ge=0)
    end_char: int | None = Field(default=None, ge=0)


class SourceRefDTO(StrictDTO):
    kind: SourceKind
    source_id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    chat_id: str | None = Field(default=None, min_length=1)
    project_id: str | None = Field(default=None, min_length=1)
    locator: LocatorDTO | None = None


class SourceSegmentDTO(StrictDTO):
    text: str
    locator: LocatorDTO | None = None


class SourceTextDTO(StrictDTO):
    source: SourceRefDTO
    scope: ScopeDTO
    segments: list[SourceSegmentDTO]


class FragmentDTO(StrictDTO):
    id: str = Field(min_length=1)
    text: str


class HistoryMessageDTO(StrictDTO):
    id: str = Field(min_length=1)
    role: Literal["user", "assistant"]
    text: str
    source: SourceRefDTO
    author_id: str | None = Field(default=None, min_length=1)
    author_label: str | None = Field(default=None, min_length=1)


class CompressionConfigDTO(StrictDTO):
    enabled: bool
    mode: CompressionMode
    parameters: dict[str, Any] | None = None

    @field_validator("parameters")
    @classmethod
    def _validate_empty_parameters(cls, v: dict[str, Any] | None) -> dict[str, Any] | None:
        if v is not None and len(v) > 0:
            raise ValueError("parameters must be empty in MVP")
        return v


class GenerationParametersDTO(StrictDTO):
    output_limit_field: OutputLimitField = OutputLimitField.MAX_TOKENS
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)


class ModelDTO(StrictDTO):
    model_id: str = Field(min_length=1)
    provider: str = Field(min_length=1, max_length=128, pattern=r"\S")
    deployment_type: DeploymentType
    provider_model_id: str = Field(min_length=1)
    tokenizer_profile: str = Field(min_length=1, max_length=128, pattern=r"\S")
    enabled: bool
    available: bool
    context_window: int = Field(ge=1)
    max_input_tokens: int = Field(ge=1)
    max_output_tokens: int = Field(ge=1)
    generation_parameters: GenerationParametersDTO
    price_rub_per_token: Decimal = Field(ge=Decimal("0"), le=Decimal("1000000"))
    model_config_version: int = Field(ge=1)

    @field_validator("price_rub_per_token")
    @classmethod
    def _validate_price_precision(cls, v: Decimal) -> Decimal:
        # Must not exceed 8 decimal places per backend.yaml
        exp = v.as_tuple().exponent
        if isinstance(exp, int) and exp < -8:
            raise ValueError("price_rub_per_token must have at most 8 decimal places")
        return v


class ModelConnectionDTO(StrictDTO):
    model_id: str = Field(min_length=1)
    provider: str = Field(min_length=1, max_length=128, pattern=r"\S")
    deployment_type: DeploymentType
    base_url: str = Field(min_length=1)
    provider_model_id: str = Field(min_length=1)
    api_key: str | None = Field(default=None, min_length=1)
    model_config_version: int = Field(ge=1)

    @model_validator(mode="after")
    def _validate_external_key(self) -> ModelConnectionDTO:
        if self.deployment_type == DeploymentType.EXTERNAL and not self.api_key:
            raise ValueError("api_key is required when deployment_type == 'external'")
        return self


class UsageDTO(StrictDTO):
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    kind: UsageKind


class EstimateDTO(StrictDTO):
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)


# ---------------------------------------------------------------------------
# Public Intake & Redis Queue DTOs
# ---------------------------------------------------------------------------


class MessageSendDTO(StrictDTO):
    """Public B09 message intake body (POST /api/v1/chats/{id}/messages)."""

    text: str = Field(min_length=1)
    model: str = Field(min_length=1)
    file_ids: list[str]
    skill_ids: list[str]

    @field_validator("file_ids", "skill_ids")
    @classmethod
    def _validate_unique_non_empty(cls, v: list[str]) -> list[str]:
        if any(not item for item in v):
            raise ValueError("IDs must be non-empty strings")
        if len(set(v)) != len(v):
            raise ValueError("IDs must be unique")
        return v


class AcceptedMessageDTO(StrictDTO):
    """Public B09 response (202 Accepted)."""

    request_id: str = Field(min_length=1)
    message_id: str = Field(min_length=1)
    chat_id: str = Field(min_length=1)
    status: RequestStatus
    accepted_at: datetime


class GenerationJobDTO(StrictDTO):
    """Redis Q1 transport payload (jobs:generation). Strict 2-field schema."""

    request_id: str = Field(min_length=1)
    deadline_at: datetime

    @field_validator("deadline_at")
    @classmethod
    def _require_tz_aware(cls, v: datetime) -> datetime:
        if v.tzinfo is None or v.utcoffset() is None:
            raise ValueError("deadline_at must be timezone-aware UTC RFC3339")
        return v


# ---------------------------------------------------------------------------
# Backend Internal API DTOs (B05, B11, B12, B13, B14, B15, B18)
# ---------------------------------------------------------------------------


class AccessCheckRequest(StrictDTO):
    action: AccessAction
    scope: ScopeDTO
    actor_id: str | None = Field(default=None, min_length=1)
    request_id: str | None = Field(default=None, min_length=1)
    execution_id: str | None = Field(default=None, min_length=1)
    incident_id: str | None = Field(default=None, min_length=1)
    sources: list[SourceRefDTO] | None = None
    owner_id: str | None = Field(default=None, min_length=1)
    include_deleted: bool = False

    @model_validator(mode="after")
    def _validate_actor_or_execution(self) -> AccessCheckRequest:
        has_actor = self.actor_id is not None
        has_exec = self.request_id is not None and self.execution_id is not None
        if not (has_actor or has_exec):
            raise ValueError("Either actor_id or both request_id and execution_id are required")
        return self


class AccessSourceDecisionDTO(StrictDTO):
    source: SourceRefDTO
    allowed: bool


class AccessResultDTO(StrictDTO):
    allowed: bool
    sources: list[AccessSourceDecisionDTO]
    scope: ScopeDTO | None = None
    reason_code: str | None = Field(default=None, min_length=1)


class ClaimRequest(StrictDTO):
    worker_id: str = Field(min_length=1)


class ClaimResponse(StrictDTO):
    request_id: str = Field(min_length=1)
    execution_id: str = Field(min_length=1)
    deadline_at: datetime


class StageUpdateRequest(StrictDTO):
    stage: RequestStage
    warnings: list[WarningDTO] | None = None


class RequestContextDTO(StrictDTO):
    request_id: str = Field(min_length=1)
    actor_id: str = Field(min_length=1)
    chat_id: str = Field(min_length=1)
    accepted_at: datetime
    deadline_at: datetime
    scope: ScopeDTO
    question: HistoryMessageDTO
    history: list[HistoryMessageDTO]
    file_ids: list[str]
    skill_ids: list[str]
    model_selection: str = Field(min_length=1)
    models: list[ModelDTO]
    system_prompt: str
    compression: CompressionConfigDTO
    caveman_mode: CavemanMode
    settings_version: int = Field(ge=1)


class QuotaPeriodDTO(StrictDTO):
    period: QuotaPeriodKind
    period_id: str = Field(min_length=1)
    starts_at: datetime
    ends_at: datetime
    limit: int = Field(ge=0)
    used: int = Field(ge=0)
    reserved: int = Field(ge=0)
    remaining: int = Field(ge=0)


class QuotaCheckRequest(StrictDTO):
    request_id: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    estimate: EstimateDTO


class QuotaResultDTO(StrictDTO):
    eligible: bool
    periods: list[QuotaPeriodDTO]
    reason_code: str | None = Field(default=None, min_length=1)
    reservation_id: str | None = Field(default=None, min_length=1)


class DlpStatsDTO(StrictDTO):
    replacement_count: int = Field(ge=0)
    triggered_rule_ids: list[str]
    entity_counts: dict[str, int] | None = None


class DlpEventRequest(StrictDTO):
    check_id: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    status: DlpEventStatus
    masking_id: str | None = Field(default=None, min_length=1)
    statistics: DlpStatsDTO | None = None
    prepared_payload: dict[str, Any] | None = None
    payload_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    error_code: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _validate_status_fields(self) -> DlpEventRequest:
        if self.status == DlpEventStatus.DONE:
            missing = [
                f
                for f in ("masking_id", "statistics", "prepared_payload", "payload_sha256")
                if getattr(self, f) is None
            ]
            if missing:
                raise ValueError(f"DLP event status='done' requires fields: {', '.join(missing)}")
        else:
            if not self.error_code:
                raise ValueError("DLP event status='failed' requires error_code")
        return self


class DispatchRequest(StrictDTO):
    model_id: str = Field(min_length=1)
    reservation_id: str = Field(min_length=1)
    check_id: str = Field(min_length=1)
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    sources: list[SourceRefDTO]
    settings_version: int = Field(ge=1)
    model_config_version: int = Field(ge=1)


class DispatchResponse(StrictDTO):
    dispatch_id: str = Field(min_length=1)
    authorized_at: datetime


class DispatchObservationRequest(StrictDTO):
    dispatch_id: str = Field(min_length=1)
    delivery: DeliveryStatus


class FinalizeRequest(StrictDTO):
    status: FinalizeStatus
    dispatch_id: str | None = Field(default=None, min_length=1)
    model_id: str | None = Field(default=None, min_length=1)
    delivery: DeliveryStatus | None = None
    answer: str | None = None
    usage: UsageDTO | None = None
    sources: list[SourceRefDTO] | None = None
    warnings: list[WarningDTO] | None = None
    error: ErrorDTO | None = None

    @model_validator(mode="after")
    def _validate_finalize_semantics(self) -> FinalizeRequest:
        if self.status == FinalizeStatus.COMPLETED:
            for field_name in ("dispatch_id", "model_id", "answer", "usage", "delivery"):
                if getattr(self, field_name) is None:
                    raise ValueError(f"Finalize status='completed' requires '{field_name}'")
            if self.delivery != DeliveryStatus.PROVIDER_RESPONDED:
                raise ValueError("Finalize status='completed' requires delivery='provider_responded'")
            assert self.usage is not None
            if self.usage.input_tokens is None or self.usage.output_tokens is None:
                raise ValueError("Finalize status='completed' requires numeric input_tokens and output_tokens")
            if self.usage.kind not in (UsageKind.ACTUAL, UsageKind.ESTIMATED):
                raise ValueError("Finalize status='completed' requires usage.kind in ('actual', 'estimated')")
        else:
            if self.error is None:
                raise ValueError("Finalize status='failed' requires 'error'")
        return self


class FinalizeResponse(StrictDTO):
    request_id: str = Field(min_length=1)
    status: FinalizeStatus
    quota_charged: int = Field(ge=0)
    message_id: str | None = Field(default=None, min_length=1)


class FileLimitsDTO(StrictDTO):
    max_user_bytes: int = Field(ge=0)
    max_file_bytes: int = Field(ge=0)
    max_attachments: int = Field(ge=0)


class SettingsDTO(StrictDTO):
    file_limits: FileLimitsDTO
    compression: CompressionConfigDTO
    chat_retention_seconds: int = Field(ge=0)
    caveman_mode: CavemanMode
    settings_version: int = Field(ge=1)
    models: list[ModelDTO] | None = None


class ModelAvailabilityRequest(StrictDTO):
    available: bool
    observed_at: datetime
    reason_code: str | None = Field(default=None, min_length=1)
    model_config_version: int = Field(ge=1)


# ---------------------------------------------------------------------------
# File Service Internal API DTOs (F04, F06, F07)
# ---------------------------------------------------------------------------


class SkillDTO(StrictDTO):
    skill_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    text: str
    description: str | None = None


class SkillsReadRequest(StrictDTO):
    skill_ids: list[str]


class SkillsReadResponse(StrictDTO):
    items: list[SkillDTO]


class FilePrepareRequest(StrictDTO):
    scope: ScopeDTO


class FileInfoDTO(StrictDTO):
    file_id: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    size_bytes: int = Field(ge=0)
    media_type: str = Field(min_length=1)
    scope: ScopeDTO
    text_status: TextStatusKind
    index_status: IndexStatusKind
    version: str | None = Field(default=None, min_length=1)
    error_code: str | None = Field(default=None, min_length=1)
    text_stage: TextStageKind | None = None

    @model_validator(mode="after")
    def _validate_text_stage(self) -> FileInfoDTO:
        if self.text_status == TextStatusKind.PROCESSING:
            if self.text_stage is None:
                raise ValueError("text_stage is required when text_status == 'processing'")
        else:
            if self.text_stage is not None:
                raise ValueError("text_stage is forbidden when text_status != 'processing'")
        return self


class ReadSourceRequest(StrictDTO):
    source_id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    purpose: ReadSourcePurpose
    job_id: str | None = Field(default=None, min_length=1)
    request_id: str | None = Field(default=None, min_length=1)
    execution_id: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _validate_purpose_fields(self) -> ReadSourceRequest:
        if self.purpose == ReadSourcePurpose.INDEX:
            if not self.job_id:
                raise ValueError("job_id is required when purpose == 'index'")
        else:
            if not (self.request_id and self.execution_id):
                raise ValueError("request_id and execution_id are required when purpose == 'retrieval'")
        return self


# ---------------------------------------------------------------------------
# ML Service Internal API DTOs (M01, M02)
# ---------------------------------------------------------------------------


class RagSearchRequest(StrictDTO):
    query: str
    scope: ScopeDTO
    max_fragments: int = Field(ge=0)
    max_tokens: int = Field(ge=0)
    exclude_source_ids: list[str] | None = None


class RagFragmentDTO(StrictDTO):
    id: str = Field(min_length=1)
    text: str
    source: SourceRefDTO


class RagSearchResponse(StrictDTO):
    fragments: list[RagFragmentDTO]


class CompressRequest(StrictDTO):
    fragments: list[FragmentDTO] = Field(min_length=1)
    config: CompressionConfigDTO


class CompressResponse(StrictDTO):
    fragments: list[FragmentDTO] = Field(min_length=1)


# ---------------------------------------------------------------------------
# DLP Service Internal API DTOs (D01, D02)
# ---------------------------------------------------------------------------


class MaskRequest(StrictDTO):
    request_id: str = Field(min_length=1)
    check_id: str = Field(min_length=1)
    fragments: list[FragmentDTO] = Field(min_length=1)
    deadline_at: datetime


class MaskResultDTO(StrictDTO):
    request_id: str = Field(min_length=1)
    check_id: str = Field(min_length=1)
    masking_id: str = Field(min_length=1)
    fragments: list[FragmentDTO] = Field(min_length=1)
    statistics: DlpStatsDTO
    expires_at: datetime


class RestoreRequest(StrictDTO):
    request_id: str = Field(min_length=1)
    check_id: str = Field(min_length=1)
    masking_id: str = Field(min_length=1)
    text: str


class RestoreResultDTO(StrictDTO):
    request_id: str = Field(min_length=1)
    check_id: str = Field(min_length=1)
    text: str
    restored_count: int = Field(ge=0)
    incomplete: bool


# ---------------------------------------------------------------------------
# LLM Provider Adapter Internal DTOs (X01 / L01 OpenAI Chat Completions)
# ---------------------------------------------------------------------------


class LLMChatMessageDTO(StrictDTO):
    role: Literal["system", "user", "assistant"]
    content: str


class LLMGenerateRequest(StrictDTO):
    connection: ModelConnectionDTO
    payload_bytes: bytes
    timeout_seconds: float = Field(gt=0)


class LLMGenerateResponse(StrictDTO):
    content: str
    finish_reason: str = Field(min_length=1)
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
