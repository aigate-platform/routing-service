"""Contract tests validating Pydantic DTOs directly against official OpenAPI YAML schemas."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import pytest
import yaml
from jsonschema import Draft202012Validator, FormatChecker, RefResolver
from pydantic import ValidationError

from routing.contracts.dto import (
    AccessAction,
    AccessCheckRequest,
    CavemanMode,
    ClaimRequest,
    CompressionConfigDTO,
    CompressionMode,
    DeliveryStatus,
    DeploymentType,
    DispatchObservationRequest,
    DispatchRequest,
    DlpEventRequest,
    DlpEventStatus,
    DlpStatsDTO,
    ErrorDTO,
    EstimateDTO,
    FileInfoDTO,
    FinalizeRequest,
    FinalizeStatus,
    FragmentDTO,
    GenerationJobDTO,
    GenerationParametersDTO,
    HistoryMessageDTO,
    IndexStatusKind,
    MaskRequest,
    ModelConnectionDTO,
    ModelDTO,
    OutputLimitField,
    QuotaCheckRequest,
    QuotaPeriodDTO,
    QuotaPeriodKind,
    RequestContextDTO,
    RestoreRequest,
    ScopeDTO,
    ScopeKind,
    SourceKind,
    SourceRefDTO,
    StageUpdateRequest,
    RequestStage,
    TextStageKind,
    TextStatusKind,
    UsageDTO,
    UsageKind,
)

C03_ROOT = (
    Path(__file__).resolve().parents[2]
    / "Разбивка на микросервисы"
    / "Разбивка на микросервисы"
    / "C-03_Routing_Service"
)
OPENAPI_DIR = C03_ROOT / "appendices" / "openapi"
COMMON_CASES_PATH = C03_ROOT / "appendices" / "contracts" / "common-dto-cases.json"


def _load_spec(name: str) -> dict:
    return yaml.safe_load((OPENAPI_DIR / name).read_text(encoding="utf-8"))


def _assert_matches_schema(spec: dict, schema_name: str, payload: dict) -> None:
    schema = spec["components"]["schemas"][schema_name]
    validator = Draft202012Validator(
        schema,
        resolver=RefResolver.from_schema(spec),
        format_checker=FormatChecker(),
    )
    errors = list(validator.iter_errors(payload))
    assert not errors, f"{schema_name} validation errors: {[e.message for e in errors]}"


def test_core_dtos_validate_against_backend_openapi() -> None:
    spec = _load_spec("backend.yaml")
    now = datetime(2026, 12, 18, 12, 0, 0, tzinfo=timezone.utc)
    deadline = datetime(2026, 12, 18, 12, 10, 0, tzinfo=timezone.utc)

    job = GenerationJobDTO(request_id="req-001", deadline_at=deadline)
    _assert_matches_schema(spec, "GenerationJob", job.model_dump(mode="json", exclude_none=True))

    scope = ScopeDTO(kind=ScopeKind.PROJECT, chat_id="chat-1", project_id="proj-1")
    _assert_matches_schema(spec, "Scope", scope.model_dump(mode="json", exclude_none=True))

    src = SourceRefDTO(kind=SourceKind.FILE, source_id="file-1", version="v1", chat_id="chat-1", project_id="proj-1")
    _assert_matches_schema(spec, "SourceRef", src.model_dump(mode="json", exclude_none=True))

    model = ModelDTO(
        model_id="m-1",
        provider="Example A",
        deployment_type=DeploymentType.EXTERNAL,
        provider_model_id="example-chat",
        tokenizer_profile="test-tokenizer",
        enabled=True,
        available=True,
        context_window=8192,
        max_input_tokens=4096,
        max_output_tokens=512,
        generation_parameters=GenerationParametersDTO(output_limit_field=OutputLimitField.MAX_TOKENS),
        price_rub_per_token=Decimal("0.0001"),
        model_config_version=1,
    )
    # OpenAPI expects numeric float for price_rub_per_token
    model_dict = model.model_dump(mode="json", exclude_none=True)
    model_dict["price_rub_per_token"] = float(model.price_rub_per_token)
    _assert_matches_schema(spec, "Model", model_dict)

    conn = ModelConnectionDTO(
        model_id="m-1",
        provider="Example A",
        deployment_type=DeploymentType.EXTERNAL,
        base_url="https://api.example.test/v1",
        provider_model_id="example-chat",
        api_key="synthetic-key",
        model_config_version=1,
    )
    _assert_matches_schema(spec, "ModelConnection", conn.model_dump(mode="json", exclude_none=True))

    q_check = QuotaCheckRequest(
        request_id="req-001",
        model_id="m-1",
        estimate=EstimateDTO(input_tokens=100, output_tokens=512),
    )
    _assert_matches_schema(spec, "QuotaCheck", q_check.model_dump(mode="json", exclude_none=True))

    q_period = QuotaPeriodDTO(
        period=QuotaPeriodKind.HOUR,
        period_id="hour:2026-12-18T12Z",
        starts_at=now,
        ends_at=deadline,
        limit=1000,
        used=100,
        reserved=200,
        remaining=700,
    )
    _assert_matches_schema(spec, "QuotaPeriod", q_period.model_dump(mode="json", exclude_none=True))

    usage = UsageDTO(input_tokens=120, output_tokens=40, kind=UsageKind.ACTUAL)
    _assert_matches_schema(spec, "Usage", usage.model_dump(mode="json"))

    err = ErrorDTO(code="DLP_UNAVAILABLE", message="Blocked fail-closed", trace_id="tr-1", request_id="req-001")
    _assert_matches_schema(spec, "Error", err.model_dump(mode="json", exclude_none=True))

    ctx = RequestContextDTO(
        request_id="req-001",
        actor_id="user-1",
        chat_id="chat-1",
        accepted_at=now,
        deadline_at=deadline,
        scope=scope,
        question=HistoryMessageDTO(
            id="msg-1",
            role="user",
            text="Hello",
            source=SourceRefDTO(kind=SourceKind.MESSAGE, source_id="msg-1", version="v1", chat_id="chat-1"),
        ),
        history=[],
        file_ids=["file-1"],
        skill_ids=["skill-1"],
        model_selection="auto",
        models=[model],
        system_prompt="System prompt",
        compression=CompressionConfigDTO(enabled=False, mode=CompressionMode.GENTLE),
        caveman_mode=CavemanMode.LITE,
        settings_version=1,
    )
    ctx_dict = ctx.model_dump(mode="json", exclude_none=True)
    ctx_dict["models"][0]["price_rub_per_token"] = float(model.price_rub_per_token)
    _assert_matches_schema(spec, "RequestContext", ctx_dict)


def test_common_dto_cases_match_pydantic_validation() -> None:
    cases = json.loads(COMMON_CASES_PATH.read_text(encoding="utf-8"))["cases"]
    schema_to_model = {
        "Error": ErrorDTO,
        "Scope": ScopeDTO,
        "SourceRef": SourceRefDTO,
        "FileInfo": FileInfoDTO,
        "Usage": UsageDTO,
        "Model": ModelDTO,
        "ModelConnection": ModelConnectionDTO,
    }
    checked = 0
    for case in cases:
        model_cls = schema_to_model.get(case["schema"])
        if model_cls is None:
            continue
        expected_valid = case["internal_valid"]
        try:
            model_cls.model_validate(case["body"])
            actual_valid = True
        except ValidationError:
            actual_valid = False
        assert actual_valid == expected_valid, f"Case {case['id']} ({case['schema']}): expected {expected_valid}"
        checked += 1
    assert checked >= 10


def test_strict_conditional_dto_invariants() -> None:
    # Scope project requires project_id
    with pytest.raises(ValidationError):
        ScopeDTO(kind=ScopeKind.PROJECT, chat_id="chat-1")

    # External ModelConnection requires api_key
    with pytest.raises(ValidationError):
        ModelConnectionDTO(
            model_id="m-1",
            provider="Provider",
            deployment_type=DeploymentType.EXTERNAL,
            base_url="https://api.example.test/v1",
            provider_model_id="chat",
            model_config_version=1,
        )

    # FileInfo text_stage required iff processing
    scope = ScopeDTO(kind=ScopeKind.PERSONAL, chat_id="chat-1")
    with pytest.raises(ValidationError):
        FileInfoDTO(
            file_id="f-1",
            filename="a.txt",
            size_bytes=10,
            media_type="text/plain",
            scope=scope,
            text_status=TextStatusKind.PROCESSING,
            index_status=IndexStatusKind.NOT_STARTED,
        )
    with pytest.raises(ValidationError):
        FileInfoDTO(
            file_id="f-1",
            filename="a.txt",
            size_bytes=10,
            media_type="text/plain",
            scope=scope,
            text_status=TextStatusKind.READY,
            index_status=IndexStatusKind.NOT_STARTED,
            text_stage=TextStageKind.OCR,
        )

    # Finalize completed requires numeric usage & provider_responded
    with pytest.raises(ValidationError):
        FinalizeRequest(
            status=FinalizeStatus.COMPLETED,
            dispatch_id="d-1",
            model_id="m-1",
            delivery=DeliveryStatus.NOT_SENT,
            answer="hi",
            usage=UsageDTO(input_tokens=10, output_tokens=5, kind=UsageKind.ACTUAL),
        )

    # Extra fields rejected
    with pytest.raises(ValidationError):
        ClaimRequest.model_validate({"worker_id": "w-1", "extra": 123})
