"""Full-cycle generation orchestrator for C-03 Routing Service.

Implements:
- SC-11 Full generation cycle (claim -> context -> files/skills -> RAG -> compress -> Mask ->
  model/tokens -> quota reserve -> access/source re-check -> dispatch gate -> single LLM ->
  Restore -> finalize).
- SC-13 / SC-13A State machine, fail-closed pre-LLM, zero retries, late result rejection.
- SC-05 / SC-05A Access checks, pre-dispatch stop on revocation, post-dispatch completion.
- SC-10 / SC-10A Model selection (manual & auto), atomic quota reserve anchored to accepted_at.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
import uuid
from datetime import timezone
from typing import Any

from routing.clients.interfaces import (
    BackendClientProtocol,
    ClientError,
    ClientHttpError,
    ClientTransportError,
    DLPClientProtocol,
    FileClientProtocol,
    LLMClientProtocol,
    MLClientProtocol,
)
from routing.config.settings import RoutingSettings
from routing.context import (
    ContextFragment,
    assemble_context,
    budget_model,
    fit_to_budget,
    merge_compressed,
    select_compressible,
)
from routing.contracts.dto import (
    AccessAction,
    AccessCheckRequest,
    CavemanMode,
    ClaimRequest,
    CompressRequest,
    DeliveryStatus,
    DispatchObservationRequest,
    DispatchRequest,
    DlpEventRequest,
    DlpEventStatus,
    EstimateDTO,
    FilePrepareRequest,
    FinalizeRequest,
    FinalizeStatus,
    FragmentDTO,
    GenerationJobDTO,
    HistoryMessageDTO,
    LLMGenerateRequest,
    MaskRequest,
    MaskResultDTO,
    ModelDTO,
    OutputLimitField,
    QuotaCheckRequest,
    RagFragmentDTO,
    RagSearchRequest,
    ReadSourcePurpose,
    ReadSourceRequest,
    RequestContextDTO,
    RequestStage,
    RestoreRequest,
    SkillsReadRequest,
    SourceKind,
    SourceRefDTO,
    SourceTextDTO,
    StageUpdateRequest,
    TextStatusKind,
    UsageDTO,
    UsageKind,
    WarningDTO,
)
from routing.observability.logging import log_event
from routing.observability.metrics import MetricsRegistry
from routing.orchestration.clock import ClockProtocol, SystemClock
from routing.orchestration.errors import (
    OrchestrationError,
    RoutingErrorCode,
    RoutingWarningCode,
    make_warning,
    map_access_http_error,
    map_dispatch_error,
    map_dlp_mask_error,
    map_llm_error,
)
from routing.orchestration.quota import (
    estimate_messages_tokens,
    estimate_text_tokens,
    model_fits_window,
    rank_auto_candidates,
    validate_returned_periods_match_accepted_at,
)
from routing.orchestration.state_machine import RequestStateMachine
from routing.worker.generation_worker import JobOutcome

CAVEMAN_INSTRUCTIONS: dict[CavemanMode, str] = {
    CavemanMode.OFF: "",
    CavemanMode.LITE: "Respond concisely and directly, avoiding unnecessary filler.",
    CavemanMode.MEDIUM: "Be brief and dense. Use short sentences, drop filler words, keep key facts.",
    CavemanMode.STRONG: "Maximum brevity. Telegraphic style: core facts and terms only.",
}


# Фрагмент контекста живёт в routing.context (зона Марии); имя _ContextItem сохранено для совместимости.
_ContextItem = ContextFragment


class GenerationOrchestrator:
    """Single-entry orchestrator executing one claimed GenerationJobDTO end-to-end."""

    def __init__(
        self,
        *,
        backend: BackendClientProtocol,
        files: FileClientProtocol,
        ml: MLClientProtocol,
        dlp: DLPClientProtocol,
        llm: LLMClientProtocol,
        settings: RoutingSettings,
        clock: ClockProtocol | None = None,
        metrics: MetricsRegistry | None = None,
        logger: logging.Logger | None = None,
        worker_id: str | None = None,
    ) -> None:
        self._backend = backend
        self._files = files
        self._ml = ml
        self._dlp = dlp
        self._llm = llm
        self._settings = settings
        self._clock: ClockProtocol = clock or SystemClock()
        self._metrics = metrics or MetricsRegistry()
        self._logger = logger or logging.getLogger("routing.orchestrator")
        self._worker_id = worker_id or settings.consumer_name(0)

    async def execute_job(self, job: GenerationJobDTO, *, trace_id: str) -> JobOutcome:
        """Execute a generation job from Redis Q1 without automatic retries."""
        now = self._clock.now()
        if now >= job.deadline_at.astimezone(timezone.utc):
            self._metrics.inc_timeout("generation")
            log_event(
                self._logger,
                logging.INFO,
                "job_expired_before_claim",
                trace_id=trace_id,
                request_id=job.request_id,
            )
            return JobOutcome(
                request_id=job.request_id,
                result="expired_before_claim",
                can_ack_and_delete=False,
                error_code=RoutingErrorCode.REQUEST_TIMEOUT.value,
            )

        # 1. Atomic single-shot claim CAS (queued -> processing)
        try:
            claim = await self._backend.claim_request(
                job.request_id,
                ClaimRequest(worker_id=self._worker_id),
                trace_id=trace_id,
            )
        except ClientHttpError as exc:
            if exc.status_code == 409:
                is_terminal = exc.code in ("ALREADY_TERMINAL", "REQUEST_ALREADY_TERMINAL")
                log_event(
                    self._logger,
                    logging.INFO,
                    "job_duplicate_or_conflict_on_claim",
                    trace_id=trace_id,
                    request_id=job.request_id,
                    http_status=exc.status_code,
                    error_code=exc.code,
                )
                return JobOutcome(
                    request_id=job.request_id,
                    result="duplicate_skipped",
                    can_ack_and_delete=is_terminal,
                    error_code=exc.code,
                )
            if exc.status_code in (404, 410):
                log_event(
                    self._logger,
                    logging.INFO,
                    "job_absent_or_expired_on_claim",
                    trace_id=trace_id,
                    request_id=job.request_id,
                    http_status=exc.status_code,
                    error_code=exc.code,
                )
                return JobOutcome(
                    request_id=job.request_id,
                    result="expired_before_claim",
                    can_ack_and_delete=True,
                    error_code=exc.code,
                )
            return JobOutcome(
                request_id=job.request_id,
                result="claim_error",
                can_ack_and_delete=False,
                error_code=exc.code,
            )
        except ClientTransportError:
            # Lost claim response: MUST NOT continue with any side-effecting step.
            log_event(
                self._logger,
                logging.WARNING,
                "claim_response_lost_aborting",
                trace_id=trace_id,
                request_id=job.request_id,
            )
            return JobOutcome(
                request_id=job.request_id,
                result="claim_error",
                can_ack_and_delete=False,
                error_code=RoutingErrorCode.INTERNAL_ERROR.value,
            )

        execution_id = (claim.execution_id or "").strip()
        if not execution_id:
            log_event(
                self._logger,
                logging.ERROR,
                "claim_missing_execution_id_aborting",
                trace_id=trace_id,
                request_id=job.request_id,
            )
            return JobOutcome(
                request_id=job.request_id,
                result="claim_error",
                can_ack_and_delete=False,
                error_code=RoutingErrorCode.INTERNAL_ERROR.value,
            )

        sm = RequestStateMachine(
            request_id=job.request_id,
            deadline_at=claim.deadline_at,
            finalization_reserve_seconds=self._settings.timeouts.finalization_reserve,
        )
        warnings: list[WarningDTO] = []
        selected_model_id: str | None = None
        dispatch_id: str | None = None
        delivery: DeliveryStatus = DeliveryStatus.NOT_SENT
        technical_usage: UsageDTO | None = None
        stage_tracker: dict[str, Any] = {"stage": None, "started_at": None}

        self._metrics.inc_active_generations()
        try:
            # 2. Fetch trusted RequestContext from Backend (B11)
            self._check_deadline(sm)
            ctx = await self._backend.get_request_context(
                job.request_id,
                execution_id=execution_id,
                trace_id=trace_id,
            )
            if ctx.request_id != job.request_id:
                raise OrchestrationError(RoutingErrorCode.INTERNAL_ERROR, "Mismatched request_id in context.")

            # Stage: preparing
            await self._advance_stage(sm, RequestStage.PREPARING, execution_id, trace_id, warnings, stage_tracker)

            # 3. Verify write permission early (also blocks incident read-only actors)
            await self._verify_access(
                action=AccessAction.WRITE,
                ctx=ctx,
                execution_id=execution_id,
                trace_id=trace_id,
                sources=None,
            )

            # Preliminary model availability sanity check
            self._validate_preliminary_models(ctx)

            # 4. Mandatory attachments (F06 prepare + poll text within remaining Q1 deadline)
            mandatory_files: list[SourceTextDTO] = []
            if ctx.file_ids:
                await self._advance_stage(sm, RequestStage.EXTRACTING, execution_id, trace_id, warnings, stage_tracker)
                mandatory_files = await self._prepare_and_fetch_files(sm, ctx, execution_id, trace_id)

            # 5. Selected skills in exact order (F04)
            skills_texts: list[tuple[str, str]] = []
            if ctx.skill_ids:
                skills_texts = await self._load_skills(ctx, execution_id, trace_id)

            # 6. Direct recent history + optional RAG (M01)
            recent_history = self._select_recent_history(ctx.history)
            rag_fragments: list[RagFragmentDTO] = []
            await self._advance_stage(sm, RequestStage.RETRIEVING, execution_id, trace_id, warnings, stage_tracker)
            rag_fragments = await self._search_rag_optional(ctx, recent_history, execution_id, trace_id, warnings)

            # 7. Assemble ordered context items (preserving roles, provenance, priority)
            items = self._build_context_items(
                ctx=ctx,
                skills_texts=skills_texts,
                recent_history=recent_history,
                mandatory_files=mandatory_files,
                rag_fragments=rag_fragments,
            )

            # 8. Optional compression (M02) before DLP Mask
            if ctx.compression.enabled and items:
                await self._advance_stage(sm, RequestStage.COMPRESSING, execution_id, trace_id, warnings, stage_tracker)
                items = await self._compress_optional(ctx, items, execution_id, trace_id, warnings)

            # 8a. Бюджет окна до Mask: сокращаем только необязательное (routing.context.budget)
            items = self._fit_context_budget(ctx, items)

            # 9. Mandatory DLP Mask (D01) + candidate selection + quota reserve (B15)
            (
                selected_model,
                mask_res,
                check_id,
                payload_dict,
                payload_bytes,
                payload_sha256,
                reservation_id,
                included_sources,
                estimated_input_tokens,
            ) = await self._mask_select_and_reserve(
                sm=sm,
                ctx=ctx,
                items=items,
                execution_id=execution_id,
                trace_id=trace_id,
                warnings=warnings,
                stage_tracker=stage_tracker,
            )
            selected_model_id = selected_model.model_id

            # 10. Pre-dispatch re-verification of file sources (F07), DLP TTL, payload bytes & Backend access (B05)
            self._check_deadline(sm)
            self._verify_dlp_and_payload_integrity(
                mask_res=mask_res,
                sm=sm,
                payload_bytes=payload_bytes,
                payload_sha256=payload_sha256,
            )
            await self._reverify_file_sources(ctx, included_sources, execution_id, trace_id)
            await self._verify_access(
                action=AccessAction.DISPATCH,
                ctx=ctx,
                execution_id=execution_id,
                trace_id=trace_id,
                sources=included_sources,
            )

            # Verify sufficient time remains before LLM call (deadline - finalization_reserve)
            llm_timeout = sm.remaining_for_llm_seconds(self._clock.now())
            if llm_timeout <= 0:
                self._metrics.inc_timeout("generation")
                raise OrchestrationError(RoutingErrorCode.REQUEST_TIMEOUT)

            # Fetch model connection credentials (B18) and confirm model_config_version + binding
            conn = await self._fetch_model_connection(
                selected_model, ctx.request_id, execution_id, trace_id
            )

            # 11. Atomic single-shot Dispatch Gate (B13) — point of no return
            dispatch_res = await self._authorize_dispatch(
                request_id=ctx.request_id,
                model=selected_model,
                reservation_id=reservation_id,
                check_id=check_id,
                payload_sha256=payload_sha256,
                sources=included_sources,
                settings_version=ctx.settings_version,
                execution_id=execution_id,
                trace_id=trace_id,
            )
            dispatch_id = dispatch_res.dispatch_id

            # 12. Single-shot LLM call (NO retries, NO fallback model, exact held payload_bytes & connection)
            await self._advance_stage(sm, RequestStage.GENERATING, execution_id, trace_id, warnings, stage_tracker)
            llm_timeout = max(0.5, sm.remaining_for_llm_seconds(self._clock.now()))
            try:
                llm_res = await self._llm.generate(
                    LLMGenerateRequest(
                        connection=conn,
                        payload_bytes=payload_bytes,
                        timeout_seconds=llm_timeout,
                    ),
                    trace_id=trace_id,
                )
            except ClientTransportError as exc:
                delivery = (
                    DeliveryStatus.NOT_SENT
                    if exc.definitely_not_sent
                    else DeliveryStatus.ATTEMPTED_UNKNOWN
                )
                technical_usage = UsageDTO(input_tokens=None, output_tokens=None, kind=UsageKind.UNKNOWN)
                await self._safe_record_observation(
                    ctx.request_id, dispatch_id, delivery, execution_id, trace_id
                )
                mapped_err = map_llm_error(exc)
                self._metrics.inc_llm_error(mapped_err.code.value)
                raise mapped_err from exc
            except ClientHttpError as exc:
                delivery = DeliveryStatus.PROVIDER_RESPONDED
                technical_usage = self._extract_known_error_usage(exc)
                await self._safe_record_observation(
                    ctx.request_id, dispatch_id, delivery, execution_id, trace_id
                )
                mapped_err = map_llm_error(exc)
                self._metrics.inc_llm_error(mapped_err.code.value)
                raise mapped_err from exc
            except Exception as exc:
                delivery = DeliveryStatus.ATTEMPTED_UNKNOWN
                technical_usage = UsageDTO(input_tokens=None, output_tokens=None, kind=UsageKind.UNKNOWN)
                await self._safe_record_observation(
                    ctx.request_id, dispatch_id, delivery, execution_id, trace_id
                )
                self._metrics.inc_llm_error(RoutingErrorCode.LLM_PROVIDER_ERROR.value)
                raise OrchestrationError(RoutingErrorCode.LLM_PROVIDER_ERROR) from exc

            delivery = DeliveryStatus.PROVIDER_RESPONDED
            await self._safe_record_observation(
                ctx.request_id, dispatch_id, delivery, execution_id, trace_id
            )

            # Capture any known provider usage BEFORE validating response so technical_usage is never lost on failure
            if llm_res.prompt_tokens is not None or llm_res.completion_tokens is not None:
                kind = (
                    UsageKind.ACTUAL
                    if (llm_res.prompt_tokens is not None and llm_res.completion_tokens is not None)
                    else UsageKind.UNKNOWN
                )
                technical_usage = UsageDTO(
                    input_tokens=llm_res.prompt_tokens,
                    output_tokens=llm_res.completion_tokens,
                    kind=kind,
                )

            if not isinstance(llm_res.content, str) or not llm_res.finish_reason:
                self._metrics.inc_llm_error(RoutingErrorCode.LLM_INVALID_RESPONSE.value)
                raise OrchestrationError(RoutingErrorCode.LLM_INVALID_RESPONSE)

            # Compute / normalize Usage BEFORE Restore (missing components estimated locally)
            final_usage = self._normalize_usage(
                llm_res.prompt_tokens,
                llm_res.completion_tokens,
                estimated_input_tokens=estimated_input_tokens,
                raw_output_text=llm_res.content,
                tokenizer_profile=selected_model.tokenizer_profile,
            )
            technical_usage = final_usage

            # 13. Mandatory DLP Restore (D02) — degradation after successful LLM yields RESTORE_INCOMPLETE
            await self._advance_stage(sm, RequestStage.RESTORING, execution_id, trace_id, warnings, stage_tracker)
            final_answer = await self._restore_answer(
                request_id=ctx.request_id,
                check_id=check_id,
                masking_id=mask_res.masking_id,
                raw_answer=llm_res.content,
                trace_id=trace_id,
                warnings=warnings,
            )

            # 14. Terminal Finalize: COMPLETED (B14)
            self._close_current_stage_metric(stage_tracker)
            self._metrics.enter_stage("completed")
            sm.complete(at=self._clock.now())
            finalize_body = FinalizeRequest(
                status=FinalizeStatus.COMPLETED,
                dispatch_id=dispatch_id,
                model_id=selected_model.model_id,
                delivery=DeliveryStatus.PROVIDER_RESPONDED,
                answer=final_answer,
                usage=final_usage,
                sources=included_sources,
                warnings=warnings or None,
            )
            return await self._finalize(
                request_id=ctx.request_id,
                body=finalize_body,
                execution_id=execution_id,
                trace_id=trace_id,
                model_id=selected_model.model_id,
                dispatch_id=dispatch_id,
            )

        except OrchestrationError as exc:
            self._close_current_stage_metric(stage_tracker)
            self._metrics.enter_stage("failed")
            self._metrics.inc_error(exc.code.value)
            if not sm.is_terminal:
                sm.fail(at=self._clock.now())
            error_dto = exc.to_error_dto(trace_id=trace_id, request_id=job.request_id)
            finalize_body = FinalizeRequest(
                status=FinalizeStatus.FAILED,
                dispatch_id=dispatch_id,
                model_id=selected_model_id,
                delivery=delivery,
                usage=technical_usage,
                warnings=warnings or None,
                error=error_dto,
            )
            return await self._finalize(
                request_id=job.request_id,
                body=finalize_body,
                execution_id=execution_id,
                trace_id=trace_id,
                model_id=selected_model_id,
                dispatch_id=dispatch_id,
                error_code=exc.code.value,
            )
        except ClientHttpError as exc:
            self._close_current_stage_metric(stage_tracker)
            self._metrics.enter_stage("failed")
            mapped = self._map_unexpected_http_error(exc)
            self._metrics.inc_error(mapped.code.value)
            if not sm.is_terminal:
                sm.fail(at=self._clock.now())
            finalize_body = FinalizeRequest(
                status=FinalizeStatus.FAILED,
                dispatch_id=dispatch_id,
                model_id=selected_model_id,
                delivery=delivery,
                usage=technical_usage,
                warnings=warnings or None,
                error=mapped.to_error_dto(trace_id=trace_id, request_id=job.request_id),
            )
            return await self._finalize(
                request_id=job.request_id,
                body=finalize_body,
                execution_id=execution_id,
                trace_id=trace_id,
                model_id=selected_model_id,
                dispatch_id=dispatch_id,
                error_code=mapped.code.value,
            )
        except Exception:
            self._close_current_stage_metric(stage_tracker)
            self._metrics.enter_stage("failed")
            self._metrics.inc_error(RoutingErrorCode.INTERNAL_ERROR.value)
            if not sm.is_terminal:
                sm.fail(at=self._clock.now())
            err = OrchestrationError(RoutingErrorCode.INTERNAL_ERROR)
            finalize_body = FinalizeRequest(
                status=FinalizeStatus.FAILED,
                dispatch_id=dispatch_id,
                model_id=selected_model_id,
                delivery=delivery,
                usage=technical_usage,
                warnings=warnings or None,
                error=err.to_error_dto(trace_id=trace_id, request_id=job.request_id),
            )
            return await self._finalize(
                request_id=job.request_id,
                body=finalize_body,
                execution_id=execution_id,
                trace_id=trace_id,
                model_id=selected_model_id,
                dispatch_id=dispatch_id,
                error_code=err.code.value,
            )
        finally:
            self._close_current_stage_metric(stage_tracker)
            self._metrics.dec_active_generations()

    # ------------------------------------------------------------------
    # Pipeline steps
    # ------------------------------------------------------------------

    def _check_deadline(self, sm: RequestStateMachine) -> None:
        if sm.is_expired(self._clock.now()):
            self._metrics.inc_timeout("generation")
            raise OrchestrationError(RoutingErrorCode.REQUEST_TIMEOUT)

    def _close_current_stage_metric(self, stage_tracker: dict[str, Any]) -> None:
        cur_stage = stage_tracker.get("stage")
        started_at = stage_tracker.get("started_at")
        if cur_stage is not None and started_at is not None:
            self._metrics.leave_stage(cur_stage, time.monotonic() - started_at)
            stage_tracker["stage"] = None
            stage_tracker["started_at"] = None

    def _verify_dlp_and_payload_integrity(
        self,
        *,
        mask_res: MaskResultDTO,
        sm: RequestStateMachine,
        payload_bytes: bytes,
        payload_sha256: str,
    ) -> None:
        if hashlib.sha256(payload_bytes).hexdigest() != payload_sha256:
            raise OrchestrationError(RoutingErrorCode.INTERNAL_ERROR, "Held payload bytes hash mismatch.")
        now_utc = self._clock.now().astimezone(timezone.utc)
        expires_utc = mask_res.expires_at.astimezone(timezone.utc)
        if expires_utc <= now_utc or expires_utc < sm.deadline_at:
            self._metrics.inc_dlp_error(RoutingErrorCode.DLP_TTL_INSUFFICIENT.value)
            raise OrchestrationError(RoutingErrorCode.DLP_TTL_INSUFFICIENT)

    @staticmethod
    def _extract_known_error_usage(exc: ClientHttpError) -> UsageDTO:
        details = exc.details or {}
        usage_raw = details.get("usage")
        if isinstance(usage_raw, dict):
            p = usage_raw.get("prompt_tokens", usage_raw.get("input_tokens"))
            c = usage_raw.get("completion_tokens", usage_raw.get("output_tokens"))
            if isinstance(p, int) or isinstance(c, int):
                kind = UsageKind.ACTUAL if (isinstance(p, int) and isinstance(c, int)) else UsageKind.UNKNOWN
                return UsageDTO(
                    input_tokens=p if isinstance(p, int) and p >= 0 else None,
                    output_tokens=c if isinstance(c, int) and c >= 0 else None,
                    kind=kind,
                )
        return UsageDTO(input_tokens=None, output_tokens=None, kind=UsageKind.UNKNOWN)

    @staticmethod
    def _assert_safe_prepared_payload(payload: dict[str, Any]) -> dict[str, Any]:
        """Ensure prepared_payload sent to B13 dlp-events contains NO headers, API keys, or replacement maps."""
        forbidden = {"headers", "authorization", "api_key", "replacement_map", "placeholders", "originals", "map"}
        overlap = forbidden & {k.lower() for k in payload.keys()}
        if overlap:
            raise OrchestrationError(RoutingErrorCode.INTERNAL_ERROR, "Forbidden secret fields in prepared_payload.")
        return payload

    async def _advance_stage(
        self,
        sm: RequestStateMachine,
        stage: RequestStage,
        execution_id: str,
        trace_id: str,
        warnings: list[WarningDTO],
        stage_tracker: dict[str, Any] | None = None,
    ) -> None:
        self._check_deadline(sm)
        record = sm.transition_stage(stage, at=self._clock.now())
        now_mono = time.monotonic()
        if stage_tracker is not None:
            prev_stage = stage_tracker.get("stage")
            prev_started = stage_tracker.get("started_at")
            prev_dur = (now_mono - prev_started) if (prev_stage is not None and prev_started is not None) else None
            self._metrics.enter_stage(stage.value, previous_stage=prev_stage, previous_duration_seconds=prev_dur)
            stage_tracker["stage"] = stage.value
            stage_tracker["started_at"] = now_mono
        else:
            self._metrics.inc_stage(stage.value)
        log_event(
            self._logger,
            logging.INFO,
            "stage_transition",
            trace_id=trace_id,
            request_id=sm.request_id,
            execution_id=execution_id,
            from_status=record.from_status.value,
            to_status=record.to_status.value,
            stage=stage.value,
        )
        try:
            await self._backend.update_stage(
                sm.request_id,
                StageUpdateRequest(stage=stage, warnings=warnings or None),
                execution_id=execution_id,
                trace_id=trace_id,
            )
        except ClientHttpError as exc:
            if exc.status_code == 409:
                raise OrchestrationError(RoutingErrorCode.REQUEST_TIMEOUT, "Request already terminal on Backend.") from exc
            if exc.status_code in (401, 403):
                raise map_access_http_error(exc) from exc
            # Non-terminal stage update failures should not leave zombie states; treat as fatal if before dispatch
            if not sm.has_started_generation:
                raise OrchestrationError(RoutingErrorCode.INTERNAL_ERROR) from exc
        except ClientTransportError:
            if not sm.has_started_generation:
                raise OrchestrationError(RoutingErrorCode.INTERNAL_ERROR)

    async def _verify_access(
        self,
        *,
        action: AccessAction,
        ctx: RequestContextDTO,
        execution_id: str,
        trace_id: str,
        sources: list[SourceRefDTO] | None,
    ) -> None:
        try:
            res = await self._backend.check_access(
                AccessCheckRequest(
                    action=action,
                    scope=ctx.scope,
                    request_id=ctx.request_id,
                    execution_id=execution_id,
                    sources=sources,
                ),
                trace_id=trace_id,
            )
        except ClientHttpError as exc:
            raise map_access_http_error(exc) from exc
        except ClientTransportError as exc:
            raise OrchestrationError(RoutingErrorCode.ACCESS_DENIED) from exc

        if not res.allowed:
            if res.reason_code == RoutingErrorCode.INCIDENT_READ_ONLY.value:
                raise OrchestrationError(RoutingErrorCode.INCIDENT_READ_ONLY)
            if res.reason_code == RoutingErrorCode.USER_BLOCKED.value:
                raise OrchestrationError(RoutingErrorCode.USER_BLOCKED)
            raise OrchestrationError(
                RoutingErrorCode.ACCESS_DENIED,
                details={"reason_code": res.reason_code} if res.reason_code else None,
            )

        if sources:
            denied_sources = [item for item in res.sources if not item.allowed]
            if denied_sources or len(res.sources) < len(sources):
                raise OrchestrationError(RoutingErrorCode.SOURCE_UNAVAILABLE)

    def _validate_preliminary_models(self, ctx: RequestContextDTO) -> None:
        if ctx.model_selection == "auto":
            if not any(m.enabled and m.available for m in ctx.models):
                raise OrchestrationError(RoutingErrorCode.NO_ELIGIBLE_MODEL)
        else:
            match = next((m for m in ctx.models if m.model_id == ctx.model_selection), None)
            if match is None or not (match.enabled and match.available):
                raise OrchestrationError(RoutingErrorCode.MODEL_UNAVAILABLE)

    async def _prepare_and_fetch_files(
        self,
        sm: RequestStateMachine,
        ctx: RequestContextDTO,
        execution_id: str,
        trace_id: str,
    ) -> list[SourceTextDTO]:
        results: list[SourceTextDTO] = []
        for file_id in ctx.file_ids:
            self._check_deadline(sm)
            try:
                info = await self._files.prepare_file(
                    file_id,
                    FilePrepareRequest(scope=ctx.scope),
                    request_id=ctx.request_id,
                    execution_id=execution_id,
                    trace_id=trace_id,
                )
            except ClientHttpError as exc:
                if exc.status_code in (401, 403):
                    raise OrchestrationError(RoutingErrorCode.ACCESS_DENIED) from exc
                if exc.status_code == 409:
                    raise OrchestrationError(RoutingErrorCode.ATTACHMENT_FAILED) from exc
                raise OrchestrationError(RoutingErrorCode.ATTACHMENT_NOT_READY) from exc
            except ClientTransportError as exc:
                raise OrchestrationError(RoutingErrorCode.ATTACHMENT_NOT_READY) from exc

            if info.text_status == TextStatusKind.FAILED:
                raise OrchestrationError(RoutingErrorCode.ATTACHMENT_FAILED)

            while True:
                self._check_deadline(sm)
                try:
                    poll = await self._files.get_file_text(
                        file_id,
                        request_id=ctx.request_id,
                        execution_id=execution_id,
                        trace_id=trace_id,
                    )
                except ClientHttpError as exc:
                    if exc.status_code in (401, 403):
                        raise OrchestrationError(RoutingErrorCode.ACCESS_DENIED) from exc
                    if exc.status_code == 409:
                        raise OrchestrationError(RoutingErrorCode.ATTACHMENT_FAILED) from exc
                    raise OrchestrationError(RoutingErrorCode.ATTACHMENT_NOT_READY) from exc
                except ClientTransportError as exc:
                    raise OrchestrationError(RoutingErrorCode.ATTACHMENT_NOT_READY) from exc

                if poll.ready and poll.source_text is not None:
                    results.append(poll.source_text)
                    break

                if poll.file_info is not None and poll.file_info.text_status == TextStatusKind.FAILED:
                    raise OrchestrationError(RoutingErrorCode.ATTACHMENT_FAILED)

                remaining = sm.remaining_seconds(self._clock.now())
                if remaining <= self._settings.timeouts.finalization_reserve:
                    self._metrics.inc_timeout("generation")
                    raise OrchestrationError(RoutingErrorCode.ATTACHMENT_TIMEOUT)

                await asyncio.sleep(min(self._settings.timeouts.file_poll_interval, max(0.01, remaining / 4.0)))
        return results

    async def _load_skills(
        self,
        ctx: RequestContextDTO,
        execution_id: str,
        trace_id: str,
    ) -> list[tuple[str, str]]:
        try:
            resp = await self._files.read_skills(
                SkillsReadRequest(skill_ids=ctx.skill_ids),
                request_id=ctx.request_id,
                execution_id=execution_id,
                trace_id=trace_id,
            )
        except ClientHttpError as exc:
            if exc.status_code in (401, 403):
                raise OrchestrationError(RoutingErrorCode.ACCESS_DENIED) from exc
            raise OrchestrationError(RoutingErrorCode.SKILL_UNAVAILABLE) from exc
        except ClientTransportError as exc:
            raise OrchestrationError(RoutingErrorCode.SKILL_UNAVAILABLE) from exc

        returned_ids = [s.skill_id for s in resp.items]
        if returned_ids != ctx.skill_ids:
            raise OrchestrationError(RoutingErrorCode.SKILL_UNAVAILABLE)
        return [(s.skill_id, s.text) for s in resp.items]

    def _select_recent_history(self, history: list[HistoryMessageDTO]) -> list[HistoryMessageDTO]:
        limit = max(0, self._settings.rag_recent_messages)
        if limit == 0 or not history:
            return []
        return history[-limit:]

    async def _search_rag_optional(
        self,
        ctx: RequestContextDTO,
        recent_history: list[HistoryMessageDTO],
        execution_id: str,
        trace_id: str,
        warnings: list[WarningDTO],
    ) -> list[RagFragmentDTO]:
        exclude_ids: list[str] = []
        seen: set[str] = set()
        for src_id in (
            [ctx.question.source.source_id]
            + [m.source.source_id for m in recent_history]
            + list(ctx.file_ids)
        ):
            if src_id not in seen:
                seen.add(src_id)
                exclude_ids.append(src_id)

        try:
            resp = await self._ml.rag_search(
                RagSearchRequest(
                    query=ctx.question.text,
                    scope=ctx.scope,
                    max_fragments=self._settings.rag_max_fragments,
                    max_tokens=2048,
                    exclude_source_ids=exclude_ids or None,
                ),
                request_id=ctx.request_id,
                execution_id=execution_id,
                trace_id=trace_id,
            )
        except (ClientError, Exception):
            warnings.append(
                make_warning(
                    RoutingWarningCode.RAG_UNAVAILABLE,
                    "Optional semantic search is unavailable; continuing with mandatory context.",
                )
            )
            log_event(
                self._logger,
                logging.WARNING,
                "rag_unavailable_continuing",
                trace_id=trace_id,
                request_id=ctx.request_id,
                warning_code=RoutingWarningCode.RAG_UNAVAILABLE.value,
            )
            return []

        deduped: list[RagFragmentDTO] = []
        seen_keys: set[tuple[str, str, str, str]] = set()
        for frag in resp.fragments:
            if frag.source.source_id in seen:
                continue
            key = (frag.source.kind.value, frag.source.source_id, frag.source.version, frag.id)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            deduped.append(frag)
        return deduped

    def _build_context_items(
        self,
        *,
        ctx: RequestContextDTO,
        skills_texts: list[tuple[str, str]],
        recent_history: list[HistoryMessageDTO],
        mandatory_files: list[SourceTextDTO],
        rag_fragments: list[RagFragmentDTO],
    ) -> list[_ContextItem]:
        """Сборка контекста (R02): см. routing.context.assembler."""
        return assemble_context(
            system_prompt=ctx.system_prompt,
            caveman_instruction=CAVEMAN_INSTRUCTIONS.get(ctx.caveman_mode, ""),
            skills=skills_texts,
            recent_history=recent_history,
            mandatory_files=mandatory_files,
            rag_fragments=rag_fragments,
            question=ctx.question,
        )

    def _fit_context_budget(self, ctx: RequestContextDTO, items: list[_ContextItem]) -> list[_ContextItem]:
        """Сократить необязательное (RAG, затем старую историю) под окно ДО DLP Mask.

        Mask после этого проверяет уже итоговый текст; повторная оценка после Mask остаётся
        в _mask_select_and_reserve. Обязательное не помещается — CONTEXT_TOO_LARGE с причиной.
        """
        model = budget_model(ctx.models, ctx.model_selection)
        if model is None:
            return items
        return fit_to_budget(items, model).fragments

    async def _compress_optional(
        self,
        ctx: RequestContextDTO,
        items: list[_ContextItem],
        execution_id: str,
        trace_id: str,
        warnings: list[WarningDTO],
    ) -> list[_ContextItem]:
        # В M02 уходят только необязательные фрагменты (история, RAG): обязательное не меняем молча.
        compressible = select_compressible(items)
        if not compressible:
            return items
        fragments = [FragmentDTO(id=it.fragment_id, text=it.text) for it in compressible]
        try:
            resp = await self._ml.compress(
                CompressRequest(fragments=fragments, config=ctx.compression),
                request_id=ctx.request_id,
                execution_id=execution_id,
                trace_id=trace_id,
            )
        except (ClientError, Exception):
            warnings.append(
                make_warning(
                    RoutingWarningCode.COMPRESSION_SKIPPED,
                    "Context compression unavailable; continuing with original fragments.",
                )
            )
            return items

        if [f.id for f in resp.fragments] != [f.id for f in fragments]:
            warnings.append(
                make_warning(
                    RoutingWarningCode.COMPRESSION_SKIPPED,
                    "Compression returned mismatched fragment IDs; keeping original fragments.",
                )
            )
            return items

        return merge_compressed(items, {f.id: f.text for f in resp.fragments})

    async def _run_dlp_mask(
        self,
        *,
        sm: RequestStateMachine,
        ctx: RequestContextDTO,
        items: list[_ContextItem],
        prelim_model_id: str,
        execution_id: str,
        trace_id: str,
        warnings: list[WarningDTO],
        stage_tracker: dict[str, Any] | None = None,
    ) -> tuple[str, MaskResultDTO, list[dict[str, str]]]:
        await self._advance_stage(sm, RequestStage.MASKING, execution_id, trace_id, warnings, stage_tracker)
        check_id = f"chk-{uuid.uuid4().hex[:12]}"
        fragments = [FragmentDTO(id=it.fragment_id, text=it.text) for it in items]

        try:
            mask_res = await self._dlp.mask(
                MaskRequest(
                    request_id=ctx.request_id,
                    check_id=check_id,
                    fragments=fragments,
                    deadline_at=sm.deadline_at,
                ),
                trace_id=trace_id,
            )
            self._validate_mask_result(
                mask_res,
                expected_request_id=ctx.request_id,
                expected_check_id=check_id,
                expected_ids=[f.id for f in fragments],
                deadline_at=sm.deadline_at,
            )
        except Exception as exc:
            mapped = map_dlp_mask_error(exc)
            self._metrics.inc_dlp_error(mapped.code.value)
            # Record failed DLP event via Backend (fail-closed, 0 LLM calls)
            await self._safe_record_dlp_event(
                ctx.request_id,
                DlpEventRequest(
                    check_id=check_id,
                    model_id=prelim_model_id,
                    status=DlpEventStatus.FAILED,
                    error_code=mapped.code.value,
                ),
                execution_id=execution_id,
                trace_id=trace_id,
            )
            raise mapped from exc

        masked_messages = [
            {"role": item.role, "content": masked.text}
            for item, masked in zip(items, mask_res.fragments)
        ]
        return check_id, mask_res, masked_messages

    @staticmethod
    def _validate_mask_result(
        res: MaskResultDTO,
        *,
        expected_request_id: str,
        expected_check_id: str,
        expected_ids: list[str],
        deadline_at: Any,
    ) -> None:
        if res.request_id != expected_request_id or res.check_id != expected_check_id:
            raise OrchestrationError(RoutingErrorCode.DLP_INCOMPLETE_RESULT)
        if [f.id for f in res.fragments] != expected_ids:
            raise OrchestrationError(RoutingErrorCode.DLP_INCOMPLETE_RESULT)
        if res.expires_at.astimezone(timezone.utc) < deadline_at.astimezone(timezone.utc):
            raise OrchestrationError(RoutingErrorCode.DLP_TTL_INSUFFICIENT)

    async def _mask_select_and_reserve(
        self,
        *,
        sm: RequestStateMachine,
        ctx: RequestContextDTO,
        items: list[_ContextItem],
        execution_id: str,
        trace_id: str,
        warnings: list[WarningDTO],
        stage_tracker: dict[str, Any] | None = None,
    ) -> tuple[ModelDTO, MaskResultDTO, str, dict[str, Any], bytes, str, str, list[SourceRefDTO], int]:
        prelim_model_id = (
            ctx.model_selection
            if ctx.model_selection != "auto"
            else next(m.model_id for m in ctx.models if m.enabled and m.available)
        )

        # First Mask pass on full context
        current_items = list(items)
        check_id, mask_res, masked_messages = await self._run_dlp_mask(
            sm=sm,
            ctx=ctx,
            items=current_items,
            prelim_model_id=prelim_model_id,
            execution_id=execution_id,
            trace_id=trace_id,
            warnings=warnings,
            stage_tracker=stage_tracker,
        )

        await self._advance_stage(sm, RequestStage.CHECKING_QUOTA, execution_id, trace_id, warnings, stage_tracker)

        candidates, est_by_model = self._evaluate_candidates(ctx, masked_messages)

        # If nothing fits the full context, drop optional RAG/history (never mandatory parts) and re-mask with new check_id
        if not candidates and any(not it.mandatory for it in current_items):
            mandatory_only = [it for it in current_items if it.mandatory]
            check_id, mask_res, masked_messages = await self._run_dlp_mask(
                sm=sm,
                ctx=ctx,
                items=mandatory_only,
                prelim_model_id=prelim_model_id,
                execution_id=execution_id,
                trace_id=trace_id,
                warnings=warnings,
                stage_tracker=stage_tracker,
            )
            current_items = mandatory_only
            await self._advance_stage(sm, RequestStage.CHECKING_QUOTA, execution_id, trace_id, warnings, stage_tracker)
            candidates, est_by_model = self._evaluate_candidates(ctx, masked_messages)

        if not candidates:
            if ctx.model_selection != "auto":
                raise OrchestrationError(RoutingErrorCode.CONTEXT_TOO_LARGE)
            raise OrchestrationError(RoutingErrorCode.NO_ELIGIBLE_MODEL)

        included_sources = self._collect_included_sources(current_items)

        # Try candidates in ranked order (single candidate in manual mode; cheapest-first in auto mode)
        last_quota_reason: str | None = None
        for candidate in candidates:
            self._check_deadline(sm)
            est_input = est_by_model[candidate.model_id]
            payload_dict, payload_bytes, payload_sha256 = self._serialize_provider_payload(
                candidate, masked_messages
            )
            safe_prepared_payload = self._assert_safe_prepared_payload(payload_dict)

            # Record prepared (NOT sent) DLP event + protected payload copy via Backend (B13)
            await self._backend.record_dlp_event(
                ctx.request_id,
                DlpEventRequest(
                    check_id=check_id,
                    model_id=candidate.model_id,
                    status=DlpEventStatus.DONE,
                    masking_id=mask_res.masking_id,
                    statistics=mask_res.statistics,
                    prepared_payload=safe_prepared_payload,
                    payload_sha256=payload_sha256,
                ),
                execution_id=execution_id,
                trace_id=trace_id,
            )

            # Atomic quota reserve anchored to accepted_at (B15)
            try:
                quota_res = await self._backend.reserve_quota(
                    QuotaCheckRequest(
                        request_id=ctx.request_id,
                        model_id=candidate.model_id,
                        estimate=EstimateDTO(
                            input_tokens=est_input,
                            output_tokens=candidate.max_output_tokens,
                        ),
                    ),
                    execution_id=execution_id,
                    trace_id=trace_id,
                )
            except ClientHttpError as exc:
                if exc.status_code in (401, 403):
                    raise map_access_http_error(exc) from exc
                raise OrchestrationError(RoutingErrorCode.QUOTA_EXCEEDED) from exc
            except ClientTransportError as exc:
                raise OrchestrationError(RoutingErrorCode.INTERNAL_ERROR) from exc

            if quota_res.periods and not validate_returned_periods_match_accepted_at(
                ctx.accepted_at, quota_res.periods
            ):
                raise OrchestrationError(
                    RoutingErrorCode.INTERNAL_ERROR,
                    "Backend quota periods do not match request accepted_at.",
                )

            if quota_res.eligible and quota_res.reservation_id:
                return (
                    candidate,
                    mask_res,
                    check_id,
                    payload_dict,
                    payload_bytes,
                    payload_sha256,
                    quota_res.reservation_id,
                    included_sources,
                    est_input,
                )

            last_quota_reason = quota_res.reason_code or RoutingErrorCode.QUOTA_EXCEEDED.value
            if ctx.model_selection != "auto":
                raise OrchestrationError(
                    RoutingErrorCode.QUOTA_EXCEEDED,
                    details={"reason_code": last_quota_reason},
                )

        raise OrchestrationError(
            RoutingErrorCode.NO_ELIGIBLE_MODEL,
            details={"reason_code": last_quota_reason} if last_quota_reason else None,
        )

    def _evaluate_candidates(
        self,
        ctx: RequestContextDTO,
        masked_messages: list[dict[str, str]],
    ) -> tuple[list[ModelDTO], dict[str, int]]:
        est_by_model: dict[str, int] = {
            m.model_id: estimate_messages_tokens(masked_messages, tokenizer_profile=m.tokenizer_profile)
            for m in ctx.models
        }
        if ctx.model_selection != "auto":
            model = next((m for m in ctx.models if m.model_id == ctx.model_selection), None)
            if model is None or not (model.enabled and model.available):
                raise OrchestrationError(RoutingErrorCode.MODEL_UNAVAILABLE)
            if not model_fits_window(model, est_by_model[model.model_id]):
                return [], est_by_model
            return [model], est_by_model

        ranked = rank_auto_candidates(ctx.models, est_by_model)
        return ranked, est_by_model

    @staticmethod
    def _serialize_provider_payload(
        model: ModelDTO,
        masked_messages: list[dict[str, str]],
    ) -> tuple[dict[str, Any], bytes, str]:
        """Build immutable OpenAI Chat Completions payload and compute SHA-256 of exact UTF-8 bytes."""
        limit_field = model.generation_parameters.output_limit_field.value
        body: dict[str, Any] = {
            "model": model.provider_model_id,
            "messages": masked_messages,
            "stream": False,
            limit_field: model.max_output_tokens,
        }
        if model.generation_parameters.temperature is not None:
            body["temperature"] = model.generation_parameters.temperature
        if model.generation_parameters.top_p is not None:
            body["top_p"] = model.generation_parameters.top_p

        # Ensure exactly one output limit field
        assert len({OutputLimitField.MAX_TOKENS.value, OutputLimitField.MAX_COMPLETION_TOKENS.value} & body.keys()) == 1
        payload_bytes = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        payload_sha256 = hashlib.sha256(payload_bytes).hexdigest()
        return body, payload_bytes, payload_sha256

    @staticmethod
    def _collect_included_sources(items: list[_ContextItem]) -> list[SourceRefDTO]:
        sources: list[SourceRefDTO] = []
        seen: set[tuple[str, str, str]] = set()
        for it in items:
            if it.source is None:
                continue
            key = (it.source.kind.value, it.source.source_id, it.source.version)
            if key not in seen:
                seen.add(key)
                sources.append(it.source)
        return sources

    async def _reverify_file_sources(
        self,
        ctx: RequestContextDTO,
        sources: list[SourceRefDTO],
        execution_id: str,
        trace_id: str,
    ) -> None:
        for src in sources:
            if src.kind != SourceKind.FILE:
                continue
            try:
                checked = await self._files.read_source_file(
                    ReadSourceRequest(
                        source_id=src.source_id,
                        version=src.version,
                        purpose=ReadSourcePurpose.RETRIEVAL,
                        request_id=ctx.request_id,
                        execution_id=execution_id,
                    ),
                    trace_id=trace_id,
                )
            except ClientHttpError as exc:
                if exc.status_code in (401, 403):
                    raise OrchestrationError(RoutingErrorCode.ACCESS_DENIED) from exc
                raise OrchestrationError(RoutingErrorCode.SOURCE_UNAVAILABLE) from exc
            except ClientTransportError as exc:
                raise OrchestrationError(RoutingErrorCode.SOURCE_UNAVAILABLE) from exc

            if checked.source.source_id != src.source_id or checked.source.version != src.version:
                raise OrchestrationError(RoutingErrorCode.SOURCE_UNAVAILABLE)

    async def _fetch_model_connection(
        self,
        model: ModelDTO,
        request_id: str,
        execution_id: str,
        trace_id: str,
    ):
        try:
            conn = await self._backend.get_model_connection(
                model.model_id,
                request_id=request_id,
                execution_id=execution_id,
                trace_id=trace_id,
            )
        except ClientHttpError as exc:
            if exc.code == RoutingErrorCode.CONFIG_CHANGED.value:
                raise OrchestrationError(RoutingErrorCode.CONFIG_CHANGED) from exc
            if exc.status_code in (401, 403):
                raise map_access_http_error(exc) from exc
            raise OrchestrationError(RoutingErrorCode.MODEL_UNAVAILABLE) from exc
        except ClientTransportError as exc:
            raise OrchestrationError(RoutingErrorCode.MODEL_UNAVAILABLE) from exc

        if (
            conn.model_config_version != model.model_config_version
            or conn.model_id != model.model_id
            or conn.provider_model_id != model.provider_model_id
        ):
            raise OrchestrationError(RoutingErrorCode.CONFIG_CHANGED)
        return conn

    async def _authorize_dispatch(
        self,
        *,
        request_id: str,
        model: ModelDTO,
        reservation_id: str,
        check_id: str,
        payload_sha256: str,
        sources: list[SourceRefDTO],
        settings_version: int,
        execution_id: str,
        trace_id: str,
    ):
        try:
            return await self._backend.authorize_dispatch(
                request_id,
                DispatchRequest(
                    model_id=model.model_id,
                    reservation_id=reservation_id,
                    check_id=check_id,
                    payload_sha256=payload_sha256,
                    sources=sources,
                    settings_version=settings_version,
                    model_config_version=model.model_config_version,
                ),
                execution_id=execution_id,
                trace_id=trace_id,
            )
        except Exception as exc:
            raise map_dispatch_error(exc) from exc

    @staticmethod
    def _normalize_usage(
        prompt_tokens: int | None,
        completion_tokens: int | None,
        *,
        estimated_input_tokens: int,
        raw_output_text: str,
        tokenizer_profile: str,
    ) -> UsageDTO:
        if prompt_tokens is not None and completion_tokens is not None:
            return UsageDTO(
                input_tokens=prompt_tokens,
                output_tokens=completion_tokens,
                kind=UsageKind.ACTUAL,
            )
        eff_in = prompt_tokens if prompt_tokens is not None else estimated_input_tokens
        eff_out = (
            completion_tokens
            if completion_tokens is not None
            else estimate_text_tokens(raw_output_text, tokenizer_profile=tokenizer_profile)
        )
        return UsageDTO(input_tokens=eff_in, output_tokens=eff_out, kind=UsageKind.ESTIMATED)

    async def _restore_answer(
        self,
        *,
        request_id: str,
        check_id: str,
        masking_id: str,
        raw_answer: str,
        trace_id: str,
        warnings: list[WarningDTO],
    ) -> str:
        try:
            restore_res = await self._dlp.restore(
                RestoreRequest(
                    request_id=request_id,
                    check_id=check_id,
                    masking_id=masking_id,
                    text=raw_answer,
                ),
                trace_id=trace_id,
            )
        except (ClientError, Exception):
            self._metrics.inc_dlp_error(RoutingWarningCode.RESTORE_INCOMPLETE.value)
            warnings.append(
                make_warning(
                    RoutingWarningCode.RESTORE_INCOMPLETE,
                    "DLP Restore was unavailable after generation; original model response preserved.",
                )
            )
            log_event(
                self._logger,
                logging.WARNING,
                "dlp_restore_failed_preserving_model_answer",
                trace_id=trace_id,
                request_id=request_id,
                check_id=check_id,
                masking_id=masking_id,
                warning_code=RoutingWarningCode.RESTORE_INCOMPLETE.value,
            )
            return raw_answer

        if restore_res.request_id != request_id or restore_res.check_id != check_id:
            self._metrics.inc_dlp_error(RoutingWarningCode.RESTORE_INCOMPLETE.value)
            warnings.append(
                make_warning(
                    RoutingWarningCode.RESTORE_INCOMPLETE,
                    "DLP Restore returned mismatched identifiers; original model response preserved.",
                )
            )
            return raw_answer

        if restore_res.incomplete:
            self._metrics.inc_dlp_error(RoutingWarningCode.RESTORE_INCOMPLETE.value)
            warnings.append(
                make_warning(
                    RoutingWarningCode.RESTORE_INCOMPLETE,
                    "One or more placeholders could not be restored.",
                )
            )
        return restore_res.text

    async def _finalize(
        self,
        *,
        request_id: str,
        body: FinalizeRequest,
        execution_id: str,
        trace_id: str,
        model_id: str | None,
        dispatch_id: str | None,
        error_code: str | None = None,
    ) -> JobOutcome:
        try:
            resp = await self._backend.finalize_request(
                request_id,
                body,
                execution_id=execution_id,
                trace_id=trace_id,
            )
            log_event(
                self._logger,
                logging.INFO,
                "request_finalized",
                trace_id=trace_id,
                request_id=request_id,
                execution_id=execution_id,
                dispatch_id=dispatch_id,
                model_id=model_id,
                status=resp.status.value,
                error_code=error_code,
            )
            return JobOutcome(
                request_id=request_id,
                result=resp.status.value,
                can_ack_and_delete=True,
                error_code=error_code,
                execution_id=execution_id,
                dispatch_id=dispatch_id,
                model_id=model_id,
            )
        except ClientHttpError as exc:
            if exc.status_code == 409:
                # Late result after watchdog terminal timeout (SC-13A): rejected cleanly, no mutations.
                log_event(
                    self._logger,
                    logging.WARNING,
                    "late_result_rejected",
                    trace_id=trace_id,
                    request_id=request_id,
                    execution_id=execution_id,
                    dispatch_id=dispatch_id,
                    http_status=exc.status_code,
                    error_code=exc.code,
                )
                return JobOutcome(
                    request_id=request_id,
                    result="late_result_rejected",
                    can_ack_and_delete=True,
                    error_code=exc.code,
                    execution_id=execution_id,
                    dispatch_id=dispatch_id,
                    model_id=model_id,
                )
            log_event(
                self._logger,
                logging.ERROR,
                "finalize_http_error",
                trace_id=trace_id,
                request_id=request_id,
                execution_id=execution_id,
                http_status=exc.status_code,
                error_code=exc.code,
            )
            return JobOutcome(
                request_id=request_id,
                result="failed",
                can_ack_and_delete=False,
                error_code=exc.code,
                execution_id=execution_id,
                dispatch_id=dispatch_id,
                model_id=model_id,
            )
        except ClientTransportError:
            # Unknown finalize outcome: NEVER repeat LLM; leave entry for Backend cleanup.
            log_event(
                self._logger,
                logging.ERROR,
                "finalize_transport_error_unknown",
                trace_id=trace_id,
                request_id=request_id,
                execution_id=execution_id,
            )
            return JobOutcome(
                request_id=request_id,
                result="failed",
                can_ack_and_delete=False,
                error_code=error_code or RoutingErrorCode.INTERNAL_ERROR.value,
                execution_id=execution_id,
                dispatch_id=dispatch_id,
                model_id=model_id,
            )

    async def _safe_record_dlp_event(
        self,
        request_id: str,
        body: DlpEventRequest,
        *,
        execution_id: str,
        trace_id: str,
    ) -> None:
        try:
            await self._backend.record_dlp_event(
                request_id, body, execution_id=execution_id, trace_id=trace_id
            )
        except Exception:
            log_event(
                self._logger,
                logging.WARNING,
                "dlp_event_record_failed",
                trace_id=trace_id,
                request_id=request_id,
                check_id=body.check_id,
            )

    async def _safe_record_observation(
        self,
        request_id: str,
        dispatch_id: str,
        delivery: DeliveryStatus,
        execution_id: str,
        trace_id: str,
    ) -> None:
        try:
            await self._backend.record_dispatch_observation(
                request_id,
                DispatchObservationRequest(dispatch_id=dispatch_id, delivery=delivery),
                execution_id=execution_id,
                trace_id=trace_id,
            )
        except Exception:
            log_event(
                self._logger,
                logging.WARNING,
                "dispatch_observation_failed",
                trace_id=trace_id,
                request_id=request_id,
                dispatch_id=dispatch_id,
                delivery=delivery.value,
            )

    @staticmethod
    def _map_unexpected_http_error(exc: ClientHttpError) -> OrchestrationError:
        if exc.status_code in (401, 403):
            return map_access_http_error(exc)
        if exc.status_code == 410:
            return OrchestrationError(RoutingErrorCode.REQUEST_TIMEOUT)
        return OrchestrationError(RoutingErrorCode.INTERNAL_ERROR, details={"upstream_code": exc.code})
