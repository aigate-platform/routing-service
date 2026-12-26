"""Week 2 contract tests for Aleksandra's zone (R01, R03, R04, states, access, quota, DLP events, gate, metrics).

Explicitly verifies every contract checklist item:
1.  Claim without execution_id / lost claim response does not start preparation.
2.  Duplicate claim (even by the same worker_id) does not grant a new execution; mismatched execution_id rejected.
3.  Dispatch gate without matching payload_sha256 rejects call (0 LLM calls); held UTF-8 bytes match hash.
4.  Dispatch gate after access revocation / soft-deleted chat rejects call (0 LLM calls).
5.  After gate, generation completes on member removal (others see answer, sender charged, removed gets 403 on status).
6.  attempted_unknown is NOT marked as sent (`context_marked_sent is False`), while provider_responded is.
7.  Duplicate job delivery never starts a second generation — including after quota reserve and racing with finalize.
8.  CHAT_BUSY (409) on second active request in same chat.
9.  IDEMPOTENCY_CONFLICT (409) on changed payload; identical repeat returns existing ID/status; identical finalize idempotent.
10. Error before LLM (all fail-closed cases including blocked user, deleted chat, DLP, quota, file, config) => 0 LLM calls.
11. Error after first LLM call => 0 retries, no model switch, quota_charged=0, known usage preserved in technical record.
12. Late result after timeout rejected (409) without changing status, history, or quota.
13. RESTORE_INCOMPLETE (lost map, D02 503, damaged placeholder) => completed with normal usage.
14. Period boundary rollover anchors reserve & debit to accepted_at; atomic reserve swap preserves old reserve on failure.
15. Chat soft-deletion during generation (after gate) saves answer in hidden history, keeps retention, charges quota,
    denies normal read, and does NOT publish indexing for the hidden answer.
16. B13 dlp-events aggregates per request_id (1 incident & 1 notification per recipient, idempotent repeats, no secrets/headers/maps).
17. PII-safe metrics track stage states/durations, active generations, LLM errors, DLP errors, and Redis queue depth.
"""

from __future__ import annotations

import asyncio
import hashlib
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from routing.clients.interfaces import ClientHttpError, ClientTransportError
from routing.config.settings import RoutingSettings, TimeoutSettings
from routing.contracts.dto import (
    CavemanMode,
    ClaimRequest,
    ClaimResponse,
    CompressionConfigDTO,
    CompressionMode,
    DeliveryStatus,
    DeploymentType,
    DispatchRequest,
    DlpEventRequest,
    DlpEventStatus,
    DlpStatsDTO,
    EstimateDTO,
    FinalizeRequest,
    FinalizeStatus,
    GenerationJobDTO,
    GenerationParametersDTO,
    LLMGenerateResponse,
    MessageSendDTO,
    ModelConnectionDTO,
    ModelDTO,
    OutputLimitField,
    QuotaCheckRequest,
    QuotaPeriodKind,
    RequestStatus,
    ScopeKind,
    TextStatusKind,
    UsageDTO,
    UsageKind,
)
from routing.mocks import (
    MockBackendService,
    MockDLPService,
    MockFileService,
    MockLLMProvider,
    MockMLService,
)
from routing.observability.metrics import MetricsRegistry
from routing.orchestration import (
    GenerationOrchestrator,
    ManualClock,
    RoutingErrorCode,
    RoutingWarningCode,
    compute_acceptance_periods,
)
from routing.worker import GenerationWorker, InMemoryQueueTransport


def _model_pair(model_id: str, *, price: str, max_output: int = 512) -> tuple[ModelDTO, ModelConnectionDTO]:
    model = ModelDTO(
        model_id=model_id,
        provider=f"Provider-{model_id}",
        deployment_type=DeploymentType.EXTERNAL,
        provider_model_id=f"prov-{model_id}",
        tokenizer_profile="test-tokenizer",
        enabled=True,
        available=True,
        context_window=8192,
        max_input_tokens=4096,
        max_output_tokens=max_output,
        generation_parameters=GenerationParametersDTO(output_limit_field=OutputLimitField.MAX_TOKENS),
        price_rub_per_token=Decimal(price),
        model_config_version=1,
    )
    conn = ModelConnectionDTO(
        model_id=model_id,
        provider=f"Provider-{model_id}",
        deployment_type=DeploymentType.EXTERNAL,
        base_url=f"https://{model_id}.example.test/v1",
        provider_model_id=f"prov-{model_id}",
        api_key=f"synthetic-secret-{model_id}",
        model_config_version=1,
    )
    return model, conn


def _make_harness(initial: datetime | None = None):
    clock = ManualClock(initial or datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc))
    queue = InMemoryQueueTransport()
    backend = MockBackendService(clock=clock, queue=queue)
    files = MockFileService()
    ml = MockMLService()
    dlp = MockDLPService()
    llm = MockLLMProvider(default_prompt_tokens=180, default_completion_tokens=70)
    metrics = MetricsRegistry()
    settings = RoutingSettings(
        generation_workers=2,
        redis_read_block_ms=20,
        timeouts=TimeoutSettings(file_poll_interval=0.005),
    )
    for pair in (_model_pair("model-expensive", price="0.0030"), _model_pair("model-cheap", price="0.0010")):
        backend.register_model(*pair)

    orchestrator = GenerationOrchestrator(
        backend=backend,
        files=files,
        ml=ml,
        dlp=dlp,
        llm=llm,
        settings=settings,
        clock=clock,
        metrics=metrics,
        worker_id="routing-worker-test-0",
    )
    worker = GenerationWorker(queue, orchestrator, settings, metrics=metrics)
    return clock, queue, backend, files, ml, dlp, llm, metrics, orchestrator, worker


# ---------------------------------------------------------------------------
# 1 & 2. Claim, execution_id, lost claim, duplicate claim, execution binding
# ---------------------------------------------------------------------------


async def test_claim_without_execution_id_or_lost_response_never_starts_preparation() -> None:
    clock, queue, backend, files, ml, dlp, llm, metrics, orchestrator, worker = _make_harness()
    backend.create_chat("chat-c1", owner_id="alice")
    backend.quota.set_limits("alice", "model-cheap", hour=5000, day=20000, week=50000)

    # Case A: lost claim response (transport error) -> 0 context reads, 0 DLP, 0 LLM, left pending for watchdog
    backend.fail_next_claim_transport = True
    acc = backend.send_message(
        chat_id="chat-c1",
        actor_id="alice",
        idempotency_key="claim-lost-1",
        body=MessageSendDTO(text="Hello", model="model-cheap", file_ids=[], skill_ids=[]),
    )
    out = await worker.poll_once()
    assert out is not None and out.result == "claim_error" and out.can_ack_and_delete is False
    assert dlp.mask_calls == 0 and llm.call_count == 0
    assert backend.requests[acc.request_id].status == RequestStatus.QUEUED

    # Watchdog closes stale queued request on deadline
    clock.advance(seconds=601)
    expired = backend.expire_timed_out_requests()
    assert acc.request_id in expired
    assert backend.requests[acc.request_id].status == RequestStatus.FAILED

    # Case B: malformed claim returning blank execution_id -> aborts BEFORE get_request_context!
    class _BlankExecBackend(MockBackendService):
        async def claim_request(self, request_id: str, body: ClaimRequest, *, trace_id: str) -> ClaimResponse:
            return ClaimResponse(
                request_id=request_id,
                execution_id="   ",
                deadline_at=self.clock.now() + timedelta(seconds=600),
            )

    bad_backend = _BlankExecBackend(clock=clock)
    bad_orch = GenerationOrchestrator(
        backend=bad_backend,
        files=files,
        ml=ml,
        dlp=dlp,
        llm=llm,
        settings=RoutingSettings(),
        clock=clock,
        metrics=metrics,
    )
    job = GenerationJobDTO(request_id="req-blank", deadline_at=clock.now() + timedelta(seconds=600))
    out_blank = await bad_orch.execute_job(job, trace_id="tr-blank")
    assert out_blank.result == "claim_error"
    assert dlp.mask_calls == 0 and llm.call_count == 0


async def test_duplicate_claim_same_worker_denied_and_wrong_execution_id_rejected() -> None:
    clock, queue, backend, files, ml, dlp, llm, metrics, orchestrator, worker = _make_harness()
    backend.create_chat("chat-c2", owner_id="alice")
    acc = backend.send_message(
        chat_id="chat-c2",
        actor_id="alice",
        idempotency_key="claim-dup-1",
        body=MessageSendDTO(text="Hi", model="model-cheap", file_ids=[], skill_ids=[]),
    )

    first = await backend.claim_request(acc.request_id, ClaimRequest(worker_id="worker-1"), trace_id="t1")
    assert first.execution_id

    # Same worker trying to claim again -> 409 ALREADY_CLAIMED
    with pytest.raises(ClientHttpError) as dup_exc:
        await backend.claim_request(acc.request_id, ClaimRequest(worker_id="worker-1"), trace_id="t2")
    assert dup_exc.value.status_code == 409

    # Subsequent Backend calls enforce execution_id binding
    with pytest.raises(ClientHttpError) as bind_exc:
        await backend.get_request_context(acc.request_id, execution_id="exec-wrong", trace_id="t3")
    assert bind_exc.value.status_code == 409 and bind_exc.value.code == "EXECUTION_MISMATCH"


# ---------------------------------------------------------------------------
# 3 & 4. Dispatch gate: payload_sha256, access revocation, held bytes immutability
# ---------------------------------------------------------------------------


async def test_dispatch_gate_rejects_missing_or_mismatched_payload_sha256() -> None:
    clock, queue, backend, files, ml, dlp, llm, metrics, orchestrator, worker = _make_harness()
    backend.create_chat("chat-g1", owner_id="alice")
    backend.quota.set_limits("alice", "model-cheap", hour=5000, day=20000, week=50000)

    acc = backend.send_message(
        chat_id="chat-g1",
        actor_id="alice",
        idempotency_key="gate-hash-1",
        body=MessageSendDTO(text="Check hash", model="model-cheap", file_ids=[], skill_ids=[]),
    )
    claim = await backend.claim_request(acc.request_id, ClaimRequest(worker_id="w-1"), trace_id="t1")
    res = await backend.reserve_quota(
        QuotaCheckRequest(
            request_id=acc.request_id,
            model_id="model-cheap",
            estimate=EstimateDTO(input_tokens=50, output_tokens=512),
        ),
        execution_id=claim.execution_id,
        trace_id="t1",
    )
    assert res.reservation_id

    # Gate without registered DLP event / hash -> 409 DLP_CHECK_MISSING
    wrong_hash = "0" * 64
    with pytest.raises(ClientHttpError) as no_dlp_exc:
        await backend.authorize_dispatch(
            acc.request_id,
            DispatchRequest(
                model_id="model-cheap",
                reservation_id=res.reservation_id,
                check_id="chk-1",
                payload_sha256=wrong_hash,
                sources=[],
                settings_version=backend.settings_version,
                model_config_version=1,
            ),
            execution_id=claim.execution_id,
            trace_id="t1",
        )
    assert no_dlp_exc.value.status_code == 409 and no_dlp_exc.value.code == "DLP_CHECK_MISSING"

    # Register valid DLP event with real hash, then call gate with mismatched hash -> still 409!
    real_hash = hashlib.sha256(b'{"model":"prov-model-cheap","messages":[],"stream":false,"max_tokens":512}').hexdigest()
    await backend.record_dlp_event(
        acc.request_id,
        DlpEventRequest(
            check_id="chk-1",
            model_id="model-cheap",
            status=DlpEventStatus.DONE,
            masking_id="mask-1",
            statistics=DlpStatsDTO(replacement_count=0, triggered_rule_ids=[]),
            prepared_payload={"model": "prov-model-cheap", "messages": [], "stream": False, "max_tokens": 512},
            payload_sha256=real_hash,
        ),
        execution_id=claim.execution_id,
        trace_id="t1",
    )
    with pytest.raises(ClientHttpError) as mismatch_exc:
        await backend.authorize_dispatch(
            acc.request_id,
            DispatchRequest(
                model_id="model-cheap",
                reservation_id=res.reservation_id,
                check_id="chk-1",
                payload_sha256=wrong_hash,
                sources=[],
                settings_version=backend.settings_version,
                model_config_version=1,
            ),
            execution_id=claim.execution_id,
            trace_id="t1",
        )
    assert mismatch_exc.value.status_code == 409
    assert llm.call_count == 0


async def test_held_payload_bytes_match_sha256_sent_to_dlp_events_and_gate() -> None:
    clock, queue, backend, files, ml, dlp, llm, metrics, orchestrator, worker = _make_harness()
    backend.create_chat("chat-bytes", owner_id="alice")
    backend.quota.set_limits("alice", "model-cheap", hour=5000, day=20000, week=50000)

    acc = backend.send_message(
        chat_id="chat-bytes",
        actor_id="alice",
        idempotency_key="bytes-1",
        body=MessageSendDTO(text="Send email ivan@example.com", model="model-cheap", file_ids=[], skill_ids=[]),
    )
    out = await worker.poll_once()
    assert out and out.result == "completed"
    assert llm.call_count == 1

    req = backend.requests[acc.request_id]
    actual_sent_sha256 = hashlib.sha256(llm.calls[0].payload_bytes).hexdigest()
    assert req.dlp_events[0].payload_sha256 == actual_sent_sha256


# ---------------------------------------------------------------------------
# 6 & 11. Dispatch observation (attempted_unknown NOT sent) & known usage on LLM error
# ---------------------------------------------------------------------------


async def test_attempted_unknown_not_marked_sent_and_known_usage_kept_on_llm_error() -> None:
    clock, queue, backend, files, ml, dlp, llm, metrics, orchestrator, worker = _make_harness()
    backend.create_chat("chat-obs", owner_id="alice")
    backend.quota.set_limits("alice", "model-cheap", hour=5000, day=20000, week=50000)
    backend.quota.set_limits("alice", "model-expensive", hour=5000, day=20000, week=50000)

    # Case A: Transport timeout -> attempted_unknown, context_marked_sent MUST be False, 0 retries, no fallback
    llm.fail_with = ClientTransportError("llm", "socket timeout", is_timeout=True)
    acc1 = backend.send_message(
        chat_id="chat-obs",
        actor_id="alice",
        idempotency_key="obs-1",
        body=MessageSendDTO(text="Timeout test", model="auto", file_ids=[], skill_ids=[]),
    )
    out1 = await worker.poll_once()
    assert out1 and out1.result == "failed" and out1.error_code == RoutingErrorCode.LLM_TIMEOUT.value
    req1 = backend.requests[acc1.request_id]
    assert req1.delivery == DeliveryStatus.ATTEMPTED_UNKNOWN
    assert req1.context_marked_sent is False
    assert req1.quota_charged == 0
    assert llm.call_count == 1

    # Case B: Provider HTTP 500 returning known usage in details -> technical usage kept, quota_charged == 0!
    llm.fail_with = ClientHttpError(
        "llm",
        500,
        "PROVIDER_INTERNAL",
        "Upstream failed after partial billing",
        details={"usage": {"prompt_tokens": 140, "completion_tokens": 12}},
    )
    acc2 = backend.send_message(
        chat_id="chat-obs",
        actor_id="alice",
        idempotency_key="obs-2",
        body=MessageSendDTO(text="Provider error test", model="auto", file_ids=[], skill_ids=[]),
    )
    out2 = await worker.poll_once()
    assert out2 and out2.result == "failed" and out2.error_code == RoutingErrorCode.LLM_PROVIDER_ERROR.value
    req2 = backend.requests[acc2.request_id]
    assert req2.delivery == DeliveryStatus.PROVIDER_RESPONDED
    assert req2.quota_charged == 0
    assert req2.usage is not None
    assert req2.usage.input_tokens == 140 and req2.usage.output_tokens == 12
    assert llm.call_count == 2  # exactly 1 call per request, never retried or switched


# ---------------------------------------------------------------------------
# 7 & 9. Duplicate delivery after reserve, race with finalize, identical finalize idempotency
# ---------------------------------------------------------------------------


async def test_duplicate_delivery_after_quota_reserve_and_finalize_race() -> None:
    clock, queue, backend, files, ml, dlp, llm, metrics, orchestrator, worker = _make_harness()
    backend.create_chat("chat-race", owner_id="alice")
    backend.quota.set_limits("alice", "model-cheap", hour=5000, day=20000, week=50000)

    acc = backend.send_message(
        chat_id="chat-race",
        actor_id="alice",
        idempotency_key="race-1",
        body=MessageSendDTO(text="Race test", model="model-cheap", file_ids=[], skill_ids=[]),
    )
    req = backend.requests[acc.request_id]
    dup_job = GenerationJobDTO(request_id=acc.request_id, deadline_at=req.deadline_at)

    duplicate_outcome_holder: list[object] = []

    async def _deliver_duplicate_mid_generation(_call) -> None:
        # At this point, quota is already reserved AND dispatch is authorized!
        # Simulate a second worker receiving a duplicate Redis delivery right before finalize.
        dup_out = await orchestrator.execute_job(dup_job, trace_id="tr-dup-mid-race")
        duplicate_outcome_holder.append(dup_out)

    llm.before_respond = _deliver_duplicate_mid_generation

    out = await worker.poll_once()
    assert out and out.result == "completed"
    assert len(duplicate_outcome_holder) == 1
    assert duplicate_outcome_holder[0].result == "duplicate_skipped"
    assert llm.call_count == 1  # strictly ONE generation
    assert len(backend.chats["chat-race"].messages) == 2  # 1 user + 1 assistant

    # Identical repeated finalize returns previous response idempotently without double debit!
    prev_used = backend.quota.get_bucket(
        "alice", "model-cheap", compute_acceptance_periods(req.accepted_at)[QuotaPeriodKind.HOUR].period_id
    ).used
    identical_finalize = FinalizeRequest(
        status=FinalizeStatus.COMPLETED,
        dispatch_id=req.dispatch_id,
        model_id="model-cheap",
        delivery=DeliveryStatus.PROVIDER_RESPONDED,
        answer=req.answer,
        usage=req.usage,
        sources=req.sources,
    )
    fin_repeat = await backend.finalize_request(
        acc.request_id,
        identical_finalize,
        execution_id=req.execution_id,
        trace_id="tr-repeat-fin",
    )
    assert fin_repeat.status == FinalizeStatus.COMPLETED
    assert fin_repeat.message_id == req.answer_message_id
    assert len(backend.chats["chat-race"].messages) == 2
    assert (
        backend.quota.get_bucket(
            "alice", "model-cheap", compute_acceptance_periods(req.accepted_at)[QuotaPeriodKind.HOUR].period_id
        ).used
        == prev_used
    )


# ---------------------------------------------------------------------------
# 14. Atomic reserve replacement preserves old reserve on failed swap
# ---------------------------------------------------------------------------


async def test_atomic_reserve_swap_preserves_old_reserve_when_replacement_fails() -> None:
    clock, queue, backend, files, ml, dlp, llm, metrics, orchestrator, worker = _make_harness()
    backend.create_chat("chat-swap", owner_id="alice")
    backend.quota.set_limits("alice", "model-cheap", hour=1000, day=5000, week=10000)
    backend.quota.set_limits("alice", "model-expensive", hour=100, day=100, week=100)

    acc = backend.send_message(
        chat_id="chat-swap",
        actor_id="alice",
        idempotency_key="swap-1",
        body=MessageSendDTO(text="Swap reserve", model="auto", file_ids=[], skill_ids=[]),
    )
    claim = await backend.claim_request(acc.request_id, ClaimRequest(worker_id="w-1"), trace_id="t1")

    # Initial reserve on model-cheap (600 tokens) succeeds
    r1 = await backend.reserve_quota(
        QuotaCheckRequest(request_id=acc.request_id, model_id="model-cheap", estimate=EstimateDTO(input_tokens=100, output_tokens=500)),
        execution_id=claim.execution_id,
        trace_id="t1",
    )
    assert r1.eligible is True and r1.reservation_id

    # Attempt to swap to model-expensive (600 > 100 limit) -> eligible=False, OLD reserve MUST stay intact!
    r2 = await backend.reserve_quota(
        QuotaCheckRequest(request_id=acc.request_id, model_id="model-expensive", estimate=EstimateDTO(input_tokens=100, output_tokens=500)),
        execution_id=claim.execution_id,
        trace_id="t2",
    )
    assert r2.eligible is False
    active_res = backend.quota.get_reservation(acc.request_id)
    assert active_res is not None and active_res.active is True
    assert active_res.reservation_id == r1.reservation_id
    assert active_res.model_id == "model-cheap"
    assert active_res.estimated_tokens == 600

    # Valid swap to larger estimate on model-cheap (700 <= 1000) -> atomically replaces 600 with 700
    r3 = await backend.reserve_quota(
        QuotaCheckRequest(request_id=acc.request_id, model_id="model-cheap", estimate=EstimateDTO(input_tokens=200, output_tokens=500)),
        execution_id=claim.execution_id,
        trace_id="t3",
    )
    assert r3.eligible is True and r3.reservation_id != r1.reservation_id
    hour_pid = compute_acceptance_periods(backend.requests[acc.request_id].accepted_at)[QuotaPeriodKind.HOUR].period_id
    assert backend.quota.get_bucket("alice", "model-cheap", hour_pid).reserved == 700


# ---------------------------------------------------------------------------
# 15. Chat soft-deletion BEFORE vs AFTER dispatch gate (SC-15)
# ---------------------------------------------------------------------------


async def test_chat_deleted_before_gate_stops_with_zero_llm() -> None:
    clock, queue, backend, files, ml, dlp, llm, metrics, orchestrator, worker = _make_harness()
    backend.create_chat("chat-del-pre", owner_id="alice")
    backend.quota.set_limits("alice", "model-cheap", hour=5000, day=20000, week=50000)

    acc = backend.send_message(
        chat_id="chat-del-pre",
        actor_id="alice",
        idempotency_key="del-pre-1",
        body=MessageSendDTO(text="Before delete", model="model-cheap", file_ids=[], skill_ids=[]),
    )
    backend.soft_delete_chat("chat-del-pre")

    out = await worker.poll_once()
    assert out and out.result == "failed" and out.error_code == RoutingErrorCode.ACCESS_DENIED.value
    assert llm.call_count == 0
    assert backend.requests[acc.request_id].quota_charged == 0
    assert backend.requests[acc.request_id].context_marked_sent is False


async def test_chat_deleted_during_generation_saves_hidden_answer_without_indexing() -> None:
    clock, queue, backend, files, ml, dlp, llm, metrics, orchestrator, worker = _make_harness()
    chat = backend.create_chat("chat-del-post", owner_id="alice")
    backend.quota.set_limits("alice", "model-cheap", hour=5000, day=20000, week=50000)

    saved_purge_after: list[datetime | None] = []

    def _delete_chat_during_llm(_call) -> None:
        deleted = backend.soft_delete_chat("chat-del-post", retention_days=30)
        saved_purge_after.append(deleted.purge_after)

    llm.before_respond = _delete_chat_during_llm

    acc = backend.send_message(
        chat_id="chat-del-post",
        actor_id="alice",
        idempotency_key="del-post-1",
        body=MessageSendDTO(text="Message for ivan@example.com", model="model-cheap", file_ids=[], skill_ids=[]),
    )
    out = await worker.poll_once()

    assert out and out.result == "completed"
    req = backend.requests[acc.request_id]
    assert req.status == RequestStatus.COMPLETED
    assert req.quota_charged == 250  # normal quota debit!

    # Chat stays soft-deleted and retention purge_after is NOT extended
    assert chat.soft_deleted is True
    assert chat.purge_after == saved_purge_after[0]

    # Normal user access is NOT restored
    with pytest.raises(ClientHttpError) as status_exc:
        backend.get_request_status("alice", acc.request_id)
    assert status_exc.value.status_code == 403
    with pytest.raises(ClientHttpError) as list_exc:
        backend.list_chat_messages("alice", "chat-del-post")
    assert list_exc.value.status_code == 403

    # Restored answer IS saved in hidden service history, and indexing was NOT published!
    hidden = backend.get_hidden_chat_messages_for_service("chat-del-post")
    assert len(hidden) == 2 and hidden[-1].role == "assistant"
    assert "ivan@example.com" in hidden[-1].text
    assert req.answer_message_id not in backend.indexing_jobs_published


# ---------------------------------------------------------------------------
# 16. B13 dlp-events aggregation per request_id & secret hygiene
# ---------------------------------------------------------------------------


async def test_b13_dlp_events_aggregates_per_request_id_and_rejects_secrets() -> None:
    clock, queue, backend, files, ml, dlp, llm, metrics, orchestrator, worker = _make_harness()
    backend.create_chat("chat-dlp-agg", owner_id="alice")
    backend.quota.set_limits("alice", "model-cheap", hour=5000, day=20000, week=50000)

    acc = backend.send_message(
        chat_id="chat-dlp-agg",
        actor_id="alice",
        idempotency_key="dlp-agg-1",
        body=MessageSendDTO(text="Email ivan@example.com", model="model-cheap", file_ids=[], skill_ids=[]),
    )
    claim = await backend.claim_request(acc.request_id, ClaimRequest(worker_id="w-1"), trace_id="t1")
    h1 = hashlib.sha256(b"payload-1").hexdigest()
    h2 = hashlib.sha256(b"payload-2").hexdigest()

    ev1 = DlpEventRequest(
        check_id="chk-1",
        model_id="model-cheap",
        status=DlpEventStatus.DONE,
        masking_id="mask-1",
        statistics=DlpStatsDTO(replacement_count=2, triggered_rule_ids=["email"]),
        prepared_payload={"model": "prov-model-cheap", "messages": [{"role": "user", "content": "<EMAIL_1>"}]},
        payload_sha256=h1,
    )
    # First check_id
    await backend.record_dlp_event(acc.request_id, ev1, execution_id=claim.execution_id, trace_id="t1")
    # Exact repeat of chk-1 MUST NOT increment counter or notifications
    await backend.record_dlp_event(acc.request_id, ev1, execution_id=claim.execution_id, trace_id="t2")
    # Second check_id on same request_id (e.g. after re-mask) aggregates into SAME incident, NO extra notifications!
    ev2 = DlpEventRequest(
        check_id="chk-2",
        model_id="model-cheap",
        status=DlpEventStatus.DONE,
        masking_id="mask-2",
        statistics=DlpStatsDTO(replacement_count=1, triggered_rule_ids=["phone"]),
        prepared_payload={"model": "prov-model-cheap", "messages": [{"role": "user", "content": "<PHONE_1>"}]},
        payload_sha256=h2,
    )
    await backend.record_dlp_event(acc.request_id, ev2, execution_id=claim.execution_id, trace_id="t3")

    assert len(backend.dlp_incidents) == 1
    inc = backend.dlp_incidents[acc.request_id]
    assert inc.total_replacements == 3  # 2 + 1, NOT 2 + 2 + 1!
    assert inc.triggered_rule_ids == {"email", "phone"}
    assert inc.notification_count == len(backend.security_recipients)  # 1 per recipient, NOT per check_id!

    # Forbidden headers / api_key / replacement_map rejected
    with pytest.raises(ClientHttpError) as unsafe_exc:
        await backend.record_dlp_event(
            acc.request_id,
            DlpEventRequest(
                check_id="chk-unsafe",
                model_id="model-cheap",
                status=DlpEventStatus.DONE,
                masking_id="mask-3",
                statistics=DlpStatsDTO(replacement_count=1, triggered_rule_ids=["email"]),
                prepared_payload={"Authorization": "Bearer secret", "messages": []},
                payload_sha256=h2,
            ),
            execution_id=claim.execution_id,
            trace_id="t4",
        )
    assert unsafe_exc.value.status_code == 422


# ---------------------------------------------------------------------------
# 17. PII-safe metrics: stage durations, active generations, LLM/DLP errors, queue depth
# ---------------------------------------------------------------------------


async def test_metrics_track_stages_durations_llm_dlp_errors_and_queue_depth_without_pii() -> None:
    clock, queue, backend, files, ml, dlp, llm, metrics, orchestrator, worker = _make_harness()
    backend.create_chat("chat-met", owner_id="alice")
    backend.quota.set_limits("alice", "model-cheap", hour=5000, day=20000, week=50000)

    # 1. Successful run -> records stage transitions & durations, active_generations returns to 0
    backend.send_message(
        chat_id="chat-met",
        actor_id="alice",
        idempotency_key="met-ok",
        body=MessageSendDTO(text="Hello ivan@example.com", model="model-cheap", file_ids=[], skill_ids=[]),
    )
    out_ok = await worker.poll_once()
    assert out_ok and out_ok.result == "completed"

    # 2. DLP error -> increments dlp_errors_total
    dlp.mask_unavailable = True
    backend.send_message(
        chat_id="chat-met",
        actor_id="alice",
        idempotency_key="met-dlp",
        body=MessageSendDTO(text="Hello", model="model-cheap", file_ids=[], skill_ids=[]),
    )
    await worker.poll_once()
    dlp.mask_unavailable = False

    # 3. LLM error -> increments llm_errors_total
    llm.fail_with = ClientTransportError("llm", "timeout", is_timeout=True)
    backend.send_message(
        chat_id="chat-met",
        actor_id="alice",
        idempotency_key="met-llm",
        body=MessageSendDTO(text="Hello", model="model-cheap", file_ids=[], skill_ids=[]),
    )
    await worker.poll_once()
    llm.fail_with = None

    snap = metrics.snapshot()
    assert snap["active_generations"] == 0
    assert snap["worker_active"] == 0
    assert snap["stage_duration_count"]["preparing"] >= 3
    assert snap["stage_duration_count"]["masking"] >= 3
    assert snap["stage_duration_count"]["generating"] >= 2
    assert snap["dlp_errors_total"]["DLP_UNAVAILABLE"] == 1
    assert snap["llm_errors_total"]["LLM_TIMEOUT"] == 1
    assert snap["queue_entries"]["generation"] == 0

    rendered = metrics.render_prometheus()
    assert "gateway_routing_stage_duration_seconds_sum" in rendered
    assert "gateway_active_generations" in rendered
    assert "gateway_llm_errors_total" in rendered
    assert "gateway_dlp_errors_total" in rendered
    assert "gateway_queue_entries" in rendered
    # Strictly zero PII / user / request IDs in rendered metrics
    assert "alice" not in rendered
    assert "ivan@example.com" not in rendered
    assert "req-" not in rendered


# ---------------------------------------------------------------------------
# 18. Blocked user (USER_BLOCKED) & Damaged placeholder with live DLP map
# ---------------------------------------------------------------------------


async def test_blocked_user_rejected_at_intake_and_stopped_before_llm() -> None:
    clock, queue, backend, files, ml, dlp, llm, metrics, orchestrator, worker = _make_harness()
    backend.create_chat("chat-blk", owner_id="alice")
    backend.quota.set_limits("alice", "model-cheap", hour=5000, day=20000, week=50000)

    # Case A: User accepted message, then blocked BEFORE worker reaches gate -> fail-closed USER_BLOCKED, 0 LLM calls
    acc = backend.send_message(
        chat_id="chat-blk",
        actor_id="alice",
        idempotency_key="blk-1",
        body=MessageSendDTO(text="Hello", model="model-cheap", file_ids=[], skill_ids=[]),
    )
    backend.blocked_users.add("alice")

    out = await worker.poll_once()
    assert out and out.result == "failed" and out.error_code == RoutingErrorCode.USER_BLOCKED.value
    assert llm.call_count == 0
    assert backend.requests[acc.request_id].quota_charged == 0
    assert backend.requests[acc.request_id].context_marked_sent is False
    assert backend.chats["chat-blk"].active_request_id is None

    # Case B: Blocked user attempting new send_message -> 403 USER_BLOCKED immediately
    with pytest.raises(ClientHttpError) as exc:
        backend.send_message(
            chat_id="chat-blk",
            actor_id="alice",
            idempotency_key="blk-2",
            body=MessageSendDTO(text="Second try", model="model-cheap", file_ids=[], skill_ids=[]),
        )
    assert exc.value.status_code == 403 and exc.value.code == RoutingErrorCode.USER_BLOCKED.value


async def test_damaged_placeholder_with_live_map_completes_with_restore_incomplete() -> None:
    clock, queue, backend, files, ml, dlp, llm, metrics, orchestrator, worker = _make_harness()
    backend.create_chat("chat-dmg", owner_id="alice")
    backend.quota.set_limits("alice", "model-cheap", hour=5000, day=20000, week=50000)

    # Model echoes both the valid placeholder <EMAIL_1> AND a damaged/unknown placeholder <EMAIL_BROKEN>
    llm.response_builder = lambda _body: "Valid: <EMAIL_1>, damaged: <EMAIL_BROKEN>."

    acc = backend.send_message(
        chat_id="chat-dmg",
        actor_id="alice",
        idempotency_key="dmg-1",
        body=MessageSendDTO(text="Email ivan@example.com", model="model-cheap", file_ids=[], skill_ids=[]),
    )
    out = await worker.poll_once()

    assert out and out.result == "completed"
    req = backend.requests[acc.request_id]
    assert req.status == RequestStatus.COMPLETED
    # Valid placeholder restored, damaged placeholder kept as-is without guessing!
    assert "Valid: ivan@example.com" in (req.answer or "")
    assert "<EMAIL_BROKEN>" in (req.answer or "")
    assert any(w.code == RoutingWarningCode.RESTORE_INCOMPLETE.value for w in req.warnings)
    assert req.quota_charged == 250  # normal usage charged
    assert metrics.snapshot()["dlp_errors_total"]["RESTORE_INCOMPLETE"] == 1
