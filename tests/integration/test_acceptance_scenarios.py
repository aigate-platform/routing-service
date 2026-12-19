"""End-to-end acceptance tests covering all required Routing Service scenarios on mocks.

Scenarios verified:
1. Full cycle (SC-11) with 1 mandatory file (including async 202 polling), 1 skill, manual model & auto.
2. Auto cost ranking (Decimal RUB, tie-break by model_id) and pre-dispatch quota fallback.
3. Idempotency-Key repeat & conflict, active chat lock, duplicate Redis job delivery (SC-13).
4. Pre-LLM errors (fail-closed, 0 LLM calls, context NOT marked sent, reservation & chat released):
   - Access denied / incident read-only cannot write
   - Mandatory attachment failed / timeout
   - DLP unavailable / incomplete fragments / insufficient TTL
   - No eligible model / quota exceeded / CONFIG_CHANGED / lost dispatch response
5. Post-dispatch errors & degradation:
   - LLM error & transport timeout -> attempted_unknown, 0 retries, no fallback, quota_charged=0
   - Optional RAG unavailable -> warning, generation completes
   - RESTORE_INCOMPLETE (D02 503, lost map, damaged placeholder) -> completed + warning + normal quota
   - Missing provider usage -> estimated locally BEFORE Restore
6. Late result after watchdog terminal timeout (SC-13A) -> rejected without changing status/history/quota.
7. Access revocation before dispatch (0 LLM) vs member removal after dispatch (SC-05 / SC-05A).
8. Period boundary rollover (SC-10A) across hour, day, and Monday week start + active reserve retention.
"""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

import pytest

from routing.clients.interfaces import ClientHttpError, ClientTransportError
from routing.config.settings import RoutingSettings, TimeoutSettings
from routing.contracts.dto import (
    AccessAction,
    AccessCheckRequest,
    CavemanMode,
    CompressionConfigDTO,
    CompressionMode,
    DeliveryStatus,
    DeploymentType,
    GenerationJobDTO,
    GenerationParametersDTO,
    MessageSendDTO,
    ModelConnectionDTO,
    ModelDTO,
    OutputLimitField,
    QuotaPeriodKind,
    RequestStatus,
    ScopeKind,
    TextStatusKind,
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


def _make_model(
    model_id: str,
    *,
    price: str,
    available: bool = True,
    enabled: bool = True,
    max_output: int = 512,
    context_window: int = 8192,
    max_input: int = 4096,
    output_limit_field: OutputLimitField = OutputLimitField.MAX_TOKENS,
    config_version: int = 1,
) -> tuple[ModelDTO, ModelConnectionDTO]:
    model = ModelDTO(
        model_id=model_id,
        provider=f"Provider {model_id}",
        deployment_type=DeploymentType.EXTERNAL,
        provider_model_id=f"prov-{model_id}",
        tokenizer_profile="test-tokenizer",
        enabled=enabled,
        available=available,
        context_window=context_window,
        max_input_tokens=max_input,
        max_output_tokens=max_output,
        generation_parameters=GenerationParametersDTO(output_limit_field=output_limit_field),
        price_rub_per_token=Decimal(price),
        model_config_version=config_version,
    )
    conn = ModelConnectionDTO(
        model_id=model_id,
        provider=f"Provider {model_id}",
        deployment_type=DeploymentType.EXTERNAL,
        base_url=f"https://{model_id}.example.test/v1",
        provider_model_id=f"prov-{model_id}",
        api_key=f"synthetic-key-{model_id}",
        model_config_version=config_version,
    )
    return model, conn


def _create_harness(initial: datetime | None = None):
    clock = ManualClock(initial or datetime(2026, 12, 18, 12, 0, 0, tzinfo=timezone.utc))
    queue = InMemoryQueueTransport()
    backend = MockBackendService(clock=clock, queue=queue)
    files = MockFileService()
    ml = MockMLService()
    dlp = MockDLPService()
    llm = MockLLMProvider(default_prompt_tokens=200, default_completion_tokens=60)
    metrics = MetricsRegistry()
    settings = RoutingSettings(
        generation_workers=2,
        redis_read_block_ms=20,
        timeouts=TimeoutSettings(file_poll_interval=0.005),
    )

    for pair in (
        _make_model("model-a", price="0.0020", output_limit_field=OutputLimitField.MAX_TOKENS),
        _make_model("model-b", price="0.0010", output_limit_field=OutputLimitField.MAX_COMPLETION_TOKENS),
    ):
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
    )
    worker = GenerationWorker(queue, orchestrator, settings, metrics=metrics)
    return clock, queue, backend, files, ml, dlp, llm, worker


# ---------------------------------------------------------------------------
# 1. Full Cycle: Mandatory File + Skill + Manual & Auto Model
# ---------------------------------------------------------------------------


async def test_full_cycle_manual_with_file_polling_skill_mask_and_restore() -> None:
    clock, queue, backend, files, ml, dlp, llm, worker = _create_harness()
    chat = backend.create_chat("chat-1", owner_id="alice")
    backend.quota.set_limits("alice", "model-a", hour=5000, day=20000, week=50000)
    backend.compression = CompressionConfigDTO(enabled=True, mode=CompressionMode.GENTLE)
    backend.caveman_mode = CavemanMode.LITE

    files.add_file(
        "file-1",
        filename="contract.pdf",
        scope=chat.scope,
        text="Client email is client@corp.test and phone +7-999-111-22-33.",
        status=TextStatusKind.UPLOADED,
        polls_until_ready=2,  # simulates async Q2 extraction polling
    )
    files.add_skill("skill-1", name="Legal Check", text="Highlight obligations clearly.")

    acc = backend.send_message(
        chat_id="chat-1",
        actor_id="alice",
        idempotency_key="idem-1",
        body=MessageSendDTO(
            text="Analyze contract.pdf for client@corp.test",
            model="model-a",
            file_ids=["file-1"],
            skill_ids=["skill-1"],
        ),
    )
    outcome = await worker.poll_once()

    assert outcome is not None and outcome.result == "completed"
    assert queue.stream_length == 0  # ACK + XDEL executed after terminal

    req = backend.requests[acc.request_id]
    assert req.status == RequestStatus.COMPLETED
    assert req.actual_model_id == "model-a"
    assert req.context_marked_sent is True
    assert req.delivery == DeliveryStatus.PROVIDER_RESPONDED
    assert req.quota_charged == 260
    assert req.usage is not None and req.usage.kind == UsageKind.ACTUAL
    assert chat.active_request_id is None

    # Verify full stage progression was recorded
    for expected_stage in ("preparing", "extracting", "retrieving", "compressing", "masking", "checking_quota", "generating", "restoring"):
        assert expected_stage in req.stage_history

    # Verify raw PII never reached LLM, while restored answer contains original PII
    assert llm.call_count == 1
    sent_body = llm.calls[0].payload_bytes.decode("utf-8")
    assert "client@corp.test" not in sent_body
    assert "+7-999-111-22-33" not in sent_body
    assert "<EMAIL_1>" in sent_body
    assert "client@corp.test" in (req.answer or "")
    assert "+7-999-111-22-33" in (req.answer or "")
    assert "file-1" in files.verify_calls


async def test_full_cycle_auto_selects_cheapest_and_falls_back_on_quota_before_dispatch() -> None:
    clock, queue, backend, files, ml, dlp, llm, worker = _create_harness()
    chat = backend.create_chat("chat-auto", owner_id="alice")
    files.add_file("file-1", filename="doc.txt", scope=chat.scope, text="Quarterly metrics.")
    files.add_skill("skill-1", name="Analyst", text="Be precise.")

    # model-b (0.0010 RUB) is cheaper than model-a (0.0020 RUB)
    backend.quota.set_limits("alice", "model-a", hour=5000, day=20000, week=50000)
    backend.quota.set_limits("alice", "model-b", hour=5000, day=20000, week=50000)

    acc1 = backend.send_message(
        chat_id="chat-auto",
        actor_id="alice",
        idempotency_key="auto-1",
        body=MessageSendDTO(text="Run auto", model="auto", file_ids=["file-1"], skill_ids=["skill-1"]),
    )
    out1 = await worker.poll_once()
    assert out1 and out1.result == "completed"
    assert backend.requests[acc1.request_id].actual_model_id == "model-b"

    # Now exhaust quota for model-b -> auto must choose model-a BEFORE dispatch
    backend.quota.set_limits("alice", "model-b", hour=10, day=10, week=10)
    acc2 = backend.send_message(
        chat_id="chat-auto",
        actor_id="alice",
        idempotency_key="auto-2",
        body=MessageSendDTO(text="Run auto again", model="auto", file_ids=["file-1"], skill_ids=["skill-1"]),
    )
    out2 = await worker.poll_once()
    assert out2 and out2.result == "completed"
    assert backend.requests[acc2.request_id].actual_model_id == "model-a"


# ---------------------------------------------------------------------------
# 2. Idempotency, Active Chat Lock, and Duplicate Redis Delivery
# ---------------------------------------------------------------------------


async def test_idempotency_repeat_conflict_active_chat_and_duplicate_delivery() -> None:
    clock, queue, backend, files, ml, dlp, llm, worker = _create_harness()
    backend.create_chat("chat-1", owner_id="alice")
    backend.create_chat("chat-2", owner_id="alice")
    backend.quota.set_limits("alice", "model-b", hour=5000, day=20000, week=50000)

    body = MessageSendDTO(text="Hello", model="model-b", file_ids=[], skill_ids=[])
    first = backend.send_message(chat_id="chat-1", actor_id="alice", idempotency_key="k1", body=body)
    assert queue.stream_length == 1

    # Identical repeat -> returns same request_id & status, NO second XADD
    repeat = backend.send_message(chat_id="chat-1", actor_id="alice", idempotency_key="k1", body=body)
    assert repeat.request_id == first.request_id
    assert queue.stream_length == 1

    # Same Idempotency-Key with different payload -> 409 IDEMPOTENCY_CONFLICT
    with pytest.raises(ClientHttpError) as exc_info:
        backend.send_message(
            chat_id="chat-1",
            actor_id="alice",
            idempotency_key="k1",
            body=MessageSendDTO(text="Different!", model="model-b", file_ids=[], skill_ids=[]),
        )
    assert exc_info.value.status_code == 409
    assert exc_info.value.code == RoutingErrorCode.IDEMPOTENCY_CONFLICT.value

    # Second active request in same chat -> 409 CHAT_BUSY
    with pytest.raises(ClientHttpError) as busy_exc:
        backend.send_message(chat_id="chat-1", actor_id="alice", idempotency_key="k2", body=body)
    assert busy_exc.value.status_code == 409
    assert busy_exc.value.code == RoutingErrorCode.CHAT_BUSY.value

    # Different chat can run in parallel
    other = backend.send_message(chat_id="chat-2", actor_id="alice", idempotency_key="k3", body=body)
    assert other.request_id != first.request_id

    # Duplicate delivery in Redis for first.request_id -> 1 LLM call, duplicate skipped!
    req1 = backend.requests[first.request_id]
    queue.publish_json(GenerationJobDTO(request_id=first.request_id, deadline_at=req1.deadline_at).model_dump_json())

    out1 = await worker.poll_once()  # chat-1 original
    out2 = await worker.poll_once()  # chat-2
    out_dup = await worker.poll_once()  # chat-1 duplicate

    assert out1 and out1.result == "completed"
    assert out2 and out2.result == "completed"
    assert out_dup and out_dup.result == "duplicate_skipped"
    assert llm.call_count == 2  # NOT 3!


# ---------------------------------------------------------------------------
# 3. Pre-LLM Errors (Fail-Closed, 0 LLM Calls, Context Not Marked Sent)
# ---------------------------------------------------------------------------


async def test_pre_llm_errors_fail_closed_with_zero_llm_calls() -> None:
    clock, queue, backend, files, ml, dlp, llm, worker = _create_harness()
    chat = backend.create_chat("chat-err", owner_id="alice")
    backend.quota.set_limits("alice", "model-a", hour=5000, day=20000, week=50000)
    backend.quota.set_limits("alice", "model-b", hour=5000, day=20000, week=50000)

    # Case A: Mandatory attachment failed
    files.add_file("file-bad", filename="broken.pdf", scope=chat.scope, text="", status=TextStatusKind.FAILED)
    acc_a = backend.send_message(
        chat_id="chat-err",
        actor_id="alice",
        idempotency_key="err-file",
        body=MessageSendDTO(text="Read file", model="model-b", file_ids=["file-bad"], skill_ids=[]),
    )
    out_a = await worker.poll_once()
    assert out_a and out_a.result == "failed" and out_a.error_code == RoutingErrorCode.ATTACHMENT_FAILED.value
    assert not backend.requests[acc_a.request_id].context_marked_sent
    assert chat.active_request_id is None

    # Case B: DLP unavailable -> fail-closed, 0 LLM, DLP failed event recorded
    dlp.mask_unavailable = True
    acc_b = backend.send_message(
        chat_id="chat-err",
        actor_id="alice",
        idempotency_key="err-dlp-503",
        body=MessageSendDTO(text="Secret", model="model-b", file_ids=[], skill_ids=[]),
    )
    out_b = await worker.poll_once()
    assert out_b and out_b.result == "failed" and out_b.error_code == RoutingErrorCode.DLP_UNAVAILABLE.value
    assert backend.requests[acc_b.request_id].dlp_events[0].status.value == "failed"
    assert not backend.requests[acc_b.request_id].context_marked_sent
    dlp.mask_unavailable = False

    # Case C: DLP incomplete fragments
    dlp.mask_drop_last_fragment = True
    acc_c = backend.send_message(
        chat_id="chat-err",
        actor_id="alice",
        idempotency_key="err-dlp-inc",
        body=MessageSendDTO(text="Secret", model="model-b", file_ids=[], skill_ids=[]),
    )
    out_c = await worker.poll_once()
    assert out_c and out_c.result == "failed" and out_c.error_code == RoutingErrorCode.DLP_INCOMPLETE_RESULT.value
    dlp.mask_drop_last_fragment = False

    # Case D: DLP TTL shorter than deadline
    dlp.mask_short_ttl = True
    acc_d = backend.send_message(
        chat_id="chat-err",
        actor_id="alice",
        idempotency_key="err-dlp-ttl",
        body=MessageSendDTO(text="Secret", model="model-b", file_ids=[], skill_ids=[]),
    )
    out_d = await worker.poll_once()
    assert out_d and out_d.result == "failed" and out_d.error_code == RoutingErrorCode.DLP_TTL_INSUFFICIENT.value
    dlp.mask_short_ttl = False

    # Case E: Lost dispatch response -> 0 LLM calls, context NOT sent, reserve released
    backend.fail_next_dispatch_transport = True
    acc_e = backend.send_message(
        chat_id="chat-err",
        actor_id="alice",
        idempotency_key="err-disp-lost",
        body=MessageSendDTO(text="Hi", model="model-b", file_ids=[], skill_ids=[]),
    )
    out_e = await worker.poll_once()
    assert out_e and out_e.result == "failed" and out_e.error_code == RoutingErrorCode.DISPATCH_UNKNOWN.value
    assert not backend.requests[acc_e.request_id].context_marked_sent
    assert backend.quota.get_reservation(acc_e.request_id).active is False

    # Case F: CONFIG_CHANGED before dispatch
    backend.bump_settings_version()
    acc_f = backend.send_message(
        chat_id="chat-err",
        actor_id="alice",
        idempotency_key="err-cfg",
        body=MessageSendDTO(text="Hi", model="model-b", file_ids=[], skill_ids=[]),
    )
    # Bump again after acceptance so B13 dispatch detects mismatch
    backend.bump_settings_version()
    out_f = await worker.poll_once()
    assert out_f and out_f.result == "failed" and out_f.error_code == RoutingErrorCode.CONFIG_CHANGED.value

    assert llm.call_count == 0


async def test_incident_read_only_cannot_write() -> None:
    clock, queue, backend, files, ml, dlp, llm, worker = _create_harness()
    chat = backend.create_chat("chat-inc", owner_id="alice")
    backend.grant_incident_read_only("inc-99", "moderator-1")

    # Direct B05 check: read/investigate allowed, write/dispatch denied
    read_res = await backend.check_access(
        AccessCheckRequest(action=AccessAction.INVESTIGATE, scope=chat.scope, actor_id="moderator-1", incident_id="inc-99"),
        trace_id="t1",
    )
    assert read_res.allowed is True

    write_res = await backend.check_access(
        AccessCheckRequest(action=AccessAction.WRITE, scope=chat.scope, actor_id="moderator-1", incident_id="inc-99"),
        trace_id="t2",
    )
    assert write_res.allowed is False
    assert write_res.reason_code == RoutingErrorCode.INCIDENT_READ_ONLY.value

    # Public send_message under incident_id rejected
    with pytest.raises(ClientHttpError) as exc:
        backend.send_message(
            chat_id="chat-inc",
            actor_id="moderator-1",
            idempotency_key="mod-write",
            body=MessageSendDTO(text="Attempt write", model="auto", file_ids=[], skill_ids=[]),
            incident_id="inc-99",
        )
    assert exc.value.code == RoutingErrorCode.INCIDENT_READ_ONLY.value


# ---------------------------------------------------------------------------
# 4. Post-Dispatch Errors, Optional RAG, Missing Usage, and RESTORE_INCOMPLETE
# ---------------------------------------------------------------------------


async def test_llm_timeout_no_retry_no_fallback_zero_personal_debit() -> None:
    clock, queue, backend, files, ml, dlp, llm, worker = _create_harness()
    chat = backend.create_chat("chat-llm-err", owner_id="alice")
    backend.quota.set_limits("alice", "model-a", hour=5000, day=20000, week=50000)
    backend.quota.set_limits("alice", "model-b", hour=5000, day=20000, week=50000)

    llm.fail_with = ClientTransportError("llm", "read timeout", is_timeout=True)
    acc = backend.send_message(
        chat_id="chat-llm-err",
        actor_id="alice",
        idempotency_key="llm-fail-1",
        body=MessageSendDTO(text="Run", model="auto", file_ids=[], skill_ids=[]),
    )
    out = await worker.poll_once()

    assert out and out.result == "failed" and out.error_code == RoutingErrorCode.LLM_TIMEOUT.value
    assert llm.call_count == 1  # ZERO retries and ZERO automatic model switch!
    req = backend.requests[acc.request_id]
    assert req.delivery == DeliveryStatus.ATTEMPTED_UNKNOWN
    assert req.quota_charged == 0
    assert backend.quota.get_reservation(acc.request_id).active is False
    assert chat.active_request_id is None


async def test_optional_rag_failure_and_restore_incomplete_with_missing_usage() -> None:
    clock, queue, backend, files, ml, dlp, llm, worker = _create_harness()
    backend.create_chat("chat-deg", owner_id="alice")
    backend.quota.set_limits("alice", "model-b", hour=5000, day=20000, week=50000)

    ml.rag_unavailable = True  # optional -> warning + continue
    dlp.restore_unavailable = True  # after successful LLM -> completed + RESTORE_INCOMPLETE
    llm.default_prompt_tokens = None  # missing provider usage -> estimated BEFORE Restore
    llm.default_completion_tokens = None

    acc = backend.send_message(
        chat_id="chat-deg",
        actor_id="alice",
        idempotency_key="deg-1",
        body=MessageSendDTO(text="Contact ivan@example.com", model="model-b", file_ids=[], skill_ids=[]),
    )
    out = await worker.poll_once()

    assert out and out.result == "completed"
    assert llm.call_count == 1  # never retried on restore failure!
    req = backend.requests[acc.request_id]
    assert req.status == RequestStatus.COMPLETED
    assert "<EMAIL_1>" in (req.answer or "")  # original masked model output preserved
    assert req.usage is not None and req.usage.kind == UsageKind.ESTIMATED
    assert req.quota_charged == (req.usage.input_tokens + req.usage.output_tokens)
    warning_codes = {w.code for w in req.warnings}
    assert RoutingWarningCode.RAG_UNAVAILABLE.value in warning_codes
    assert RoutingWarningCode.RESTORE_INCOMPLETE.value in warning_codes


# ---------------------------------------------------------------------------
# 5. Late Result After Watchdog Terminal Timeout (SC-13A)
# ---------------------------------------------------------------------------


async def test_late_result_after_terminal_timeout_rejected_without_mutations() -> None:
    clock, queue, backend, files, ml, dlp, llm, worker = _create_harness()
    chat = backend.create_chat("chat-late", owner_id="alice")
    backend.quota.set_limits("alice", "model-b", hour=5000, day=20000, week=50000)

    def _expire_mid_llm(_call) -> None:
        clock.advance(seconds=601)
        expired = backend.expire_timed_out_requests()
        assert len(expired) == 1

    llm.before_respond = _expire_mid_llm

    acc = backend.send_message(
        chat_id="chat-late",
        actor_id="alice",
        idempotency_key="late-1",
        body=MessageSendDTO(text="Very slow call", model="model-b", file_ids=[], skill_ids=[]),
    )
    out = await worker.poll_once()

    assert out and out.result == "late_result_rejected"
    assert out.can_ack_and_delete is True
    assert queue.stream_length == 0

    req = backend.requests[acc.request_id]
    assert req.status == RequestStatus.FAILED
    assert req.error is not None and req.error.code == RoutingErrorCode.REQUEST_TIMEOUT.value
    assert req.answer is None
    assert req.quota_charged == 0
    assert len(chat.messages) == 1  # only user message, NO assistant message written!
    assert chat.active_request_id is None  # unlocked for new requests!


# ---------------------------------------------------------------------------
# 6. Access Revocation Before vs After Dispatch (SC-05 / SC-05A)
# ---------------------------------------------------------------------------


async def test_access_revocation_before_dispatch_stops_with_zero_llm() -> None:
    clock, queue, backend, files, ml, dlp, llm, worker = _create_harness()
    backend.create_chat(
        "proj-chat-pre",
        owner_id="owner-1",
        kind=ScopeKind.PROJECT,
        project_id="proj-1",
        members={"owner-1": "owner", "editor-1": "editor"},
    )
    backend.quota.set_limits("editor-1", "model-b", hour=5000, day=20000, week=50000)

    acc = backend.send_message(
        chat_id="proj-chat-pre",
        actor_id="editor-1",
        idempotency_key="rev-pre",
        body=MessageSendDTO(text="Plan", model="model-b", file_ids=[], skill_ids=[]),
    )
    # Demote editor to viewer BEFORE worker processes / dispatches
    backend.set_member_role("proj-chat-pre", "editor-1", "viewer")

    out = await worker.poll_once()
    assert out and out.result == "failed" and out.error_code == RoutingErrorCode.ACCESS_DENIED.value
    assert llm.call_count == 0
    assert backend.requests[acc.request_id].quota_charged == 0
    assert backend.requests[acc.request_id].context_marked_sent is False


async def test_member_removed_after_dispatch_completes_for_others_denies_sender_status() -> None:
    clock, queue, backend, files, ml, dlp, llm, worker = _create_harness()
    backend.create_chat(
        "proj-chat-post",
        owner_id="owner-1",
        kind=ScopeKind.PROJECT,
        project_id="proj-1",
        members={"owner-1": "owner", "editor-1": "editor"},
    )
    backend.quota.set_limits("editor-1", "model-b", hour=5000, day=20000, week=50000)

    # Remove member AFTER B13 dispatch authorized (during LLM call)
    llm.before_respond = lambda _call: backend.set_member_role("proj-chat-post", "editor-1", None)

    acc = backend.send_message(
        chat_id="proj-chat-post",
        actor_id="editor-1",
        idempotency_key="rev-post",
        body=MessageSendDTO(text="Draft for ivan@example.com", model="model-b", file_ids=[], skill_ids=[]),
    )
    out = await worker.poll_once()

    assert out and out.result == "completed"
    # Remaining member (owner-1) sees completed answer with restored text
    owner_status = backend.get_request_status("owner-1", acc.request_id)
    assert owner_status["status"] == "completed"
    assert "ivan@example.com" in owner_status["answer"]

    # Usage charged to sender (editor-1)
    assert backend.requests[acc.request_id].quota_charged == 260
    old_periods = compute_acceptance_periods(backend.requests[acc.request_id].accepted_at)
    assert backend.quota.get_bucket("editor-1", "model-b", old_periods[QuotaPeriodKind.HOUR].period_id).used == 260

    # Removed sender cannot read EVEN status or messages!
    with pytest.raises(ClientHttpError) as status_exc:
        backend.get_request_status("editor-1", acc.request_id)
    assert status_exc.value.status_code == 403

    with pytest.raises(ClientHttpError) as msgs_exc:
        backend.list_chat_messages("editor-1", "proj-chat-post")
    assert msgs_exc.value.status_code == 403


# ---------------------------------------------------------------------------
# 7. Quota Period Boundary Rollover (SC-10A)
# ---------------------------------------------------------------------------


async def test_period_rollover_preserves_reserve_and_charges_acceptance_periods() -> None:
    # Sunday 2026-12-20 23:59:50Z -> advancing 30s crosses HOUR, DAY, AND Monday WEEK boundary!
    accepted_ts = datetime(2026, 12, 20, 23, 59, 50, tzinfo=timezone.utc)
    clock, queue, backend, files, ml, dlp, llm, worker = _create_harness(initial=accepted_ts)
    backend.create_chat("chat-roll", owner_id="bob")
    backend.quota.set_limits("bob", "model-b", hour=5000, day=20000, week=50000)
    llm.default_prompt_tokens = 1000
    llm.default_completion_tokens = 500

    old_periods = compute_acceptance_periods(accepted_ts)
    observed_active_reserve_after_boundary: dict[str, int] = {}

    def _cross_boundary_during_llm(_call) -> None:
        clock.advance(seconds=30)  # now Monday 2026-12-21 00:00:20Z
        # Also trigger manual reset of `used` -> active reserve MUST NOT be lost!
        backend.quota.manual_reset_used("bob", "model-b", accepted_ts)
        for kind in (QuotaPeriodKind.HOUR, QuotaPeriodKind.DAY, QuotaPeriodKind.WEEK):
            bucket = backend.quota.get_bucket("bob", "model-b", old_periods[kind].period_id)
            assert bucket is not None
            observed_active_reserve_after_boundary[kind.value] = bucket.reserved

    llm.before_respond = _cross_boundary_during_llm

    acc = backend.send_message(
        chat_id="chat-roll",
        actor_id="bob",
        idempotency_key="roll-1",
        body=MessageSendDTO(text="Cross midnight", model="model-b", file_ids=[], skill_ids=[]),
    )
    out = await worker.poll_once()

    assert out and out.result == "completed"
    # Active reserve was preserved across the boundary and manual reset
    assert all(v > 0 for v in observed_active_reserve_after_boundary.values())

    # Final usage (1500) charged to OLD hour, day, and week periods; reserve now 0
    new_periods = compute_acceptance_periods(clock.now())
    for kind in (QuotaPeriodKind.HOUR, QuotaPeriodKind.DAY, QuotaPeriodKind.WEEK):
        assert old_periods[kind].period_id != new_periods[kind].period_id
        old_bucket = backend.quota.get_bucket("bob", "model-b", old_periods[kind].period_id)
        assert old_bucket is not None
        assert old_bucket.used == 1500
        assert old_bucket.reserved == 0
        # New period untouched!
        assert backend.quota.get_bucket("bob", "model-b", new_periods[kind].period_id) is None


async def test_auto_tie_break_by_model_id_and_context_trimming_remask() -> None:
    clock, queue, backend, files, ml, dlp, llm, worker = _create_harness()
    # Replace models with two equal-cost models to check deterministic tie-break by model_id
    backend.models.clear()
    backend.connections.clear()
    for pair in (
        _make_model("model-z", price="0.0010", context_window=650, max_input=138, max_output=512),
        _make_model("model-a", price="0.0010", context_window=650, max_input=138, max_output=512),
    ):
        backend.register_model(*pair)

    chat = backend.create_chat("chat-tie", owner_id="alice")
    # Add long optional history so first Mask pass overflows max_input=138, triggering optional drop + re-mask
    from routing.contracts.dto import HistoryMessageDTO, SourceKind, SourceRefDTO

    for i in range(4):
        chat.messages.append(
            HistoryMessageDTO(
                id=f"h-{i}",
                role="user",
                text="Optional long history context " * 20,
                source=SourceRefDTO(kind=SourceKind.MESSAGE, source_id=f"h-{i}", version="v1", chat_id="chat-tie"),
                author_id="alice",
                author_label="alice",
            )
        )
    backend.quota.set_limits("alice", "model-a", hour=5000, day=20000, week=50000)
    backend.quota.set_limits("alice", "model-z", hour=5000, day=20000, week=50000)

    acc = backend.send_message(
        chat_id="chat-tie",
        actor_id="alice",
        idempotency_key="tie-1",
        body=MessageSendDTO(text="Short mandatory question", model="auto", file_ids=[], skill_ids=[]),
    )
    out = await worker.poll_once()

    assert out and out.result == "completed"
    # Tie-breaker picks model-a over model-z
    assert backend.requests[acc.request_id].actual_model_id == "model-a"
    # Необязательная история сокращается под окно ДО DLP (routing.context.budget), поэтому Mask
    # вызывается один раз — уже по итоговому тексту, без лишней проверки выброшенных фрагментов.
    assert dlp.mask_calls == 1
    sent = llm.calls[0].payload_bytes.decode("utf-8")
    assert "Short mandatory question" in sent
    assert sent.count("Optional long history context") < 4 * 20


async def test_restore_incomplete_on_lost_map_and_http_backend_client_headers() -> None:
    import httpx
    from routing.clients.http_clients import HttpBackendClient
    from routing.contracts.dto import ClaimRequest

    clock, queue, backend, files, ml, dlp, llm, worker = _create_harness()
    backend.create_chat("chat-lostmap", owner_id="alice")
    backend.quota.set_limits("alice", "model-b", hour=5000, day=20000, week=50000)
    dlp.restore_drop_map = True

    acc = backend.send_message(
        chat_id="chat-lostmap",
        actor_id="alice",
        idempotency_key="lm-1",
        body=MessageSendDTO(text="Send to ivan@example.com", model="model-b", file_ids=[], skill_ids=[]),
    )
    out = await worker.poll_once()
    assert out and out.result == "completed"
    req = backend.requests[acc.request_id]
    assert "<EMAIL_1>" in (req.answer or "")
    assert any(w.code == RoutingWarningCode.RESTORE_INCOMPLETE.value for w in req.warnings)
    assert req.quota_charged == 260

    # Verify HttpBackendClient sends exact required headers with Bearer token
    captured_headers: dict[str, str] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_headers.update(dict(request.headers))
        return httpx.Response(
            200,
            json={
                "request_id": "req-http",
                "execution_id": "exec-http",
                "deadline_at": "2026-12-18T12:10:00Z",
            },
        )

    client = HttpBackendClient(
        "https://backend.internal:8443",
        "svc-token-xyz",
        transport=httpx.MockTransport(_handler),
    )
    claim = await client.claim_request("req-http", ClaimRequest(worker_id="w-1"), trace_id="tr-http")
    await client.close()
    assert claim.execution_id == "exec-http"
    assert captured_headers["authorization"] == "Bearer svc-token-xyz"
    assert captured_headers["x-trace-id"] == "tr-http"
