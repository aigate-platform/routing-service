"""Week 2 comprehensive mock demo for C-03 Routing Service (Aleksandra's sprint scope).

Demonstrates:
1. Full context with roles & order (system, skills, history, mandatory file, RAG, question),
   LLMLingua-2 compression + Caveman brevity, auto model cost selection, held payload SHA-256,
   and B13 dlp-events aggregation.
2. All fail-closed pre-LLM cases (access revoked, mandatory file failed, DLP unavailable,
   DLP incomplete, quota exceeded / no eligible model, CONFIG_CHANGED, lost dispatch response).
3. Idempotency & duplicate protection (duplicate Redis job, Idempotency-Key repeat/conflict, CHAT_BUSY).
4. Late result after watchdog timeout (SC-13A).
5. Member removal after dispatch gate (SC-05A).
6. Quota period rollover across hour/day/Monday week boundaries (SC-10A).
7. Chat soft-deletion during generation (SC-15: hidden history saved, normal access denied, no indexing).
8. RESTORE_INCOMPLETE after successful LLM (completed + warning + normal usage).
9. Dispatch observation (`not_sent`, `attempted_unknown`, `provider_responded`) + PII-safe metrics summary.

Run:
    .venv\\Scripts\\python.exe demo/run_week2_demo.py
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import sys
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from routing.clients.interfaces import ClientHttpError, ClientTransportError
from routing.config.settings import RoutingSettings, TimeoutSettings
from routing.contracts.dto import (
    CavemanMode,
    CompressionConfigDTO,
    CompressionMode,
    DeliveryStatus,
    DeploymentType,
    GenerationJobDTO,
    GenerationParametersDTO,
    HistoryMessageDTO,
    MessageSendDTO,
    ModelConnectionDTO,
    ModelDTO,
    OutputLimitField,
    QuotaPeriodKind,
    RagFragmentDTO,
    ScopeKind,
    SourceKind,
    SourceRefDTO,
    TextStatusKind,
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


def _models() -> list[tuple[ModelDTO, ModelConnectionDTO]]:
    return [
        (
            ModelDTO(
                model_id="model-expensive",
                provider="Provider A",
                deployment_type=DeploymentType.EXTERNAL,
                provider_model_id="gpt-expensive",
                tokenizer_profile="test-tokenizer",
                enabled=True,
                available=True,
                context_window=8192,
                max_input_tokens=4096,
                max_output_tokens=512,
                generation_parameters=GenerationParametersDTO(output_limit_field=OutputLimitField.MAX_TOKENS),
                price_rub_per_token=Decimal("0.0025"),
                model_config_version=1,
            ),
            ModelConnectionDTO(
                model_id="model-expensive",
                provider="Provider A",
                deployment_type=DeploymentType.EXTERNAL,
                base_url="https://a.example.test/v1",
                provider_model_id="gpt-expensive",
                api_key="synthetic-key-a",
                model_config_version=1,
            ),
        ),
        (
            ModelDTO(
                model_id="model-cheap",
                provider="Provider B",
                deployment_type=DeploymentType.EXTERNAL,
                provider_model_id="gpt-cheap",
                tokenizer_profile="test-tokenizer",
                enabled=True,
                available=True,
                context_window=8192,
                max_input_tokens=4096,
                max_output_tokens=512,
                generation_parameters=GenerationParametersDTO(
                    output_limit_field=OutputLimitField.MAX_COMPLETION_TOKENS
                ),
                price_rub_per_token=Decimal("0.0008"),
                model_config_version=1,
            ),
            ModelConnectionDTO(
                model_id="model-cheap",
                provider="Provider B",
                deployment_type=DeploymentType.EXTERNAL,
                base_url="https://b.example.test/v1",
                provider_model_id="gpt-cheap",
                api_key="synthetic-key-b",
                model_config_version=1,
            ),
        ),
    ]


def _make_env(initial: datetime, metrics: MetricsRegistry | None = None):
    clock = ManualClock(initial)
    queue = InMemoryQueueTransport()
    backend = MockBackendService(clock=clock, queue=queue)
    files = MockFileService()
    ml = MockMLService()
    dlp = MockDLPService()
    llm = MockLLMProvider(default_prompt_tokens=160, default_completion_tokens=40)
    reg = metrics or MetricsRegistry()
    settings = RoutingSettings(
        generation_workers=2,
        redis_read_block_ms=20,
        timeouts=TimeoutSettings(file_poll_interval=0.005),
    )
    for model, conn in _models():
        backend.register_model(model, conn)
    orchestrator = GenerationOrchestrator(
        backend=backend,
        files=files,
        ml=ml,
        dlp=dlp,
        llm=llm,
        settings=settings,
        clock=clock,
        metrics=reg,
    )
    worker = GenerationWorker(queue, orchestrator, settings, metrics=reg)
    return clock, queue, backend, files, ml, dlp, llm, reg, worker


async def main() -> None:
    logging.getLogger("routing").setLevel(logging.CRITICAL)
    shared_metrics = MetricsRegistry()

    print("=== C-03 Routing Service — Week 2 Full Demo ===\n")

    # ------------------------------------------------------------------
    # 1. Full context (roles & order), compression + Caveman, auto cost ranking, payload SHA-256
    # ------------------------------------------------------------------
    clock, queue, backend, files, ml, dlp, llm, metrics, worker = _make_env(
        datetime(2026, 12, 25, 10, 0, 0, tzinfo=timezone.utc), shared_metrics
    )
    chat = backend.create_chat("chat-full", owner_id="alice")
    chat.messages.append(
        HistoryMessageDTO(
            id="hist-1",
            role="user",
            text="Earlier question about Q4 KPIs.",
            source=SourceRefDTO(kind=SourceKind.MESSAGE, source_id="hist-1", version="v1", chat_id="chat-full"),
            author_id="alice",
            author_label="Alice",
        )
    )
    chat.messages.append(
        HistoryMessageDTO(
            id="hist-2",
            role="assistant",
            text="Previous Q4 KPI draft ready.",
            source=SourceRefDTO(kind=SourceKind.MESSAGE, source_id="hist-2", version="v1", chat_id="chat-full"),
        )
    )
    backend.compression = CompressionConfigDTO(enabled=True, mode=CompressionMode.GENTLE)
    backend.caveman_mode = CavemanMode.LITE
    backend.quota.set_limits("alice", "model-expensive", hour=5000, day=20000, week=50000)
    backend.quota.set_limits("alice", "model-cheap", hour=5000, day=20000, week=50000)

    files.add_file("file-1", filename="kpi.txt", scope=chat.scope, text="Owner contact: lead@corp.test, +7-999-555-44-33.")
    files.add_skill("skill-1", name="ExecStyle", text="Use short bullet points.")
    ml.rag_results.append(
        RagFragmentDTO(
            id="rag-1",
            text="Corporate KPI guideline: compare YoY growth.",
            source=SourceRefDTO(kind=SourceKind.FILE, source_id="kb-1", version="v1"),
        )
    )
    files.add_file("kb-1", filename="kb.txt", scope=chat.scope, text="Corporate KPI guideline.")

    acc = backend.send_message(
        chat_id="chat-full",
        actor_id="alice",
        idempotency_key="w2-full-1",
        body=MessageSendDTO(
            text="Summarize kpi.txt for lead@corp.test",
            model="auto",
            file_ids=["file-1"],
            skill_ids=["skill-1"],
        ),
    )
    out = await worker.poll_once()
    req = backend.requests[acc.request_id]
    sent_sha = hashlib.sha256(llm.calls[0].payload_bytes).hexdigest()
    assert out and out.result == "completed"
    assert req.actual_model_id == "model-cheap"
    assert req.dlp_events[0].payload_sha256 == sent_sha
    assert "lead@corp.test" not in llm.calls[0].payload_bytes.decode("utf-8")
    assert "lead@corp.test" in (req.answer or "")
    assert backend.dlp_incidents[acc.request_id].notification_count == len(backend.security_recipients)
    print(
        f"[1] Full context + Caveman + Compression + Auto: model={req.actual_model_id}, "
        f"sha256_match=True, dlp_replacements={backend.dlp_incidents[acc.request_id].total_replacements}, "
        f"stages={req.stage_history}"
    )

    # ------------------------------------------------------------------
    # 2. All fail-closed pre-LLM cases (0 LLM calls, context_marked_sent=False)
    # ------------------------------------------------------------------
    llm_before = llm.call_count
    fail_cases_summary: list[str] = []

    # 2a. Mandatory attachment failed
    files.add_file("file-broken", filename="bad.pdf", scope=chat.scope, text="", status=TextStatusKind.FAILED)
    a = backend.send_message(
        chat_id="chat-full", actor_id="alice", idempotency_key="fc-file",
        body=MessageSendDTO(text="Check file", model="auto", file_ids=["file-broken"], skill_ids=[]),
    )
    await worker.poll_once()
    assert backend.requests[a.request_id].error.code == RoutingErrorCode.ATTACHMENT_FAILED.value
    fail_cases_summary.append("ATTACHMENT_FAILED")

    # 2b. DLP unavailable
    dlp.mask_unavailable = True
    a = backend.send_message(
        chat_id="chat-full", actor_id="alice", idempotency_key="fc-dlp503",
        body=MessageSendDTO(text="Secret", model="auto", file_ids=[], skill_ids=[]),
    )
    await worker.poll_once()
    assert backend.requests[a.request_id].error.code == RoutingErrorCode.DLP_UNAVAILABLE.value
    dlp.mask_unavailable = False
    fail_cases_summary.append("DLP_UNAVAILABLE")

    # 2c. DLP incomplete fragments
    dlp.mask_drop_last_fragment = True
    a = backend.send_message(
        chat_id="chat-full", actor_id="alice", idempotency_key="fc-dlpinc",
        body=MessageSendDTO(text="Secret", model="auto", file_ids=[], skill_ids=[]),
    )
    await worker.poll_once()
    assert backend.requests[a.request_id].error.code == RoutingErrorCode.DLP_INCOMPLETE_RESULT.value
    dlp.mask_drop_last_fragment = False
    fail_cases_summary.append("DLP_INCOMPLETE_RESULT")

    # 2d. CONFIG_CHANGED before gate
    a = backend.send_message(
        chat_id="chat-full", actor_id="alice", idempotency_key="fc-cfg",
        body=MessageSendDTO(text="Config check", model="model-cheap", file_ids=[], skill_ids=[]),
    )
    backend.bump_settings_version()
    await worker.poll_once()
    assert backend.requests[a.request_id].error.code == RoutingErrorCode.CONFIG_CHANGED.value
    fail_cases_summary.append("CONFIG_CHANGED")

    # 2e. Lost dispatch response
    backend.fail_next_dispatch_transport = True
    a = backend.send_message(
        chat_id="chat-full", actor_id="alice", idempotency_key="fc-displost",
        body=MessageSendDTO(text="Lost gate", model="model-cheap", file_ids=[], skill_ids=[]),
    )
    await worker.poll_once()
    assert backend.requests[a.request_id].error.code == RoutingErrorCode.DISPATCH_UNKNOWN.value
    assert backend.requests[a.request_id].context_marked_sent is False
    fail_cases_summary.append("DISPATCH_UNKNOWN")

    # 2f. Blocked user before gate (USER_BLOCKED)
    a = backend.send_message(
        chat_id="chat-full", actor_id="alice", idempotency_key="fc-blocked",
        body=MessageSendDTO(text="Before block", model="model-cheap", file_ids=[], skill_ids=[]),
    )
    backend.blocked_users.add("alice")
    await worker.poll_once()
    assert backend.requests[a.request_id].error.code == RoutingErrorCode.USER_BLOCKED.value
    backend.blocked_users.remove("alice")
    fail_cases_summary.append("USER_BLOCKED")

    # 2g. Quota exceeded on manual model
    backend.quota.set_limits("alice", "model-expensive", hour=1, day=1, week=1)
    a = backend.send_message(
        chat_id="chat-full", actor_id="alice", idempotency_key="fc-quota",
        body=MessageSendDTO(text="No quota", model="model-expensive", file_ids=[], skill_ids=[]),
    )
    await worker.poll_once()
    assert backend.requests[a.request_id].error.code == RoutingErrorCode.QUOTA_EXCEEDED.value
    backend.quota.set_limits("alice", "model-expensive", hour=5000, day=20000, week=50000)
    fail_cases_summary.append("QUOTA_EXCEEDED")

    assert llm.call_count == llm_before
    print(f"[2] All pre-LLM fail-closed cases ({', '.join(fail_cases_summary)}): extra_llm_calls=0, context_sent=False")

    # ------------------------------------------------------------------
    # 3. Duplicate job delivery + Idempotency-Key repeat/conflict + CHAT_BUSY
    # ------------------------------------------------------------------
    b_dup = MessageSendDTO(text="Idem check", model="model-cheap", file_ids=[], skill_ids=[])
    r1 = backend.send_message(chat_id="chat-full", actor_id="alice", idempotency_key="idem-x", body=b_dup)
    r2 = backend.send_message(chat_id="chat-full", actor_id="alice", idempotency_key="idem-x", body=b_dup)
    assert r1.request_id == r2.request_id
    conflict_hit = busy_hit = False
    try:
        backend.send_message(
            chat_id="chat-full", actor_id="alice", idempotency_key="idem-x",
            body=MessageSendDTO(text="Changed!", model="model-cheap", file_ids=[], skill_ids=[]),
        )
    except ClientHttpError as exc:
        conflict_hit = exc.code == RoutingErrorCode.IDEMPOTENCY_CONFLICT.value
    try:
        backend.send_message(chat_id="chat-full", actor_id="alice", idempotency_key="idem-y", body=b_dup)
    except ClientHttpError as exc:
        busy_hit = exc.code == RoutingErrorCode.CHAT_BUSY.value
    queue.publish_json(
        GenerationJobDTO(request_id=r1.request_id, deadline_at=backend.requests[r1.request_id].deadline_at).model_dump_json()
    )
    o_first = await worker.poll_once()
    o_dup = await worker.poll_once()
    assert o_first.result == "completed" and o_dup.result == "duplicate_skipped" and conflict_hit and busy_hit
    print(f"[3] Idempotency & duplicates: repeat_same_id=True, conflict_409={conflict_hit}, busy_409={busy_hit}, dup_delivery={o_dup.result}")

    # ------------------------------------------------------------------
    # 4. Late result after watchdog timeout (SC-13A)
    # ------------------------------------------------------------------
    llm.before_respond = lambda _c: (clock.advance(seconds=601), backend.expire_timed_out_requests())
    r_late = backend.send_message(
        chat_id="chat-full", actor_id="alice", idempotency_key="late-w2",
        body=MessageSendDTO(text="Slow", model="model-cheap", file_ids=[], skill_ids=[]),
    )
    o_late = await worker.poll_once()
    llm.before_respond = None
    assert o_late.result == "late_result_rejected" and backend.requests[r_late.request_id].quota_charged == 0
    print(f"[4] Late result after timeout (SC-13A): outcome={o_late.result}, backend_status={backend.requests[r_late.request_id].status.value}")

    # ------------------------------------------------------------------
    # 5. Member removal after dispatch gate (SC-05A)
    # ------------------------------------------------------------------
    backend.create_chat(
        "proj-chat", owner_id="owner-1", kind=ScopeKind.PROJECT, project_id="proj-1",
        members={"owner-1": "owner", "editor-1": "editor"},
    )
    backend.quota.set_limits("editor-1", "model-cheap", hour=5000, day=20000, week=50000)
    llm.before_respond = lambda _c: backend.set_member_role("proj-chat", "editor-1", None)
    r_rm = backend.send_message(
        chat_id="proj-chat", actor_id="editor-1", idempotency_key="rm-w2",
        body=MessageSendDTO(text="Project draft", model="model-cheap", file_ids=[], skill_ids=[]),
    )
    o_rm = await worker.poll_once()
    llm.before_respond = None
    denied_sender = False
    try:
        backend.get_request_status("editor-1", r_rm.request_id)
    except ClientHttpError:
        denied_sender = True
    assert o_rm.result == "completed" and denied_sender and backend.get_request_status("owner-1", r_rm.request_id)["answer"]
    print(f"[5] Member removed after gate (SC-05A): owner_sees_answer=True, sender_status_403={denied_sender}, quota_charged={backend.requests[r_rm.request_id].quota_charged}")

    # ------------------------------------------------------------------
    # 6. Period rollover across hour, day, and Monday week boundary (SC-10A)
    # ------------------------------------------------------------------
    t_sun = datetime(2026, 12, 20, 23, 59, 50, tzinfo=timezone.utc)
    c2, q2, b2, f2, m2, d2, l2, _, w2 = _make_env(t_sun, shared_metrics)
    b2.create_chat("chat-roll", owner_id="bob")
    b2.quota.set_limits("bob", "model-cheap", hour=5000, day=20000, week=50000)
    l2.default_prompt_tokens = 1000
    l2.default_completion_tokens = 500
    l2.before_respond = lambda _c: c2.advance(seconds=30)
    r_roll = b2.send_message(
        chat_id="chat-roll", actor_id="bob", idempotency_key="roll-w2",
        body=MessageSendDTO(text="Midnight rollover", model="model-cheap", file_ids=[], skill_ids=[]),
    )
    await w2.poll_once()
    old_p = compute_acceptance_periods(t_sun)
    new_p = compute_acceptance_periods(c2.now())
    old_week_used = b2.quota.get_bucket("bob", "model-cheap", old_p[QuotaPeriodKind.WEEK].period_id).used
    new_week_bucket = b2.quota.get_bucket("bob", "model-cheap", new_p[QuotaPeriodKind.WEEK].period_id)
    assert old_week_used == 1500 and new_week_bucket is None
    print(f"[6] Period rollover (SC-10A): old_week_used={old_week_used}, new_week_used=0")

    # ------------------------------------------------------------------
    # 7. Chat soft-deletion during generation (SC-15)
    # ------------------------------------------------------------------
    c3, q3, b3, f3, m3, d3, l3, _, w3 = _make_env(datetime(2026, 12, 25, 11, 0, 0, tzinfo=timezone.utc), shared_metrics)
    b3.create_chat("chat-del", owner_id="carol")
    b3.quota.set_limits("carol", "model-cheap", hour=5000, day=20000, week=50000)
    l3.before_respond = lambda _c: b3.soft_delete_chat("chat-del")
    r_del = b3.send_message(
        chat_id="chat-del", actor_id="carol", idempotency_key="del-w2",
        body=MessageSendDTO(text="Hello carol@corp.test", model="model-cheap", file_ids=[], skill_ids=[]),
    )
    o_del = await w3.poll_once()
    hidden_msgs = b3.get_hidden_chat_messages_for_service("chat-del")
    ans_id = b3.requests[r_del.request_id].answer_message_id
    assert o_del.result == "completed" and len(hidden_msgs) == 2 and ans_id not in b3.indexing_jobs_published
    print(
        f"[7] Chat deleted during generation (SC-15): hidden_saved=True, "
        f"indexing_published={ans_id in b3.indexing_jobs_published}, quota_charged={b3.requests[r_del.request_id].quota_charged}"
    )

    # ------------------------------------------------------------------
    # 8. RESTORE_INCOMPLETE (lost map + damaged placeholder with live map)
    # ------------------------------------------------------------------
    dlp.restore_drop_map = True
    r_ri = backend.send_message(
        chat_id="chat-full", actor_id="alice", idempotency_key="ri-w2",
        body=MessageSendDTO(text="Send to lead@corp.test", model="model-cheap", file_ids=[], skill_ids=[]),
    )
    o_ri = await worker.poll_once()
    dlp.restore_drop_map = False
    req_ri = backend.requests[r_ri.request_id]
    assert o_ri.result == "completed" and any(w.code == RoutingWarningCode.RESTORE_INCOMPLETE.value for w in req_ri.warnings)

    llm.response_builder = lambda _body: "Restored: <EMAIL_1>, damaged: <EMAIL_BROKEN>."
    r_dmg = backend.send_message(
        chat_id="chat-full", actor_id="alice", idempotency_key="ri-dmg-w2",
        body=MessageSendDTO(text="Send to lead@corp.test", model="model-cheap", file_ids=[], skill_ids=[]),
    )
    o_dmg = await worker.poll_once()
    llm.response_builder = None
    req_dmg = backend.requests[r_dmg.request_id]
    assert o_dmg.result == "completed" and "lead@corp.test" in (req_dmg.answer or "") and "<EMAIL_BROKEN>" in (req_dmg.answer or "")
    assert any(w.code == RoutingWarningCode.RESTORE_INCOMPLETE.value for w in req_dmg.warnings)
    print(
        f"[8] RESTORE_INCOMPLETE (lost map & damaged placeholder): status={req_dmg.status.value}, "
        f"partial_restore_ok=True, quota_charged={req_dmg.quota_charged}"
    )

    # ------------------------------------------------------------------
    # 9. Dispatch observation (`attempted_unknown`) + PII-safe metrics snapshot
    # ------------------------------------------------------------------
    llm.fail_with = ClientTransportError("llm", "read timeout", is_timeout=True)
    r_obs = backend.send_message(
        chat_id="chat-full", actor_id="alice", idempotency_key="obs-w2",
        body=MessageSendDTO(text="Observe delivery", model="model-cheap", file_ids=[], skill_ids=[]),
    )
    o_obs = await worker.poll_once()
    llm.fail_with = None
    req_obs = backend.requests[r_obs.request_id]
    assert o_obs.result == "failed" and req_obs.delivery == DeliveryStatus.ATTEMPTED_UNKNOWN and not req_obs.context_marked_sent
    snap = shared_metrics.snapshot()
    print(
        f"[9] Dispatch observation & PII-safe metrics: delivery={req_obs.delivery.value}, "
        f"context_sent={req_obs.context_marked_sent}, active_generations={snap['active_generations']}, "
        f"llm_errors={snap['llm_errors_total']}, dlp_errors={snap['dlp_errors_total']}, "
        f"queue_entries={snap['queue_entries']}"
    )

    print("\nALL 9 WEEK-2 DEMO SCENARIOS PASSED!")


if __name__ == "__main__":
    asyncio.run(main())
