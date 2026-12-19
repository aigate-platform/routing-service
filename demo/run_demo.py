"""Executable end-to-end demo on deterministic mocks covering all Routing scenarios.

Run:
    .venv\\Scripts\\python.exe demo/run_demo.py
"""

from __future__ import annotations

import asyncio
import logging
import sys
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from routing.config.settings import RoutingSettings, TimeoutSettings
from routing.contracts.dto import (
    DeploymentType,
    GenerationJobDTO,
    GenerationParametersDTO,
    MessageSendDTO,
    ModelConnectionDTO,
    ModelDTO,
    OutputLimitField,
    QuotaPeriodKind,
    ScopeKind,
)
from routing.mocks import (
    MockBackendService,
    MockDLPService,
    MockFileService,
    MockLLMProvider,
    MockMLService,
)
from routing.observability.metrics import MetricsRegistry
from routing.orchestration import GenerationOrchestrator, ManualClock, compute_acceptance_periods
from routing.worker import GenerationWorker, InMemoryQueueTransport


def _build_models() -> list[tuple[ModelDTO, ModelConnectionDTO]]:
    expensive = (
        ModelDTO(
            model_id="model-expensive",
            provider="Example A",
            deployment_type=DeploymentType.EXTERNAL,
            provider_model_id="gpt-expensive",
            tokenizer_profile="test-tokenizer",
            enabled=True,
            available=True,
            context_window=8192,
            max_input_tokens=4096,
            max_output_tokens=512,
            generation_parameters=GenerationParametersDTO(output_limit_field=OutputLimitField.MAX_TOKENS),
            price_rub_per_token=Decimal("0.0020"),
            model_config_version=1,
        ),
        ModelConnectionDTO(
            model_id="model-expensive",
            provider="Example A",
            deployment_type=DeploymentType.EXTERNAL,
            base_url="https://api.example.test/v1",
            provider_model_id="gpt-expensive",
            api_key="synthetic-key-a",
            model_config_version=1,
        ),
    )
    cheap = (
        ModelDTO(
            model_id="model-cheap",
            provider="Example B",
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
            price_rub_per_token=Decimal("0.0005"),
            model_config_version=1,
        ),
        ModelConnectionDTO(
            model_id="model-cheap",
            provider="Example B",
            deployment_type=DeploymentType.EXTERNAL,
            base_url="https://second.example.test/api",
            provider_model_id="gpt-cheap",
            api_key="synthetic-key-b",
            model_config_version=1,
        ),
    )
    return [expensive, cheap]


def _make_env(initial_time: datetime):
    clock = ManualClock(initial_time)
    queue = InMemoryQueueTransport()
    backend = MockBackendService(clock=clock, queue=queue)
    files = MockFileService()
    ml = MockMLService()
    dlp = MockDLPService()
    llm = MockLLMProvider(default_prompt_tokens=150, default_completion_tokens=50)
    metrics = MetricsRegistry()
    settings = RoutingSettings(
        generation_workers=2,
        redis_read_block_ms=50,
        timeouts=TimeoutSettings(file_poll_interval=0.01),
    )

    for model, conn in _build_models():
        backend.register_model(model, conn)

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


async def main() -> None:
    logging.getLogger("routing").setLevel(logging.CRITICAL)
    print("=== C-03 Routing Service — Demo of All Acceptance Scenarios ===\n")

    # 1. Full cycle: 1 mandatory file + 1 skill + manual model
    clock, queue, backend, files, ml, dlp, llm, worker = _make_env(
        datetime(2026, 12, 18, 12, 0, 0, tzinfo=timezone.utc)
    )
    chat = backend.create_chat("chat-1", owner_id="alice")
    backend.quota.set_limits("alice", "model-expensive", hour=5000, day=20000, week=50000)
    backend.quota.set_limits("alice", "model-cheap", hour=5000, day=20000, week=50000)
    files.add_file("file-1", filename="brief.txt", scope=chat.scope, text="Contact ivan@example.com for Q4 report.")
    files.add_skill("skill-1", name="Executive Summary", text="Provide structured bullet points.")

    acc = backend.send_message(
        chat_id="chat-1",
        actor_id="alice",
        idempotency_key="idem-manual-1",
        body=MessageSendDTO(
            text="Summarize brief.txt for ivan@example.com",
            model="model-expensive",
            file_ids=["file-1"],
            skill_ids=["skill-1"],
        ),
    )
    out = await worker.poll_once()
    req = backend.requests[acc.request_id]
    assert out and out.result == "completed"
    assert "ivan@example.com" not in llm.calls[0].payload_bytes.decode("utf-8")
    assert "ivan@example.com" in (req.answer or "")
    print(
        f"[1] Full cycle (manual + 1 file + 1 skill): status={req.status.value}, "
        f"model={req.actual_model_id}, quota_charged={req.quota_charged}, "
        f"stages={req.stage_history}, queue_len={queue.stream_length}"
    )

    # 2. Full cycle: auto model selection (chooses cheapest eligible RUB model)
    acc_auto = backend.send_message(
        chat_id="chat-1",
        actor_id="alice",
        idempotency_key="idem-auto-1",
        body=MessageSendDTO(
            text="Summarize again using auto",
            model="auto",
            file_ids=["file-1"],
            skill_ids=["skill-1"],
        ),
    )
    out_auto = await worker.poll_once()
    req_auto = backend.requests[acc_auto.request_id]
    assert out_auto and out_auto.result == "completed" and req_auto.actual_model_id == "model-cheap"
    print(
        f"[2] Full cycle (auto + 1 file + 1 skill): status={req_auto.status.value}, "
        f"selected_model={req_auto.actual_model_id}, quota_charged={req_auto.quota_charged}"
    )

    # 3. Duplicate delivery in Redis (same request_id) -> 0 extra LLM calls
    prev_llm_calls = llm.call_count
    dup_job = GenerationJobDTO(request_id=acc_auto.request_id, deadline_at=req_auto.deadline_at)
    queue.publish_json(dup_job.model_dump_json())
    dup_out = await worker.poll_once()
    assert dup_out and dup_out.result == "duplicate_skipped" and llm.call_count == prev_llm_calls
    print(f"[3] Duplicate Redis delivery: result={dup_out.result}, extra_llm_calls={llm.call_count - prev_llm_calls}")

    # 4. Pre-LLM error (DLP unavailable) -> fail-closed, 0 LLM calls, context NOT marked sent
    dlp.mask_unavailable = True
    acc_dlp = backend.send_message(
        chat_id="chat-1",
        actor_id="alice",
        idempotency_key="idem-dlp-fail",
        body=MessageSendDTO(text="Secret data ivan@example.com", model="auto", file_ids=[], skill_ids=[]),
    )
    out_dlp = await worker.poll_once()
    req_dlp = backend.requests[acc_dlp.request_id]
    assert out_dlp and out_dlp.result == "failed" and not req_dlp.context_marked_sent
    assert llm.call_count == prev_llm_calls and req_dlp.quota_charged == 0
    print(
        f"[4] Pre-LLM DLP failure: status={req_dlp.status.value}, error={req_dlp.error.code}, "
        f"context_sent={req_dlp.context_marked_sent}, llm_calls_added=0, chat_unlocked={chat.active_request_id is None}"
    )

    # 5. Late result after watchdog terminal timeout (SC-13A)
    dlp.mask_unavailable = False

    def _timeout_during_llm(_call):
        clock.advance(seconds=601)
        backend.expire_timed_out_requests()

    llm.before_respond = _timeout_during_llm
    acc_late = backend.send_message(
        chat_id="chat-1",
        actor_id="alice",
        idempotency_key="idem-late-1",
        body=MessageSendDTO(text="Slow request", model="model-cheap", file_ids=[], skill_ids=[]),
    )
    out_late = await worker.poll_once()
    req_late = backend.requests[acc_late.request_id]
    assert out_late and out_late.result == "late_result_rejected"
    assert req_late.status.value == "failed" and req_late.answer is None and req_late.quota_charged == 0
    print(
        f"[5] Late result after timeout (SC-13A): worker_outcome={out_late.result}, "
        f"backend_status={req_late.status.value}, quota_charged={req_late.quota_charged}"
    )

    # 6. Member removal after dispatch (SC-05A)
    clock2, queue2, backend2, files2, ml2, dlp2, llm2, worker2 = _make_env(
        datetime(2026, 12, 18, 14, 0, 0, tzinfo=timezone.utc)
    )
    proj_chat = backend2.create_chat(
        "proj-chat-1",
        owner_id="owner-1",
        kind=ScopeKind.PROJECT,
        project_id="proj-1",
        members={"owner-1": "owner", "editor-1": "editor"},
    )
    backend2.quota.set_limits("editor-1", "model-cheap", hour=5000, day=20000, week=50000)

    def _revoke_after_dispatch(_call):
        backend2.set_member_role("proj-chat-1", "editor-1", None)

    llm2.before_respond = _revoke_after_dispatch
    acc_rm = backend2.send_message(
        chat_id="proj-chat-1",
        actor_id="editor-1",
        idempotency_key="idem-rm-1",
        body=MessageSendDTO(text="Draft project update", model="model-cheap", file_ids=[], skill_ids=[]),
    )
    out_rm = await worker2.poll_once()
    owner_view = backend2.get_request_status("owner-1", acc_rm.request_id)
    editor_denied = False
    try:
        backend2.get_request_status("editor-1", acc_rm.request_id)
    except Exception:
        editor_denied = True
    assert out_rm and out_rm.result == "completed" and owner_view["answer"] and editor_denied
    print(
        f"[6] Member removed after dispatch (SC-05A): status={owner_view['status']}, "
        f"owner_sees_answer=True, removed_sender_denied_status={editor_denied}, "
        f"sender_quota_charged={backend2.requests[acc_rm.request_id].quota_charged}"
    )

    # 7. Period boundary rollover (SC-10A): accepted Sunday 23:59:50Z, finished Monday 00:00:20Z
    rollover_start = datetime(2026, 12, 20, 23, 59, 50, tzinfo=timezone.utc)  # Sunday!
    clock3, queue3, backend3, files3, ml3, dlp3, llm3, worker3 = _make_env(rollover_start)
    backend3.create_chat("chat-rollover", owner_id="bob")
    backend3.quota.set_limits("bob", "model-cheap", hour=5000, day=20000, week=50000)
    llm3.default_prompt_tokens = 1000
    llm3.default_completion_tokens = 500
    llm3.before_respond = lambda _call: clock3.advance(seconds=30)  # crosses hour + day + week!

    acc_roll = backend3.send_message(
        chat_id="chat-rollover",
        actor_id="bob",
        idempotency_key="idem-rollover-1",
        body=MessageSendDTO(text="Cross midnight", model="model-cheap", file_ids=[], skill_ids=[]),
    )
    out_roll = await worker3.poll_once()
    old_periods = compute_acceptance_periods(rollover_start)
    new_periods = compute_acceptance_periods(clock3.now())
    old_day_used = backend3.quota.get_bucket("bob", "model-cheap", old_periods[QuotaPeriodKind.DAY].period_id).used
    new_day_bucket = backend3.quota.get_bucket("bob", "model-cheap", new_periods[QuotaPeriodKind.DAY].period_id)
    assert out_roll and out_roll.result == "completed" and old_day_used == 1500 and new_day_bucket is None
    print(
        f"[7] Period rollover (SC-10A): accepted={rollover_start.isoformat()}, finished={clock3.now().isoformat()}, "
        f"old_day_used={old_day_used}, new_day_used={0 if new_day_bucket is None else new_day_bucket.used}"
    )

    print("\nALL 7 DEMO SCENARIOS PASSED!")


if __name__ == "__main__":
    asyncio.run(main())
