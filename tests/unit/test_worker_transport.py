"""Unit tests for Redis Q1 payload validation, ACK+XDEL policy, and worker slot bounding."""

from __future__ import annotations

import asyncio
import json

import pytest

from routing.config.settings import RoutingSettings
from routing.contracts.dto import GenerationJobDTO
from routing.observability.metrics import MetricsRegistry
from routing.worker import (
    GenerationWorker,
    InMemoryQueueTransport,
    JobOutcome,
    PayloadValidationError,
    parse_generation_job_fields,
)


def test_payload_validation_strict_rules() -> None:
    valid_json = '{"request_id":"req-001","deadline_at":"2026-12-18T12:10:00Z"}'
    job = parse_generation_job_fields({"payload": valid_json})
    assert job.request_id == "req-001"

    # Extra field in stream entry
    with pytest.raises(PayloadValidationError, match="INVALID_FIELD_COUNT"):
        parse_generation_job_fields({"payload": valid_json, "extra": "x"})

    # Wrong field name
    with pytest.raises(PayloadValidationError, match="INVALID_FIELD_NAME"):
        parse_generation_job_fields({"data": valid_json})

    # Oversize > 4096 bytes
    oversize = json.dumps({"request_id": "x" * 4100, "deadline_at": "2026-12-18T12:10:00Z"})
    with pytest.raises(PayloadValidationError, match="PAYLOAD_SIZE_INVALID"):
        parse_generation_job_fields({"payload": oversize})

    # Duplicate JSON keys
    dup_json = '{"request_id":"req-1","request_id":"req-2","deadline_at":"2026-12-18T12:10:00Z"}'
    with pytest.raises(PayloadValidationError, match="DUPLICATE_JSON_KEY"):
        parse_generation_job_fields({"payload": dup_json})

    # Extra JSON field
    extra_json = '{"request_id":"req-1","deadline_at":"2026-12-18T12:10:00Z","actor_id":"alice"}'
    with pytest.raises(PayloadValidationError, match="SCHEMA_VALIDATION_FAILED"):
        parse_generation_job_fields({"payload": extra_json})

    # Invalid UTF-8 bytes
    with pytest.raises(PayloadValidationError, match="INVALID_UTF8"):
        parse_generation_job_fields({b"payload": b"\xff\xfe"})

    # Naive datetime without timezone
    naive_json = '{"request_id":"req-1","deadline_at":"2026-12-18T12:10:00"}'
    with pytest.raises(PayloadValidationError, match="SCHEMA_VALIDATION_FAILED"):
        parse_generation_job_fields({"payload": naive_json})


async def test_worker_acks_only_when_terminal_or_invalid_never_on_unknown() -> None:
    transport = InMemoryQueueTransport()
    metrics = MetricsRegistry()
    settings = RoutingSettings(generation_workers=2, redis_read_block_ms=20)

    outcomes_by_req = {
        "req-terminal": JobOutcome(request_id="req-terminal", result="completed", can_ack_and_delete=True),
        "req-unknown": JobOutcome(request_id="req-unknown", result="claim_error", can_ack_and_delete=False),
    }

    class _FakeExecutor:
        def __init__(self) -> None:
            self.seen: list[str] = []

        async def execute_job(self, job: GenerationJobDTO, *, trace_id: str) -> JobOutcome:
            self.seen.append(job.request_id)
            return outcomes_by_req[job.request_id]

    executor = _FakeExecutor()
    worker = GenerationWorker(transport, executor, settings, metrics=metrics)

    # 1. Invalid transport payload -> discarded & ack_deleted, executor NOT called
    bad_id = transport.publish_json('{"bad":true}')
    await worker.poll_once()
    assert bad_id in transport.acked_deleted_ids
    assert executor.seen == []
    assert metrics.snapshot()["invalid_payload_total"]["generation"] == 1

    # 2. Confirmed terminal -> ack_deleted, stream empty
    ok_id = transport.publish_json('{"request_id":"req-terminal","deadline_at":"2026-12-18T12:10:00Z"}')
    await worker.poll_once()
    assert ok_id in transport.acked_deleted_ids
    assert ok_id not in transport.pending_ids

    # 3. Unknown outcome (e.g. lost claim/finalize) -> left pending in PEL, NOT ack_deleted, NOT replayed!
    unk_id = transport.publish_json('{"request_id":"req-unknown","deadline_at":"2026-12-18T12:10:00Z"}')
    await worker.poll_once()
    assert unk_id not in transport.acked_deleted_ids
    assert unk_id in transport.pending_ids

    # Polling again reads only `>` (new entries), so pending entry is NEVER replayed!
    again = await worker.poll_once()
    assert again is None
    assert executor.seen == ["req-terminal", "req-unknown"]


async def test_worker_respects_max_concurrency_slots() -> None:
    transport = InMemoryQueueTransport()
    settings = RoutingSettings(generation_workers=2, redis_read_block_ms=20)

    active = 0
    max_active = 0
    release_event = asyncio.Event()
    started_count = 0
    two_started = asyncio.Event()

    class _SlowExecutor:
        async def execute_job(self, job: GenerationJobDTO, *, trace_id: str) -> JobOutcome:
            nonlocal active, max_active, started_count
            active += 1
            max_active = max(max_active, active)
            started_count += 1
            if started_count == 2:
                two_started.set()
            await release_event.wait()
            active -= 1
            return JobOutcome(request_id=job.request_id, result="completed", can_ack_and_delete=True)

    for i in range(3):
        transport.publish_json(f'{{"request_id":"req-{i}","deadline_at":"2026-12-18T12:10:00Z"}}')

    worker = GenerationWorker(transport, _SlowExecutor(), settings)
    loop_task = asyncio.create_task(worker.start())
    await asyncio.wait_for(two_started.wait(), timeout=2.0)
    await asyncio.sleep(0.05)
    assert max_active == 2
    assert active == 2

    release_event.set()
    await asyncio.sleep(0.1)
    await worker.stop()
    await loop_task
    assert max_active == 2
    assert transport.stream_length == 0
