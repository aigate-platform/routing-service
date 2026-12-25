"""Generation Worker: consumes Q1 Redis entries and hands off to Orchestrator via a single entry point."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Protocol

from routing.config.settings import RoutingSettings
from routing.contracts.dto import GenerationJobDTO
from routing.observability.logging import log_event
from routing.observability.metrics import MetricsRegistry
from routing.worker.payload import PayloadValidationError, parse_generation_job_fields
from routing.worker.redis_transport import QueueEntry, QueueTransportProtocol


@dataclass(frozen=True, slots=True)
class JobOutcome:
    """Result returned by the orchestrator to inform worker ACK+XDEL policy."""

    request_id: str
    result: str  # completed | failed | duplicate_skipped | expired_before_claim | late_result_rejected | claim_error
    can_ack_and_delete: bool
    error_code: str | None = None
    execution_id: str | None = None
    dispatch_id: str | None = None
    model_id: str | None = None


class JobExecutorProtocol(Protocol):
    """Single entry point from Routing Worker into Generation Orchestrator."""

    async def execute_job(self, job: GenerationJobDTO, *, trace_id: str) -> JobOutcome: ...


class GenerationWorker:
    """Bounded-concurrency worker consuming `jobs:generation` (`routing-workers`).

    Invariants:
    - Redis is strictly delivery transport, never a status source.
    - Reads only new (`>`) entries when a worker slot is free (`generation_workers`).
    - Never replays pending entries on startup, never retries failed jobs.
    - Runs `ack_delete.lua` ONLY when terminal state or invalid transport payload is confirmed.
    """

    def __init__(
        self,
        transport: QueueTransportProtocol,
        executor: JobExecutorProtocol,
        settings: RoutingSettings,
        *,
        metrics: MetricsRegistry | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._transport = transport
        self._executor = executor
        self._settings = settings
        self._metrics = metrics or MetricsRegistry()
        self._logger = logger or logging.getLogger("routing.worker")
        self._semaphore = asyncio.Semaphore(settings.generation_workers)
        self._stop_event = asyncio.Event()
        self._in_flight: set[asyncio.Task[None]] = set()
        self._consumer = settings.consumer_name(0)

    async def check_readiness(self) -> tuple[bool, str]:
        return await self._transport.check_readiness()

    async def _refresh_queue_depth_metric(self) -> None:
        try:
            entries, pending = await self._transport.get_queue_depth()
            self._metrics.set_queue_depth(entries, pending, queue="generation")
        except Exception:
            pass

    async def process_single_entry(self, entry: QueueEntry, *, trace_id: str | None = None) -> JobOutcome | None:
        """Process one delivered queue entry through validation -> orchestrator -> conditional ACK+XDEL."""
        started = time.monotonic()
        self._metrics.inc_worker_active()
        await self._refresh_queue_depth_metric()
        try:
            try:
                job = parse_generation_job_fields(
                    entry.fields,
                    max_payload_bytes=self._settings.redis_max_payload_bytes,
                )
            except PayloadValidationError as exc:
                # Never log raw payload; emit safe metric and delete invalid transport entry.
                self._metrics.inc_invalid_payload("generation")
                self._metrics.observe_job_result("invalid_payload", time.monotonic() - started)
                acked, deleted = await self._transport.ack_and_delete(entry.entry_id)
                log_event(
                    self._logger,
                    logging.WARNING,
                    "queue_invalid_payload_discarded",
                    stream=entry.stream,
                    entry_id=entry.entry_id,
                    reason_code=exc.reason_code,
                    acked=acked,
                    deleted=deleted,
                )
                return None

            effective_trace = trace_id or f"trace-{entry.entry_id}"
            log_event(
                self._logger,
                logging.INFO,
                "job_received",
                trace_id=effective_trace,
                request_id=job.request_id,
                stream=entry.stream,
                entry_id=entry.entry_id,
                consumer=self._consumer,
            )

            outcome = await self._executor.execute_job(job, trace_id=effective_trace)
            duration = time.monotonic() - started
            self._metrics.observe_job_result(outcome.result, duration)

            if outcome.can_ack_and_delete:
                try:
                    acked, deleted = await self._transport.ack_and_delete(entry.entry_id)
                    log_event(
                        self._logger,
                        logging.INFO,
                        "job_ack_deleted",
                        trace_id=effective_trace,
                        request_id=job.request_id,
                        entry_id=entry.entry_id,
                        status=outcome.result,
                        acked=acked,
                        deleted=deleted,
                        duration_ms=int(duration * 1000),
                    )
                except Exception:
                    # Do NOT repeat job work on ACK/DEL error; Backend cleanup handles terminal leftovers.
                    log_event(
                        self._logger,
                        logging.ERROR,
                        "job_ack_delete_failed",
                        trace_id=effective_trace,
                        request_id=job.request_id,
                        entry_id=entry.entry_id,
                        status=outcome.result,
                    )
            else:
                log_event(
                    self._logger,
                    logging.INFO,
                    "job_left_pending_no_terminal_confirmation",
                    trace_id=effective_trace,
                    request_id=job.request_id,
                    entry_id=entry.entry_id,
                    status=outcome.result,
                    error_code=outcome.error_code,
                    duration_ms=int(duration * 1000),
                )
            return outcome
        finally:
            await self._refresh_queue_depth_metric()
            self._metrics.dec_worker_active()

    async def poll_once(self) -> JobOutcome | None:
        """Read at most one new entry (if a slot is free) and process it synchronously (handy for tests/demo)."""
        async with self._semaphore:
            entry = await self._transport.read_new_entry(
                self._consumer,
                block_ms=self._settings.redis_read_block_ms,
            )
            if entry is None:
                return None
            return await self.process_single_entry(entry)

    async def start(self) -> None:
        """Continuous read loop respecting bounded worker slots."""
        self._stop_event.clear()
        log_event(self._logger, logging.INFO, "worker_started", consumer=self._consumer)
        while not self._stop_event.is_set():
            await self._semaphore.acquire()
            if self._stop_event.is_set():
                self._semaphore.release()
                break
            try:
                entry = await self._transport.read_new_entry(
                    self._consumer,
                    block_ms=self._settings.redis_read_block_ms,
                )
            except Exception:
                self._semaphore.release()
                self._metrics.set_redis_up(False)
                log_event(self._logger, logging.ERROR, "redis_read_error", consumer=self._consumer)
                await asyncio.sleep(0.5)
                continue

            if entry is None:
                self._semaphore.release()
                continue

            task = asyncio.create_task(self._run_entry_and_release(entry))
            self._in_flight.add(task)
            task.add_done_callback(self._in_flight.discard)

    async def _run_entry_and_release(self, entry: QueueEntry) -> None:
        try:
            await self.process_single_entry(entry)
        finally:
            self._semaphore.release()

    async def stop(self) -> None:
        """Signal loop shutdown and wait for in-flight tasks without replaying pending entries."""
        self._stop_event.set()
        if self._in_flight:
            await asyncio.gather(*list(self._in_flight), return_exceptions=True)
        await self._transport.close()
        log_event(self._logger, logging.INFO, "worker_stopped", consumer=self._consumer)
