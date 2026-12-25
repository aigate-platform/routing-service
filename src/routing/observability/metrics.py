"""Low-cardinality PII-safe metrics registry (no user_id, request_id, or text labels).

Tracks:
- Stage states & stage durations (`gateway_routing_stage_transitions_total`,
  `gateway_routing_stage_duration_seconds_*`, `gateway_routing_stage_active`)
- Active generations (`gateway_worker_active`, `gateway_active_generations`)
- LLM errors (`gateway_llm_errors_total`)
- DLP errors (`gateway_dlp_errors_total`)
- Redis queue depth (`gateway_queue_entries`, `gateway_queue_pending`)
- Job outcomes & durations (`gateway_generation_jobs_total`, `gateway_job_duration_seconds_*`)
"""

from __future__ import annotations

import threading
from collections import defaultdict


ALLOWED_QUEUES = frozenset({"generation"})
ALLOWED_RESULTS = frozenset(
    {
        "completed",
        "failed",
        "duplicate_skipped",
        "expired_before_claim",
        "late_result_rejected",
        "invalid_payload",
        "claim_error",
    }
)
ALLOWED_STAGES = frozenset(
    {
        "queued",
        "preparing",
        "extracting",
        "retrieving",
        "compressing",
        "masking",
        "checking_quota",
        "generating",
        "restoring",
        "completed",
        "failed",
    }
)
ALLOWED_LLM_ERROR_REASONS = frozenset(
    {
        "LLM_PROVIDER_ERROR",
        "LLM_TIMEOUT",
        "LLM_INVALID_RESPONSE",
    }
)
ALLOWED_DLP_ERROR_REASONS = frozenset(
    {
        "DLP_UNAVAILABLE",
        "DLP_INCOMPLETE_RESULT",
        "DLP_TTL_INSUFFICIENT",
        "RESTORE_INCOMPLETE",
    }
)


def _sanitize_enum(value: str, allowed: frozenset[str], fallback: str) -> str:
    return value if value in allowed else fallback


class MetricsRegistry:
    """Thread-safe low-cardinality metrics collector (no Prometheus push/scrape integration required)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._worker_active: int = 0
        self._active_generations: int = 0
        self._redis_up: int = 0
        self._queue_entries: dict[str, int] = defaultdict(int)
        self._queue_pending: dict[str, int] = defaultdict(int)
        self._jobs_total: dict[tuple[str, str], int] = defaultdict(int)
        self._job_timeouts_total: dict[str, int] = defaultdict(int)
        self._invalid_payload_total: dict[str, int] = defaultdict(int)
        self._errors_total: dict[str, int] = defaultdict(int)
        self._llm_errors_total: dict[str, int] = defaultdict(int)
        self._dlp_errors_total: dict[str, int] = defaultdict(int)
        self._stage_transitions_total: dict[str, int] = defaultdict(int)
        self._stage_active: dict[str, int] = defaultdict(int)
        self._stage_duration_sum_seconds: dict[str, float] = defaultdict(float)
        self._stage_duration_count: dict[str, int] = defaultdict(int)
        self._duration_sum_seconds: dict[str, float] = defaultdict(float)
        self._duration_count: dict[str, int] = defaultdict(int)

    def set_redis_up(self, up: bool) -> None:
        with self._lock:
            self._redis_up = 1 if up else 0

    def set_queue_depth(self, entries: int, pending: int = 0, queue: str = "generation") -> None:
        safe_queue = _sanitize_enum(queue, ALLOWED_QUEUES, "generation")
        with self._lock:
            self._queue_entries[safe_queue] = max(0, int(entries))
            self._queue_pending[safe_queue] = max(0, int(pending))

    def inc_worker_active(self) -> None:
        with self._lock:
            self._worker_active += 1

    def dec_worker_active(self) -> None:
        with self._lock:
            self._worker_active = max(0, self._worker_active - 1)

    def inc_active_generations(self) -> None:
        with self._lock:
            self._active_generations += 1

    def dec_active_generations(self) -> None:
        with self._lock:
            self._active_generations = max(0, self._active_generations - 1)

    def observe_job_result(self, result: str, duration_seconds: float, queue: str = "generation") -> None:
        safe_queue = _sanitize_enum(queue, ALLOWED_QUEUES, "generation")
        safe_result = _sanitize_enum(result, ALLOWED_RESULTS, "failed")
        with self._lock:
            self._jobs_total[(safe_queue, safe_result)] += 1
            self._duration_sum_seconds[safe_queue] += max(0.0, duration_seconds)
            self._duration_count[safe_queue] += 1

    def inc_timeout(self, queue: str = "generation") -> None:
        safe_queue = _sanitize_enum(queue, ALLOWED_QUEUES, "generation")
        with self._lock:
            self._job_timeouts_total[safe_queue] += 1

    def inc_invalid_payload(self, queue: str = "generation") -> None:
        safe_queue = _sanitize_enum(queue, ALLOWED_QUEUES, "generation")
        with self._lock:
            self._invalid_payload_total[safe_queue] += 1

    def inc_error(self, error_code: str) -> None:
        safe_code = error_code if error_code.replace("_", "").isalnum() and len(error_code) <= 48 else "UNKNOWN_ERROR"
        with self._lock:
            self._errors_total[safe_code] += 1

    def inc_llm_error(self, reason: str) -> None:
        safe_reason = _sanitize_enum(reason, ALLOWED_LLM_ERROR_REASONS, "LLM_PROVIDER_ERROR")
        with self._lock:
            self._llm_errors_total[safe_reason] += 1

    def inc_dlp_error(self, reason: str) -> None:
        safe_reason = _sanitize_enum(reason, ALLOWED_DLP_ERROR_REASONS, "DLP_UNAVAILABLE")
        with self._lock:
            self._dlp_errors_total[safe_reason] += 1

    def inc_stage(self, stage: str) -> None:
        safe_stage = _sanitize_enum(stage, ALLOWED_STAGES, "preparing")
        with self._lock:
            self._stage_transitions_total[safe_stage] += 1

    def enter_stage(self, stage: str, previous_stage: str | None = None, previous_duration_seconds: float | None = None) -> None:
        safe_stage = _sanitize_enum(stage, ALLOWED_STAGES, "preparing")
        with self._lock:
            if previous_stage is not None:
                prev = _sanitize_enum(previous_stage, ALLOWED_STAGES, "preparing")
                self._stage_active[prev] = max(0, self._stage_active[prev] - 1)
                if previous_duration_seconds is not None:
                    self._stage_duration_sum_seconds[prev] += max(0.0, previous_duration_seconds)
                    self._stage_duration_count[prev] += 1
            self._stage_transitions_total[safe_stage] += 1
            if safe_stage not in ("completed", "failed"):
                self._stage_active[safe_stage] += 1

    def observe_stage_duration(self, stage: str, duration_seconds: float) -> None:
        safe_stage = _sanitize_enum(stage, ALLOWED_STAGES, "preparing")
        with self._lock:
            self._stage_duration_sum_seconds[safe_stage] += max(0.0, duration_seconds)
            self._stage_duration_count[safe_stage] += 1

    def leave_stage(self, stage: str, duration_seconds: float) -> None:
        safe_stage = _sanitize_enum(stage, ALLOWED_STAGES, "preparing")
        with self._lock:
            self._stage_active[safe_stage] = max(0, self._stage_active[safe_stage] - 1)
            self._stage_duration_sum_seconds[safe_stage] += max(0.0, duration_seconds)
            self._stage_duration_count[safe_stage] += 1

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            return {
                "worker_active": self._worker_active,
                "active_generations": self._active_generations,
                "redis_up": self._redis_up,
                "queue_entries": dict(self._queue_entries),
                "queue_pending": dict(self._queue_pending),
                "jobs_total": dict(self._jobs_total),
                "job_timeouts_total": dict(self._job_timeouts_total),
                "invalid_payload_total": dict(self._invalid_payload_total),
                "errors_total": dict(self._errors_total),
                "llm_errors_total": dict(self._llm_errors_total),
                "dlp_errors_total": dict(self._dlp_errors_total),
                "stage_transitions_total": dict(self._stage_transitions_total),
                "stage_active": dict(self._stage_active),
                "stage_duration_sum_seconds": dict(self._stage_duration_sum_seconds),
                "stage_duration_count": dict(self._stage_duration_count),
            }

    def render_prometheus(self) -> str:
        """Render exposition text with strictly low-cardinality enum labels (zero PII/IDs)."""
        lines: list[str] = []
        with self._lock:
            lines.append("# HELP gateway_worker_active Active generation worker slots in use.")
            lines.append("# TYPE gateway_worker_active gauge")
            lines.append(f'gateway_worker_active{{service="routing",queue="generation"}} {self._worker_active}')

            lines.append("# HELP gateway_active_generations Active claimed generations currently executing.")
            lines.append("# TYPE gateway_active_generations gauge")
            lines.append(f'gateway_active_generations{{service="routing"}} {self._active_generations}')

            lines.append("# HELP gateway_redis_up Redis transport readiness (1=up, 0=down).")
            lines.append("# TYPE gateway_redis_up gauge")
            lines.append(f'gateway_redis_up{{service="routing"}} {self._redis_up}')

            lines.append("# HELP gateway_queue_entries Total entries currently in Redis stream (XLEN).")
            lines.append("# TYPE gateway_queue_entries gauge")
            for queue in sorted(set(self._queue_entries.keys()) | {"generation"}):
                lines.append(
                    f'gateway_queue_entries{{service="routing",queue="{queue}"}} {self._queue_entries[queue]}'
                )

            lines.append("# HELP gateway_queue_pending Pending unacknowledged entries in consumer group PEL.")
            lines.append("# TYPE gateway_queue_pending gauge")
            for queue in sorted(set(self._queue_pending.keys()) | {"generation"}):
                lines.append(
                    f'gateway_queue_pending{{service="routing",queue="{queue}"}} {self._queue_pending[queue]}'
                )

            lines.append("# HELP gateway_generation_jobs_total Processed generation jobs by outcome.")
            lines.append("# TYPE gateway_generation_jobs_total counter")
            for (queue, result), count in sorted(self._jobs_total.items()):
                lines.append(
                    f'gateway_generation_jobs_total{{service="routing",queue="{queue}",result="{result}"}} {count}'
                )

            lines.append("# HELP gateway_job_timeout_total Jobs failed due to deadline expiration.")
            lines.append("# TYPE gateway_job_timeout_total counter")
            for queue, count in sorted(self._job_timeouts_total.items()):
                lines.append(f'gateway_job_timeout_total{{service="routing",queue="{queue}"}} {count}')

            lines.append("# HELP gateway_queue_invalid_payload_total Invalid Redis stream payloads discarded.")
            lines.append("# TYPE gateway_queue_invalid_payload_total counter")
            for queue, count in sorted(self._invalid_payload_total.items()):
                lines.append(f'gateway_queue_invalid_payload_total{{service="routing",queue="{queue}"}} {count}')

            lines.append("# HELP gateway_routing_errors_total Generation errors by canonical error code.")
            lines.append("# TYPE gateway_routing_errors_total counter")
            for code, count in sorted(self._errors_total.items()):
                lines.append(f'gateway_routing_errors_total{{service="routing",reason="{code}"}} {count}')

            lines.append("# HELP gateway_llm_errors_total LLM provider call errors by reason.")
            lines.append("# TYPE gateway_llm_errors_total counter")
            for reason, count in sorted(self._llm_errors_total.items()):
                lines.append(f'gateway_llm_errors_total{{service="routing",reason="{reason}"}} {count}')

            lines.append("# HELP gateway_dlp_errors_total DLP mask/restore errors by reason.")
            lines.append("# TYPE gateway_dlp_errors_total counter")
            for reason, count in sorted(self._dlp_errors_total.items()):
                lines.append(f'gateway_dlp_errors_total{{service="routing",reason="{reason}"}} {count}')

            lines.append("# HELP gateway_routing_stage_transitions_total Stage transitions emitted by orchestrator.")
            lines.append("# TYPE gateway_routing_stage_transitions_total counter")
            for stage, count in sorted(self._stage_transitions_total.items()):
                lines.append(f'gateway_routing_stage_transitions_total{{service="routing",stage="{stage}"}} {count}')

            lines.append("# HELP gateway_routing_stage_active Active requests currently in each stage.")
            lines.append("# TYPE gateway_routing_stage_active gauge")
            for stage, count in sorted(self._stage_active.items()):
                lines.append(f'gateway_routing_stage_active{{service="routing",stage="{stage}"}} {count}')

            lines.append("# HELP gateway_routing_stage_duration_seconds Duration spent per orchestration stage.")
            lines.append("# TYPE gateway_routing_stage_duration_seconds summary")
            for stage, total_sec in sorted(self._stage_duration_sum_seconds.items()):
                cnt = self._stage_duration_count[stage]
                lines.append(
                    f'gateway_routing_stage_duration_seconds_sum{{service="routing",stage="{stage}"}} {total_sec:.6f}'
                )
                lines.append(
                    f'gateway_routing_stage_duration_seconds_count{{service="routing",stage="{stage}"}} {cnt}'
                )

            lines.append("# HELP gateway_job_duration_seconds Total generation job duration sum and count.")
            lines.append("# TYPE gateway_job_duration_seconds summary")
            for queue, total_sec in sorted(self._duration_sum_seconds.items()):
                cnt = self._duration_count[queue]
                lines.append(f'gateway_job_duration_seconds_sum{{service="routing",queue="{queue}"}} {total_sec:.6f}')
                lines.append(f'gateway_job_duration_seconds_count{{service="routing",queue="{queue}"}} {cnt}')

        return "\n".join(lines) + "\n"
