"""Low-cardinality Prometheus-compatible metrics registry (no user_id/request_id labels)."""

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


class MetricsRegistry:
    """Thread-safe low-cardinality metrics collector rendering Prometheus text exposition format."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._worker_active: int = 0
        self._redis_up: int = 0
        self._jobs_total: dict[tuple[str, str], int] = defaultdict(int)
        self._job_timeouts_total: dict[str, int] = defaultdict(int)
        self._invalid_payload_total: dict[str, int] = defaultdict(int)
        self._errors_total: dict[str, int] = defaultdict(int)
        self._stage_transitions_total: dict[str, int] = defaultdict(int)
        self._duration_sum_seconds: dict[str, float] = defaultdict(float)
        self._duration_count: dict[str, int] = defaultdict(int)

    def set_redis_up(self, up: bool) -> None:
        with self._lock:
            self._redis_up = 1 if up else 0

    def inc_worker_active(self) -> None:
        with self._lock:
            self._worker_active += 1

    def dec_worker_active(self) -> None:
        with self._lock:
            self._worker_active = max(0, self._worker_active - 1)

    def observe_job_result(self, result: str, duration_seconds: float, queue: str = "generation") -> None:
        safe_queue = queue if queue in ALLOWED_QUEUES else "generation"
        safe_result = result if result in ALLOWED_RESULTS else "failed"
        with self._lock:
            self._jobs_total[(safe_queue, safe_result)] += 1
            self._duration_sum_seconds[safe_queue] += max(0.0, duration_seconds)
            self._duration_count[safe_queue] += 1

    def inc_timeout(self, queue: str = "generation") -> None:
        safe_queue = queue if queue in ALLOWED_QUEUES else "generation"
        with self._lock:
            self._job_timeouts_total[safe_queue] += 1

    def inc_invalid_payload(self, queue: str = "generation") -> None:
        safe_queue = queue if queue in ALLOWED_QUEUES else "generation"
        with self._lock:
            self._invalid_payload_total[safe_queue] += 1

    def inc_error(self, error_code: str) -> None:
        # Strictly bound error_code characters to enum-like uppercase identifier
        safe_code = error_code if error_code.replace("_", "").isalnum() and len(error_code) <= 48 else "UNKNOWN_ERROR"
        with self._lock:
            self._errors_total[safe_code] += 1

    def inc_stage(self, stage: str) -> None:
        with self._lock:
            self._stage_transitions_total[stage] += 1

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            return {
                "worker_active": self._worker_active,
                "redis_up": self._redis_up,
                "jobs_total": dict(self._jobs_total),
                "job_timeouts_total": dict(self._job_timeouts_total),
                "invalid_payload_total": dict(self._invalid_payload_total),
                "errors_total": dict(self._errors_total),
                "stage_transitions_total": dict(self._stage_transitions_total),
            }

    def render_prometheus(self) -> str:
        """Render Prometheus exposition format 0.0.4 with strictly low-cardinality labels."""
        lines: list[str] = []
        with self._lock:
            lines.append("# HELP gateway_worker_active Active generation worker slots in use.")
            lines.append("# TYPE gateway_worker_active gauge")
            lines.append(f'gateway_worker_active{{service="routing",queue="generation"}} {self._worker_active}')

            lines.append("# HELP gateway_redis_up Redis transport readiness (1=up, 0=down).")
            lines.append("# TYPE gateway_redis_up gauge")
            lines.append(f'gateway_redis_up{{service="routing"}} {self._redis_up}')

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

            lines.append("# HELP gateway_routing_stage_transitions_total Stage transitions emitted by orchestrator.")
            lines.append("# TYPE gateway_routing_stage_transitions_total counter")
            for stage, count in sorted(self._stage_transitions_total.items()):
                lines.append(f'gateway_routing_stage_transitions_total{{service="routing",stage="{stage}"}} {count}')

            lines.append("# HELP gateway_job_duration_seconds Total generation job duration sum and count.")
            lines.append("# TYPE gateway_job_duration_seconds summary")
            for queue, total_sec in sorted(self._duration_sum_seconds.items()):
                cnt = self._duration_count[queue]
                lines.append(f'gateway_job_duration_seconds_sum{{service="routing",queue="{queue}"}} {total_sec:.6f}')
                lines.append(f'gateway_job_duration_seconds_count{{service="routing",queue="{queue}"}} {cnt}')

        return "\n".join(lines) + "\n"
