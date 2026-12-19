"""Request state machine enforcing SC-13 transitions, terminal immutability, and deadlines.

Lifecycle:
  queued -> preparing (extracting, retrieving, compressing, masking, checking_quota)
         -> generating -> restoring -> completed | failed

Rules:
- Terminal states (`completed`, `failed`) are strictly absorbing; retry requires a new request.
- Optional preparation sub-stages may be skipped.
- Returning to `masking` / `checking_quota` is allowed ONLY BEFORE `generating` (e.g., auto
  switching candidate model before dispatch).
- Once in `generating`, no backward transitions, no model switching, and no retries are allowed.
- Absolute deadline (`deadline_at`) is checked deterministically; never extended.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from routing.contracts.dto import RequestStage, RequestStatus

TERMINAL_STATUSES: frozenset[RequestStatus] = frozenset(
    {RequestStatus.COMPLETED, RequestStatus.FAILED}
)

PREPARATION_STATUSES: frozenset[RequestStatus] = frozenset(
    {
        RequestStatus.PREPARING,
        RequestStatus.EXTRACTING,
        RequestStatus.RETRIEVING,
        RequestStatus.COMPRESSING,
        RequestStatus.MASKING,
        RequestStatus.CHECKING_QUOTA,
    }
)

# Allowed transitions from each non-terminal status.
ALLOWED_TRANSITIONS: dict[RequestStatus, frozenset[RequestStatus]] = {
    RequestStatus.QUEUED: frozenset(
        {
            RequestStatus.PREPARING,
            RequestStatus.FAILED,
        }
    ),
    RequestStatus.PREPARING: frozenset(
        {
            RequestStatus.EXTRACTING,
            RequestStatus.RETRIEVING,
            RequestStatus.COMPRESSING,
            RequestStatus.MASKING,
            RequestStatus.CHECKING_QUOTA,
            RequestStatus.FAILED,
        }
    ),
    RequestStatus.EXTRACTING: frozenset(
        {
            RequestStatus.RETRIEVING,
            RequestStatus.COMPRESSING,
            RequestStatus.MASKING,
            RequestStatus.CHECKING_QUOTA,
            RequestStatus.FAILED,
        }
    ),
    RequestStatus.RETRIEVING: frozenset(
        {
            RequestStatus.COMPRESSING,
            RequestStatus.MASKING,
            RequestStatus.CHECKING_QUOTA,
            RequestStatus.FAILED,
        }
    ),
    RequestStatus.COMPRESSING: frozenset(
        {
            RequestStatus.MASKING,
            RequestStatus.CHECKING_QUOTA,
            RequestStatus.FAILED,
        }
    ),
    RequestStatus.MASKING: frozenset(
        {
            RequestStatus.MASKING,  # re-masking with new check_id before dispatch
            RequestStatus.CHECKING_QUOTA,
            RequestStatus.FAILED,
        }
    ),
    RequestStatus.CHECKING_QUOTA: frozenset(
        {
            RequestStatus.MASKING,  # auto candidate change requiring new DLP check before dispatch
            RequestStatus.CHECKING_QUOTA,  # trying next eligible auto candidate before dispatch
            RequestStatus.GENERATING,
            RequestStatus.FAILED,
        }
    ),
    RequestStatus.GENERATING: frozenset(
        {
            RequestStatus.RESTORING,
            RequestStatus.FAILED,
        }
    ),
    RequestStatus.RESTORING: frozenset(
        {
            RequestStatus.COMPLETED,
            RequestStatus.FAILED,
        }
    ),
    RequestStatus.COMPLETED: frozenset(),
    RequestStatus.FAILED: frozenset(),
}


class InvalidStateTransitionError(RuntimeError):
    """Raised when attempting an illegal state transition (e.g., leaving a terminal state)."""

    def __init__(self, current: RequestStatus, target: RequestStatus) -> None:
        super().__init__(f"Illegal transition: {current.value} -> {target.value}")
        self.current = current
        self.target = target


@dataclass(frozen=True, slots=True)
class StateTransitionRecord:
    from_status: RequestStatus
    to_status: RequestStatus
    at: datetime


class RequestStateMachine:
    """Observable, terminal-safe state machine for a single generation request execution."""

    def __init__(
        self,
        request_id: str,
        deadline_at: datetime,
        *,
        initial_status: RequestStatus = RequestStatus.QUEUED,
        finalization_reserve_seconds: float = 15.0,
    ) -> None:
        if deadline_at.tzinfo is None:
            raise ValueError("deadline_at must be timezone-aware UTC")
        self.request_id = request_id
        self.deadline_at = deadline_at.astimezone(timezone.utc)
        self.finalization_reserve_seconds = finalization_reserve_seconds
        self._status = initial_status
        self._history: list[StateTransitionRecord] = []

    @property
    def status(self) -> RequestStatus:
        return self._status

    @property
    def is_terminal(self) -> bool:
        return self._status in TERMINAL_STATUSES

    @property
    def has_started_generation(self) -> bool:
        return self._status in (RequestStatus.GENERATING, RequestStatus.RESTORING, RequestStatus.COMPLETED)

    @property
    def history(self) -> tuple[StateTransitionRecord, ...]:
        return tuple(self._history)

    def remaining_seconds(self, now: datetime) -> float:
        return (self.deadline_at - now.astimezone(timezone.utc)).total_seconds()

    def is_expired(self, now: datetime) -> bool:
        return self.remaining_seconds(now) <= 0.0

    def remaining_for_llm_seconds(self, now: datetime) -> float:
        """Remaining time available for LLM call after reserving finalization budget."""
        return self.remaining_seconds(now) - self.finalization_reserve_seconds

    def can_transition(self, target: RequestStatus) -> bool:
        return target in ALLOWED_TRANSITIONS[self._status]

    def transition(self, target: RequestStatus, *, at: datetime) -> StateTransitionRecord:
        if not self.can_transition(target):
            raise InvalidStateTransitionError(self._status, target)
        record = StateTransitionRecord(
            from_status=self._status,
            to_status=target,
            at=at.astimezone(timezone.utc),
        )
        self._status = target
        self._history.append(record)
        return record

    def transition_stage(self, stage: RequestStage, *, at: datetime) -> StateTransitionRecord:
        return self.transition(RequestStatus(stage.value), at=at)

    def complete(self, *, at: datetime) -> StateTransitionRecord:
        return self.transition(RequestStatus.COMPLETED, at=at)

    def fail(self, *, at: datetime) -> StateTransitionRecord:
        return self.transition(RequestStatus.FAILED, at=at)
