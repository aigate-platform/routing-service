"""Controllable UTC clock for deterministic deadline and period-rollover testing."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Protocol


class ClockProtocol(Protocol):
    def now(self) -> datetime: ...


class SystemClock:
    def now(self) -> datetime:
        return datetime.now(timezone.utc)


class ManualClock:
    """Deterministic clock for tests and demos (SC-10A period rollover, SC-13A timeouts)."""

    def __init__(self, initial: datetime) -> None:
        if initial.tzinfo is None:
            raise ValueError("ManualClock requires timezone-aware UTC datetime")
        self._now = initial.astimezone(timezone.utc)

    def now(self) -> datetime:
        return self._now

    def set(self, value: datetime) -> None:
        if value.tzinfo is None:
            raise ValueError("ManualClock requires timezone-aware UTC datetime")
        self._now = value.astimezone(timezone.utc)

    def advance(self, *, seconds: float = 0, minutes: float = 0, hours: float = 0, days: float = 0) -> datetime:
        self._now = self._now + timedelta(seconds=seconds, minutes=minutes, hours=hours, days=days)
        return self._now
