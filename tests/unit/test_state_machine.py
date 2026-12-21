"""Unit tests for RequestStateMachine transitions, terminal immutability, and deadlines."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from routing.contracts.dto import RequestStage, RequestStatus
from routing.orchestration import InvalidStateTransitionError, RequestStateMachine


def test_full_happy_path_transitions() -> None:
    t0 = datetime(2026, 12, 18, 12, 0, 0, tzinfo=timezone.utc)
    sm = RequestStateMachine("req-1", deadline_at=t0 + timedelta(seconds=600))

    assert sm.status == RequestStatus.QUEUED
    assert not sm.is_terminal

    for stage in (
        RequestStage.PREPARING,
        RequestStage.EXTRACTING,
        RequestStage.RETRIEVING,
        RequestStage.COMPRESSING,
        RequestStage.MASKING,
        RequestStage.CHECKING_QUOTA,
        RequestStage.GENERATING,
        RequestStage.RESTORING,
    ):
        sm.transition_stage(stage, at=t0)
        assert sm.status.value == stage.value

    sm.complete(at=t0 + timedelta(seconds=10))
    assert sm.status == RequestStatus.COMPLETED
    assert sm.is_terminal
    assert len(sm.history) == 9


def test_optional_preparation_stages_can_be_skipped() -> None:
    t0 = datetime(2026, 12, 18, 12, 0, 0, tzinfo=timezone.utc)
    sm = RequestStateMachine("req-2", deadline_at=t0 + timedelta(seconds=600))

    sm.transition_stage(RequestStage.PREPARING, at=t0)
    # Skip extracting, retrieving, compressing -> directly to masking
    sm.transition_stage(RequestStage.MASKING, at=t0)
    sm.transition_stage(RequestStage.CHECKING_QUOTA, at=t0)
    # Re-masking before dispatch is allowed
    sm.transition_stage(RequestStage.MASKING, at=t0)
    sm.transition_stage(RequestStage.CHECKING_QUOTA, at=t0)
    sm.transition_stage(RequestStage.GENERATING, at=t0)
    sm.transition_stage(RequestStage.RESTORING, at=t0)
    sm.complete(at=t0)
    assert sm.status == RequestStatus.COMPLETED


def test_generating_cannot_return_to_preparation_or_retry() -> None:
    t0 = datetime(2026, 12, 18, 12, 0, 0, tzinfo=timezone.utc)
    sm = RequestStateMachine("req-3", deadline_at=t0 + timedelta(seconds=600))
    sm.transition_stage(RequestStage.PREPARING, at=t0)
    sm.transition_stage(RequestStage.CHECKING_QUOTA, at=t0)
    sm.transition_stage(RequestStage.GENERATING, at=t0)

    for forbidden in (
        RequestStatus.PREPARING,
        RequestStatus.MASKING,
        RequestStatus.CHECKING_QUOTA,
        RequestStatus.GENERATING,
        RequestStatus.COMPLETED,
    ):
        with pytest.raises(InvalidStateTransitionError):
            sm.transition(forbidden, at=t0)


def test_terminal_states_are_strictly_absorbing() -> None:
    t0 = datetime(2026, 12, 18, 12, 0, 0, tzinfo=timezone.utc)
    sm_fail = RequestStateMachine("req-4", deadline_at=t0 + timedelta(seconds=600))
    sm_fail.fail(at=t0)
    assert sm_fail.is_terminal

    for target in RequestStatus:
        with pytest.raises(InvalidStateTransitionError):
            sm_fail.transition(target, at=t0)

    sm_ok = RequestStateMachine("req-5", deadline_at=t0 + timedelta(seconds=600))
    sm_ok.transition_stage(RequestStage.PREPARING, at=t0)
    sm_ok.transition_stage(RequestStage.CHECKING_QUOTA, at=t0)
    sm_ok.transition_stage(RequestStage.GENERATING, at=t0)
    sm_ok.transition_stage(RequestStage.RESTORING, at=t0)
    sm_ok.complete(at=t0)

    for target in RequestStatus:
        with pytest.raises(InvalidStateTransitionError):
            sm_ok.transition(target, at=t0)


def test_deadline_and_finalization_reserve_calculations() -> None:
    t0 = datetime(2026, 12, 18, 12, 0, 0, tzinfo=timezone.utc)
    sm = RequestStateMachine("req-6", deadline_at=t0 + timedelta(seconds=600), finalization_reserve_seconds=15.0)

    assert not sm.is_expired(t0 + timedelta(seconds=599))
    assert sm.is_expired(t0 + timedelta(seconds=600))
    assert sm.remaining_for_llm_seconds(t0 + timedelta(seconds=585)) == 0.0
    assert sm.remaining_for_llm_seconds(t0 + timedelta(seconds=500)) == 85.0
