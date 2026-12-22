"""Quota acceptance period helpers (UTC, Monday week start) and Auto model ranking.

Rules (SC-10, SC-10A, mvp-settings.json):
- Backend is the sole owner of personal quotas.
- All three quota periods (hour, day, week) are anchored strictly to `accepted_at` in UTC,
  with week starting on Monday 00:00:00Z.
- Auto model ranking:
    cost_rub = (estimated_input_tokens + max_output_tokens) * price_rub_per_token (Decimal)
    tie-breaker: model_id ascending
- Token estimation is local and deterministic; missing provider usage is estimated before Restore.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal

from routing.contracts.dto import ModelDTO, QuotaPeriodDTO, QuotaPeriodKind


@dataclass(frozen=True, slots=True)
class AcceptancePeriodWindow:
    period: QuotaPeriodKind
    period_id: str
    starts_at: datetime
    ends_at: datetime


def compute_acceptance_periods(accepted_at: datetime) -> dict[QuotaPeriodKind, AcceptancePeriodWindow]:
    """Compute canonical UTC hour, day, and week (Monday-start) periods for `accepted_at`."""
    if accepted_at.tzinfo is None:
        raise ValueError("accepted_at must be timezone-aware UTC")
    ts = accepted_at.astimezone(timezone.utc)

    hour_start = ts.replace(minute=0, second=0, microsecond=0)
    hour_end = hour_start + timedelta(hours=1)
    hour_id = hour_start.strftime("hour:%Y-%m-%dT%HZ")

    day_start = ts.replace(hour=0, minute=0, second=0, microsecond=0)
    day_end = day_start + timedelta(days=1)
    day_id = day_start.strftime("day:%Y-%m-%d")

    # Monday = 0 .. Sunday = 6
    week_start = day_start - timedelta(days=day_start.weekday())
    week_end = week_start + timedelta(days=7)
    iso_year, iso_week, _ = week_start.isocalendar()
    week_id = f"week:{iso_year}-W{iso_week:02d}"

    return {
        QuotaPeriodKind.HOUR: AcceptancePeriodWindow(
            period=QuotaPeriodKind.HOUR,
            period_id=hour_id,
            starts_at=hour_start,
            ends_at=hour_end,
        ),
        QuotaPeriodKind.DAY: AcceptancePeriodWindow(
            period=QuotaPeriodKind.DAY,
            period_id=day_id,
            starts_at=day_start,
            ends_at=day_end,
        ),
        QuotaPeriodKind.WEEK: AcceptancePeriodWindow(
            period=QuotaPeriodKind.WEEK,
            period_id=week_id,
            starts_at=week_start,
            ends_at=week_end,
        ),
    }


def validate_returned_periods_match_accepted_at(
    accepted_at: datetime,
    returned_periods: list[QuotaPeriodDTO],
) -> bool:
    """Verify every QuotaPeriodDTO returned by Backend covers `accepted_at` (not current clock)."""
    ts = accepted_at.astimezone(timezone.utc)
    expected = compute_acceptance_periods(ts)
    for qp in returned_periods:
        exp = expected.get(qp.period)
        if exp is None:
            return False
        start = qp.starts_at.astimezone(timezone.utc)
        end = qp.ends_at.astimezone(timezone.utc)
        if not (start <= ts < end):
            return False
        if start != exp.starts_at or end != exp.ends_at:
            return False
    return True


def estimate_text_tokens(text: str, *, tokenizer_profile: str = "default") -> int:
    """Deterministic conservative local token estimator (no external network calls).

    Approximates token counts per tokenizer profile while guaranteeing >= 1 for non-empty text.
    """
    if not text:
        return 0
    # Slightly conservative factor (~3.5 chars/token for multilingual RU/EN)
    chars_per_token = 3.2 if "qwen" in tokenizer_profile.lower() else 3.5
    return max(1, math.ceil(len(text) / chars_per_token))


def estimate_messages_tokens(
    messages: list[dict[str, str]],
    *,
    tokenizer_profile: str = "default",
) -> int:
    """Estimate full provider chat payload input tokens including message/role template overhead."""
    total = 3  # assistant reply priming
    for msg in messages:
        total += 4  # per-message role/framing overhead
        total += estimate_text_tokens(msg.get("role", ""), tokenizer_profile=tokenizer_profile)
        total += estimate_text_tokens(msg.get("content", ""), tokenizer_profile=tokenizer_profile)
    return total


def calculate_estimated_cost_rub(
    model: ModelDTO,
    estimated_input_tokens: int,
) -> Decimal:
    """Compute `(estimated_input_tokens + max_output_tokens) * price_rub_per_token` using Decimal."""
    total_tokens = Decimal(estimated_input_tokens + model.max_output_tokens)
    return total_tokens * model.price_rub_per_token


def model_fits_window(model: ModelDTO, estimated_input_tokens: int) -> bool:
    """Check both max_input_tokens and context_window >= input + max_output."""
    if estimated_input_tokens > model.max_input_tokens:
        return False
    if estimated_input_tokens + model.max_output_tokens > model.context_window:
        return False
    return True


def rank_auto_candidates(
    models: list[ModelDTO],
    input_tokens_by_model: dict[str, int],
) -> list[ModelDTO]:
    """Filter enabled/available/fitting models and sort by (estimated_rub_cost, model_id)."""
    eligible: list[tuple[Decimal, str, ModelDTO]] = []
    for model in models:
        if not (model.enabled and model.available):
            continue
        est_input = input_tokens_by_model.get(model.model_id)
        if est_input is None:
            continue
        if not model_fits_window(model, est_input):
            continue
        cost = calculate_estimated_cost_rub(model, est_input)
        eligible.append((cost, model.model_id, model))
    eligible.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in eligible]
