"""Бюджет контекста — стык с Ильёй (оценка токенов и окна модели).

Мария передаёт фрагменты с признаками mandatory / role / source / kind,
Илья подставляет точную оценку токенов через `TokenEstimatorProtocol`.
По умолчанию работает локальная консервативная оценка из `routing.orchestration.quota`.

Правила (SC-08, R03):
- обязательное (system, skills, вложения, вопрос) никогда не удаляется молча;
- при нехватке окна сначала убираются RAG-фрагменты (с конца — наименее релевантные),
  затем самые старые сообщения истории;
- если не помещается даже обязательное — ошибка CONTEXT_TOO_LARGE с причиной и цифрами;
- если состав изменился (`changed=True`), фактически отправляемый текст новый и должен
  заново пройти DLP Mask (новый check_id). Сокращение делается ДО Mask, поэтому Mask
  проверяет уже итоговый текст.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from routing.context.fragments import TRIM_ORDER, ContextFragment, FragmentKind
from routing.contracts.dto import ModelDTO


class TokenEstimatorProtocol(Protocol):
    """Интерфейс для Ильи: оценка входных токенов фрагментов в формате провайдера модели."""

    def estimate_input_tokens(self, fragments: Sequence[ContextFragment], model: ModelDTO) -> int: ...


class LocalTokenEstimator:
    """Оценка по умолчанию: та же формула, что у оркестратора для chat-сообщений."""

    def estimate_input_tokens(self, fragments: Sequence[ContextFragment], model: ModelDTO) -> int:
        from routing.orchestration.quota import estimate_messages_tokens  # ленивый импорт (цикл)

        messages = [{"role": f.role, "content": f.text} for f in fragments]
        return estimate_messages_tokens(messages, tokenizer_profile=model.tokenizer_profile)


def input_limit(model: ModelDTO) -> int:
    """Сколько входных токенов допускает модель с учётом резерва под ответ."""
    return max(0, min(model.max_input_tokens, model.context_window - model.max_output_tokens))


@dataclass(slots=True)
class BudgetResult:
    fragments: list[ContextFragment]
    estimated_input_tokens: int
    limit: int
    dropped_ids: list[str] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        """True — состав изменён, итоговый текст обязан пройти DLP заново."""
        return bool(self.dropped_ids)


def fit_to_budget(
    fragments: Sequence[ContextFragment],
    model: ModelDTO,
    *,
    estimator: TokenEstimatorProtocol | None = None,
) -> BudgetResult:
    """Сократить необязательное, чтобы контекст поместился в окно модели."""
    est = estimator or LocalTokenEstimator()
    limit = input_limit(model)
    current = list(fragments)
    dropped: list[str] = []

    tokens = est.estimate_input_tokens(current, model)
    if tokens <= limit:
        return BudgetResult(current, tokens, limit)

    # Кандидаты на удаление: RAG с конца, затем история от самой старой.
    victims: list[str] = []
    for kind in TRIM_ORDER:
        kind_items = [f for f in current if f.trimmable and f.kind == kind]
        if kind == FragmentKind.RAG:
            kind_items.reverse()  # RAG отсортирован по релевантности: убираем с конца
        victims.extend(f.fragment_id for f in kind_items)  # история: от самой старой

    for victim_id in victims:
        current = [f for f in current if f.fragment_id != victim_id]
        dropped.append(victim_id)
        tokens = est.estimate_input_tokens(current, model)
        if tokens <= limit:
            return BudgetResult(current, tokens, limit, dropped)

    from routing.orchestration.errors import OrchestrationError, RoutingErrorCode  # ленивый импорт

    raise OrchestrationError(
        RoutingErrorCode.CONTEXT_TOO_LARGE,
        "Mandatory context does not fit the model context window.",
        details={
            "reason": "mandatory_context_exceeds_window",
            "model_id": model.model_id,
            "mandatory_tokens": tokens,
            "limit": limit,
        },
    )


def budget_model(models: Sequence[ModelDTO], model_selection: str) -> ModelDTO | None:
    """Модель, по окну которой сокращаем до DLP.

    manual — выбранная модель; auto — самая вместительная из включённых и доступных
    (окончательный выбор дешёвой модели всё равно делается после Mask по факту).
    """
    if model_selection != "auto":
        return next((m for m in models if m.model_id == model_selection), None)
    usable = [m for m in models if m.enabled and m.available]
    return max(usable, key=lambda m: (input_limit(m), m.model_id), default=None)


def rag_token_budget(
    fragments: Sequence[ContextFragment],
    model: ModelDTO,
    *,
    cap: int,
    estimator: TokenEstimatorProtocol | None = None,
) -> int:
    """Сколько токенов осталось для RAG (`max_tokens` в M01) после обязательного и истории.

    0 — места нет, поиск можно не запускать. Оценка предварительная: окно проверяется после DLP.
    """
    used = (estimator or LocalTokenEstimator()).estimate_input_tokens(fragments, model)
    return max(0, min(cap, input_limit(model) - used))
