"""Сборка контекста, бюджет окна и точки расширения сжатия (зона Марии).

Используется оркестратором (`routing.orchestration.orchestrator`); интерфейс бюджета —
стык с оценкой токенов (зона Ильи).
"""

from routing.context.assembler import assemble_context
from routing.context.budget import (
    BudgetResult,
    LocalTokenEstimator,
    TokenEstimatorProtocol,
    budget_model,
    fit_to_budget,
    input_limit,
)
from routing.context.compression import merge_compressed, select_compressible
from routing.context.fragments import TRIM_ORDER, ContextFragment, ContextRole, FragmentKind

__all__ = [
    "TRIM_ORDER",
    "BudgetResult",
    "ContextFragment",
    "ContextRole",
    "FragmentKind",
    "LocalTokenEstimator",
    "TokenEstimatorProtocol",
    "assemble_context",
    "budget_model",
    "fit_to_budget",
    "input_limit",
    "merge_compressed",
    "select_compressible",
]
