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
    rag_token_budget,
)
from routing.context.compression import apply_compression, build_compression_input
from routing.context.fragments import TRIM_ORDER, ContextFragment, ContextRole, FragmentKind
from routing.context.rag import filter_rag_fragments, source_in_scope

__all__ = [
    "TRIM_ORDER",
    "BudgetResult",
    "ContextFragment",
    "ContextRole",
    "FragmentKind",
    "LocalTokenEstimator",
    "TokenEstimatorProtocol",
    "apply_compression",
    "assemble_context",
    "budget_model",
    "build_compression_input",
    "filter_rag_fragments",
    "fit_to_budget",
    "input_limit",
    "rag_token_budget",
    "source_in_scope",
]
