"""Проверка выдачи RAG (M01) на стороне Routing: область доступа, дубликаты, верхнее количество.

Основную фильтрацию прав делает ML до поиска, а окончательную — F07/B05 перед dispatch.
Здесь — защита от явно чужих источников, чтобы они не попали даже в DLP.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence

from routing.contracts.dto import RagFragmentDTO, ScopeDTO, ScopeKind, SourceRefDTO


def source_in_scope(source: SourceRefDTO, scope: ScopeDTO, chat_id: str) -> bool:
    """False, если источник явно относится к другому личному чату или другому проекту.

    Источник без chat_id/project_id — корпоративный материал, он доступен из любого чата.
    """
    if scope.kind == ScopeKind.PROJECT:
        if source.project_id is not None:
            return source.project_id == scope.project_id
        return source.chat_id is None or source.chat_id == chat_id
    return source.project_id is None and (source.chat_id is None or source.chat_id == chat_id)


def filter_rag_fragments(
    fragments: Sequence[RagFragmentDTO],
    *,
    scope: ScopeDTO,
    chat_id: str,
    exclude_source_ids: Collection[str],
    max_fragments: int,
) -> list[RagFragmentDTO]:
    """Оставить доступные уникальные фрагменты в порядке релевантности, не больше max_fragments."""
    result: list[RagFragmentDTO] = []
    seen: set[tuple[str, str, str, str]] = set()
    for frag in fragments:
        src = frag.source
        key = (src.kind.value, src.source_id, src.version, frag.id)
        if src.source_id in exclude_source_ids or key in seen or not source_in_scope(src, scope, chat_id):
            continue
        seen.add(key)
        result.append(frag)
    return result[: max(0, max_fragments)]
