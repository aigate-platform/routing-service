"""Точки расширения сжатия (LLMLingua-2 через ML M02 и Caveman) — заглушки первой недели.

На первой неделе реального сжатия нет: ML-сервис может вернуть фрагменты как есть,
Caveman — только короткая инструкция в системном промпте (см. orchestrator.CAVEMAN_INSTRUCTIONS).
Здесь зафиксировано, ЧТО разрешено сжимать: только необязательные фрагменты (история, RAG).
Обязательные (system, skills, вложения, вопрос) в M02 не отправляются — их нельзя менять молча.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

from routing.context.fragments import ContextFragment


def select_compressible(fragments: Sequence[ContextFragment]) -> list[ContextFragment]:
    """Фрагменты, которые можно отдать в M02."""
    return [f for f in fragments if f.trimmable and f.text.strip()]


def merge_compressed(
    fragments: Sequence[ContextFragment],
    compressed_text_by_id: Mapping[str, str],
) -> list[ContextFragment]:
    """Подставить сжатые тексты по ID, сохранив порядок, роли и происхождение."""
    return [
        replace(f, text=compressed_text_by_id[f.fragment_id]) if f.fragment_id in compressed_text_by_id else f
        for f in fragments
    ]
