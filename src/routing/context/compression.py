"""Сжатие M02 (LLMLingua-2) и инструкция Caveman — правила на стороне Routing.

По контракту M02 сжимать можно текст всех ролей, включая системный промпт и текущий вопрос.
В ML уходит только само содержимое (`ContextFragment.body`). Служебные метки (`[Skill …]`,
`[Attachment …]`, автор реплики), инструкция Caveman и `source`/`locator` не сжимаются.
Исходные фрагменты не изменяются: результат — новые объекты.
"""

from __future__ import annotations

from collections.abc import Sequence

from routing.context.fragments import ContextFragment
from routing.contracts.dto import FragmentDTO


def build_compression_input(fragments: Sequence[ContextFragment]) -> list[FragmentDTO]:
    """Содержимое, которое отправляется в M02 (пустые фрагменты пропускаются)."""
    return [FragmentDTO(id=f.fragment_id, text=f.body) for f in fragments if f.body.strip()]


def apply_compression(
    fragments: Sequence[ContextFragment],
    sent: Sequence[FragmentDTO],
    received: Sequence[FragmentDTO],
) -> list[ContextFragment] | None:
    """Подставить сжатые тексты. None — ответ M02 нарушает контракт, нужен исходный контекст.

    Нарушение: другое число, порядок или ID фрагментов либо непустой текст, ставший пустым.
    """
    if [f.id for f in received] != [f.id for f in sent] or any(not f.text.strip() for f in received):
        return None
    by_id = {f.id: f.text for f in received}
    return [f.with_body(by_id[f.fragment_id]) if f.fragment_id in by_id else f for f in fragments]
