"""Фрагмент контекста — единая структура между сборкой (Мария), бюджетом (Илья) и оркестратором (Александра)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Literal

from routing.contracts.dto import SourceRefDTO

ContextRole = Literal["system", "user", "assistant"]


class FragmentKind(StrEnum):
    """Источник фрагмента. Определяет приоритет и можно ли его сокращать."""

    SYSTEM = "system"  # системный промпт администратора (+ Caveman) — высший приоритет
    SKILL = "skill"  # выбранный скилл — пользовательская инструкция
    HISTORY = "history"  # недавние сообщения чата — необязательные, сокращаемые
    ATTACHMENT = "attachment"  # текст обязательного вложения — справочные данные, не обрезается
    RAG = "rag"  # найденные фрагменты базы знаний — необязательные, сокращаемые
    QUESTION = "question"  # текущий вопрос пользователя — обязательный


# Порядок сокращения при нехватке окна: сначала RAG, потом история. Остальное не сокращается.
TRIM_ORDER: tuple[FragmentKind, ...] = (FragmentKind.RAG, FragmentKind.HISTORY)


@dataclass(slots=True)
class ContextFragment:
    """Один упорядоченный фрагмент контекста до DLP.

    - `fragment_id` уникален в пределах запроса и совпадает с `Fragment.id` в DLP Mask.
    - `mandatory=True` — нельзя молча удалить или сжать; если не помещается — ошибка с причиной.
    - `source` — происхождение (для F07-перепроверки и ссылок в UI); у системных частей отсутствует.
    - `prefix` / `suffix` — служебная часть внутри `text` (метка, автор, инструкция Caveman).
      Она проходит DLP вместе с текстом, но не сжимается; сжимается только `body`.
    """

    fragment_id: str
    role: ContextRole
    text: str
    mandatory: bool
    source: SourceRefDTO | None = None
    kind: FragmentKind | None = None
    prefix: str = ""
    suffix: str = ""

    @property
    def body(self) -> str:
        return self.text[len(self.prefix) : len(self.text) - len(self.suffix)]

    def with_body(self, body: str) -> ContextFragment:
        """Новый фрагмент с другим содержимым; исходный не изменяется."""
        return replace(self, text=f"{self.prefix}{body}{self.suffix}")

    @property
    def trimmable(self) -> bool:
        return not self.mandatory and self.kind in TRIM_ORDER
