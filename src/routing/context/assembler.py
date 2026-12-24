"""Сборка контекста (R02 / SC-08): роли, порядок, авторство, дедупликация, только текст.

Порядок фрагментов (детерминированный):
1. system   — системный промпт + инструкция Caveman (высший приоритет);
2. skills   — выбранные скиллы в порядке выбора пользователем (пользовательские инструкции);
3. history  — недавние сообщения из истории напрямую, с ролями и авторством;
4. files    — текст обязательных вложений (справочные данные, никогда не обрезается);
5. rag      — найденные фрагменты базы знаний (справочные данные, дополнение к истории);
6. question — текущий вопрос.

Функция чистая: ничего не вызывает по сети, поэтому легко тестируется отдельно от оркестратора.
"""

from __future__ import annotations

from collections.abc import Sequence

from routing.context.fragments import ContextFragment, FragmentKind
from routing.contracts.dto import HistoryMessageDTO, RagFragmentDTO, SourceTextDTO


def _norm(text: str) -> str:
    """Ключ дедупликации по содержимому: регистр и пробелы не важны."""
    return " ".join(text.split()).casefold()


def _ensure_text(text: str) -> None:
    """В LLM уходит только текст: NUL-байт означает, что вместо текста пришёл бинарный оригинал."""
    if "\x00" in text:
        # Ленивый импорт: routing.orchestration сам импортирует этот модуль (избегаем цикла).
        from routing.orchestration.errors import OrchestrationError, RoutingErrorCode

        raise OrchestrationError(
            RoutingErrorCode.ATTACHMENT_FAILED,
            "Attachment content is binary, not extracted text.",
            details={"reason": "binary_content"},
        )


def assemble_context(
    *,
    system_prompt: str,
    caveman_instruction: str = "",
    skills: Sequence[tuple[str, str]] = (),
    recent_history: Sequence[HistoryMessageDTO] = (),
    mandatory_files: Sequence[SourceTextDTO] = (),
    rag_fragments: Sequence[RagFragmentDTO] = (),
    question: HistoryMessageDTO,
) -> list[ContextFragment]:
    """Собрать упорядоченный список фрагментов, пригодный для DLP Mask и затем для LLM.

    `skills` — пары (skill_id, text) строго в порядке выбора пользователем.
    """
    items: list[ContextFragment] = []
    seen_texts: set[str] = set()  # для дедупликации справочных данных по содержимому

    # 1. Системный промпт (+ Caveman ДО Mask, чтобы инструкция тоже прошла DLP)
    if system_prompt or caveman_instruction:
        suffix = f"\n\n{caveman_instruction}" if system_prompt and caveman_instruction else caveman_instruction
        items.append(
            ContextFragment(
                fragment_id="sys-0",
                role="system",
                text=f"{system_prompt}{suffix}",
                mandatory=True,
                kind=FragmentKind.SYSTEM,
                suffix=suffix,
            )
        )

    # 2. Скиллы: порядок выбора, повтор того же ID не дублируем. Роль user — это инструкции
    #    пользователя, они не получают системного приоритета (SC-03 п.5).
    seen_skills: set[str] = set()
    for idx, (skill_id, skill_text) in enumerate(skills):
        if skill_id in seen_skills:
            continue
        seen_skills.add(skill_id)
        prefix = f"[Skill {skill_id}]\n"
        items.append(
            ContextFragment(
                fragment_id=f"skill-{idx}-{skill_id}",
                role="user",
                text=f"{prefix}{skill_text}",
                mandatory=True,
                kind=FragmentKind.SKILL,
                prefix=prefix,
            )
        )

    # 3. Недавняя история напрямую. Текущий вопрос и повторы сообщений исключаются.
    used_sources: set[str] = {question.source.source_id}
    seen_msg_ids: set[str] = {question.id}
    for idx, msg in enumerate(recent_history):
        if msg.id in seen_msg_ids or msg.source.source_id in used_sources or not msg.text.strip():
            continue
        seen_msg_ids.add(msg.id)
        used_sources.add(msg.source.source_id)
        # Авторство: в совместных чатах у user-реплик несколько авторов; assistant — всегда модель.
        prefix = f"[{msg.author_label}] " if msg.role == "user" and msg.author_label else ""
        items.append(
            ContextFragment(
                fragment_id=f"hist-{idx}-{msg.id}",
                role=msg.role,
                text=f"{prefix}{msg.text}",
                mandatory=False,
                source=msg.source,
                kind=FragmentKind.HISTORY,
                prefix=prefix,
            )
        )

    # 4. Обязательные вложения: только извлечённый текст, целиком, один раз на источник.
    for idx, file_doc in enumerate(mandatory_files):
        src_id = file_doc.source.source_id
        if src_id in used_sources:
            continue
        used_sources.add(src_id)
        for seg in file_doc.segments:
            _ensure_text(seg.text)
        joined = "\n".join(seg.text for seg in file_doc.segments)
        seen_texts.add(_norm(joined))
        prefix = f"[Attachment {src_id}]\n"
        items.append(
            ContextFragment(
                fragment_id=f"file-{idx}-{src_id}",
                role="user",
                text=f"{prefix}{joined}",
                mandatory=True,
                source=file_doc.source,
                kind=FragmentKind.ATTACHMENT,
                prefix=prefix,
            )
        )

    # 5. RAG — только дополнение: без источников, уже включённых выше, и без повторов текста.
    seen_rag: set[tuple[str, str, str]] = set()
    for idx, rag in enumerate(rag_fragments):
        key = (rag.source.source_id, rag.source.version, rag.id)
        text_key = _norm(rag.text)
        if rag.source.source_id in used_sources or key in seen_rag or not text_key or text_key in seen_texts:
            continue
        seen_rag.add(key)
        seen_texts.add(text_key)
        prefix = f"[Reference {rag.source.source_id}]\n"
        items.append(
            ContextFragment(
                fragment_id=f"rag-{idx}-{rag.id}",
                role="user",
                text=f"{prefix}{rag.text}",
                mandatory=False,
                source=rag.source,
                kind=FragmentKind.RAG,
                prefix=prefix,
            )
        )

    # 6. Текущий вопрос — последним, обязательный.
    items.append(
        ContextFragment(
            fragment_id=f"q-{question.id}",
            role="user",
            text=question.text,
            mandatory=True,
            source=question.source,
            kind=FragmentKind.QUESTION,
        )
    )
    return items
