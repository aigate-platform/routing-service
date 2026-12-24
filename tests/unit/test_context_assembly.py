"""Сборка контекста, бюджет окна и сжатие (зона Марии): порядок, роли, авторство, дедупликация."""

from __future__ import annotations

from decimal import Decimal

import pytest

from routing.context import (
    ContextFragment,
    FragmentKind,
    apply_compression,
    assemble_context,
    budget_model,
    build_compression_input,
    filter_rag_fragments,
    fit_to_budget,
    rag_token_budget,
)
from routing.contracts.dto import (
    DeploymentType,
    FragmentDTO,
    GenerationParametersDTO,
    HistoryMessageDTO,
    ModelDTO,
    OutputLimitField,
    RagFragmentDTO,
    ScopeDTO,
    ScopeKind,
    SourceKind,
    SourceRefDTO,
    SourceSegmentDTO,
    SourceTextDTO,
)
from routing.orchestration import OrchestrationError, RoutingErrorCode

SCOPE = ScopeDTO(kind=ScopeKind.PERSONAL, chat_id="chat-1")


def _src(kind: SourceKind, source_id: str, version: str = "v1") -> SourceRefDTO:
    return SourceRefDTO(kind=kind, source_id=source_id, version=version, chat_id="chat-1")


def _msg(msg_id: str, text: str, role: str = "user", author: str | None = None) -> HistoryMessageDTO:
    return HistoryMessageDTO(
        id=msg_id,
        role=role,
        text=text,
        source=_src(SourceKind.MESSAGE, msg_id),
        author_id=author,
        author_label=author,
    )


def _file(file_id: str, *segments: str) -> SourceTextDTO:
    return SourceTextDTO(
        source=_src(SourceKind.FILE, file_id),
        scope=SCOPE,
        segments=[SourceSegmentDTO(text=t) for t in segments],
    )


def _rag(frag_id: str, source_id: str, text: str) -> RagFragmentDTO:
    return RagFragmentDTO(id=frag_id, text=text, source=_src(SourceKind.FILE, source_id))


def _model(*, max_input: int, window: int = 100_000, max_output: int = 100, model_id: str = "m") -> ModelDTO:
    return ModelDTO(
        model_id=model_id,
        provider="p",
        deployment_type=DeploymentType.EXTERNAL,
        provider_model_id="pm",
        tokenizer_profile="default",
        enabled=True,
        available=True,
        context_window=window,
        max_input_tokens=max_input,
        max_output_tokens=max_output,
        generation_parameters=GenerationParametersDTO(output_limit_field=OutputLimitField.MAX_TOKENS),
        price_rub_per_token=Decimal("0.001"),
        model_config_version=1,
    )


QUESTION = _msg("q-1", "Что в договоре?")


# --- порядок, роли, приоритет -----------------------------------------------------------


def test_order_is_system_skills_history_files_rag_question() -> None:
    items = assemble_context(
        system_prompt="Ты корпоративный ассистент.",
        caveman_instruction="Отвечай кратко.",
        skills=[("s-1", "Юридический стиль.")],
        recent_history=[_msg("h-1", "Привет"), _msg("h-2", "Здравствуйте", role="assistant")],
        mandatory_files=[_file("f-1", "Текст договора")],
        rag_fragments=[_rag("r-1", "kb-1", "Справка из базы знаний")],
        question=QUESTION,
    )
    assert [i.kind for i in items] == [
        FragmentKind.SYSTEM,
        FragmentKind.SKILL,
        FragmentKind.HISTORY,
        FragmentKind.HISTORY,
        FragmentKind.ATTACHMENT,
        FragmentKind.RAG,
        FragmentKind.QUESTION,
    ]
    # Системный промпт и Caveman — одна системная часть (Caveman тоже пройдёт DLP).
    assert items[0].role == "system" and "Отвечай кратко." in items[0].text
    # Скилл — пользовательская инструкция, а не системная: системный промпт главнее.
    assert items[1].role == "user"
    # Только системный промпт имеет роль system.
    assert [i.role for i in items].count("system") == 1
    # Справочные данные и вопрос — user, вопрос последним.
    assert items[-1].text == "Что в договоре?"


def test_skills_keep_selection_order_and_skip_duplicate_ids() -> None:
    items = assemble_context(
        system_prompt="",
        skills=[("s-b", "B"), ("s-a", "A"), ("s-b", "B снова"), ("s-c", "C")],
        question=QUESTION,
    )
    skills = [i for i in items if i.kind == FragmentKind.SKILL]
    assert [s.text.splitlines()[0] for s in skills] == ["[Skill s-b]", "[Skill s-a]", "[Skill s-c]"]
    # Детерминированно: повторная сборка даёт тот же результат.
    again = assemble_context(system_prompt="", skills=[("s-b", "B"), ("s-a", "A"), ("s-b", "x"), ("s-c", "C")], question=QUESTION)
    assert [i.fragment_id for i in again] == [i.fragment_id for i in items]


def test_history_preserves_roles_and_authorship() -> None:
    items = assemble_context(
        system_prompt="",
        recent_history=[
            _msg("h-1", "Посмотри пункт 3", author="Анна"),
            _msg("h-2", "Пункт 3 про сроки", role="assistant", author="ignored"),
            _msg("h-3", "А пункт 4?", author="Борис"),
        ],
        question=QUESTION,
    )
    hist = [i for i in items if i.kind == FragmentKind.HISTORY]
    assert [(h.role, h.text) for h in hist] == [
        ("user", "[Анна] Посмотри пункт 3"),
        ("assistant", "Пункт 3 про сроки"),  # у ответа модели нет автора-человека
        ("user", "[Борис] А пункт 4?"),
    ]
    assert all(not h.mandatory for h in hist)


# --- дедупликация -----------------------------------------------------------------------


def test_dedup_question_and_repeated_history_messages() -> None:
    items = assemble_context(
        system_prompt="",
        recent_history=[_msg("h-1", "Раз"), _msg("h-1", "Раз"), QUESTION, _msg("h-2", "   ")],
        question=QUESTION,
    )
    assert [i.fragment_id for i in items] == ["hist-0-h-1", "q-q-1"]


def test_dedup_rag_against_files_history_and_itself() -> None:
    items = assemble_context(
        system_prompt="",
        recent_history=[_msg("h-1", "сообщение")],
        mandatory_files=[_file("f-1", "Текст договора"), _file("f-1", "Текст договора")],
        rag_fragments=[
            _rag("r-1", "f-1", "кусок того же файла"),  # источник уже включён целиком
            _rag("r-2", "h-1", "кусок того же сообщения"),  # источник уже в истории
            _rag("r-3", "kb-1", "Справка"),
            _rag("r-3", "kb-1", "Справка"),  # тот же фрагмент дважды
            _rag("r-4", "kb-2", "  справка "),  # тот же текст из другого источника
            _rag("r-5", "kb-3", "текст ДОГОВОРА"),  # совпадает с текстом вложения
            _rag("r-6", "kb-4", "Новая справка"),
        ],
        question=QUESTION,
    )
    assert [i.fragment_id for i in items if i.kind == FragmentKind.ATTACHMENT] == ["file-0-f-1"]
    assert [i.fragment_id for i in items if i.kind == FragmentKind.RAG] == ["rag-2-r-3", "rag-6-r-6"]


# --- только текст, обязательное целиком ----------------------------------------------------


def test_attachment_text_is_included_whole_and_mandatory() -> None:
    long_text = "Пункт договора. " * 2000
    items = assemble_context(system_prompt="", mandatory_files=[_file("f-1", long_text, "Приложение")], question=QUESTION)
    att = next(i for i in items if i.kind == FragmentKind.ATTACHMENT)
    assert att.mandatory and long_text in att.text and att.text.endswith("Приложение")
    assert att.source is not None and att.source.source_id == "f-1"


def test_binary_attachment_is_rejected() -> None:
    with pytest.raises(OrchestrationError) as err:
        assemble_context(system_prompt="", mandatory_files=[_file("f-1", "%PDF-1.7\x00\x01\x02")], question=QUESTION)
    assert err.value.code == RoutingErrorCode.ATTACHMENT_FAILED


# --- бюджет окна (стык с Ильёй) --------------------------------------------------------------


def _items_for_budget() -> list[ContextFragment]:
    return assemble_context(
        system_prompt="Системный промпт",
        recent_history=[_msg(f"h-{i}", f"старое сообщение {i} " * 30) for i in range(3)],
        mandatory_files=[_file("f-1", "Обязательный текст вложения " * 5)],
        rag_fragments=[_rag(f"r-{i}", f"kb-{i}", f"справка {i} " * 30) for i in range(3)],
        question=QUESTION,
    )


def test_budget_keeps_everything_when_it_fits() -> None:
    items = _items_for_budget()
    res = fit_to_budget(items, _model(max_input=100_000))
    assert res.fragments == items and not res.changed


def test_budget_drops_rag_from_the_end_then_oldest_history_never_mandatory() -> None:
    items = _items_for_budget()
    mandatory_ids = {i.fragment_id for i in items if i.mandatory}
    full = fit_to_budget(items, _model(max_input=100_000)).estimated_input_tokens
    res = fit_to_budget(items, _model(max_input=full - 100))
    assert res.changed  # итоговый текст изменился -> нужен новый DLP Mask
    assert res.dropped_ids[0] == "rag-2-r-2"  # наименее релевантный RAG первым
    assert mandatory_ids <= {i.fragment_id for i in res.fragments}
    assert res.estimated_input_tokens <= res.limit

    tight = fit_to_budget(items, _model(max_input=fit_to_budget([i for i in items if i.mandatory], _model(max_input=10**6)).estimated_input_tokens + 60))
    dropped = tight.dropped_ids
    rag_ids = [d for d in dropped if d.startswith("rag-")]
    hist_ids = [d for d in dropped if d.startswith("hist-")]
    assert rag_ids == ["rag-2-r-2", "rag-1-r-1", "rag-0-r-0"]
    assert hist_ids and hist_ids[0] == "hist-0-h-0"  # история — от самой старой
    assert dropped.index(hist_ids[0]) > dropped.index(rag_ids[-1])  # сначала весь RAG


def test_budget_error_with_reason_when_mandatory_does_not_fit() -> None:
    with pytest.raises(OrchestrationError) as err:
        fit_to_budget(_items_for_budget(), _model(max_input=10))
    assert err.value.code == RoutingErrorCode.CONTEXT_TOO_LARGE
    assert err.value.details and err.value.details["reason"] == "mandatory_context_exceeds_window"
    assert err.value.details["limit"] == 10


def test_budget_limit_reserves_room_for_answer_and_uses_custom_estimator() -> None:
    class CountFragments:
        def estimate_input_tokens(self, fragments, model):  # type: ignore[no-untyped-def]
            return len(fragments)

    items = _items_for_budget()  # 9 фрагментов, 4 обязательных
    res = fit_to_budget(items, _model(max_input=1000, window=106, max_output=100), estimator=CountFragments())
    assert res.limit == 6 and len(res.fragments) == 6


def test_budget_model_manual_and_auto() -> None:
    small, big = _model(max_input=100, model_id="small"), _model(max_input=900, model_id="big")
    off = _model(max_input=5000, model_id="off").model_copy(update={"available": False})
    assert budget_model([small, big, off], "small") is small
    assert budget_model([small, big, off], "auto") is big


# --- сжатие: все текстовые роли, без служебных меток ---------------------------------------------


def _items_for_compression() -> list[ContextFragment]:
    return assemble_context(
        system_prompt="Системный промпт",
        caveman_instruction="Отвечай кратко.",
        skills=[("s-1", "Текст скилла")],
        recent_history=[_msg("h-1", "Реплика", author="Анна")],
        mandatory_files=[_file("f-1", "Текст файла")],
        rag_fragments=[_rag("r-1", "kb-1", "Справка")],
        question=QUESTION,
    )


def test_compression_input_covers_all_roles_without_labels_and_caveman() -> None:
    items = _items_for_compression()
    sent = build_compression_input(items)
    assert [f.id for f in sent] == [i.fragment_id for i in items]
    assert [f.text for f in sent] == [
        "Системный промпт", "Текст скилла", "Реплика", "Текст файла", "Справка", "Что в договоре?",
    ]


def test_compression_keeps_labels_metadata_and_originals() -> None:
    items = _items_for_compression()
    before = [i.text for i in items]
    sent = build_compression_input(items)
    result = apply_compression(items, sent, [FragmentDTO(id=f.id, text="сжато") for f in sent])
    assert result is not None
    assert [i.text for i in items] == before  # оригиналы не изменены
    assert [r.text for r in result] == [
        "сжато\n\nОтвечай кратко.", "[Skill s-1]\nсжато", "[Анна] сжато",
        "[Attachment f-1]\nсжато", "[Reference kb-1]\nсжато", "сжато",
    ]
    assert [(r.fragment_id, r.role, r.source, r.mandatory) for r in result] == [
        (i.fragment_id, i.role, i.source, i.mandatory) for i in items
    ]


def test_invalid_compression_result_is_rejected() -> None:
    items = _items_for_compression()
    sent = build_compression_input(items)
    assert apply_compression(items, sent, sent[:-1]) is None
    assert apply_compression(items, sent, list(reversed(sent))) is None
    assert apply_compression(items, sent, [FragmentDTO(id=f.id, text=" ") for f in sent]) is None


def test_caveman_without_system_prompt() -> None:
    items = assemble_context(system_prompt="", caveman_instruction="Кратко.", question=QUESTION)
    assert (items[0].text, items[0].body) == ("Кратко.", "")


# --- RAG: бюджет, права, количество --------------------------------------------------------------


def test_rag_budget_is_remaining_window_limited_by_cap() -> None:
    items = _items_for_compression()
    assert rag_token_budget(items, _model(max_input=100_000), cap=2048) == 2048
    used = fit_to_budget(items, _model(max_input=100_000)).estimated_input_tokens
    assert rag_token_budget(items, _model(max_input=used + 50), cap=2048) == 50
    assert rag_token_budget(items, _model(max_input=10), cap=2048) == 0


def _rag_from(frag_id: str, kind: SourceKind = SourceKind.MESSAGE, **owner: str) -> RagFragmentDTO:
    return RagFragmentDTO(id=frag_id, text=frag_id, source=SourceRefDTO(kind=kind, source_id=frag_id, version="v1", **owner))


def test_rag_from_foreign_chats_and_projects_is_dropped() -> None:
    found = [
        _rag_from("own", chat_id="chat-1"),
        _rag_from("foreign-chat", chat_id="chat-2"),
        _rag_from("project-chat", chat_id="chat-3", project_id="p-1"),
        _rag_from("foreign-project", chat_id="chat-4", project_id="p-2"),
        _rag_from("knowledge", kind=SourceKind.FILE),
    ]

    def ids(scope: ScopeDTO, **kw) -> list[str]:  # type: ignore[no-untyped-def]
        opts = {"exclude_source_ids": set(), "max_fragments": 10, **kw}
        return [f.id for f in filter_rag_fragments(found, scope=scope, chat_id="chat-1", **opts)]

    project = ScopeDTO(kind=ScopeKind.PROJECT, chat_id="chat-1", project_id="p-1")
    assert ids(SCOPE) == ["own", "knowledge"]
    assert ids(project) == ["own", "project-chat", "knowledge"]
    assert ids(SCOPE, max_fragments=1) == ["own"]
    assert ids(SCOPE, exclude_source_ids={"own"}) == ["knowledge"]
