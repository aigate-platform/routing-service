"""Сквозные проверки зоны Марии через оркестратор на моках (список Данила от 15.12).

- порядок скиллов и авторство реплик доходят до LLM;
- без обязательного текста вложения LLM не вызывается (ошибка и таймаут извлечения);
- DLP недоступен / неполный результат — LLM не вызывается, Restore тоже;
- в LLM уходит ровно результат Mask — никаких непроверенных полей после DLP;
- Restore вызывается всегда, даже с пустой картой;
- ошибка Restore после успешной LLM — исходный ответ с метками, RESTORE_INCOMPLETE, штатный usage;
- в сжатие (M02) уходят только необязательные фрагменты.
"""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

from routing.clients.interfaces import FileTextPollResult
from routing.config.settings import RoutingSettings, TimeoutSettings
from routing.contracts.dto import (
    CompressionConfigDTO,
    CompressionMode,
    CompressRequest,
    DeploymentType,
    GenerationParametersDTO,
    HistoryMessageDTO,
    MaskRequest,
    MaskResultDTO,
    MessageSendDTO,
    ModelConnectionDTO,
    ModelDTO,
    OutputLimitField,
    RagFragmentDTO,
    RequestStatus,
    SourceKind,
    SourceRefDTO,
    TextStatusKind,
    UsageKind,
)
from routing.mocks import MockBackendService, MockDLPService, MockFileService, MockLLMProvider, MockMLService
from routing.orchestration import GenerationOrchestrator, ManualClock, RoutingErrorCode, RoutingWarningCode
from routing.worker import GenerationWorker, InMemoryQueueTransport


class RecordingDLP(MockDLPService):
    """DLP-мок, который запоминает отданный результат Mask (чтобы сверить его с тем, что ушло в LLM)."""

    def __init__(self) -> None:
        super().__init__()
        self.mask_results: list[MaskResultDTO] = []
        self.mask_requests: list[MaskRequest] = []

    async def mask(self, body: MaskRequest, *, trace_id: str) -> MaskResultDTO:
        self.mask_requests.append(body)
        res = await super().mask(body, trace_id=trace_id)
        self.mask_results.append(res)
        return res


class RecordingML(MockMLService):
    def __init__(self) -> None:
        super().__init__()
        self.compress_requests: list[CompressRequest] = []

    async def compress(self, body: CompressRequest, *, request_id: str, execution_id: str, trace_id: str):  # type: ignore[no-untyped-def]
        self.compress_requests.append(body)
        return await super().compress(body, request_id=request_id, execution_id=execution_id, trace_id=trace_id)


class SlowFileService(MockFileService):
    """Извлечение никогда не завершается; каждый опрос «съедает» 100 с дедлайна."""

    def __init__(self, clock: ManualClock) -> None:
        super().__init__()
        self.clock = clock
        self.text_polls = 0

    async def get_file_text(self, file_id: str, *, request_id: str, execution_id: str, trace_id: str) -> FileTextPollResult:
        self.text_polls += 1
        self.clock.advance(seconds=100)
        self.files[file_id].polls_until_ready = 10**6
        return await super().get_file_text(file_id, request_id=request_id, execution_id=execution_id, trace_id=trace_id)


def _model() -> tuple[ModelDTO, ModelConnectionDTO]:
    model = ModelDTO(
        model_id="model-a",
        provider="Provider A",
        deployment_type=DeploymentType.EXTERNAL,
        provider_model_id="prov-model-a",
        tokenizer_profile="test-tokenizer",
        enabled=True,
        available=True,
        context_window=16384,
        max_input_tokens=8192,
        max_output_tokens=512,
        generation_parameters=GenerationParametersDTO(output_limit_field=OutputLimitField.MAX_TOKENS),
        price_rub_per_token=Decimal("0.001"),
        model_config_version=1,
    )
    conn = ModelConnectionDTO(
        model_id="model-a",
        provider="Provider A",
        deployment_type=DeploymentType.EXTERNAL,
        base_url="https://model-a.example.test/v1",
        provider_model_id="prov-model-a",
        api_key="synthetic-key",
        model_config_version=1,
    )
    return model, conn


def _harness(*, slow_files: bool = False):  # type: ignore[no-untyped-def]
    clock = ManualClock(datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc))
    queue = InMemoryQueueTransport()
    backend = MockBackendService(clock=clock, queue=queue)
    files = SlowFileService(clock) if slow_files else MockFileService()
    ml, dlp, llm = RecordingML(), RecordingDLP(), MockLLMProvider()
    settings = RoutingSettings(generation_workers=1, redis_read_block_ms=10, timeouts=TimeoutSettings(file_poll_interval=0.001))
    backend.register_model(*_model())
    orchestrator = GenerationOrchestrator(backend=backend, files=files, ml=ml, dlp=dlp, llm=llm, settings=settings, clock=clock)
    worker = GenerationWorker(queue, orchestrator, settings)
    chat = backend.create_chat("chat-1", owner_id="alice")
    backend.quota.set_limits("alice", "model-a", hour=50_000, day=100_000, week=500_000)
    return backend, files, ml, dlp, llm, worker, chat


def _send(backend: MockBackendService, key: str, text: str, *, file_ids=(), skill_ids=()):  # type: ignore[no-untyped-def]
    return backend.send_message(
        chat_id="chat-1",
        actor_id="alice",
        idempotency_key=key,
        body=MessageSendDTO(text=text, model="model-a", file_ids=list(file_ids), skill_ids=list(skill_ids)),
    )


def _sent_messages(llm: MockLLMProvider) -> list[dict]:
    return llm.calls[0].payload_json["messages"]


# --- порядок скиллов, авторство, дедупликация --------------------------------------------------


async def test_skill_order_and_authorship_reach_llm() -> None:
    backend, files, ml, dlp, llm, worker, chat = _harness()
    files.add_skill("s-2", name="Второй", text="Пиши по-деловому.")
    files.add_skill("s-1", name="Первый", text="Выдели обязательства.")
    for i, (author, text) in enumerate([("Анна", "Посмотри пункт 3"), ("Борис", "И пункт 4")]):
        chat.messages.append(
            HistoryMessageDTO(
                id=f"h-{i}",
                role="user",
                text=text,
                source=SourceRefDTO(kind=SourceKind.MESSAGE, source_id=f"h-{i}", version="v1", chat_id="chat-1"),
                author_id=author,
                author_label=author,
            )
        )

    acc = _send(backend, "k-order", "Что с пунктами?", skill_ids=["s-2", "s-1"])
    out = await worker.poll_once()

    assert out and out.result == "completed", out
    contents = [m["content"] for m in _sent_messages(llm)]
    skill_lines = [c.splitlines()[0] for c in contents if c.startswith("[Skill ")]
    assert skill_lines == ["[Skill s-2]", "[Skill s-1]"]  # порядок выбора, не алфавит
    assert "[Анна] Посмотри пункт 3" in contents and "[Борис] И пункт 4" in contents
    assert contents[-1] == "Что с пунктами?"
    assert contents.count("Что с пунктами?") == 1  # вопрос не дублируется историей
    assert backend.requests[acc.request_id].status == RequestStatus.COMPLETED


# --- обязательное вложение ----------------------------------------------------------------


async def test_failed_attachment_extraction_means_no_llm_call() -> None:
    backend, files, ml, dlp, llm, worker, chat = _harness()
    files.add_file("f-bad", filename="scan.pdf", scope=chat.scope, text="", status=TextStatusKind.FAILED)
    acc = _send(backend, "k-fail", "Прочитай файл", file_ids=["f-bad"])
    out = await worker.poll_once()
    assert out and out.error_code == RoutingErrorCode.ATTACHMENT_FAILED.value
    assert llm.call_count == 0 and dlp.mask_calls == 0
    assert not backend.requests[acc.request_id].context_marked_sent


async def test_attachment_extraction_timeout_means_no_llm_call() -> None:
    backend, files, ml, dlp, llm, worker, chat = _harness(slow_files=True)
    files.add_file("f-slow", filename="big.pdf", scope=chat.scope, text="текст", status=TextStatusKind.UPLOADED, polls_until_ready=1)
    _send(backend, "k-slow", "Прочитай файл", file_ids=["f-slow"])
    out = await worker.poll_once()
    assert out and out.error_code == RoutingErrorCode.ATTACHMENT_TIMEOUT.value
    assert files.text_polls >= 2  # Routing действительно ждал в рамках дедлайна
    assert llm.call_count == 0 and dlp.mask_calls == 0


async def test_ready_attachment_text_is_used_without_reextraction() -> None:
    backend, files, ml, dlp, llm, worker, chat = _harness()
    files.add_file("f-1", filename="contract.txt", scope=chat.scope, text="Срок оплаты — 10 дней.")
    _send(backend, "k-ready", "Какой срок оплаты?", file_ids=["f-1"])
    out = await worker.poll_once()
    assert out and out.result == "completed"
    assert files.prepare_calls == ["f-1"]  # один prepare, без повторного извлечения
    assert any("Срок оплаты — 10 дней." in m["content"] for m in _sent_messages(llm))


# --- маскирование: fail-closed и ничего лишнего после DLP --------------------------------------


async def test_dlp_unavailable_or_incomplete_means_no_llm_and_no_restore() -> None:
    backend, files, ml, dlp, llm, worker, chat = _harness()

    dlp.mask_unavailable = True
    _send(backend, "k-dlp-down", "Мой email a@b.ru")
    out = await worker.poll_once()
    assert out and out.error_code == RoutingErrorCode.DLP_UNAVAILABLE.value
    dlp.mask_unavailable = False

    dlp.mask_drop_last_fragment = True
    _send(backend, "k-dlp-partial", "Мой email a@b.ru")
    out = await worker.poll_once()
    assert out and out.error_code == RoutingErrorCode.DLP_INCOMPLETE_RESULT.value

    assert llm.call_count == 0 and dlp.restore_calls == 0


async def test_llm_receives_exactly_the_mask_result_and_nothing_else() -> None:
    backend, files, ml, dlp, llm, worker, chat = _harness()
    files.add_file("f-1", filename="c.txt", scope=chat.scope, text="Клиент: client@corp.test, +7-999-111-22-33")
    files.add_skill("s-1", name="S", text="Кратко.")
    # Источник RAG тоже должен существовать: перед dispatch Routing перепроверяет его через F07.
    files.add_file("kb-1", filename="kb.txt", scope=chat.scope, text="база знаний")
    ml.rag_results = [
        RagFragmentDTO(
            id="r-1",
            text="Справка: менеджер boss@corp.test",
            source=SourceRefDTO(kind=SourceKind.FILE, source_id="kb-1", version="v1"),
        )
    ]
    acc = _send(backend, "k-exact", "Кто клиент? Пишите на me@corp.test", file_ids=["f-1"], skill_ids=["s-1"])
    out = await worker.poll_once()
    assert out and out.result == "completed"

    masked = dlp.mask_results[-1]
    sent = _sent_messages(llm)
    # Тексты и порядок — ровно как вернул DLP; у сообщений только role и content.
    assert [m["content"] for m in sent] == [f.text for f in masked.fragments]
    assert all(set(m) == {"role", "content"} for m in sent)
    raw = llm.calls[0].payload_bytes.decode("utf-8")
    for secret in ("client@corp.test", "+7-999-111-22-33", "boss@corp.test", "me@corp.test"):
        assert secret not in raw
    # В DLP ушёл весь финальный контекст, включая справку RAG и скилл.
    sent_to_dlp = " ".join(f.text for f in dlp.mask_requests[-1].fragments)
    assert "boss@corp.test" in sent_to_dlp and "Кратко." in sent_to_dlp
    # В Backend фиксируются только безопасные метаданные срабатываний, без карты замен.
    event = backend.requests[acc.request_id].dlp_events[0]
    assert event.masking_id == masked.masking_id and event.statistics is not None
    assert "client@corp.test" not in event.model_dump_json()


# --- восстановление -----------------------------------------------------------------------


async def test_restore_is_called_even_with_empty_map() -> None:
    backend, files, ml, dlp, llm, worker, chat = _harness()
    acc = _send(backend, "k-empty", "Привет, как дела?")  # нечего маскировать
    out = await worker.poll_once()
    assert out and out.result == "completed"
    assert dlp.mask_results[-1].statistics.replacement_count == 0
    assert dlp.restore_calls == 1
    req = backend.requests[acc.request_id]
    assert RoutingWarningCode.RESTORE_INCOMPLETE.value not in {w.code for w in req.warnings}


async def test_restore_failure_after_llm_keeps_model_answer_and_usage() -> None:
    backend, files, ml, dlp, llm, worker, chat = _harness()
    dlp.restore_unavailable = True
    acc = _send(backend, "k-restore", "Напиши ivan@example.com")
    out = await worker.poll_once()

    assert out and out.result == "completed"
    assert llm.call_count == 1  # без повтора генерации
    req = backend.requests[acc.request_id]
    assert "<EMAIL_1>" in (req.answer or "")  # исходный ответ модели с метками
    assert RoutingWarningCode.RESTORE_INCOMPLETE.value in {w.code for w in req.warnings}
    assert req.usage is not None and req.usage.kind == UsageKind.ACTUAL
    assert req.quota_charged == req.usage.input_tokens + req.usage.output_tokens > 0


# --- сжатие только необязательного --------------------------------------------------------


async def test_compression_receives_only_optional_fragments() -> None:
    backend, files, ml, dlp, llm, worker, chat = _harness()
    backend.compression = CompressionConfigDTO(enabled=True, mode=CompressionMode.GENTLE)
    files.add_file("f-1", filename="c.txt", scope=chat.scope, text="Обязательный текст")
    chat.messages.append(
        HistoryMessageDTO(
            id="h-0",
            role="user",
            text="старое   сообщение",
            source=SourceRefDTO(kind=SourceKind.MESSAGE, source_id="h-0", version="v1", chat_id="chat-1"),
        )
    )
    _send(backend, "k-comp", "Вопрос", file_ids=["f-1"])
    out = await worker.poll_once()
    assert out and out.result == "completed"
    assert ml.compress_requests, "сжатие должно вызываться для необязательной истории"
    ids = [f.id for f in ml.compress_requests[0].fragments]
    assert ids and all(i.startswith(("hist-", "rag-")) for i in ids)
    assert any(m["content"] == "старое сообщение" for m in _sent_messages(llm))  # сжатый текст подставлен
