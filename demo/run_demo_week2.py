"""Демо второй недели, зона Марии: контекст, RAG, сжатие, Mask/Restore, взаимозаменяемость DLP.

Всё на моках и синтетических данных. Запуск: python demo/run_demo_week2.py
Каждый шаг проверяется assert-ами: при расхождении скрипт завершается с ошибкой.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from routing.config.settings import RoutingSettings, TimeoutSettings
from routing.contracts.dto import (
    CavemanMode,
    CompressionConfigDTO,
    CompressionMode,
    DeploymentType,
    GenerationParametersDTO,
    HistoryMessageDTO,
    LocatorDTO,
    MessageSendDTO,
    ModelConnectionDTO,
    ModelDTO,
    OutputLimitField,
    RagFragmentDTO,
    SourceKind,
    SourceRefDTO,
)
from routing.interop import InteropDLPClient
from routing.mocks import (
    MockBackendService,
    MockDLPService,
    MockFileService,
    MockInteropPeer,
    MockLLMProvider,
    MockMLService,
)
from routing.orchestration import GenerationOrchestrator, ManualClock
from routing.worker import GenerationWorker, InMemoryQueueTransport

NOW = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)


class Env:
    """Один чат и все соседние сервисы на моках."""

    def __init__(self, dlp=None) -> None:  # type: ignore[no-untyped-def]
        clock, queue = ManualClock(NOW), InMemoryQueueTransport()
        self.backend = MockBackendService(clock=clock, queue=queue)
        self.files, self.ml, self.llm = MockFileService(), MockMLService(), MockLLMProvider()
        self.dlp = dlp or MockDLPService()
        common = {"model_id": "m", "provider": "Demo", "deployment_type": DeploymentType.EXTERNAL,
                  "provider_model_id": "demo", "model_config_version": 1}
        self.backend.register_model(
            ModelDTO(
                **common,
                tokenizer_profile="test-tokenizer",
                enabled=True,
                available=True,
                context_window=8192,
                max_input_tokens=4096,
                max_output_tokens=512,
                generation_parameters=GenerationParametersDTO(output_limit_field=OutputLimitField.MAX_TOKENS),
                price_rub_per_token=Decimal("0.001"),
            ),
            ModelConnectionDTO(**common, base_url="https://llm.example.test/v1", api_key="synthetic-key"),
        )
        self.chat = self.backend.create_chat("chat-1", owner_id="alice")
        self.backend.quota.set_limits("alice", "m", hour=50_000, day=100_000, week=500_000)
        settings = RoutingSettings(generation_workers=1, redis_read_block_ms=10, timeouts=TimeoutSettings(file_poll_interval=0.001))
        self.worker = GenerationWorker(
            queue,
            GenerationOrchestrator(
                backend=self.backend, files=self.files, ml=self.ml, dlp=self.dlp, llm=self.llm, settings=settings, clock=clock
            ),
            settings,
        )

    async def ask(self, text: str, *, file_ids: tuple[str, ...] = (), skill_ids: tuple[str, ...] = ()):  # type: ignore[no-untyped-def]
        """Возвращает (итог задачи, запись запроса, тексты, ушедшие в LLM)."""
        accepted = self.backend.send_message(
            chat_id="chat-1",
            actor_id="alice",
            idempotency_key="k-1",
            body=MessageSendDTO(text=text, model="m", file_ids=list(file_ids), skill_ids=list(skill_ids)),
        )
        outcome = await self.worker.poll_once()
        messages = self.llm.calls[-1].payload_json["messages"] if self.llm.calls else []
        return outcome, self.backend.requests[accepted.request_id], messages


def _echo(payload: dict) -> str:
    return payload["messages"][-1]["content"]


def _warnings(record) -> list[str]:  # type: ignore[no-untyped-def]
    return [w.code for w in record.warnings or []]


def _title(number: int, text: str) -> None:
    print(f"\n=== {number}. {text}")


async def full_context() -> None:
    _title(1, "Полный контекст: порядок, роли, RAG с правами, вложение, сжатие и Caveman")
    env = Env()
    env.backend.compression = CompressionConfigDTO(enabled=True, mode=CompressionMode.GENTLE)
    env.backend.caveman_mode = CavemanMode.LITE
    env.files.add_skill("s-2", name="Стиль", text="Пиши   просто   по-деловому.")
    env.files.add_skill("s-1", name="Фокус", text="Выдели сроки.")
    env.files.add_file("contract", filename="contract.pdf", scope=env.chat.scope, text="Срок   оплаты 10 дней.", polls_until_ready=1)
    env.files.add_file("kb", filename="kb.pdf", scope=env.chat.scope, text="Регламент")
    env.chat.messages.append(
        HistoryMessageDTO(
            id="h-1",
            role="user",
            text="Посмотри договор",
            source=SourceRefDTO(kind=SourceKind.MESSAGE, source_id="h-1", version="v1", chat_id="chat-1"),
            author_id="anna",
            author_label="Анна",
        )
    )

    def rag(fid: str, text: str, **src) -> RagFragmentDTO:  # type: ignore[no-untyped-def]
        return RagFragmentDTO(id=fid, text=text, source=SourceRefDTO(version="v1", **src))

    env.ml.rag_results = [
        rag("r-1", "Оплата по регламенту.", kind=SourceKind.FILE, source_id="kb", locator=LocatorDTO(page=7)),
        rag("r-2", "Посмотри договор", kind=SourceKind.MESSAGE, source_id="h-1", chat_id="chat-1"),
        rag("r-3", "Секрет чужого чата", kind=SourceKind.MESSAGE, source_id="m-9", chat_id="chat-other"),
    ]
    outcome, record, messages = await env.ask("Какой   срок?", file_ids=("contract",), skill_ids=("s-2", "s-1"))
    for m in messages:
        print(f"  {m['role']:<9} | {m['content']!r}")
    contents = [m["content"] for m in messages]
    joined = " ".join(contents)
    assert outcome.result == "completed", outcome
    assert joined.index("[Skill s-2]") < joined.index("[Skill s-1]") < joined.index("[Анна]")
    assert joined.count("Посмотри договор") == 1 and "чужого" not in joined
    assert "[Attachment contract]\nСрок оплаты 10 дней." in contents and contents[-1] == "Какой срок?"
    assert env.files.files["contract"].text == "Срок   оплаты 10 дней."
    print("  повтор истории и чужой чат из RAG отброшены; исходные тексты не изменены")
    print("  страницы источников:", [s.locator.page for s in record.sources if s.locator])


async def compression_failure() -> None:
    _title(2, "Сжатие недоступно: исходный контекст и предупреждение")
    env = Env()
    env.backend.compression = CompressionConfigDTO(enabled=True, mode=CompressionMode.STRONG)
    env.ml.compress_unavailable = True
    outcome, record, messages = await env.ask("Просто   вопрос")
    assert outcome.result == "completed" and messages[-1]["content"] == "Просто   вопрос"
    assert "COMPRESSION_SKIPPED" in _warnings(record)
    print("  ответ получен, предупреждения:", _warnings(record))


async def mask_and_restore() -> None:
    _title(3, "Mask и Restore")
    cases = [
        ("обычный случай", {}, _echo, "Адрес ivan@example.com", []),
        ("повреждённая метка", {}, lambda _: "<EMAIL_1> и <EMAIL_9>", "ivan@example.com и <EMAIL_9>", ["RESTORE_INCOMPLETE"]),
        ("карта утрачена", {"restore_drop_map": True}, _echo, "Адрес <EMAIL_1>", ["RESTORE_INCOMPLETE"]),
        ("Restore недоступен", {"restore_unavailable": True}, _echo, "Адрес <EMAIL_1>", ["RESTORE_INCOMPLETE"]),
    ]
    for name, knobs, answer, expected, warnings in cases:
        env = Env()
        for knob, value in knobs.items():
            setattr(env.dlp, knob, value)
        env.llm.response_builder = answer
        outcome, record, messages = await env.ask("Адрес ivan@example.com")
        assert outcome.result == "completed" and messages[-1]["content"] == "Адрес <EMAIL_1>"
        assert (record.answer, _warnings(record)) == (expected, warnings), (record.answer, record.warnings)
        print(f"  {name:<20} -> {record.answer!r} {warnings or ''}")


async def fail_closed() -> None:
    _title(4, "Нет проверки DLP или текста вложения: модель не вызывается")
    for name, knob in [("DLP недоступен", "mask_unavailable"), ("неполный результат", "mask_drop_last_fragment"),
                       ("короткий TTL", "mask_short_ttl")]:
        env = Env()
        setattr(env.dlp, knob, True)
        outcome, _, _ = await env.ask("Адрес ivan@example.com")
        assert outcome.result == "failed" and env.llm.call_count == 0, outcome
        print(f"  {name:<20} -> {outcome.error_code}, вызовов LLM: 0")
    env = Env()
    outcome, _, _ = await env.ask("Прочитай", file_ids=("missing",))
    assert outcome.result == "failed" and env.llm.call_count == 0, outcome
    print(f"  {'нет вложения':<20} -> {outcome.error_code}, вызовов LLM: 0")


async def interchangeable_dlp() -> None:
    _title(5, "Чужой DLP (Interop) вместо штатного, остальной код тот же")

    def env_for(peer: MockInteropPeer) -> Env:
        client = InteropDLPClient("http://peer.example.test", transport=peer.transport, poll_interval_seconds=0, now=lambda: NOW)
        env = Env(client)
        env.llm.response_builder = _echo
        return env

    for name, asynchronous in [("синхронный, 200", False), ("асинхронный, 202", True)]:
        peer = MockInteropPeer(asynchronous=asynchronous)
        outcome, record, messages = await env_for(peer).ask("Адрес ivan@example.com")
        assert outcome.result == "completed" and "ivan@" not in messages[-1]["content"]
        assert "RESTORE_INCOMPLETE" in _warnings(record)
        print(f"  {name:<20} -> {record.answer!r} (карты нет, Restore не обещан)")
    for name, knob in [("verdict=block", "block"), ("status=failed", "fail")]:
        peer = MockInteropPeer(asynchronous=True)
        setattr(peer, knob, True)
        env = env_for(peer)
        outcome, _, _ = await env.ask("Адрес ivan@example.com")
        assert outcome.result == "failed" and env.llm.call_count == 0
        print(f"  {name:<20} -> {outcome.error_code}, вызовов LLM: 0")


async def main() -> None:
    logging.disable(logging.CRITICAL)
    for step in (full_context, compression_failure, mask_and_restore, fail_closed, interchangeable_dlp):
        await step()
    print("\nВСЕ 5 БЛОКОВ ДЕМО ВТОРОЙ НЕДЕЛИ ПРОШЛИ")


if __name__ == "__main__":
    asyncio.run(main())
