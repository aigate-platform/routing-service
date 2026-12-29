"""Проверка настоящих File, ML, DLP Adapter и DLP Interop: зона Марии, неделя 3.

Запуск на машине Routing с заполненным окружением (.env.example):

    PYTHONPATH=src python scripts/smoke_integration.py                  # всё, что настроено
    PYTHONPATH=src python scripts/smoke_integration.py --only ml dlp

File и RAG сверяют права с Backend, поэтому им нужен настоящий принятый запрос:
    --request-id … --execution-id … --chat-id … [--project-id …] [--file-id …] [--skill-id …]

Данные только синтетические. Тексты, метки, токены и адреса не печатаются.
Код возврата: 0 — провалов нет, 1 — есть провалы, 2 — не проверено ничего.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import sys
import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone

from routing.clients.factory import build_dlp_client, build_file_client, build_ml_client
from routing.clients.interfaces import ClientHttpError, ClientTransportError, DLPClientProtocol
from routing.config.settings import RoutingSettings, load_settings
from routing.contracts.dto import (
    CompressionConfigDTO,
    CompressionMode,
    CompressRequest,
    FilePrepareRequest,
    FragmentDTO,
    MaskRequest,
    MaskResultDTO,
    RagSearchRequest,
    ReadSourcePurpose,
    ReadSourceRequest,
    RestoreRequest,
    ScopeDTO,
    ScopeKind,
    SkillsReadRequest,
    TextStatusKind,
)

EMAIL, PHONE = "ivan.petrov@example.com", "+7-900-123-45-67"
SAFE = "Подготовь краткий план совещания по итогам квартала."
SENSITIVE = [EMAIL, PHONE, "ORD-2026-00417"]
LONG_TEXTS = {
    "ru": f"Пожалуйста, внимательно посмотри на это обращение клиента. Клиент просит вернуть деньги за заказ "
    f"ORD-2026-00417 и очень надеется на быстрый ответ. Написать ему можно на {EMAIL} или позвонить по номеру {PHONE}.",
    "en": f"Please take a careful look at this customer request. The customer would like to get a refund for the order "
    f"ORD-2026-00417 and is really hoping for a quick answer. You can write to {EMAIL} or call {PHONE}.",
}


class Report:
    def __init__(self) -> None:
        self.passed = self.failed = self.skipped = 0

    def skip(self, name: str, reason: str) -> None:
        self.skipped += 1
        print(f"  ПРОПУЩЕНО  {name}: {reason}")

    async def check(self, name: str, run: Callable[[], Awaitable[None]]) -> None:
        try:
            await run()
        except ClientHttpError as exc:
            self._fail(name, f"HTTP {exc.status_code} {exc.code}")
        except ClientTransportError as exc:
            self._fail(name, "таймаут" if exc.is_timeout else "нет соединения")
        except AssertionError as exc:
            self._fail(name, str(exc) or "условие не выполнено")
        except Exception as exc:  # тип без текста: в тексте могут быть значения
            self._fail(name, type(exc).__name__)
        else:
            self.passed += 1
            print(f"  ПРОЙДЕНО   {name}")

    def _fail(self, name: str, reason: str) -> None:
        self.failed += 1
        print(f"  ПРОВАЛЕНО  {name}: {reason}")


def _expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex}"


def _mask_request(*texts: str, check_id: str | None = None, request_id: str | None = None) -> MaskRequest:
    return MaskRequest(
        request_id=request_id or _id("smoke-req"),
        check_id=check_id or _id("smoke-chk"),
        fragments=[FragmentDTO(id=f"f{i}", text=t) for i, t in enumerate(texts)],
        deadline_at=datetime.now(timezone.utc) + timedelta(minutes=5),
    )


def _verify_masked(body: MaskRequest, res: MaskResultDTO) -> None:
    _expect((res.request_id, res.check_id) == (body.request_id, body.check_id), "чужой request_id или check_id")
    _expect([f.id for f in res.fragments] == [f.id for f in body.fragments], "другой состав или порядок фрагментов")


async def check_ml(report: Report, settings: RoutingSettings) -> None:
    ml = build_ml_client(settings)
    ids = {"request_id": _id("smoke-req"), "execution_id": _id("smoke-exe"), "trace_id": _id("smoke")}

    async def compress(mode: CompressionMode) -> None:
        fragments = [FragmentDTO(id=lang, text=text) for lang, text in LONG_TEXTS.items()]
        config = CompressionConfigDTO(enabled=True, mode=mode)
        res = await ml.compress(CompressRequest(fragments=fragments, config=config), **ids)
        _expect([f.id for f in res.fragments] == [f.id for f in fragments], "другой состав или порядок фрагментов")
        for before, after in zip(fragments, res.fragments, strict=True):
            _expect(all(v in after.text for v in SENSITIVE), f"{before.id}: искажены чувствительные значения")
            _expect(len(after.text) < len(before.text), f"{before.id}: текст не стал короче")

    for mode in CompressionMode:
        await report.check(f"M02 сжатие {mode.value}, RU и EN", lambda mode=mode: compress(mode))


async def check_rag(report: Report, settings: RoutingSettings, args: argparse.Namespace, scope: ScopeDTO | None) -> None:
    if scope is None or not (args.request_id and args.execution_id):
        report.skip("M01 поиск", "нужны --request-id, --execution-id, --chat-id")
        return
    ml = build_ml_client(settings)

    async def search() -> None:
        body = RagSearchRequest(query="сроки и условия", scope=scope, max_fragments=6, max_tokens=1000)
        res = await ml.rag_search(body, request_id=args.request_id, execution_id=args.execution_id, trace_id=_id("smoke"))
        _expect(len(res.fragments) <= 6, "фрагментов больше max_fragments")
        print(f"             найдено фрагментов: {len(res.fragments)} (пустая выдача допустима)")

    await report.check("M01 поиск", search)


async def check_dlp(report: Report, settings: RoutingSettings) -> None:
    dlp = build_dlp_client(dataclasses.replace(settings, dlp_mode="native"))

    async def restore(body: MaskRequest, masking_id: str, text: str):  # type: ignore[no-untyped-def]
        request = RestoreRequest(request_id=body.request_id, check_id=body.check_id, masking_id=masking_id, text=text)
        return await dlp.restore(request, trace_id=_id("smoke"))

    async def empty_map() -> None:
        body = _mask_request(SAFE)
        res = await dlp.mask(body, trace_id=_id("smoke"))
        _verify_masked(body, res)
        _expect(res.fragments[0].text == SAFE and res.statistics.replacement_count == 0, "безопасный текст изменён")
        back = await restore(body, res.masking_id, SAFE)
        _expect(back.text == SAFE and not back.incomplete, "Restore с пустой картой изменил ответ")

    async def round_trip() -> None:
        body = _mask_request(f"Почта {EMAIL}", f"Ещё раз {EMAIL}, телефон {PHONE}")
        res = await dlp.mask(body, trace_id=_id("smoke"))
        _verify_masked(body, res)
        masked = [f.text for f in res.fragments]
        _expect(not any(v in t for t in masked for v in (EMAIL, PHONE)), "исходное значение осталось в тексте")
        _expect(masked[0].removeprefix("Почта ") in masked[1], "одинаковые значения получили разные метки")
        _expect(res.expires_at >= body.deadline_at, "TTL не покрывает дедлайн")
        back = await restore(body, res.masking_id, "\n".join(masked))
        _expect(back.text == "\n".join(f.text for f in body.fragments) and not back.incomplete, "значения не восстановлены")

    async def isolation() -> None:
        first, second = _mask_request(f"Почта {EMAIL}"), _mask_request("Почта other@example.com")
        masked = await dlp.mask(first, trace_id=_id("smoke"))
        other = await dlp.mask(second, trace_id=_id("smoke"))
        try:
            leaked = await restore(second, masked.masking_id, masked.fragments[0].text)
        except ClientHttpError as exc:
            _expect(400 <= exc.status_code < 500, f"неожиданный код {exc.status_code}")
        else:
            _expect(EMAIL not in leaked.text, "карта доступна из чужой проверки")
        _expect(other.masking_id != masked.masking_id, "общий masking_id у разных проверок")

    await report.check("D01/D02 пустая карта", empty_map)
    await report.check("D01/D02 маскирование и восстановление", round_trip)
    await report.check("D02 изоляция проверок", isolation)


async def check_interop(report: Report, dlp: DLPClientProtocol) -> None:
    async def mask(text: str, *, value: str | None) -> None:
        body = _mask_request(text, SAFE)
        res = await dlp.mask(body, trace_id=_id("smoke"))
        _verify_masked(body, res)
        _expect(res.fragments[1].text == SAFE, "безопасный фрагмент изменён")
        if value is None:
            _expect(res.fragments[0].text == text, "безопасный текст изменён")
        else:
            _expect(value not in res.fragments[0].text, "исходное значение осталось в тексте")

    async def idempotent() -> None:
        body = _mask_request(f"Почта {EMAIL}")
        first = await dlp.mask(body, trace_id=_id("smoke"))
        _expect(await dlp.mask(body, trace_id=_id("smoke")) == first, "повтор дал другой результат")
        try:
            await dlp.mask(_mask_request(SAFE, check_id=body.check_id), trace_id=_id("smoke"))
        except ClientHttpError as exc:
            _expect(exc.status_code == 409, f"вместо 409 получен {exc.status_code}")
        else:
            raise AssertionError("изменённый текст с тем же ID принят")

    async def parallel() -> None:
        texts = [f"Почта user{i}@example.com" for i in range(5)]
        bodies = [_mask_request(t) for t in texts]
        results = await asyncio.gather(*(dlp.mask(b, trace_id=_id("smoke")) for b in bodies))
        for i, (body, res) in enumerate(zip(bodies, results, strict=True)):
            _verify_masked(body, res)
            _expect(f"user{i}@" not in res.fragments[0].text, "исходное значение осталось в тексте")

    await report.check("D04 безопасный текст", lambda: mask("Просто текст", value=None))
    await report.check("D04 email", lambda: mask(f"Почта {EMAIL}", value=EMAIL))
    await report.check("D04 телефон", lambda: mask(f"Телефон {PHONE}", value=PHONE))
    await report.check("D04 повтор и конфликт ID", idempotent)
    await report.check("D04 параллельные проверки", parallel)


async def check_file(report: Report, settings: RoutingSettings, args: argparse.Namespace, scope: ScopeDTO | None) -> None:
    if scope is None or not (args.request_id and args.execution_id):
        report.skip("F04/F06/F07", "нужны --request-id, --execution-id, --chat-id")
        return
    files = build_file_client(settings)
    ids = {"request_id": args.request_id, "execution_id": args.execution_id, "trace_id": _id("smoke")}

    async def skill() -> None:
        res = await files.read_skills(SkillsReadRequest(skill_ids=[args.skill_id]), **ids)
        _expect([s.skill_id for s in res.items] == [args.skill_id], "вернулся другой скилл")

    async def text() -> None:
        info = await files.prepare_file(args.file_id, FilePrepareRequest(scope=scope), **ids)
        _expect(info.text_status != TextStatusKind.FAILED, "извлечение текста завершилось ошибкой")
        for _ in range(120):
            poll = await files.get_file_text(args.file_id, **ids)
            if poll.ready and poll.source_text is not None:
                break
            await asyncio.sleep(settings.timeouts.file_poll_interval)
        else:
            raise AssertionError("текст не готов за отведённое время")
        source = poll.source_text.source
        _expect(source.source_id == args.file_id, "вернулся текст другого файла")
        checked = await files.read_source_file(
            ReadSourceRequest(
                source_id=source.source_id,
                version=source.version,
                purpose=ReadSourcePurpose.RETRIEVAL,
                request_id=args.request_id,
                execution_id=args.execution_id,
            ),
            trace_id=_id("smoke"),
        )
        _expect(checked.source.version == source.version, "F07 вернул другую версию")

    if args.skill_id:
        await report.check("F04 скилл", skill)
    else:
        report.skip("F04 скилл", "нужен --skill-id")
    if args.file_id:
        await report.check("F06/F07 текст вложения", text)
    else:
        report.skip("F06/F07 текст вложения", "нужен --file-id")


async def run(settings: RoutingSettings, args: argparse.Namespace) -> int:
    report = Report()
    scope = None
    if args.chat_id:
        kind = ScopeKind.PROJECT if args.project_id else ScopeKind.PERSONAL
        scope = ScopeDTO(kind=kind, chat_id=args.chat_id, project_id=args.project_id)

    selected = args.only or ["ml", "dlp", "interop", "file"]
    urls = {
        "ml": settings.ml_base_url,
        "dlp": settings.dlp_base_url,
        "interop": settings.dlp_interop_base_url,
        "file": settings.file_base_url,
    }
    for name in selected:
        print(f"\n{name}")
        if not urls[name]:
            report.skip(name, "адрес не задан")
        elif name == "ml":
            await check_ml(report, settings)
            await check_rag(report, settings, args, scope)
        elif name == "dlp":
            await check_dlp(report, settings)
        elif name == "interop":
            await check_interop(report, build_dlp_client(dataclasses.replace(settings, dlp_mode="interop")))
        else:
            await check_file(report, settings, args, scope)

    print(f"\nИтог: пройдено {report.passed}, провалено {report.failed}, пропущено {report.skipped}")
    if report.failed:
        return 1
    return 0 if report.passed else 2


def main() -> int:
    parser = argparse.ArgumentParser(description="Проверка File, ML и DLP на настоящих сервисах")
    parser.add_argument("--only", nargs="+", choices=["ml", "dlp", "interop", "file"])
    for name in ("request-id", "execution-id", "chat-id", "project-id", "file-id", "skill-id"):
        parser.add_argument(f"--{name}")
    args = parser.parse_args()
    # Проверяются только настоящие клиенты: режимы mock/stub из окружения здесь не действуют
    settings = dataclasses.replace(load_settings(), file_client_mode="auto", ml_client_mode="auto")
    return asyncio.run(run(settings, args))


if __name__ == "__main__":
    sys.exit(main())
