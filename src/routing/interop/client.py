"""Клиент DLP другой команды по общему профилю DLP Interop v1.0 (D04/D05/D06, R06).

Демонстрационный режим, включается только явно (`DLP_MODE=interop`). Реализует тот же
`DLPClientProtocol`, что и штатный клиент, поэтому оркестратор и сборка контекста не меняются.

- POST /interop/v1/check: 200 — готовый результат, 202 — опрос GET до done/failed или таймаута.
- `request_id` профиля — уникальный ID проверки, то есть наш `check_id`: изменённый текст
  всегда отправляется под новым ID.
- Fail-closed: block, failed, таймаут, неизвестный статус/вердикт, чужой ID, неполный результат
  приводят к исключению, и модель не вызывается. Автоповторов нет.
- Перед отправкой текста проверяется GET /health/ready.
- Карты замен в профиле нет, Restore не обещан: если текст был замаскирован, ответ модели
  возвращается с метками и `incomplete=True` (оркестратор ставит RESTORE_INCOMPLETE).
"""

from __future__ import annotations

import asyncio
import re
import ssl
from collections.abc import Callable
from datetime import datetime, timezone
from enum import StrEnum
from typing import Literal
from urllib.parse import quote

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from routing.clients.downstream_http import _HttpServiceClient
from routing.clients.interfaces import ClientError, ClientHttpError, ClientTransportError, DLPClientProtocol
from routing.contracts.dto import (
    DlpStatsDTO,
    FragmentDTO,
    MaskRequest,
    MaskResultDTO,
    RestoreRequest,
    RestoreResultDTO,
)

_SAFE_CODE = re.compile(r"[A-Z][A-Z0-9_]{0,63}")
_MASKED = "interop-mask-"
_ALLOWED = "interop-allow-"


class _InteropDTO(BaseModel):
    """Неизвестные дополнительные поля игнорируются (п. 6 профиля), обязательные проверяются строго."""

    model_config = ConfigDict(extra="ignore", strict=True)


class InteropVerdict(StrEnum):
    ALLOW = "allow"
    MASK = "mask"
    BLOCK = "block"


class InteropFragment(_InteropDTO):
    id: str = Field(min_length=1)
    text: str


class InteropCheckRequest(_InteropDTO):
    request_id: str = Field(min_length=1)
    fragments: list[InteropFragment] = Field(min_length=1)


class InteropIncident(_InteropDTO):
    detected: bool
    entity_counts: dict[str, int] = Field(default_factory=dict)


class InteropCheckResult(_InteropDTO):
    request_id: str = Field(min_length=1)
    status: Literal["done"]
    verdict: Literal["allow", "mask", "block"]
    fragments: list[InteropFragment]
    incident: InteropIncident


class InteropDLPClient(_HttpServiceClient, DLPClientProtocol):
    service_name = "dlp_interop"

    def __init__(
        self,
        base_url: str,
        service_token: str = "",
        *,
        timeout_seconds: float = 10.0,
        connect_timeout_seconds: float = 3.0,
        verify: bool | str | ssl.SSLContext = True,
        transport: httpx.AsyncBaseTransport | None = None,
        total_timeout_seconds: float = 30.0,
        poll_interval_seconds: float = 0.5,
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        super().__init__(
            base_url,
            service_token,
            timeout_seconds=timeout_seconds,
            connect_timeout_seconds=connect_timeout_seconds,
            verify=verify,
            transport=transport,
        )
        self._total_timeout = total_timeout_seconds
        self._poll_interval = poll_interval_seconds
        self._now = now

    # --- DLPClientProtocol ---------------------------------------------------------------

    async def mask(self, body: MaskRequest, *, trace_id: str) -> MaskResultDTO:
        remaining = (body.deadline_at - self._now()).total_seconds()
        budget = min(self._total_timeout, remaining)
        if budget <= 0:
            raise ClientTransportError(self.service_name, "timeout", definitely_not_sent=True, is_timeout=True)
        try:
            async with asyncio.timeout(budget):
                if not await self.is_ready(trace_id=trace_id):
                    raise self._failure("DLP_NOT_READY", 503)
                result = await self._check(body, trace_id=trace_id)
        except TimeoutError as exc:
            raise ClientTransportError(self.service_name, "timeout", is_timeout=True) from exc

        self._verify(body, result)
        counts = result.incident.entity_counts
        prefix = _MASKED if result.verdict == InteropVerdict.MASK else _ALLOWED
        return MaskResultDTO(
            request_id=body.request_id,
            check_id=body.check_id,
            masking_id=f"{prefix}{body.check_id}",
            fragments=[FragmentDTO(id=f.id, text=f.text) for f in result.fragments],
            statistics=DlpStatsDTO(
                replacement_count=sum(counts.values()) if result.verdict == InteropVerdict.MASK else 0,
                triggered_rule_ids=[],
                entity_counts=counts or None,
            ),
            # Карты замен в этом режиме нет, поэтому и срок её жизни ограничивать нечему.
            expires_at=body.deadline_at,
        )

    async def restore(self, body: RestoreRequest, *, trace_id: str) -> RestoreResultDTO:
        """Сетевого вызова нет: профиль не даёт Restore. Метки не угадываются."""
        return RestoreResultDTO(
            request_id=body.request_id,
            check_id=body.check_id,
            text=body.text,
            restored_count=0,
            incomplete=not body.masking_id.startswith(_ALLOWED),
        )

    # --- Операции профиля ----------------------------------------------------------------

    async def is_ready(self, *, trace_id: str) -> bool:
        """D06: только 200 означает готовность."""
        try:
            return (await self._send("GET", "/health/ready", trace_id=trace_id)).status_code == 200
        except ClientError:
            return False

    async def _check(self, body: MaskRequest, *, trace_id: str) -> InteropCheckResult:
        request = InteropCheckRequest(
            request_id=body.check_id,
            fragments=[InteropFragment(id=f.id, text=f.text) for f in body.fragments],
        )
        resp = await self._send("POST", "/interop/v1/check", trace_id=trace_id, body=request)
        if resp.status_code == 200:
            return self._parse_result(resp, body.check_id)
        if resp.status_code != 202 or self._status(resp, body.check_id) != "pending":
            raise self._failure("DLP_INCOMPLETE_RESULT", resp.status_code)

        path = f"/interop/v1/check/{quote(body.check_id, safe='')}"
        while True:
            await asyncio.sleep(self._poll_interval)
            resp = await self._send("GET", path, trace_id=trace_id)
            if resp.status_code != 200:
                raise self._failure("DLP_INCOMPLETE_RESULT", resp.status_code)
            if self._status(resp, body.check_id) != "pending":
                return self._parse_result(resp, body.check_id)

    # --- Проверки ------------------------------------------------------------------------

    def _status(self, resp: httpx.Response, check_id: str) -> object:
        try:
            data = resp.json()
        except ValueError:
            data = None
        if not isinstance(data, dict) or data.get("request_id") != check_id:
            raise self._failure("DLP_INCOMPLETE_RESULT", resp.status_code)
        return data.get("status")

    def _parse_result(self, resp: httpx.Response, check_id: str) -> InteropCheckResult:
        if self._status(resp, check_id) == "failed":
            raise self._failure("DLP_CHECK_FAILED", 503)
        try:
            return InteropCheckResult.model_validate_json(resp.content)
        except ValidationError:
            # from None: в тексте ошибки pydantic могут быть фрагменты пользовательского текста
            raise self._failure("DLP_INCOMPLETE_RESULT", resp.status_code) from None

    def _verify(self, body: MaskRequest, result: InteropCheckResult) -> None:
        if result.verdict == InteropVerdict.BLOCK:
            raise self._failure("DLP_BLOCKED", 200)
        if [f.id for f in result.fragments] != [f.id for f in body.fragments]:
            raise self._failure("DLP_INCOMPLETE_RESULT", 200)
        if result.verdict == InteropVerdict.ALLOW and [f.text for f in result.fragments] != [
            f.text for f in body.fragments
        ]:
            raise self._failure("DLP_INCOMPLETE_RESULT", 200)

    def _failure(self, code: str, status: int) -> ClientHttpError:
        return ClientHttpError(self.service_name, status, code, "DLP interop check did not succeed")

    def _http_error(self, resp: httpx.Response) -> ClientHttpError:
        """Код ошибки лежит в `error.code`. Текст чужого сервиса не сохраняем: он может попасть в лог."""
        code = f"HTTP_{resp.status_code}"
        try:
            raw = resp.json()["error"]["code"]
            if isinstance(raw, str) and _SAFE_CODE.fullmatch(raw):
                code = raw
        except (ValueError, KeyError, TypeError):
            pass
        return self._failure(code, resp.status_code)
