"""HTTPX-клиенты File Service (F04/F06/F07), ML Service (M01/M02) и DLP Adapter (D01/D02).

Реализуют протоколы из `routing.clients.interfaces` по OpenAPI `file.yaml`, `ml.yaml`, `dlp.yaml`.
Общие правила (как у `HttpBackendClient`):
- 0 автоматических повторов, `follow_redirects=False`, `trust_env=False`;
- обязательный `X-Trace-Id`; для операций в рамках генерации — `X-Request-Id` + `X-Execution-Id`;
- ошибки HTTP -> `ClientHttpError` (code/message из тела `Error`), сеть -> `ClientTransportError`;
- тексты запросов/ответов не логируются (могут содержать PII до маскирования);
- таймаут операции ограничивает весь запрос целиком, а не паузу между байтами; Mask не дольше дедлайна.
"""

from __future__ import annotations

import asyncio
import ssl
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel

from routing.clients.interfaces import (
    ClientHttpError,
    ClientTransportError,
    DLPClientProtocol,
    FileClientProtocol,
    FileTextPollResult,
    MLClientProtocol,
)
from routing.contracts.dto import (
    CompressRequest,
    CompressResponse,
    FileInfoDTO,
    FilePrepareRequest,
    MaskRequest,
    MaskResultDTO,
    RagSearchRequest,
    RagSearchResponse,
    ReadSourceRequest,
    RestoreRequest,
    RestoreResultDTO,
    SkillsReadRequest,
    SkillsReadResponse,
    SourceTextDTO,
)

TModel = TypeVar("TModel", bound=BaseModel)


class _HttpServiceClient:
    """Общий транспорт для внутренних REST API соседних сервисов."""

    service_name = "service"

    def __init__(
        self,
        base_url: str,
        service_token: str = "",
        *,
        timeout_seconds: float = 10.0,
        connect_timeout_seconds: float = 3.0,
        verify: bool | str | ssl.SSLContext = True,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._timeout = timeout_seconds
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {service_token}"} if service_token else {},
            timeout=httpx.Timeout(timeout_seconds, connect=connect_timeout_seconds),
            follow_redirects=False,
            trust_env=False,
            verify=verify,
            transport=transport,
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def _send(
        self,
        method: str,
        path: str,
        *,
        trace_id: str,
        request_id: str | None = None,
        execution_id: str | None = None,
        body: BaseModel | None = None,
        timeout_seconds: float | None = None,
    ) -> httpx.Response:
        headers: dict[str, str] = {"X-Trace-Id": trace_id}
        if request_id is not None:
            headers["X-Request-Id"] = request_id
        if execution_id is not None:
            headers["X-Execution-Id"] = execution_id

        json_payload: Any = body.model_dump(mode="json", exclude_none=True) if body is not None else None
        total = self._timeout if timeout_seconds is None else timeout_seconds
        try:
            async with asyncio.timeout(total):
                resp = await self._client.request(method, path, headers=headers, json=json_payload)
        except TimeoutError as exc:
            raise ClientTransportError(self.service_name, "timeout", is_timeout=True) from exc
        except httpx.ConnectError as exc:
            raise ClientTransportError(self.service_name, "connect_error", definitely_not_sent=True) from exc
        except httpx.TimeoutException as exc:
            raise ClientTransportError(self.service_name, "timeout", is_timeout=True) from exc
        except httpx.HTTPError as exc:
            raise ClientTransportError(self.service_name, type(exc).__name__) from exc

        if resp.status_code >= 400:
            raise self._http_error(resp)
        return resp

    def _http_error(self, resp: httpx.Response) -> ClientHttpError:
        code = f"HTTP_{resp.status_code}"
        msg = f"{self.service_name} error"
        resp_trace: str | None = None
        details: dict[str, object] | None = None
        try:
            err_json = resp.json()
            if isinstance(err_json, dict):
                code = str(err_json.get("code") or code)
                msg = str(err_json.get("message") or msg)
                resp_trace = err_json.get("trace_id")
                details = err_json.get("details")
        except ValueError:
            pass
        return ClientHttpError(self.service_name, resp.status_code, code, msg, trace_id=resp_trace, details=details)

    def _parse(self, resp: httpx.Response, model: type[TModel]) -> TModel:
        """Строгий разбор ответа: лишние/неверные поля = нарушение контракта, а не тихое принятие."""
        try:
            return model.model_validate(resp.json())
        except ValueError:  # json.JSONDecodeError и pydantic.ValidationError
            raise ClientHttpError(
                self.service_name,
                resp.status_code,
                "CONTRACT_VIOLATION",
                f"{self.service_name} response does not match {model.__name__}",
            ) from None  # текст ошибки pydantic содержит значения полей, в трассировку он попасть не должен


class HttpFileClient(_HttpServiceClient, FileClientProtocol):
    """File Service: скиллы (F04), обязательный текст вложения (F06), перепроверка источника (F07)."""

    service_name = "file"

    async def read_skills(
        self, body: SkillsReadRequest, *, request_id: str, execution_id: str, trace_id: str
    ) -> SkillsReadResponse:
        resp = await self._send(
            "POST",
            "/internal/v1/skills/read",
            trace_id=trace_id,
            request_id=request_id,
            execution_id=execution_id,
            body=body,
        )
        return self._parse(resp, SkillsReadResponse)

    async def prepare_file(
        self, file_id: str, body: FilePrepareRequest, *, request_id: str, execution_id: str, trace_id: str
    ) -> FileInfoDTO:
        # 200 — .meta уже ready; 202 — извлечение queued/processing. Оба ответа — FileInfo.
        resp = await self._send(
            "POST",
            f"/internal/v1/files/{file_id}/prepare",
            trace_id=trace_id,
            request_id=request_id,
            execution_id=execution_id,
            body=body,
        )
        return self._parse(resp, FileInfoDTO)

    async def get_file_text(
        self, file_id: str, *, request_id: str, execution_id: str, trace_id: str
    ) -> FileTextPollResult:
        # 200 — SourceText (текст готов); 202 — FileInfo (ещё извлекается); 409 — failed (ClientHttpError).
        resp = await self._send(
            "GET",
            f"/internal/v1/files/{file_id}/text",
            trace_id=trace_id,
            request_id=request_id,
            execution_id=execution_id,
        )
        if resp.status_code == 202:
            return FileTextPollResult(ready=False, file_info=self._parse(resp, FileInfoDTO))
        return FileTextPollResult(ready=True, source_text=self._parse(resp, SourceTextDTO))

    async def read_source_file(self, body: ReadSourceRequest, *, trace_id: str) -> SourceTextDTO:
        resp = await self._send("POST", "/internal/v1/sources/files/read", trace_id=trace_id, body=body)
        return self._parse(resp, SourceTextDTO)


class HttpMLClient(_HttpServiceClient, MLClientProtocol):
    """ML Service: семантический поиск RAG (M01) и сжатие LLMLingua-2 (M02)."""

    service_name = "ml"

    def __init__(
        self,
        base_url: str,
        service_token: str = "",
        *,
        rag_timeout_seconds: float = 15.0,
        compress_timeout_seconds: float = 30.0,
        **options: Any,
    ) -> None:
        options.setdefault("timeout_seconds", max(rag_timeout_seconds, compress_timeout_seconds))
        super().__init__(base_url, service_token, **options)
        self._rag_timeout = rag_timeout_seconds
        self._compress_timeout = compress_timeout_seconds

    async def rag_search(
        self, body: RagSearchRequest, *, request_id: str, execution_id: str, trace_id: str
    ) -> RagSearchResponse:
        resp = await self._send(
            "POST",
            "/internal/v1/rag/search",
            trace_id=trace_id,
            request_id=request_id,
            execution_id=execution_id,
            body=body,
            timeout_seconds=self._rag_timeout,
        )
        return self._parse(resp, RagSearchResponse)

    async def compress(
        self, body: CompressRequest, *, request_id: str, execution_id: str, trace_id: str
    ) -> CompressResponse:
        resp = await self._send(
            "POST",
            "/internal/v1/compress",
            trace_id=trace_id,
            request_id=request_id,
            execution_id=execution_id,
            body=body,
            timeout_seconds=self._compress_timeout,
        )
        return self._parse(resp, CompressResponse)


class HttpDLPClient(_HttpServiceClient, DLPClientProtocol):
    """DLP Adapter (native API): Mask (D01) и Restore (D02). Карта замен Routing не выдаётся."""

    service_name = "dlp"

    def __init__(
        self,
        base_url: str,
        service_token: str = "",
        *,
        mask_timeout_seconds: float = 10.0,
        restore_timeout_seconds: float = 10.0,
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        **options: Any,
    ) -> None:
        options.setdefault("timeout_seconds", max(mask_timeout_seconds, restore_timeout_seconds))
        super().__init__(base_url, service_token, **options)
        self._mask_timeout = mask_timeout_seconds
        self._restore_timeout = restore_timeout_seconds
        self._now = now

    async def mask(self, body: MaskRequest, *, trace_id: str) -> MaskResultDTO:
        budget = min(self._mask_timeout, (body.deadline_at - self._now()).total_seconds())
        if budget <= 0:
            raise ClientTransportError(self.service_name, "timeout", definitely_not_sent=True, is_timeout=True)
        resp = await self._send(
            "POST", "/internal/v1/dlp/mask", trace_id=trace_id, body=body, timeout_seconds=budget
        )
        return self._parse(resp, MaskResultDTO)

    async def restore(self, body: RestoreRequest, *, trace_id: str) -> RestoreResultDTO:
        resp = await self._send(
            "POST",
            "/internal/v1/dlp/restore",
            trace_id=trace_id,
            body=body,
            timeout_seconds=self._restore_timeout,
        )
        return self._parse(resp, RestoreResultDTO)
