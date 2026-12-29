"""HTTP-клиенты File / ML / DLP: пути и заголовки по OpenAPI, 200/202, ошибки, 0 повторов, строгий разбор."""

from __future__ import annotations

import asyncio
import json
import traceback
from datetime import datetime, timezone

import httpx
import pytest

from routing.clients import (
    ClientHttpError,
    ClientTransportError,
    HttpDLPClient,
    HttpFileClient,
    HttpMLClient,
)
from routing.contracts.dto import (
    CompressionConfigDTO,
    CompressionMode,
    CompressRequest,
    DlpStatsDTO,
    FileInfoDTO,
    FilePrepareRequest,
    FragmentDTO,
    IndexStatusKind,
    MaskRequest,
    MaskResultDTO,
    RagSearchRequest,
    ReadSourcePurpose,
    ReadSourceRequest,
    RestoreRequest,
    ScopeDTO,
    ScopeKind,
    SkillsReadRequest,
    SourceKind,
    SourceRefDTO,
    SourceSegmentDTO,
    SourceTextDTO,
    TextStageKind,
    TextStatusKind,
)

SCOPE = ScopeDTO(kind=ScopeKind.PERSONAL, chat_id="chat-1")
NOW = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
DEADLINE = datetime(2026, 12, 20, 12, 10, tzinfo=timezone.utc)
IDS = {"request_id": "req-1", "execution_id": "exe-1", "trace_id": "tr-1"}


class Recorder:
    """MockTransport, который запоминает запросы и отдаёт заготовленные ответы по порядку."""

    def __init__(self, *responses: httpx.Response | Exception) -> None:
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        nxt = self.responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)

    def body(self, idx: int = 0) -> dict:
        return json.loads(self.requests[idx].content)


def _json(status: int, dto_or_dict) -> httpx.Response:  # type: ignore[no-untyped-def]
    data = dto_or_dict.model_dump(mode="json", exclude_none=True) if hasattr(dto_or_dict, "model_dump") else dto_or_dict
    return httpx.Response(status, json=data)


def _source_text(text: str = "Текст договора") -> SourceTextDTO:
    return SourceTextDTO(
        source=SourceRefDTO(kind=SourceKind.FILE, source_id="f-1", version="v1", chat_id="chat-1"),
        scope=SCOPE,
        segments=[SourceSegmentDTO(text=text)],
    )


def _file_info(status: TextStatusKind) -> FileInfoDTO:
    return FileInfoDTO(
        file_id="f-1",
        filename="contract.pdf",
        size_bytes=10,
        media_type="application/pdf",
        scope=SCOPE,
        text_status=status,
        index_status=IndexStatusKind.NOT_STARTED,
        text_stage=TextStageKind.EXTRACTING if status == TextStatusKind.PROCESSING else None,
    )


def _assert_headers(req: httpx.Request, *, with_execution: bool) -> None:
    assert req.headers["X-Trace-Id"] == "tr-1"
    assert req.headers["Authorization"] == "Bearer svc-token"
    if with_execution:
        assert req.headers["X-Request-Id"] == "req-1"
        assert req.headers["X-Execution-Id"] == "exe-1"
    else:
        assert "X-Request-Id" not in req.headers and "X-Execution-Id" not in req.headers


# --- File Service ---------------------------------------------------------------------------


async def test_file_read_skills_preserves_order_and_headers() -> None:
    rec = Recorder(_json(200, {"items": [{"skill_id": "s-2", "name": "B", "text": "b"}, {"skill_id": "s-1", "name": "A", "text": "a"}]}))
    client = HttpFileClient("http://file.test/", "svc-token", transport=rec.transport)
    resp = await client.read_skills(SkillsReadRequest(skill_ids=["s-2", "s-1"]), **IDS)
    req = rec.requests[0]
    assert (req.method, req.url.path) == ("POST", "/internal/v1/skills/read")
    _assert_headers(req, with_execution=True)
    assert rec.body() == {"skill_ids": ["s-2", "s-1"]}
    assert [s.skill_id for s in resp.items] == ["s-2", "s-1"]


async def test_file_prepare_accepts_200_and_202() -> None:
    rec = Recorder(_json(200, _file_info(TextStatusKind.READY)), _json(202, _file_info(TextStatusKind.QUEUED)))
    client = HttpFileClient("http://file.test", "svc-token", transport=rec.transport)
    ready = await client.prepare_file("f-1", FilePrepareRequest(scope=SCOPE), **IDS)
    queued = await client.prepare_file("f-1", FilePrepareRequest(scope=SCOPE), **IDS)
    assert rec.requests[0].url.path == "/internal/v1/files/f-1/prepare"
    assert rec.body() == {"scope": {"kind": "personal", "chat_id": "chat-1"}}
    assert ready.text_status == TextStatusKind.READY and queued.text_status == TextStatusKind.QUEUED


async def test_file_text_200_ready_and_202_pending() -> None:
    rec = Recorder(_json(202, _file_info(TextStatusKind.PROCESSING)), _json(200, _source_text()))
    client = HttpFileClient("http://file.test", "svc-token", transport=rec.transport)
    pending = await client.get_file_text("f-1", **IDS)
    ready = await client.get_file_text("f-1", **IDS)
    assert rec.requests[0].method == "GET" and rec.requests[0].url.path == "/internal/v1/files/f-1/text"
    _assert_headers(rec.requests[0], with_execution=True)
    assert not pending.ready and pending.file_info and pending.file_info.text_stage == TextStageKind.EXTRACTING
    assert ready.ready and ready.source_text and ready.source_text.segments[0].text == "Текст договора"


async def test_file_text_409_failed_raises_structured_error() -> None:
    rec = Recorder(httpx.Response(409, json={"code": "EXTRACTION_FAILED", "message": "failed", "trace_id": "tr-1"}))
    client = HttpFileClient("http://file.test", "svc-token", transport=rec.transport)
    with pytest.raises(ClientHttpError) as err:
        await client.get_file_text("f-1", **IDS)
    assert (err.value.service, err.value.status_code, err.value.code) == ("file", 409, "EXTRACTION_FAILED")


async def test_file_read_source_uses_only_trace_header() -> None:
    rec = Recorder(_json(200, _source_text()))
    client = HttpFileClient("http://file.test", "svc-token", transport=rec.transport)
    body = ReadSourceRequest(source_id="f-1", version="v1", purpose=ReadSourcePurpose.RETRIEVAL, request_id="req-1", execution_id="exe-1")
    await client.read_source_file(body, trace_id="tr-1")
    assert rec.requests[0].url.path == "/internal/v1/sources/files/read"
    _assert_headers(rec.requests[0], with_execution=False)
    assert rec.body()["purpose"] == "retrieval"


# --- ML Service -----------------------------------------------------------------------------


async def test_ml_rag_search_and_compress() -> None:
    rag = {"fragments": [{"id": "r-1", "text": "справка", "source": {"kind": "file", "source_id": "kb-1", "version": "v1"}}]}
    rec = Recorder(_json(200, rag), _json(200, {"fragments": [{"id": "hist-0", "text": "сжато"}]}))
    client = HttpMLClient("http://ml.test", "svc-token", transport=rec.transport)
    found = await client.rag_search(RagSearchRequest(query="q", scope=SCOPE, max_fragments=3, max_tokens=100), **IDS)
    comp = await client.compress(
        CompressRequest(fragments=[FragmentDTO(id="hist-0", text="длинно")], config=CompressionConfigDTO(enabled=True, mode=CompressionMode.GENTLE)),
        **IDS,
    )
    assert [r.url.path for r in rec.requests] == ["/internal/v1/rag/search", "/internal/v1/compress"]
    for r in rec.requests:
        _assert_headers(r, with_execution=True)
    assert "exclude_source_ids" not in rec.body(0)  # None не отправляется
    assert found.fragments[0].id == "r-1" and comp.fragments[0].text == "сжато"


# --- DLP Adapter ----------------------------------------------------------------------------


def _mask_result(**overrides) -> MaskResultDTO:  # type: ignore[no-untyped-def]
    base = dict(
        request_id="req-1",
        check_id="chk-1",
        masking_id="mask-1",
        fragments=[FragmentDTO(id="q-1", text="Пишите на <EMAIL_1>")],
        statistics=DlpStatsDTO(replacement_count=1, triggered_rule_ids=["email"]),
        expires_at=DEADLINE,
    )
    base.update(overrides)
    return MaskResultDTO(**base)


async def test_dlp_mask_and_restore_paths_bodies_and_headers() -> None:
    restore = {"request_id": "req-1", "check_id": "chk-1", "text": "Пишите на a@b.ru", "restored_count": 1, "incomplete": False}
    rec = Recorder(_json(200, _mask_result()), _json(200, restore))
    client = HttpDLPClient("http://dlp.test", "svc-token", transport=rec.transport, now=lambda: NOW)
    masked = await client.mask(
        MaskRequest(request_id="req-1", check_id="chk-1", fragments=[FragmentDTO(id="q-1", text="Пишите на a@b.ru")], deadline_at=DEADLINE),
        trace_id="tr-1",
    )
    restored = await client.restore(
        RestoreRequest(request_id="req-1", check_id="chk-1", masking_id="mask-1", text="Пишите на <EMAIL_1>"), trace_id="tr-1"
    )
    assert [r.url.path for r in rec.requests] == ["/internal/v1/dlp/mask", "/internal/v1/dlp/restore"]
    for r in rec.requests:
        _assert_headers(r, with_execution=False)
    assert rec.body(0)["fragments"] == [{"id": "q-1", "text": "Пишите на a@b.ru"}]
    assert rec.body(0)["deadline_at"].startswith("2026-12-20T12:10:00")
    assert masked.masking_id == "mask-1" and restored.restored_count == 1


async def test_dlp_response_with_extra_field_is_contract_violation() -> None:
    """Карта замен не должна приходить в Routing: лишнее поле в ответе = нарушение контракта."""
    payload = _mask_result().model_dump(mode="json")
    payload["map"] = {"<EMAIL_1>": "a@b.ru"}
    rec = Recorder(httpx.Response(200, json=payload))
    client = HttpDLPClient("http://dlp.test", transport=rec.transport, now=lambda: NOW)
    with pytest.raises(ClientHttpError) as err:
        await client.mask(MaskRequest(request_id="req-1", check_id="chk-1", fragments=[FragmentDTO(id="q-1", text="x")], deadline_at=DEADLINE), trace_id="tr-1")
    assert err.value.code == "CONTRACT_VIOLATION"
    assert "Authorization" not in rec.requests[0].headers  # без токена заголовок не ставится


async def test_transport_errors_are_classified_and_never_retried() -> None:
    req = httpx.Request("POST", "http://dlp.test/internal/v1/dlp/mask")
    rec = Recorder(httpx.ConnectError("refused", request=req), httpx.ReadTimeout("slow", request=req), httpx.Response(503, text="down"))
    client = HttpDLPClient("http://dlp.test", "svc-token", transport=rec.transport, now=lambda: NOW)
    body = MaskRequest(request_id="req-1", check_id="chk-1", fragments=[FragmentDTO(id="q-1", text="x")], deadline_at=DEADLINE)

    with pytest.raises(ClientTransportError) as e1:
        await client.mask(body, trace_id="tr-1")
    assert e1.value.definitely_not_sent and e1.value.service == "dlp"
    with pytest.raises(ClientTransportError) as e2:
        await client.mask(body, trace_id="tr-1")
    assert e2.value.is_timeout
    with pytest.raises(ClientHttpError) as e3:
        await client.mask(body, trace_id="tr-1")
    assert (e3.value.status_code, e3.value.code) == (503, "HTTP_503")  # тело не JSON — код по статусу
    assert len(rec.requests) == 3  # ровно по одному запросу на вызов, без повторов


# --- таймауты и утечки ----------------------------------------------------------------------


async def test_mask_after_deadline_sends_nothing() -> None:
    rec = Recorder()
    dlp = HttpDLPClient("http://dlp.test", transport=httpx.MockTransport(rec), now=lambda: DEADLINE)
    with pytest.raises(ClientTransportError) as err:
        await dlp.mask(
            MaskRequest(request_id="r", check_id="c", fragments=[FragmentDTO(id="f", text="x")], deadline_at=DEADLINE),
            trace_id="tr-1",
        )
    assert err.value.is_timeout and err.value.definitely_not_sent and rec.requests == []


async def test_each_ml_operation_has_its_own_total_timeout() -> None:
    async def slow(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.2)
        return httpx.Response(200, json={"fragments": [{"id": "f", "text": "x"}]})

    ml = HttpMLClient(
        "http://ml.test", rag_timeout_seconds=0.02, compress_timeout_seconds=5, transport=httpx.MockTransport(slow)
    )
    with pytest.raises(ClientTransportError) as err:
        await ml.rag_search(RagSearchRequest(query="q", scope=SCOPE, max_fragments=1, max_tokens=10), **IDS)
    assert err.value.is_timeout
    config = CompressionConfigDTO(enabled=True, mode=CompressionMode.GENTLE)
    res = await ml.compress(CompressRequest(fragments=[FragmentDTO(id="f", text="x")], config=config), **IDS)
    assert res.fragments[0].text == "x"


async def test_contract_violation_traceback_has_no_response_text() -> None:
    rec = Recorder(httpx.Response(200, json={"fragments": [{"id": "f", "text": 5, "secret": "ivan@example.com"}]}))
    ml = HttpMLClient("http://ml.test", transport=httpx.MockTransport(rec))
    config = CompressionConfigDTO(enabled=True, mode=CompressionMode.GENTLE)
    with pytest.raises(ClientHttpError) as err:
        await ml.compress(CompressRequest(fragments=[FragmentDTO(id="f", text="x")], config=config), **IDS)
    assert err.value.code == "CONTRACT_VIOLATION"
    assert "ivan@example.com" not in "".join(traceback.format_exception(err.value))
