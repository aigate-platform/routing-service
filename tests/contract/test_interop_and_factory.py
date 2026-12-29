"""Клиент DLP Interop v1.0 (R06) и выбор реализаций через конфигурацию."""

from __future__ import annotations

import json
import ssl
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from routing.clients import HttpDLPClient, HttpFileClient, HttpMLClient, StubDLPClient, StubFileClient
from routing.clients.factory import build_dlp_client, build_file_client, build_ml_client, tls_verify
from routing.clients.interfaces import ClientHttpError, ClientTransportError
from routing.config.settings import RoutingSettings, load_settings
from routing.contracts.dto import FragmentDTO, MaskRequest, RestoreRequest
from routing.interop import InteropDLPClient
from routing.mocks import MockDLPService, MockFileService, MockInteropPeer, MockMLService

NOW = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)


def _client(transport: httpx.MockTransport, **options) -> InteropDLPClient:  # type: ignore[no-untyped-def]
    opts = {"poll_interval_seconds": 0, "total_timeout_seconds": 2, "now": lambda: NOW, **options}
    return InteropDLPClient("http://peer.test", "peer-token", transport=transport, **opts)


def _body(*texts: str, check_id: str = "chk-1", deadline: datetime = NOW + timedelta(minutes=5)) -> MaskRequest:
    fragments = [FragmentDTO(id=f"f{i}", text=t) for i, t in enumerate(texts)]
    return MaskRequest(request_id="req-1", check_id=check_id, fragments=fragments, deadline_at=deadline)


async def test_sync_request_shape_and_result() -> None:
    peer = MockInteropPeer()
    res = await _client(peer.transport).mask(_body("a@b.ru и a@b.ru", "c@d.ru"), trace_id="tr-1")
    assert [(r.method, r.url.path) for r in peer.requests] == [("GET", "/health/ready"), ("POST", "/interop/v1/check")]
    assert json.loads(peer.requests[1].content) == {
        "request_id": "chk-1",  # ID проверки, а не генерации; полей нашего D01 (deadline_at) нет
        "fragments": [{"id": "f0", "text": "a@b.ru и a@b.ru"}, {"id": "f1", "text": "c@d.ru"}],
    }
    assert peer.requests[1].headers["Authorization"] == "Bearer peer-token"
    assert [f.text for f in res.fragments] == ["[[peer-email-1]] и [[peer-email-1]]", "[[peer-email-2]]"]
    assert (res.request_id, res.check_id, res.statistics.replacement_count) == ("req-1", "chk-1", 3)


async def test_async_polls_until_done_without_rescan() -> None:
    peer = MockInteropPeer(asynchronous=True, polls_until_done=3)
    res = await _client(peer.transport).mask(_body("a@b.ru"), trace_id="tr-1")
    assert res.fragments[0].text == "[[peer-email-1]]"
    assert [r.method for r in peer.requests] == ["GET", "POST", "GET", "GET", "GET"]
    assert peer.scans == 1


async def test_same_id_is_idempotent_and_changed_text_conflicts() -> None:
    peer = MockInteropPeer()
    client = _client(peer.transport)
    first = await client.mask(_body("a@b.ru"), trace_id="tr-1")
    assert await client.mask(_body("a@b.ru"), trace_id="tr-1") == first
    assert peer.scans == 1
    with pytest.raises(ClientHttpError) as err:
        await client.mask(_body("другой текст"), trace_id="tr-1")
    assert (err.value.status_code, err.value.code) == (409, "REQUEST_ID_CONFLICT")


async def test_polling_stops_on_timeout() -> None:
    peer = MockInteropPeer(asynchronous=True, polls_until_done=10**9)
    client = _client(peer.transport, poll_interval_seconds=0.01, total_timeout_seconds=0.1)
    with pytest.raises(ClientTransportError) as err:
        await client.mask(_body("x"), trace_id="tr-1")
    assert err.value.is_timeout


async def test_expired_deadline_sends_nothing() -> None:
    peer = MockInteropPeer()
    with pytest.raises(ClientTransportError):
        await _client(peer.transport).mask(_body("x", deadline=NOW), trace_id="tr-1")
    assert peer.requests == []


async def test_text_is_not_sent_to_unready_peer() -> None:
    peer = MockInteropPeer()
    peer.ready = False
    with pytest.raises(ClientHttpError):
        await _client(peer.transport).mask(_body("a@b.ru"), trace_id="tr-1")
    assert [r.url.path for r in peer.requests] == ["/health/ready"]


async def test_allow_must_return_original_text() -> None:
    peer = MockInteropPeer()
    peer.override = {"verdict": "allow", "fragments": [{"id": "f0", "text": "подменено"}]}
    with pytest.raises(ClientHttpError) as err:
        await _client(peer.transport).mask(_body("исходный"), trace_id="tr-1")
    assert err.value.code == "DLP_INCOMPLETE_RESULT"


async def test_peer_error_text_is_not_kept() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health/ready":
            return httpx.Response(200)
        return httpx.Response(500, json={"error": {"code": "bad a@b.ru", "message": "secret a@b.ru"}})

    with pytest.raises(ClientHttpError) as err:
        await _client(httpx.MockTransport(handler)).mask(_body("a@b.ru"), trace_id="tr-1")
    assert err.value.code == "HTTP_500"
    assert "a@b.ru" not in str(err.value) + err.value.error_message


@pytest.mark.parametrize(("text", "incomplete"), [("a@b.ru", True), ("без данных", False)])
async def test_restore_never_guesses(text: str, incomplete: bool) -> None:
    peer = MockInteropPeer()
    client = _client(peer.transport)
    masked = await client.mask(_body(text), trace_id="tr-1")
    sent = len(peer.requests)
    res = await client.restore(
        RestoreRequest(request_id="req-1", check_id="chk-1", masking_id=masked.masking_id, text="ответ"), trace_id="tr-1"
    )
    assert (res.text, res.incomplete, res.restored_count) == ("ответ", incomplete, 0)
    assert len(peer.requests) == sent


# --- фабрика ---------------------------------------------------------------------------------


def test_factory_auto_uses_url_or_stub() -> None:
    empty = RoutingSettings()
    assert isinstance(build_file_client(empty), StubFileClient) and isinstance(build_dlp_client(empty), StubDLPClient)
    full = RoutingSettings(file_base_url="http://f", ml_base_url="http://m", dlp_base_url="http://d")
    assert isinstance(build_file_client(full), HttpFileClient)
    assert isinstance(build_ml_client(full), HttpMLClient)
    assert isinstance(build_dlp_client(full), HttpDLPClient)


def test_factory_mocks_are_explicit_and_forbidden_in_production() -> None:
    modes = {"file_client_mode": "mock", "ml_client_mode": "mock", "dlp_mode": "mock"}
    dev = RoutingSettings(**modes)
    assert isinstance(build_file_client(dev), MockFileService)
    assert isinstance(build_ml_client(dev), MockMLService)
    assert isinstance(build_dlp_client(dev), MockDLPService)
    prod = RoutingSettings(app_env="production", **modes)
    for build in (build_file_client, build_ml_client, build_dlp_client):
        with pytest.raises(ValueError):
            build(prod)


def test_factory_interop_is_explicit_and_never_falls_back() -> None:
    # Адрес чужого DLP сам по себе режим не включает
    assert isinstance(build_dlp_client(RoutingSettings(dlp_interop_base_url="http://p")), StubDLPClient)
    env = {"DLP_MODE": "interop", "DLP_INTEROP_BASE_URL": "http://p", "DLP_BASE_URL": "http://d"}
    assert isinstance(build_dlp_client(load_settings(env)), InteropDLPClient)
    for bad in ({"dlp_mode": "interop", "dlp_base_url": "http://d"}, {"dlp_mode": "native"}, {"dlp_mode": "oops"}):
        with pytest.raises(ValueError):
            build_dlp_client(RoutingSettings(**bad))


def test_tls_verification_is_always_on() -> None:
    assert tls_verify(RoutingSettings()) is True
    for half in ({"tls_cert_file": "c.pem"}, {"tls_key_file": "k.pem"}):
        with pytest.raises(ValueError):
            tls_verify(RoutingSettings(**half))


def test_client_certificate_is_loaded_for_mtls(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded: list[tuple[str, str]] = []
    monkeypatch.setattr(ssl.SSLContext, "load_cert_chain", lambda self, cert, key: loaded.append((cert, key)))
    context = tls_verify(RoutingSettings(tls_cert_file="c.pem", tls_key_file="k.pem"))
    assert isinstance(context, ssl.SSLContext) and loaded == [("c.pem", "k.pem")]
    assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname
