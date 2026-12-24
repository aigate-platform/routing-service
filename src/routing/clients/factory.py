"""Выбор реализаций File / ML / DLP по конфигурации.

Оркестратор знает только протоколы из `clients.interfaces`; мок на реальный клиент меняется
переменной окружения, без правок в сборке контекста и Mask/Restore.

FILE_CLIENT_MODE, ML_CLIENT_MODE: auto | http | mock | stub
DLP_MODE:                         auto | native | interop | mock | stub

`auto` — реальный клиент, если задан адрес, иначе заглушка (любой вызов — ошибка).
Чужой DLP (`interop`) и моки включаются только явно; при `APP_ENV=production` моки запрещены.
Если для выбранного режима не задан адрес, сервис не стартует, а не переключается молча.
"""

from __future__ import annotations

from typing import Any

from routing.clients.downstream_http import HttpDLPClient, HttpFileClient, HttpMLClient
from routing.clients.interfaces import DLPClientProtocol, FileClientProtocol, MLClientProtocol
from routing.clients.stubs import StubDLPClient, StubFileClient, StubMLClient
from routing.config.settings import RoutingSettings


def _resolve(settings: RoutingSettings, name: str, mode: str, base_url: str, *, real: tuple[str, ...]) -> str:
    if mode == "auto":
        return real[0] if base_url else "stub"
    if mode not in (*real, "mock", "stub"):
        raise ValueError(f"{name}: unknown mode {mode!r}")
    if mode in real and not base_url:
        raise ValueError(f"{name}={mode} requires a base URL")
    if mode == "mock" and settings.app_env == "production":
        raise ValueError(f"{name}=mock is forbidden in production")
    return mode


def _http_options(settings: RoutingSettings, timeout_seconds: float) -> dict[str, Any]:
    return {
        "timeout_seconds": timeout_seconds,
        "connect_timeout_seconds": settings.timeouts.connect,
        "verify": settings.tls_ca_file or True,
    }


def build_file_client(settings: RoutingSettings) -> FileClientProtocol:
    mode = _resolve(settings, "FILE_CLIENT_MODE", settings.file_client_mode, settings.file_base_url, real=("http",))
    if mode == "http":
        return HttpFileClient(
            settings.file_base_url,
            settings.file_service_token,
            **_http_options(settings, settings.timeouts.internal_http),
        )
    if mode == "mock":
        from routing.mocks import MockFileService

        return MockFileService()
    return StubFileClient()


def build_ml_client(settings: RoutingSettings) -> MLClientProtocol:
    mode = _resolve(settings, "ML_CLIENT_MODE", settings.ml_client_mode, settings.ml_base_url, real=("http",))
    if mode == "http":
        return HttpMLClient(
            settings.ml_base_url,
            settings.ml_service_token,
            **_http_options(settings, max(settings.timeouts.rag, settings.timeouts.compression)),
        )
    if mode == "mock":
        from routing.mocks import MockMLService

        return MockMLService()
    return StubMLClient()


def build_dlp_client(settings: RoutingSettings) -> DLPClientProtocol:
    interop = settings.dlp_mode == "interop"
    base_url = settings.dlp_interop_base_url if interop else settings.dlp_base_url
    mode = _resolve(settings, "DLP_MODE", settings.dlp_mode, base_url, real=("native", "interop"))
    if mode == "native":
        return HttpDLPClient(
            settings.dlp_base_url,
            settings.dlp_service_token,
            **_http_options(settings, max(settings.timeouts.mask, settings.timeouts.restore)),
        )
    if mode == "interop":
        from routing.interop import InteropDLPClient

        return InteropDLPClient(
            settings.dlp_interop_base_url,
            settings.dlp_interop_service_token,
            total_timeout_seconds=settings.dlp_interop_timeout,
            poll_interval_seconds=settings.dlp_interop_poll_interval,
            **_http_options(settings, settings.timeouts.mask),
        )
    if mode == "mock":
        from routing.mocks import MockDLPService

        return MockDLPService()
    return StubDLPClient()
