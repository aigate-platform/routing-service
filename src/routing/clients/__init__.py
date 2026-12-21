"""Downstream client protocols, errors, stubs, and HTTPX adapters."""

from routing.clients.interfaces import (
    BackendClientProtocol,
    ClientError,
    ClientHttpError,
    ClientTransportError,
    DLPClientProtocol,
    FileClientProtocol,
    FileTextPollResult,
    LLMClientProtocol,
    MLClientProtocol,
)
from routing.clients.stubs import (
    StubBackendClient,
    StubDLPClient,
    StubFileClient,
    StubLLMClient,
    StubMLClient,
)

__all__ = [
    "BackendClientProtocol",
    "ClientError",
    "ClientHttpError",
    "ClientTransportError",
    "DLPClientProtocol",
    "FileClientProtocol",
    "FileTextPollResult",
    "LLMClientProtocol",
    "MLClientProtocol",
    "StubBackendClient",
    "StubDLPClient",
    "StubFileClient",
    "StubLLMClient",
    "StubMLClient",
]
