"""Concrete HTTPX client for Backend internal API (zero automatic retries, strict headers)."""

from __future__ import annotations

from typing import Any, TypeVar

import httpx
from pydantic import BaseModel

from routing.clients.interfaces import (
    BackendClientProtocol,
    ClientHttpError,
    ClientTransportError,
)
from routing.contracts.dto import (
    AccessCheckRequest,
    AccessResultDTO,
    AckDTO,
    ClaimRequest,
    ClaimResponse,
    DispatchObservationRequest,
    DispatchRequest,
    DispatchResponse,
    DlpEventRequest,
    FinalizeRequest,
    FinalizeResponse,
    ModelAvailabilityRequest,
    ModelConnectionDTO,
    QuotaCheckRequest,
    QuotaResultDTO,
    RequestContextDTO,
    SettingsDTO,
    StageUpdateRequest,
)

TModel = TypeVar("TModel", bound=BaseModel)


class HttpBackendClient(BackendClientProtocol):
    """HTTPX implementation of BackendClientProtocol aligned with backend.yaml."""

    def __init__(
        self,
        base_url: str,
        service_token: str,
        *,
        timeout_seconds: float = 10.0,
        connect_timeout_seconds: float = 3.0,
        verify: bool | str = True,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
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

    async def _request(
        self,
        method: str,
        path: str,
        response_model: type[TModel],
        *,
        trace_id: str,
        request_id: str | None = None,
        execution_id: str | None = None,
        body: BaseModel | None = None,
    ) -> TModel:
        headers: dict[str, str] = {"X-Trace-Id": trace_id}
        if request_id is not None:
            headers["X-Request-Id"] = request_id
        if execution_id is not None:
            headers["X-Execution-Id"] = execution_id

        json_payload: Any = body.model_dump(mode="json", exclude_none=True) if body is not None else None
        try:
            resp = await self._client.request(method, path, headers=headers, json=json_payload)
        except httpx.ConnectError as exc:
            raise ClientTransportError("backend", str(exc), definitely_not_sent=True) from exc
        except httpx.TimeoutException as exc:
            raise ClientTransportError("backend", "timeout", is_timeout=True) from exc
        except httpx.HTTPError as exc:
            raise ClientTransportError("backend", str(exc)) from exc

        if resp.status_code >= 400:
            code = f"HTTP_{resp.status_code}"
            msg = "Backend error"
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
            raise ClientHttpError("backend", resp.status_code, code, msg, trace_id=resp_trace, details=details)

        return response_model.model_validate(resp.json())

    async def claim_request(self, request_id: str, body: ClaimRequest, *, trace_id: str) -> ClaimResponse:
        return await self._request(
            "POST",
            f"/internal/v1/requests/{request_id}/claim",
            ClaimResponse,
            trace_id=trace_id,
            body=body,
        )

    async def get_request_context(
        self, request_id: str, *, execution_id: str, trace_id: str
    ) -> RequestContextDTO:
        return await self._request(
            "GET",
            f"/internal/v1/requests/{request_id}/context",
            RequestContextDTO,
            trace_id=trace_id,
            request_id=request_id,
            execution_id=execution_id,
        )

    async def update_stage(
        self, request_id: str, body: StageUpdateRequest, *, execution_id: str, trace_id: str
    ) -> AckDTO:
        return await self._request(
            "PATCH",
            f"/internal/v1/requests/{request_id}/stage",
            AckDTO,
            trace_id=trace_id,
            request_id=request_id,
            execution_id=execution_id,
            body=body,
        )

    async def check_access(self, body: AccessCheckRequest, *, trace_id: str) -> AccessResultDTO:
        return await self._request(
            "POST",
            "/internal/v1/access/check",
            AccessResultDTO,
            trace_id=trace_id,
            body=body,
        )

    async def check_quota(
        self, body: QuotaCheckRequest, *, execution_id: str, trace_id: str
    ) -> QuotaResultDTO:
        return await self._request(
            "POST",
            "/internal/v1/quotas/check",
            QuotaResultDTO,
            trace_id=trace_id,
            request_id=body.request_id,
            execution_id=execution_id,
            body=body,
        )

    async def reserve_quota(
        self, body: QuotaCheckRequest, *, execution_id: str, trace_id: str
    ) -> QuotaResultDTO:
        return await self._request(
            "POST",
            "/internal/v1/quotas/reserve",
            QuotaResultDTO,
            trace_id=trace_id,
            request_id=body.request_id,
            execution_id=execution_id,
            body=body,
        )

    async def record_dlp_event(
        self, request_id: str, body: DlpEventRequest, *, execution_id: str, trace_id: str
    ) -> AckDTO:
        return await self._request(
            "POST",
            f"/internal/v1/requests/{request_id}/dlp-events",
            AckDTO,
            trace_id=trace_id,
            request_id=request_id,
            execution_id=execution_id,
            body=body,
        )

    async def authorize_dispatch(
        self, request_id: str, body: DispatchRequest, *, execution_id: str, trace_id: str
    ) -> DispatchResponse:
        return await self._request(
            "POST",
            f"/internal/v1/requests/{request_id}/dispatch",
            DispatchResponse,
            trace_id=trace_id,
            request_id=request_id,
            execution_id=execution_id,
            body=body,
        )

    async def record_dispatch_observation(
        self, request_id: str, body: DispatchObservationRequest, *, execution_id: str, trace_id: str
    ) -> AckDTO:
        return await self._request(
            "POST",
            f"/internal/v1/requests/{request_id}/dispatch-observation",
            AckDTO,
            trace_id=trace_id,
            request_id=request_id,
            execution_id=execution_id,
            body=body,
        )

    async def finalize_request(
        self, request_id: str, body: FinalizeRequest, *, execution_id: str, trace_id: str
    ) -> FinalizeResponse:
        return await self._request(
            "POST",
            f"/internal/v1/requests/{request_id}/finalize",
            FinalizeResponse,
            trace_id=trace_id,
            request_id=request_id,
            execution_id=execution_id,
            body=body,
        )

    async def get_settings(self, *, trace_id: str) -> SettingsDTO:
        return await self._request("GET", "/internal/v1/settings", SettingsDTO, trace_id=trace_id)

    async def get_model_connection(
        self,
        model_id: str,
        *,
        trace_id: str,
        request_id: str | None = None,
        execution_id: str | None = None,
    ) -> ModelConnectionDTO:
        if (request_id is None) != (execution_id is None):
            raise ValueError("X-Request-Id and X-Execution-Id must either both be provided or both omitted")
        return await self._request(
            "GET",
            f"/internal/v1/models/{model_id}/connection",
            ModelConnectionDTO,
            trace_id=trace_id,
            request_id=request_id,
            execution_id=execution_id,
        )

    async def report_model_availability(
        self, model_id: str, body: ModelAvailabilityRequest, *, trace_id: str
    ) -> AckDTO:
        return await self._request(
            "POST",
            f"/internal/v1/models/{model_id}/availability",
            AckDTO,
            trace_id=trace_id,
            body=body,
        )
