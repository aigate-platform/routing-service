"""Мок DLP другой команды по профилю Interop v1.0: HTTP-обработчик для `httpx.MockTransport`."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


class MockInteropPeer:
    """Синхронный (200) или асинхронный (202 + GET) чужой DLP с управляемыми отказами."""

    def __init__(self, *, asynchronous: bool = False, polls_until_done: int = 2) -> None:
        self.asynchronous = asynchronous
        self.polls_until_done = polls_until_done
        self.ready = True
        self.block = False
        self.fail = False
        self.override: dict[str, Any] = {}  # подмена полей результата для негативных проверок
        self.requests: list[httpx.Request] = []
        self.scans = 0
        self._inputs: dict[str, Any] = {}
        self._results: dict[str, dict[str, Any]] = {}
        self._polls: dict[str, int] = {}

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path == "/health/ready":
            return httpx.Response(200 if self.ready else 503)
        if request.method == "POST":
            return self._create(json.loads(request.content))
        return self._poll(request.url.path.rsplit("/", 1)[-1])

    def _create(self, body: dict[str, Any]) -> httpx.Response:
        rid = body["request_id"]
        if rid in self._inputs and self._inputs[rid] != body["fragments"]:
            return httpx.Response(409, json=self._error(rid, "REQUEST_ID_CONFLICT"))
        if rid not in self._inputs:
            self._inputs[rid] = body["fragments"]
            self._results[rid] = self._scan(rid, body["fragments"])
            self._polls[rid] = 0
        if self.asynchronous:
            return httpx.Response(202, json={"request_id": rid, "status": "pending"})
        result = self._results[rid]
        return httpx.Response(503 if result["status"] == "failed" else 200, json=result)

    def _poll(self, rid: str) -> httpx.Response:
        if rid not in self._results:
            return httpx.Response(404, json=self._error(rid, "NOT_FOUND"))
        self._polls[rid] += 1
        if self._polls[rid] < self.polls_until_done:
            return httpx.Response(200, json={"request_id": rid, "status": "pending"})
        return httpx.Response(200, json=self._results[rid])

    def _scan(self, rid: str, fragments: list[dict[str, str]]) -> dict[str, Any]:
        self.scans += 1
        if self.fail:
            return self._error(rid, "DLP_UNAVAILABLE")
        labels: dict[str, str] = {}
        count = 0

        def _sub(match: re.Match[str]) -> str:
            nonlocal count
            count += 1
            return labels.setdefault(match.group(0), f"[[peer-email-{len(labels) + 1}]]")

        masked = [{"id": f["id"], "text": _EMAIL_RE.sub(_sub, f["text"])} for f in fragments]
        verdict = "block" if self.block else ("mask" if count else "allow")
        return {
            "request_id": rid,
            "status": "done",
            "verdict": verdict,
            "fragments": [] if self.block else masked,
            "incident": {"detected": count > 0, "entity_counts": {"email": count} if count else {}},
            "engine_version": "peer-1.0",  # неизвестное поле: клиент обязан его игнорировать
            **self.override,
        }

    @staticmethod
    def _error(rid: str, code: str) -> dict[str, Any]:
        return {"request_id": rid, "status": "failed", "error": {"code": code, "message": "synthetic"}}
