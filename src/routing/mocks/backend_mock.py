"""Reference in-memory Backend mock implementing B05, B09, B10, B11, B12, B13, B14, B15, B18.

Faithfully models Backend's ownership of:
- Idempotency-Key (scoped to actor + chat + canonical payload hash)
- Single active request per chat
- Trusted sender context (actor_id, scope, accepted_at)
- Personal quota ledger anchored to accepted_at (UTC hour/day/week, Monday start)
- Access control (personal owner, project owner/editor/viewer, blocked users, incident read-only)
- Atomic CAS claim, dispatch gate, finalize, and watchdog timeout
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from routing.clients.interfaces import (
    BackendClientProtocol,
    ClientHttpError,
    ClientTransportError,
)
from routing.contracts.dto import (
    AcceptedMessageDTO,
    AccessAction,
    AccessCheckRequest,
    AccessResultDTO,
    AccessSourceDecisionDTO,
    AckDTO,
    CavemanMode,
    ClaimRequest,
    ClaimResponse,
    CompressionConfigDTO,
    CompressionMode,
    DeliveryStatus,
    DispatchObservationRequest,
    DispatchRequest,
    DispatchResponse,
    DlpEventRequest,
    DlpEventStatus,
    ErrorDTO,
    EstimateDTO,
    FileLimitsDTO,
    FinalizeRequest,
    FinalizeResponse,
    FinalizeStatus,
    GenerationJobDTO,
    HistoryMessageDTO,
    MessageSendDTO,
    ModelAvailabilityRequest,
    ModelConnectionDTO,
    ModelDTO,
    QuotaCheckRequest,
    QuotaPeriodDTO,
    QuotaPeriodKind,
    QuotaResultDTO,
    RequestContextDTO,
    RequestStatus,
    ScopeDTO,
    ScopeKind,
    SettingsDTO,
    SourceKind,
    SourceRefDTO,
    StageUpdateRequest,
    UsageDTO,
    WarningDTO,
)
from routing.orchestration.clock import ClockProtocol, SystemClock
from routing.orchestration.errors import RoutingErrorCode
from routing.orchestration.quota import compute_acceptance_periods
from routing.worker.redis_transport import InMemoryQueueTransport


@dataclass
class QuotaBucketState:
    period: QuotaPeriodKind
    period_id: str
    starts_at: datetime
    ends_at: datetime
    limit: int
    used: int = 0
    reserved: int = 0

    @property
    def remaining(self) -> int:
        return max(0, self.limit - self.used - self.reserved)

    def to_dto(self) -> QuotaPeriodDTO:
        return QuotaPeriodDTO(
            period=self.period,
            period_id=self.period_id,
            starts_at=self.starts_at,
            ends_at=self.ends_at,
            limit=self.limit,
            used=self.used,
            reserved=self.reserved,
            remaining=self.remaining,
        )


@dataclass
class ReservationRecord:
    reservation_id: str
    request_id: str
    actor_id: str
    model_id: str
    estimated_tokens: int
    period_keys: dict[QuotaPeriodKind, tuple[str, str, str]]  # kind -> (actor_id, model_id, period_id)
    active: bool = True


class QuotaLedger:
    """Authoritative Backend personal quota store anchored to request `accepted_at`."""

    def __init__(self) -> None:
        # (actor_id, model_id, period_kind) -> limit
        self._limits: dict[tuple[str, str, QuotaPeriodKind], int] = {}
        # (actor_id, model_id, period_id) -> QuotaBucketState
        self._buckets: dict[tuple[str, str, str], QuotaBucketState] = {}
        # request_id -> ReservationRecord
        self._reservations: dict[str, ReservationRecord] = {}

    def set_limits(
        self,
        actor_id: str,
        model_id: str,
        *,
        hour: int,
        day: int,
        week: int,
    ) -> None:
        self._limits[(actor_id, model_id, QuotaPeriodKind.HOUR)] = hour
        self._limits[(actor_id, model_id, QuotaPeriodKind.DAY)] = day
        self._limits[(actor_id, model_id, QuotaPeriodKind.WEEK)] = week
        # Update limit on existing buckets without resetting used or reserved (SC-10 rule 6)
        for (a_id, m_id, _), bucket in self._buckets.items():
            if a_id == actor_id and m_id == model_id:
                bucket.limit = self._limits[(actor_id, model_id, bucket.period)]

    def get_buckets_for_timestamp(
        self,
        actor_id: str,
        model_id: str,
        ts: datetime,
    ) -> list[QuotaBucketState]:
        windows = compute_acceptance_periods(ts)
        result: list[QuotaBucketState] = []
        for kind in (QuotaPeriodKind.HOUR, QuotaPeriodKind.DAY, QuotaPeriodKind.WEEK):
            win = windows[kind]
            key = (actor_id, model_id, win.period_id)
            limit = self._limits.get((actor_id, model_id, kind))
            if limit is None:
                # Missing limit = deny per mvp-settings.json ("missing_limit": "deny")
                return []
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = QuotaBucketState(
                    period=kind,
                    period_id=win.period_id,
                    starts_at=win.starts_at,
                    ends_at=win.ends_at,
                    limit=limit,
                )
                self._buckets[key] = bucket
            result.append(bucket)
        return result

    def check(self, actor_id: str, model_id: str, accepted_at: datetime, estimate: EstimateDTO) -> QuotaResultDTO:
        needed = estimate.input_tokens + estimate.output_tokens
        buckets = self.get_buckets_for_timestamp(actor_id, model_id, accepted_at)
        if not buckets:
            return QuotaResultDTO(eligible=False, periods=[], reason_code="QUOTA_LIMIT_NOT_CONFIGURED")
        for bucket in buckets:
            if bucket.remaining < needed:
                return QuotaResultDTO(
                    eligible=False,
                    periods=[b.to_dto() for b in buckets],
                    reason_code=f"QUOTA_EXCEEDED_{bucket.period.value.upper()}",
                )
        return QuotaResultDTO(eligible=True, periods=[b.to_dto() for b in buckets])

    def reserve(
        self,
        request_id: str,
        actor_id: str,
        model_id: str,
        accepted_at: datetime,
        estimate: EstimateDTO,
    ) -> QuotaResultDTO:
        needed = estimate.input_tokens + estimate.output_tokens
        existing = self._reservations.get(request_id)
        if existing and existing.active and existing.model_id == model_id and existing.estimated_tokens == needed:
            buckets = self.get_buckets_for_timestamp(actor_id, model_id, accepted_at)
            return QuotaResultDTO(
                eligible=True,
                periods=[b.to_dto() for b in buckets],
                reservation_id=existing.reservation_id,
            )

        buckets = self.get_buckets_for_timestamp(actor_id, model_id, accepted_at)
        if not buckets:
            return QuotaResultDTO(eligible=False, periods=[], reason_code="QUOTA_LIMIT_NOT_CONFIGURED")

        # Calculate effective remaining if replacing an existing reserve for the same model
        for bucket in buckets:
            own_reserved = (
                existing.estimated_tokens
                if (existing and existing.active and existing.model_id == model_id)
                else 0
            )
            if bucket.remaining + own_reserved < needed:
                return QuotaResultDTO(
                    eligible=False,
                    periods=[b.to_dto() for b in buckets],
                    reason_code=f"QUOTA_EXCEEDED_{bucket.period.value.upper()}",
                )

        # Release previous reservation only after new one is confirmed eligible (atomic swap)
        if existing and existing.active:
            self.release(request_id)

        res_id = f"res-{uuid.uuid4().hex[:10]}"
        period_keys: dict[QuotaPeriodKind, tuple[str, str, str]] = {}
        for bucket in buckets:
            bucket.reserved += needed
            period_keys[bucket.period] = (actor_id, model_id, bucket.period_id)

        self._reservations[request_id] = ReservationRecord(
            reservation_id=res_id,
            request_id=request_id,
            actor_id=actor_id,
            model_id=model_id,
            estimated_tokens=needed,
            period_keys=period_keys,
            active=True,
        )
        return QuotaResultDTO(
            eligible=True,
            periods=[b.to_dto() for b in buckets],
            reservation_id=res_id,
        )

    def settle(self, request_id: str, actual_tokens: int) -> int:
        """Replace active reservation with actual/estimated usage in original accepted_at periods."""
        rec = self._reservations.get(request_id)
        if rec is None or not rec.active:
            return 0
        for key in rec.period_keys.values():
            bucket = self._buckets[key]
            bucket.reserved = max(0, bucket.reserved - rec.estimated_tokens)
            bucket.used += actual_tokens
        rec.active = False
        return actual_tokens

    def release(self, request_id: str) -> None:
        """Release active reservation on failure with zero personal debit."""
        rec = self._reservations.get(request_id)
        if rec is None or not rec.active:
            return
        for key in rec.period_keys.values():
            bucket = self._buckets[key]
            bucket.reserved = max(0, bucket.reserved - rec.estimated_tokens)
        rec.active = False

    def manual_reset_used(self, actor_id: str, model_id: str, ts: datetime) -> None:
        """Reset `used` for periods covering `ts` WITHOUT clearing active reservations (SC-10 rule 6)."""
        for bucket in self.get_buckets_for_timestamp(actor_id, model_id, ts):
            bucket.used = 0

    def get_reservation(self, request_id: str) -> ReservationRecord | None:
        return self._reservations.get(request_id)

    def get_bucket(self, actor_id: str, model_id: str, period_id: str) -> QuotaBucketState | None:
        return self._buckets.get((actor_id, model_id, period_id))


@dataclass
class ChatRecord:
    chat_id: str
    scope: ScopeDTO
    owner_id: str
    # project_id -> actor_id -> role ("owner" | "editor" | "viewer")
    members: dict[str, str] = field(default_factory=dict)
    messages: list[HistoryMessageDTO] = field(default_factory=list)
    active_request_id: str | None = None
    soft_deleted: bool = False
    deleted_at: datetime | None = None
    purge_after: datetime | None = None


@dataclass
class DlpIncidentRecord:
    """Aggregated DLP incident per request_id (one incident + one notification per recipient)."""

    request_id: str
    actor_id: str
    model_ids: list[str] = field(default_factory=list)
    check_ids: list[str] = field(default_factory=list)
    total_replacements: int = 0
    triggered_rule_ids: set[str] = field(default_factory=set)
    notified_recipients: set[str] = field(default_factory=set)
    notification_count: int = 0


@dataclass
class RequestRecord:
    request_id: str
    chat_id: str
    actor_id: str
    idempotency_key: str
    payload_hash: str
    accepted_at: datetime
    deadline_at: datetime
    scope: ScopeDTO
    question: HistoryMessageDTO
    history_snapshot: list[HistoryMessageDTO]
    file_ids: list[str]
    skill_ids: list[str]
    model_selection: str
    settings_version: int
    status: RequestStatus = RequestStatus.QUEUED
    execution_id: str | None = None
    worker_id: str | None = None
    dispatch_id: str | None = None
    dispatched_at: datetime | None = None
    delivery: DeliveryStatus = DeliveryStatus.NOT_SENT
    actual_model_id: str | None = None
    answer: str | None = None
    answer_message_id: str | None = None
    usage: UsageDTO | None = None
    quota_charged: int = 0
    error: ErrorDTO | None = None
    warnings: list[WarningDTO] = field(default_factory=list)
    sources: list[SourceRefDTO] = field(default_factory=list)
    dlp_events: list[DlpEventRequest] = field(default_factory=list)
    dlp_error_events: list[DlpEventRequest] = field(default_factory=list)
    context_marked_sent: bool = False
    stage_history: list[str] = field(default_factory=list)
    finalize_fingerprint: str | None = None
    finalize_response: FinalizeResponse | None = None


class MockBackendService(BackendClientProtocol):
    """Stateful reference Backend mock for unit/acceptance tests, demos, and team development."""

    def __init__(
        self,
        *,
        clock: ClockProtocol | None = None,
        queue: InMemoryQueueTransport | None = None,
        generation_deadline_seconds: int = 600,
    ) -> None:
        self.clock: ClockProtocol = clock or SystemClock()
        self.queue = queue
        self.generation_deadline_seconds = generation_deadline_seconds

        self.quota = QuotaLedger()
        self.chats: dict[str, ChatRecord] = {}
        self.requests: dict[str, RequestRecord] = {}
        self.idempotency_index: dict[tuple[str, str, str], str] = {}  # (actor_id, chat_id, key) -> request_id

        self.models: dict[str, ModelDTO] = {}
        self.connections: dict[str, ModelConnectionDTO] = {}
        self.blocked_users: set[str] = set()
        self.revoked_files: set[str] = set()
        self.incident_viewers: dict[str, set[str]] = {}  # incident_id -> set of actor_ids (read-only)
        self.security_recipients: list[str] = ["admin-1", "moderator-1"]
        self.dlp_incidents: dict[str, DlpIncidentRecord] = {}  # request_id -> aggregated incident
        self.dlp_error_records: list[tuple[str, DlpEventRequest]] = []  # (request_id, failed event)
        self.indexing_jobs_published: list[str] = []  # assistant message_ids published to Q3 indexing

        self.system_prompt: str = "You are a helpful corporate AI assistant."
        self.compression = CompressionConfigDTO(enabled=False, mode=CompressionMode.GENTLE)
        self.caveman_mode: CavemanMode = CavemanMode.OFF
        self.settings_version: int = 1

        # Fault-injection knobs for tests
        self.fail_next_claim_transport: bool = False
        self.fail_next_dispatch_transport: bool = False
        self.fail_next_finalize_transport: bool = False
        self.on_dispatch_authorized: Any = None  # optional callback(request_id) for barrier/race tests

    # ------------------------------------------------------------------
    # Setup / Admin helpers for tests and demos
    # ------------------------------------------------------------------

    def register_model(self, model: ModelDTO, connection: ModelConnectionDTO) -> None:
        self.models[model.model_id] = model
        self.connections[model.model_id] = connection

    def create_chat(
        self,
        chat_id: str,
        *,
        owner_id: str,
        kind: ScopeKind = ScopeKind.PERSONAL,
        project_id: str | None = None,
        members: dict[str, str] | None = None,
    ) -> ChatRecord:
        scope = ScopeDTO(kind=kind, chat_id=chat_id, project_id=project_id)
        member_map = dict(members or {})
        member_map.setdefault(owner_id, "owner")
        chat = ChatRecord(chat_id=chat_id, scope=scope, owner_id=owner_id, members=member_map)
        self.chats[chat_id] = chat
        return chat

    def set_member_role(self, chat_id: str, actor_id: str, role: str | None) -> None:
        chat = self.chats[chat_id]
        if role is None:
            chat.members.pop(actor_id, None)
        else:
            chat.members[actor_id] = role

    def grant_incident_read_only(self, incident_id: str, actor_id: str) -> None:
        self.incident_viewers.setdefault(incident_id, set()).add(actor_id)

    def revoke_file(self, file_id: str) -> None:
        self.revoked_files.add(file_id)

    def soft_delete_chat(self, chat_id: str, *, retention_days: int = 30) -> ChatRecord:
        """Mark chat as soft-deleted (SC-15): hides from normal access/RAG without purging active requests."""
        chat = self.chats[chat_id]
        now = self.clock.now().astimezone(timezone.utc)
        chat.soft_deleted = True
        if chat.deleted_at is None:
            chat.deleted_at = now
            chat.purge_after = now + timedelta(days=retention_days)
        return chat

    def get_hidden_chat_messages_for_service(self, chat_id: str) -> list[HistoryMessageDTO]:
        """Service-level inspection (e.g. incident investigation before purge)."""
        return list(self.chats[chat_id].messages)

    def bump_settings_version(self) -> int:
        self.settings_version += 1
        return self.settings_version

    def expire_timed_out_requests(self) -> list[str]:
        """Watchdog (B25): transition overdue non-terminal requests to failed, unlocking chat and reserve."""
        now = self.clock.now()
        expired_ids: list[str] = []
        for req in self.requests.values():
            if req.status in (RequestStatus.COMPLETED, RequestStatus.FAILED):
                continue
            if now >= req.deadline_at:
                req.status = RequestStatus.FAILED
                req.error = ErrorDTO(
                    code=RoutingErrorCode.REQUEST_TIMEOUT.value,
                    message="Request timed out by Backend watchdog.",
                    trace_id="watchdog",
                    request_id=req.request_id,
                )
                req.quota_charged = 0
                self.quota.release(req.request_id)
                chat = self.chats.get(req.chat_id)
                if chat and chat.active_request_id == req.request_id:
                    chat.active_request_id = None
                expired_ids.append(req.request_id)
        return expired_ids

    # ------------------------------------------------------------------
    # Public B09 / B10 simulated operations
    # ------------------------------------------------------------------

    def send_message(
        self,
        *,
        chat_id: str,
        actor_id: str,
        idempotency_key: str,
        body: MessageSendDTO,
        incident_id: str | None = None,
    ) -> AcceptedMessageDTO:
        """Simulate Public B09 POST /api/v1/chats/{id}/messages with Idempotency-Key & active chat lock."""
        if actor_id in self.blocked_users:
            raise ClientHttpError("backend", 403, RoutingErrorCode.USER_BLOCKED.value, "User is blocked")

        if incident_id is not None:
            raise ClientHttpError(
                "backend", 403, RoutingErrorCode.INCIDENT_READ_ONLY.value, "Incident view is read-only"
            )

        chat = self.chats.get(chat_id)
        if chat is None or chat.soft_deleted:
            raise ClientHttpError("backend", 404, "CHAT_NOT_FOUND", "Chat not found")

        if not self._can_write_chat(chat, actor_id):
            raise ClientHttpError("backend", 403, RoutingErrorCode.ACCESS_DENIED.value, "Write access denied")

        canonical_payload = json.dumps(body.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        payload_hash = hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()

        idem_key = (actor_id, chat_id, idempotency_key)
        existing_req_id = self.idempotency_index.get(idem_key)
        if existing_req_id is not None:
            existing = self.requests[existing_req_id]
            if existing.payload_hash != payload_hash:
                raise ClientHttpError(
                    "backend",
                    409,
                    RoutingErrorCode.IDEMPOTENCY_CONFLICT.value,
                    "Idempotency-Key conflict with different payload",
                )
            # Identical repeat returns existing request_id and current status WITHOUT new XADD!
            return AcceptedMessageDTO(
                request_id=existing.request_id,
                message_id=existing.question.id,
                chat_id=chat_id,
                status=existing.status,
                accepted_at=existing.accepted_at,
            )

        if chat.active_request_id is not None:
            raise ClientHttpError(
                "backend", 409, RoutingErrorCode.CHAT_BUSY.value, "Chat already has an active request"
            )

        accepted_at = self.clock.now().astimezone(timezone.utc)
        deadline_at = accepted_at + timedelta(seconds=self.generation_deadline_seconds)
        request_id = f"req-{uuid.uuid4().hex[:10]}"
        msg_id = f"msg-{uuid.uuid4().hex[:10]}"

        user_msg = HistoryMessageDTO(
            id=msg_id,
            role="user",
            text=body.text,
            source=SourceRefDTO(
                kind=SourceKind.MESSAGE,
                source_id=msg_id,
                version="v1",
                chat_id=chat_id,
                project_id=chat.scope.project_id,
            ),
            author_id=actor_id,
            author_label=actor_id,
        )
        history_snapshot = list(chat.messages)
        chat.messages.append(user_msg)
        chat.active_request_id = request_id

        rec = RequestRecord(
            request_id=request_id,
            chat_id=chat_id,
            actor_id=actor_id,
            idempotency_key=idempotency_key,
            payload_hash=payload_hash,
            accepted_at=accepted_at,
            deadline_at=deadline_at,
            scope=chat.scope,
            question=user_msg,
            history_snapshot=history_snapshot,
            file_ids=list(body.file_ids),
            skill_ids=list(body.skill_ids),
            model_selection=body.model,
            settings_version=self.settings_version,
        )
        self.requests[request_id] = rec
        self.idempotency_index[idem_key] = request_id

        if self.queue is not None:
            job = GenerationJobDTO(request_id=request_id, deadline_at=deadline_at)
            self.queue.publish_json(job.model_dump_json())

        return AcceptedMessageDTO(
            request_id=request_id,
            message_id=msg_id,
            chat_id=chat_id,
            status=rec.status,
            accepted_at=accepted_at,
        )

    def get_request_status(self, actor_id: str, request_id: str) -> dict[str, Any]:
        """Simulate Public B10 GET /api/v1/requests/{id} enforcing current membership (SC-05A)."""
        if actor_id in self.blocked_users:
            raise ClientHttpError("backend", 403, RoutingErrorCode.USER_BLOCKED.value, "User is blocked")
        req = self.requests.get(request_id)
        if req is None:
            raise ClientHttpError("backend", 404, "NOT_FOUND", "Request not found")
        chat = self.chats[req.chat_id]
        if chat.soft_deleted or not self._can_read_chat(chat, actor_id):
            raise ClientHttpError("backend", 403, RoutingErrorCode.ACCESS_DENIED.value, "Access denied")
        return {
            "request_id": req.request_id,
            "chat_id": req.chat_id,
            "status": req.status.value,
            "model_id": req.actual_model_id,
            "answer": req.answer if req.status == RequestStatus.COMPLETED else None,
            "usage": req.usage,
            "error": req.error,
            "warnings": list(req.warnings),
        }

    def list_chat_messages(self, actor_id: str, chat_id: str) -> list[HistoryMessageDTO]:
        if actor_id in self.blocked_users:
            raise ClientHttpError("backend", 403, RoutingErrorCode.USER_BLOCKED.value, "User is blocked")
        chat = self.chats.get(chat_id)
        if chat is None or chat.soft_deleted or not self._can_read_chat(chat, actor_id):
            raise ClientHttpError("backend", 403, RoutingErrorCode.ACCESS_DENIED.value, "Access denied")
        return list(chat.messages)

    # ------------------------------------------------------------------
    # BackendClientProtocol (Internal API consumed by Routing)
    # ------------------------------------------------------------------

    async def claim_request(self, request_id: str, body: ClaimRequest, *, trace_id: str) -> ClaimResponse:
        if self.fail_next_claim_transport:
            self.fail_next_claim_transport = False
            raise ClientTransportError("backend", "simulated_lost_claim_response")

        req = self.requests.get(request_id)
        if req is None:
            raise ClientHttpError("backend", 404, "REQUEST_NOT_FOUND", "Not found", trace_id=trace_id)

        if req.status in (RequestStatus.COMPLETED, RequestStatus.FAILED):
            raise ClientHttpError("backend", 409, "ALREADY_TERMINAL", "Request already terminal", trace_id=trace_id)

        if req.status != RequestStatus.QUEUED or req.execution_id is not None:
            raise ClientHttpError("backend", 409, "ALREADY_CLAIMED", "Already claimed", trace_id=trace_id)

        if self.clock.now() >= req.deadline_at:
            raise ClientHttpError("backend", 410, "REQUEST_EXPIRED", "Expired", trace_id=trace_id)

        req.execution_id = f"exec-{uuid.uuid4().hex[:10]}"
        req.worker_id = body.worker_id
        req.status = RequestStatus.PREPARING
        req.stage_history.append("claimed")
        return ClaimResponse(
            request_id=req.request_id,
            execution_id=req.execution_id,
            deadline_at=req.deadline_at,
        )

    async def get_request_context(
        self, request_id: str, *, execution_id: str, trace_id: str
    ) -> RequestContextDTO:
        req = self._require_active_execution(request_id, execution_id, trace_id)
        return RequestContextDTO(
            request_id=req.request_id,
            actor_id=req.actor_id,
            chat_id=req.chat_id,
            accepted_at=req.accepted_at,
            deadline_at=req.deadline_at,
            scope=req.scope,
            question=req.question,
            history=list(req.history_snapshot),
            file_ids=list(req.file_ids),
            skill_ids=list(req.skill_ids),
            model_selection=req.model_selection,
            models=list(self.models.values()),
            system_prompt=self.system_prompt,
            compression=self.compression,
            caveman_mode=self.caveman_mode,
            settings_version=req.settings_version,
        )

    async def update_stage(
        self, request_id: str, body: StageUpdateRequest, *, execution_id: str, trace_id: str
    ) -> AckDTO:
        req = self._require_active_execution(request_id, execution_id, trace_id)
        req.status = RequestStatus(body.stage.value)
        req.stage_history.append(body.stage.value)
        if body.warnings:
            req.warnings = list(body.warnings)
        return AckDTO(accepted=True)

    async def check_access(self, body: AccessCheckRequest, *, trace_id: str) -> AccessResultDTO:
        # Derive trusted actor_id from request_id+execution_id if present
        actor_id: str
        chat_id = body.scope.chat_id
        if body.request_id and body.execution_id:
            req = self._require_active_execution(body.request_id, body.execution_id, trace_id)
            if body.actor_id and body.actor_id != req.actor_id:
                raise ClientHttpError("backend", 403, "ACTOR_MISMATCH", "Actor mismatch", trace_id=trace_id)
            actor_id = req.actor_id
            chat_id = req.chat_id
        else:
            assert body.actor_id is not None
            actor_id = body.actor_id

        if actor_id in self.blocked_users:
            return AccessResultDTO(allowed=False, sources=[], reason_code=RoutingErrorCode.USER_BLOCKED.value)

        # Incident review is strictly read-only — never grants write/dispatch!
        if body.incident_id is not None:
            if body.action in (AccessAction.WRITE, AccessAction.DISPATCH, AccessAction.UPLOAD, AccessAction.ATTACH):
                return AccessResultDTO(
                    allowed=False,
                    sources=[],
                    reason_code=RoutingErrorCode.INCIDENT_READ_ONLY.value,
                )
            allowed_mod = actor_id in self.incident_viewers.get(body.incident_id, set())
            return AccessResultDTO(
                allowed=allowed_mod,
                sources=[],
                scope=body.scope,
                reason_code=None if allowed_mod else RoutingErrorCode.ACCESS_DENIED.value,
            )

        chat = self.chats.get(chat_id or "")
        if chat is None or chat.soft_deleted:
            return AccessResultDTO(allowed=False, sources=[], reason_code="CHAT_UNAVAILABLE")

        if body.action in (AccessAction.WRITE, AccessAction.DISPATCH):
            if not self._can_write_chat(chat, actor_id):
                return AccessResultDTO(allowed=False, sources=[], reason_code=RoutingErrorCode.ACCESS_DENIED.value)
        else:
            if not self._can_read_chat(chat, actor_id):
                return AccessResultDTO(allowed=False, sources=[], reason_code=RoutingErrorCode.ACCESS_DENIED.value)

        decisions: list[AccessSourceDecisionDTO] = []
        for src in body.sources or []:
            ok = True
            if src.kind == SourceKind.FILE and src.source_id in self.revoked_files:
                ok = False
            decisions.append(AccessSourceDecisionDTO(source=src, allowed=ok))

        all_ok = all(d.allowed for d in decisions)
        return AccessResultDTO(
            allowed=all_ok,
            sources=decisions,
            scope=chat.scope,
            reason_code=None if all_ok else RoutingErrorCode.SOURCE_UNAVAILABLE.value,
        )

    async def check_quota(
        self, body: QuotaCheckRequest, *, execution_id: str, trace_id: str
    ) -> QuotaResultDTO:
        req = self._require_active_execution(body.request_id, execution_id, trace_id)
        return self.quota.check(req.actor_id, body.model_id, req.accepted_at, body.estimate)

    async def reserve_quota(
        self, body: QuotaCheckRequest, *, execution_id: str, trace_id: str
    ) -> QuotaResultDTO:
        req = self._require_active_execution(body.request_id, execution_id, trace_id)
        if req.dispatch_id is not None:
            raise ClientHttpError("backend", 409, "DISPATCH_ALREADY_AUTHORIZED", "Cannot change reserve after dispatch")
        return self.quota.reserve(req.request_id, req.actor_id, body.model_id, req.accepted_at, body.estimate)

    async def record_dlp_event(
        self, request_id: str, body: DlpEventRequest, *, execution_id: str, trace_id: str
    ) -> AckDTO:
        req = self._require_active_execution(request_id, execution_id, trace_id)

        if body.status == DlpEventStatus.FAILED:
            if not any(ev.check_id == body.check_id for ev in req.dlp_error_events):
                req.dlp_error_events.append(body)
                req.dlp_events.append(body)
                self.dlp_error_records.append((request_id, body))
            return AckDTO(accepted=True)

        # Reject forbidden secrets/headers/maps in prepared_payload
        forbidden = {"headers", "authorization", "api_key", "replacement_map", "placeholders", "originals", "map"}
        if body.prepared_payload and (forbidden & {k.lower() for k in body.prepared_payload.keys()}):
            raise ClientHttpError("backend", 422, "UNSAFE_DLP_PAYLOAD", "Prepared payload contains forbidden keys")

        # Idempotent by check_id (or check_id + model_id): repeat must NOT increment counters!
        already_recorded_check = any(
            ev.check_id == body.check_id and ev.status == DlpEventStatus.DONE for ev in req.dlp_events
        )
        if not any(ev.check_id == body.check_id and ev.model_id == body.model_id for ev in req.dlp_events):
            req.dlp_events.append(body)

        # Aggregate DLP detections by request_id: 1 incident and 1 notification per recipient per request_id
        if body.statistics and body.statistics.replacement_count > 0:
            inc = self.dlp_incidents.get(request_id)
            if inc is None:
                inc = DlpIncidentRecord(request_id=request_id, actor_id=req.actor_id)
                self.dlp_incidents[request_id] = inc
                for recipient in self.security_recipients:
                    if recipient not in inc.notified_recipients:
                        inc.notified_recipients.add(recipient)
                        inc.notification_count += 1
            if not already_recorded_check:
                inc.check_ids.append(body.check_id)
                inc.total_replacements += body.statistics.replacement_count
                inc.triggered_rule_ids.update(body.statistics.triggered_rule_ids)
            if body.model_id not in inc.model_ids:
                inc.model_ids.append(body.model_id)

        return AckDTO(accepted=True)

    async def authorize_dispatch(
        self, request_id: str, body: DispatchRequest, *, execution_id: str, trace_id: str
    ) -> DispatchResponse:
        if self.fail_next_dispatch_transport:
            self.fail_next_dispatch_transport = False
            raise ClientTransportError("backend", "simulated_lost_dispatch_response")

        req = self._require_active_execution(request_id, execution_id, trace_id)
        if req.dispatch_id is not None:
            raise ClientHttpError("backend", 409, "ALREADY_DISPATCHED", "Dispatch already authorized")
        if self.clock.now() >= req.deadline_at:
            raise ClientHttpError("backend", 410, "REQUEST_EXPIRED", "Deadline exceeded")

        # Atomic version checks
        model = self.models.get(body.model_id)
        if (
            body.settings_version != self.settings_version
            or model is None
            or body.model_config_version != model.model_config_version
        ):
            raise ClientHttpError("backend", 409, RoutingErrorCode.CONFIG_CHANGED.value, "Configuration changed")

        # Atomic access & source re-check under gate
        access = await self.check_access(
            AccessCheckRequest(
                action=AccessAction.DISPATCH,
                scope=req.scope,
                request_id=request_id,
                execution_id=execution_id,
                sources=body.sources,
            ),
            trace_id=trace_id,
        )
        if not access.allowed:
            raise ClientHttpError("backend", 403, access.reason_code or "ACCESS_DENIED", "Access revoked before dispatch")

        # Verify active quota reservation matches model
        res = self.quota.get_reservation(request_id)
        if res is None or not res.active or res.reservation_id != body.reservation_id or res.model_id != body.model_id:
            raise ClientHttpError("backend", 409, "RESERVATION_INVALID", "Reservation invalid")

        # Verify DLP event & payload hash registered
        matching_dlp = next(
            (
                ev
                for ev in req.dlp_events
                if ev.check_id == body.check_id
                and ev.status == DlpEventStatus.DONE
                and ev.payload_sha256 == body.payload_sha256
            ),
            None,
        )
        if matching_dlp is None:
            raise ClientHttpError("backend", 409, "DLP_CHECK_MISSING", "No matching DLP check registered")

        req.dispatch_id = f"disp-{uuid.uuid4().hex[:10]}"
        req.dispatched_at = self.clock.now().astimezone(timezone.utc)
        req.actual_model_id = body.model_id

        if callable(self.on_dispatch_authorized):
            self.on_dispatch_authorized(request_id)

        return DispatchResponse(dispatch_id=req.dispatch_id, authorized_at=req.dispatched_at)

    async def record_dispatch_observation(
        self, request_id: str, body: DispatchObservationRequest, *, execution_id: str, trace_id: str
    ) -> AckDTO:
        req = self.requests.get(request_id)
        if req is None or req.execution_id != execution_id:
            raise ClientHttpError("backend", 409, "EXECUTION_MISMATCH", "Execution mismatch")
        if req.status in (RequestStatus.COMPLETED, RequestStatus.FAILED):
            return AckDTO(accepted=True)  # Late observation does not alter terminal state
        req.delivery = body.delivery
        if body.delivery == DeliveryStatus.PROVIDER_RESPONDED:
            req.context_marked_sent = True
        return AckDTO(accepted=True)

    async def finalize_request(
        self, request_id: str, body: FinalizeRequest, *, execution_id: str, trace_id: str
    ) -> FinalizeResponse:
        if self.fail_next_finalize_transport:
            self.fail_next_finalize_transport = False
            raise ClientTransportError("backend", "simulated_lost_finalize_response")

        req = self.requests.get(request_id)
        if req is None:
            raise ClientHttpError("backend", 404, "REQUEST_NOT_FOUND", "Not found")
        if req.execution_id != execution_id:
            raise ClientHttpError("backend", 409, "EXECUTION_MISMATCH", "Execution mismatch")

        canonical_fin = json.dumps(
            {"execution_id": execution_id, "body": body.model_dump(mode="json", exclude_none=True)},
            sort_keys=True,
            separators=(",", ":"),
        )
        fin_fingerprint = hashlib.sha256(canonical_fin.encode("utf-8")).hexdigest()

        # Already terminal: identical finalize returns previous response idempotently;
        # different/late finalize returns 409 without modifying state, history, or quota!
        if req.status in (RequestStatus.COMPLETED, RequestStatus.FAILED):
            if req.finalize_fingerprint == fin_fingerprint and req.finalize_response is not None:
                return req.finalize_response
            raise ClientHttpError("backend", 409, "ALREADY_TERMINAL", "Late finalize rejected")

        chat = self.chats[req.chat_id]

        if body.status == FinalizeStatus.COMPLETED:
            assert body.usage is not None
            assert body.usage.input_tokens is not None and body.usage.output_tokens is not None
            assert body.answer is not None and body.model_id is not None
            total_tokens = body.usage.input_tokens + body.usage.output_tokens
            charged = self.quota.settle(request_id, total_tokens)

            req.status = RequestStatus.COMPLETED
            req.actual_model_id = body.model_id
            req.delivery = DeliveryStatus.PROVIDER_RESPONDED
            req.context_marked_sent = True
            req.answer = body.answer
            req.usage = body.usage
            req.quota_charged = charged
            req.sources = list(body.sources or [])
            if body.warnings:
                req.warnings = list(body.warnings)

            ans_msg_id = f"msg-{uuid.uuid4().hex[:10]}"
            req.answer_message_id = ans_msg_id
            # Save assistant answer to chat (even if sender removed OR chat soft-deleted after dispatch: SC-05A/SC-15!)
            chat.messages.append(
                HistoryMessageDTO(
                    id=ans_msg_id,
                    role="assistant",
                    text=body.answer,
                    source=SourceRefDTO(
                        kind=SourceKind.MESSAGE,
                        source_id=ans_msg_id,
                        version="v1",
                        chat_id=chat.chat_id,
                        project_id=chat.scope.project_id,
                    ),
                )
            )
            # Publish Q3 indexing ONLY for non-deleted chats; NEVER index hidden answers of soft-deleted chats!
            if not chat.soft_deleted:
                self.indexing_jobs_published.append(ans_msg_id)
            if chat.active_request_id == request_id:
                chat.active_request_id = None

            resp = FinalizeResponse(
                request_id=request_id,
                status=FinalizeStatus.COMPLETED,
                quota_charged=charged,
                message_id=ans_msg_id,
            )
            req.finalize_fingerprint = fin_fingerprint
            req.finalize_response = resp
            return resp

        # FAILED: release reservation with 0 personal charge, keep technical usage, release chat lock
        self.quota.release(request_id)
        req.status = RequestStatus.FAILED
        req.actual_model_id = body.model_id or req.actual_model_id
        if body.delivery is not None:
            req.delivery = body.delivery
        req.usage = body.usage
        req.quota_charged = 0
        req.error = body.error
        if body.warnings:
            req.warnings = list(body.warnings)
        if chat.active_request_id == request_id:
            chat.active_request_id = None

        resp = FinalizeResponse(
            request_id=request_id,
            status=FinalizeStatus.FAILED,
            quota_charged=0,
        )
        req.finalize_fingerprint = fin_fingerprint
        req.finalize_response = resp
        return resp

    async def get_settings(self, *, trace_id: str) -> SettingsDTO:
        return SettingsDTO(
            file_limits=FileLimitsDTO(
                max_user_bytes=20 * 1024 * 1024 * 1024,
                max_file_bytes=10 * 1024 * 1024,
                max_attachments=10,
            ),
            compression=self.compression,
            chat_retention_seconds=30 * 86400,
            caveman_mode=self.caveman_mode,
            settings_version=self.settings_version,
            models=list(self.models.values()),
        )

    async def get_model_connection(
        self,
        model_id: str,
        *,
        trace_id: str,
        request_id: str | None = None,
        execution_id: str | None = None,
    ) -> ModelConnectionDTO:
        if (request_id is None) != (execution_id is None):
            raise ClientHttpError("backend", 400, "INVALID_HEADERS", "Both X-Request-Id and X-Execution-Id required")
        if request_id and execution_id:
            self._require_active_execution(request_id, execution_id, trace_id)
        conn = self.connections.get(model_id)
        if conn is None:
            raise ClientHttpError("backend", 404, "MODEL_NOT_FOUND", "Model not found")
        return conn

    async def report_model_availability(
        self, model_id: str, body: ModelAvailabilityRequest, *, trace_id: str
    ) -> AckDTO:
        model = self.models.get(model_id)
        if model is None:
            raise ClientHttpError("backend", 404, "MODEL_NOT_FOUND", "Model not found")
        if body.model_config_version != model.model_config_version:
            raise ClientHttpError("backend", 409, "STALE_MODEL_CONFIG", "Model config version mismatch")
        self.models[model_id] = model.model_copy(update={"available": body.available})
        return AckDTO(accepted=True)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _require_active_execution(self, request_id: str, execution_id: str, trace_id: str) -> RequestRecord:
        req = self.requests.get(request_id)
        if req is None:
            raise ClientHttpError("backend", 404, "REQUEST_NOT_FOUND", "Not found", trace_id=trace_id)
        if req.status in (RequestStatus.COMPLETED, RequestStatus.FAILED):
            raise ClientHttpError("backend", 409, "ALREADY_TERMINAL", "Already terminal", trace_id=trace_id)
        if req.execution_id != execution_id:
            raise ClientHttpError("backend", 409, "EXECUTION_MISMATCH", "Execution mismatch", trace_id=trace_id)
        return req

    @staticmethod
    def _can_read_chat(chat: ChatRecord, actor_id: str) -> bool:
        if chat.scope.kind == ScopeKind.PERSONAL:
            return actor_id == chat.owner_id
        return actor_id in chat.members

    @staticmethod
    def _can_write_chat(chat: ChatRecord, actor_id: str) -> bool:
        if chat.scope.kind == ScopeKind.PERSONAL:
            return actor_id == chat.owner_id
        return chat.members.get(actor_id) in ("owner", "editor")
