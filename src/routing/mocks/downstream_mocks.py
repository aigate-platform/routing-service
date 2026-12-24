"""Deterministic reference mocks for File, ML, DLP, and LLM services."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

from routing.clients.interfaces import (
    ClientHttpError,
    ClientTransportError,
    DLPClientProtocol,
    FileClientProtocol,
    FileTextPollResult,
    LLMClientProtocol,
    MLClientProtocol,
)
from routing.contracts.dto import (
    CompressionMode,
    CompressRequest,
    CompressResponse,
    DlpStatsDTO,
    FileInfoDTO,
    FilePrepareRequest,
    FragmentDTO,
    IndexStatusKind,
    LLMGenerateRequest,
    LLMGenerateResponse,
    MaskRequest,
    MaskResultDTO,
    RagFragmentDTO,
    RagSearchRequest,
    RagSearchResponse,
    ReadSourceRequest,
    RestoreRequest,
    RestoreResultDTO,
    ScopeDTO,
    SkillDTO,
    SkillsReadRequest,
    SkillsReadResponse,
    SourceKind,
    SourceRefDTO,
    SourceSegmentDTO,
    SourceTextDTO,
    TextStageKind,
    TextStatusKind,
)


@dataclass
class _StoredFile:
    file_id: str
    filename: str
    scope: ScopeDTO
    version: str
    text: str
    status: TextStatusKind = TextStatusKind.READY
    polls_until_ready: int = 0
    revoked: bool = False


class MockFileService(FileClientProtocol):
    """Reference File Service mock (F04 skills, F06 prepare/text, F07 source verification)."""

    def __init__(self) -> None:
        self.files: dict[str, _StoredFile] = {}
        self.skills: dict[str, SkillDTO] = {}
        self.prepare_calls: list[str] = []
        self.verify_calls: list[str] = []

    def add_file(
        self,
        file_id: str,
        *,
        filename: str,
        scope: ScopeDTO,
        text: str,
        version: str = "v1",
        status: TextStatusKind = TextStatusKind.READY,
        polls_until_ready: int = 0,
    ) -> None:
        self.files[file_id] = _StoredFile(
            file_id=file_id,
            filename=filename,
            scope=scope,
            version=version,
            text=text,
            status=status,
            polls_until_ready=polls_until_ready,
        )

    def add_skill(self, skill_id: str, *, name: str, text: str, description: str | None = None) -> None:
        self.skills[skill_id] = SkillDTO(skill_id=skill_id, name=name, text=text, description=description)

    def revoke_file(self, file_id: str) -> None:
        if file_id in self.files:
            self.files[file_id].revoked = True

    async def read_skills(
        self, body: SkillsReadRequest, *, request_id: str, execution_id: str, trace_id: str
    ) -> SkillsReadResponse:
        items: list[SkillDTO] = []
        for sid in body.skill_ids:
            skill = self.skills.get(sid)
            if skill is None:
                raise ClientHttpError("file", 404, "SKILL_NOT_FOUND", f"Skill {sid} not found")
            items.append(skill)
        return SkillsReadResponse(items=items)

    async def prepare_file(
        self,
        file_id: str,
        body: FilePrepareRequest,
        *,
        request_id: str,
        execution_id: str,
        trace_id: str,
    ) -> FileInfoDTO:
        self.prepare_calls.append(file_id)
        f = self.files.get(file_id)
        if f is None or f.revoked:
            raise ClientHttpError("file", 404, "FILE_NOT_FOUND", "File inaccessible")
        if f.status == TextStatusKind.UPLOADED:
            f.status = TextStatusKind.PROCESSING if f.polls_until_ready > 0 else TextStatusKind.READY
        return FileInfoDTO(
            file_id=f.file_id,
            filename=f.filename,
            size_bytes=len(f.text.encode("utf-8")),
            media_type="text/plain",
            scope=f.scope,
            text_status=f.status,
            index_status=IndexStatusKind.NOT_STARTED,
            version=f.version,
            text_stage=TextStageKind.EXTRACTING if f.status == TextStatusKind.PROCESSING else None,
        )

    async def get_file_text(
        self, file_id: str, *, request_id: str, execution_id: str, trace_id: str
    ) -> FileTextPollResult:
        f = self.files.get(file_id)
        if f is None or f.revoked:
            raise ClientHttpError("file", 404, "FILE_NOT_FOUND", "File inaccessible")
        if f.status == TextStatusKind.FAILED:
            raise ClientHttpError("file", 409, "EXTRACTION_FAILED", "Extraction failed")
        if f.polls_until_ready > 0:
            f.polls_until_ready -= 1
            f.status = TextStatusKind.PROCESSING
            return FileTextPollResult(
                ready=False,
                file_info=FileInfoDTO(
                    file_id=f.file_id,
                    filename=f.filename,
                    size_bytes=len(f.text.encode("utf-8")),
                    media_type="text/plain",
                    scope=f.scope,
                    text_status=TextStatusKind.PROCESSING,
                    index_status=IndexStatusKind.NOT_STARTED,
                    version=f.version,
                    text_stage=TextStageKind.OCR,
                ),
            )
        f.status = TextStatusKind.READY
        src_text = SourceTextDTO(
            source=SourceRefDTO(
                kind=SourceKind.FILE,
                source_id=f.file_id,
                version=f.version,
                chat_id=f.scope.chat_id,
                project_id=f.scope.project_id,
            ),
            scope=f.scope,
            segments=[SourceSegmentDTO(text=f.text)],
        )
        return FileTextPollResult(ready=True, source_text=src_text)

    async def read_source_file(self, body: ReadSourceRequest, *, trace_id: str) -> SourceTextDTO:
        self.verify_calls.append(body.source_id)
        f = self.files.get(body.source_id)
        if f is None or f.revoked:
            raise ClientHttpError("file", 404, "FILE_NOT_FOUND", "File revoked or deleted")
        if f.version != body.version:
            raise ClientHttpError("file", 409, "VERSION_MISMATCH", "File version changed")
        return SourceTextDTO(
            source=SourceRefDTO(
                kind=SourceKind.FILE,
                source_id=f.file_id,
                version=f.version,
                chat_id=f.scope.chat_id,
                project_id=f.scope.project_id,
            ),
            scope=f.scope,
            segments=[SourceSegmentDTO(text=f.text)],
        )


# Имитация трёх степеней LLMLingua-2: чем сильнее степень, тем больше слов-связок выбрасывается.
_FILLERS_GENTLE = {"пожалуйста", "просто", "очень", "please", "very", "just"}
_FILLERS_MEDIUM = _FILLERS_GENTLE | {"это", "также", "the", "a", "an", "also"}
_FILLERS_STRONG = _FILLERS_MEDIUM | {"и", "в", "на", "что", "of", "and", "to", "is"}
_FILLERS = {
    CompressionMode.GENTLE: _FILLERS_GENTLE,
    CompressionMode.MEDIUM: _FILLERS_MEDIUM,
    CompressionMode.STRONG: _FILLERS_STRONG,
}


def _mock_compress(text: str, mode: CompressionMode) -> str:
    words = text.split()
    kept = [w for w in words if w.casefold() not in _FILLERS[mode]]
    return " ".join(kept or words)


class MockMLService(MLClientProtocol):
    """Reference ML Service mock (M01 RAG search, M02 LLMLingua-2 compression)."""

    def __init__(self) -> None:
        self.rag_results: list[RagFragmentDTO] = []
        self.rag_unavailable: bool = False
        self.compress_unavailable: bool = False
        self.rag_calls: int = 0
        self.compress_calls: int = 0

    async def rag_search(
        self, body: RagSearchRequest, *, request_id: str, execution_id: str, trace_id: str
    ) -> RagSearchResponse:
        self.rag_calls += 1
        if self.rag_unavailable:
            raise ClientHttpError("ml", 503, "RAG_UNAVAILABLE", "ML RAG unavailable")
        excluded = set(body.exclude_source_ids or [])
        filtered = [f for f in self.rag_results if f.source.source_id not in excluded][: body.max_fragments]
        return RagSearchResponse(fragments=filtered)

    async def compress(
        self, body: CompressRequest, *, request_id: str, execution_id: str, trace_id: str
    ) -> CompressResponse:
        self.compress_calls += 1
        if self.compress_unavailable:
            raise ClientHttpError("ml", 503, "COMPRESS_UNAVAILABLE", "ML compress unavailable")
        # Preserve IDs, order, count, and sensitive values cleanly
        compressed = [
            FragmentDTO(id=f.id, text=_mock_compress(f.text, body.config.mode))
            for f in body.fragments
        ]
        return CompressResponse(fragments=compressed)


_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PLACEHOLDER_RE = re.compile(r"<(?:EMAIL|PHONE)_\w+>")
_PHONE_RE = re.compile(r"\+7-\d{3}-\d{3}-\d{2}-\d{2}")


class MockDLPService(DLPClientProtocol):
    """Reference Native DLP Adapter mock (D01 Mask, D02 Restore) with isolated per-check RAM maps."""

    def __init__(self) -> None:
        # (request_id, check_id, masking_id) -> dict[placeholder, original]
        self._maps: dict[tuple[str, str, str], dict[str, str]] = {}
        self._literals: dict[tuple[str, str, str], set[str]] = {}
        self.mask_calls: int = 0
        self.restore_calls: int = 0

        # Fault-injection controls
        self.mask_unavailable: bool = False
        self.mask_drop_last_fragment: bool = False
        self.mask_short_ttl: bool = False
        self.restore_unavailable: bool = False
        self.restore_drop_map: bool = False

    def clear_map(self, request_id: str, check_id: str, masking_id: str) -> None:
        self._maps.pop((request_id, check_id, masking_id), None)

    async def mask(self, body: MaskRequest, *, trace_id: str) -> MaskResultDTO:
        self.mask_calls += 1
        if self.mask_unavailable:
            raise ClientHttpError("dlp", 503, "DLP_UNAVAILABLE", "DLP unavailable")

        masking_id = f"mask-{uuid.uuid4().hex[:10]}"
        val_to_placeholder: dict[str, str] = {}
        placeholder_to_val: dict[str, str] = {}
        email_seq = 0
        phone_seq = 0
        replacements = 0
        # Метка, буквально присутствующая в исходном тексте, не должна совпасть с созданной
        literals = set(_PLACEHOLDER_RE.findall(" ".join(f.text for f in body.fragments)))
        triggered: set[str] = set()
        entity_counts: dict[str, int] = {}

        masked_fragments: list[FragmentDTO] = []
        for frag in body.fragments:
            text = frag.text

            def _replace_email(match: re.Match[str]) -> str:
                nonlocal email_seq, replacements
                val = match.group(0)
                if val not in val_to_placeholder:
                    email_seq += 1
                    while f"<EMAIL_{email_seq}>" in literals:
                        email_seq += 1
                    ph = f"<EMAIL_{email_seq}>"
                    val_to_placeholder[val] = ph
                    placeholder_to_val[ph] = val
                replacements += 1
                triggered.add("email")
                entity_counts["email"] = entity_counts.get("email", 0) + 1
                return val_to_placeholder[val]

            def _replace_phone(match: re.Match[str]) -> str:
                nonlocal phone_seq, replacements
                val = match.group(0)
                if val not in val_to_placeholder:
                    phone_seq += 1
                    while f"<PHONE_{phone_seq}>" in literals:
                        phone_seq += 1
                    ph = f"<PHONE_{phone_seq}>"
                    val_to_placeholder[val] = ph
                    placeholder_to_val[ph] = val
                replacements += 1
                triggered.add("phone")
                entity_counts["phone"] = entity_counts.get("phone", 0) + 1
                return val_to_placeholder[val]

            text = _EMAIL_RE.sub(_replace_email, text)
            text = _PHONE_RE.sub(_replace_phone, text)
            masked_fragments.append(FragmentDTO(id=frag.id, text=text))

        if self.mask_drop_last_fragment and len(masked_fragments) > 1:
            masked_fragments = masked_fragments[:-1]

        self._maps[(body.request_id, body.check_id, masking_id)] = placeholder_to_val
        self._literals[(body.request_id, body.check_id, masking_id)] = literals
        expires_at = (
            body.deadline_at - timedelta(seconds=30)
            if self.mask_short_ttl
            else body.deadline_at + timedelta(seconds=60)
        )

        return MaskResultDTO(
            request_id=body.request_id,
            check_id=body.check_id,
            masking_id=masking_id,
            fragments=masked_fragments,
            statistics=DlpStatsDTO(
                replacement_count=replacements,
                triggered_rule_ids=sorted(triggered),
                entity_counts=entity_counts or None,
            ),
            expires_at=expires_at.astimezone(timezone.utc),
        )

    async def restore(self, body: RestoreRequest, *, trace_id: str) -> RestoreResultDTO:
        self.restore_calls += 1
        if self.restore_unavailable:
            raise ClientHttpError("dlp", 503, "DLP_RESTORE_UNAVAILABLE", "Restore unavailable")

        key = (body.request_id, body.check_id, body.masking_id)
        if self.restore_drop_map or key not in self._maps:
            return RestoreResultDTO(
                request_id=body.request_id,
                check_id=body.check_id,
                text=body.text,
                restored_count=0,
                incomplete=True,
            )

        mapping = self._maps[key]
        restored_count = 0

        # Non-recursive single-pass replacement of exact known placeholders
        if mapping:
            pattern = re.compile("|".join(re.escape(ph) for ph in mapping))

            def _sub(match: re.Match[str]) -> str:
                nonlocal restored_count
                restored_count += 1
                return mapping[match.group(0)]

            restored_text = pattern.sub(_sub, body.text)
        else:
            restored_text = body.text

        # Detect any remaining unknown/damaged placeholder-like token
        remaining_placeholders = set(_PLACEHOLDER_RE.findall(restored_text)) - self._literals.get(key, set())
        incomplete = len(remaining_placeholders) > 0
        return RestoreResultDTO(
            request_id=body.request_id,
            check_id=body.check_id,
            text=restored_text,
            restored_count=restored_count,
            incomplete=incomplete,
        )


@dataclass
class CapturedLLMCall:
    model_id: str
    base_url: str
    payload_bytes: bytes
    payload_json: dict[str, Any]
    timeout_seconds: float


class MockLLMProvider(LLMClientProtocol):
    """Deterministic OpenAI Chat Completions-compatible mock with call counter and hooks."""

    def __init__(
        self,
        *,
        default_prompt_tokens: int | None = 120,
        default_completion_tokens: int | None = 45,
        response_builder: Callable[[dict[str, Any]], str] | None = None,
    ) -> None:
        self.default_prompt_tokens = default_prompt_tokens
        self.default_completion_tokens = default_completion_tokens
        self.response_builder = response_builder
        self.calls: list[CapturedLLMCall] = []

        # Fault-injection / race hooks
        self.fail_with: Exception | None = None
        self.before_respond: Callable[[CapturedLLMCall], Any] | None = None

    @property
    def call_count(self) -> int:
        return len(self.calls)

    async def generate(self, request: LLMGenerateRequest, *, trace_id: str) -> LLMGenerateResponse:
        parsed = json.loads(request.payload_bytes.decode("utf-8"))
        captured = CapturedLLMCall(
            model_id=request.connection.model_id,
            base_url=request.connection.base_url,
            payload_bytes=request.payload_bytes,
            payload_json=parsed,
            timeout_seconds=request.timeout_seconds,
        )
        self.calls.append(captured)

        if self.before_respond is not None:
            res = self.before_respond(captured)
            if hasattr(res, "__await__"):
                await res

        if self.fail_with is not None:
            raise self.fail_with

        if self.response_builder is not None:
            content = self.response_builder(parsed)
        else:
            # Echo back any placeholder found in messages so Restore can be verified end-to-end
            all_text = " ".join(m.get("content", "") for m in parsed.get("messages", []))
            placeholders = re.findall(r"<(?:EMAIL|PHONE)_\d+>", all_text)
            ph_suffix = f" ({', '.join(placeholders)})" if placeholders else ""
            content = f"Processed by {parsed['model']}{ph_suffix}: summary ready."

        return LLMGenerateResponse(
            content=content,
            finish_reason="stop",
            prompt_tokens=self.default_prompt_tokens,
            completion_tokens=self.default_completion_tokens,
        )
