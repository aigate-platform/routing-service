"""Redis Streams queue transport (delivery ONLY, never status store) + in-memory test transport."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from redis import asyncio as aioredis
from redis.exceptions import RedisError

DEFAULT_ACK_DELETE_LUA = """#!lua flags=allow-oom
local groups = { ['jobs:generation']='routing-workers', ['jobs:files']='file-workers', ['jobs:indexing']='ml-workers' }
if #KEYS ~= 1 or #ARGV ~= 1 then return redis.error_reply('INVALID_QUEUE_ARGUMENTS') end
local group = groups[KEYS[1]]
if not group then return redis.error_reply('INVALID_QUEUE') end
if not string.match(ARGV[1], '^%d+%-%d+$') then return redis.error_reply('INVALID_ENTRY_ID') end
local acked = redis.call('XACK',KEYS[1],group,ARGV[1])
local deleted = redis.call('XDEL',KEYS[1],ARGV[1])
return {acked,deleted}
"""


@dataclass(frozen=True, slots=True)
class QueueEntry:
    stream: str
    entry_id: str
    fields: dict[str | bytes, str | bytes]


class QueueTransportProtocol(Protocol):
    """Transport abstraction for Q1 jobs:generation delivery."""

    async def check_readiness(self) -> tuple[bool, str]: ...

    async def read_new_entry(self, consumer: str, *, block_ms: int) -> QueueEntry | None: ...

    async def ack_and_delete(self, entry_id: str) -> tuple[int, int]: ...

    async def get_queue_depth(self) -> tuple[int, int]: ...

    async def close(self) -> None: ...


class RedisStreamTransport(QueueTransportProtocol):
    """Redis 7.x Streams transport using separate connections for XREADGROUP and ACK/readiness.

    Invariants:
    - Reads ONLY new entries (`>`), never `0`/PEL, never XCLAIM/XAUTOCLAIM/NOACK.
    - Readiness verifies stream + expected consumer group via XINFO GROUPS without auto-creating.
    - Atomic XACK + XDEL via `ack_delete.lua` called ONLY after durable terminal state.
    - Retry on timeout disabled to prevent write replay.
    """

    def __init__(
        self,
        redis_url: str,
        *,
        stream_key: str = "jobs:generation",
        consumer_group: str = "routing-workers",
        ack_delete_lua_path: Path | None = None,
        read_block_ms: int = 1000,
        tls_ca_file: str = "",
        tls_cert_file: str = "",
        tls_key_file: str = "",
    ) -> None:
        self._stream_key = stream_key
        self._consumer_group = consumer_group
        self._lua_script = (
            ack_delete_lua_path.read_text(encoding="utf-8")
            if ack_delete_lua_path and ack_delete_lua_path.is_file()
            else DEFAULT_ACK_DELETE_LUA
        )

        common_kwargs: dict[str, Any] = {
            "decode_responses": False,
            "retry_on_timeout": False,
            "socket_connect_timeout": 3.0,
        }
        if tls_ca_file:
            common_kwargs["ssl_ca_certs"] = tls_ca_file
            common_kwargs["ssl_cert_reqs"] = "required"
        if tls_cert_file:
            common_kwargs["ssl_certfile"] = tls_cert_file
        if tls_key_file:
            common_kwargs["ssl_keyfile"] = tls_key_file

        # Separate connections: blocking reader vs ack/readiness
        self._read_client = aioredis.from_url(
            redis_url,
            socket_timeout=(read_block_ms / 1000.0) + 5.0,
            **common_kwargs,
        )
        self._ops_client = aioredis.from_url(
            redis_url,
            socket_timeout=5.0,
            **common_kwargs,
        )

    async def check_readiness(self) -> tuple[bool, str]:
        """Verify Redis connectivity and exact presence of expected consumer group."""
        try:
            pong = await self._ops_client.ping()
            if not pong:
                return False, "redis_ping_failed"
            groups = await self._ops_client.xinfo_groups(self._stream_key)
        except RedisError:
            return False, "redis_or_stream_unavailable"

        group_names = {
            (g.get(b"name") or g.get("name") or b"").decode("utf-8", errors="ignore")
            if isinstance(g.get(b"name") or g.get("name"), bytes)
            else str(g.get("name", ""))
            for g in groups
        }
        if self._consumer_group not in group_names:
            return False, "missing_consumer_group"
        return True, "ok"

    async def read_new_entry(self, consumer: str, *, block_ms: int) -> QueueEntry | None:
        """Read at most 1 new (`>`) entry from jobs:generation."""
        response = await self._read_client.xreadgroup(
            groupname=self._consumer_group,
            consumername=consumer,
            streams={self._stream_key: ">"},
            count=1,
            block=block_ms,
        )
        if not response:
            return None
        stream_raw, entries = response[0]
        if not entries:
            return None
        entry_id_raw, fields = entries[0]
        stream_str = stream_raw.decode("utf-8") if isinstance(stream_raw, bytes) else str(stream_raw)
        entry_id_str = entry_id_raw.decode("utf-8") if isinstance(entry_id_raw, bytes) else str(entry_id_raw)
        return QueueEntry(stream=stream_str, entry_id=entry_id_str, fields=dict(fields))

    async def ack_and_delete(self, entry_id: str) -> tuple[int, int]:
        """Atomically XACK + XDEL via ack_delete.lua (only after confirmed terminal/invalid)."""
        res = await self._ops_client.eval(self._lua_script, 1, self._stream_key, entry_id)
        if isinstance(res, (list, tuple)) and len(res) == 2:
            return int(res[0]), int(res[1])
        return 0, 0

    async def get_queue_depth(self) -> tuple[int, int]:
        """Return (XLEN, pending_count) for safe Redis queue depth metrics."""
        try:
            entries = int(await self._ops_client.xlen(self._stream_key))
            pending_info = await self._ops_client.xpending(self._stream_key, self._consumer_group)
            pending = int(pending_info.get("pending", 0)) if isinstance(pending_info, dict) else 0
            return entries, pending
        except RedisError:
            return 0, 0

    async def close(self) -> None:
        await self._read_client.aclose()
        await self._ops_client.aclose()


class InMemoryQueueTransport(QueueTransportProtocol):
    """Deterministic in-memory Redis Streams simulator for local demos and unit/acceptance tests.

    Simulates:
    - Stream entries, unread cursor (`>`), PEL (pending entries list).
    - No automatic replay of pending entries on consumer restart.
    - Atomic XACK + XDEL only when `ack_and_delete` is explicitly invoked.
    """

    def __init__(
        self,
        *,
        stream_key: str = "jobs:generation",
        consumer_group: str = "routing-workers",
        max_entries: int = 64,
        group_ready: bool = True,
    ) -> None:
        self.stream_key = stream_key
        self.consumer_group = consumer_group
        self.max_entries = max_entries
        self.group_ready = group_ready
        self._seq = 0
        self._entries: dict[str, QueueEntry] = {}
        self._unread: deque[str] = deque()
        self._pending: dict[str, str] = {}  # entry_id -> consumer
        self._acked_deleted: list[str] = []
        self._event = asyncio.Event()

    @property
    def stream_length(self) -> int:
        return len(self._entries)

    @property
    def pending_ids(self) -> set[str]:
        return set(self._pending.keys())

    @property
    def acked_deleted_ids(self) -> list[str]:
        return list(self._acked_deleted)

    def publish_raw(self, fields: dict[str | bytes, str | bytes]) -> str:
        """Simulate publish.lua (atomic XLEN cap + XADD)."""
        if len(self._entries) >= self.max_entries:
            raise RuntimeError("QUEUE_FULL")
        self._seq += 1
        entry_id = f"1700000000000-{self._seq}"
        entry = QueueEntry(stream=self.stream_key, entry_id=entry_id, fields=dict(fields))
        self._entries[entry_id] = entry
        self._unread.append(entry_id)
        self._event.set()
        return entry_id

    def publish_json(self, payload_json: str) -> str:
        return self.publish_raw({"payload": payload_json})

    async def check_readiness(self) -> tuple[bool, str]:
        if not self.group_ready:
            return False, "missing_consumer_group"
        return True, "ok"

    async def read_new_entry(self, consumer: str, *, block_ms: int) -> QueueEntry | None:
        if not self._unread:
            self._event.clear()
            try:
                await asyncio.wait_for(self._event.wait(), timeout=max(0.01, block_ms / 1000.0))
            except asyncio.TimeoutError:
                return None
        if not self._unread:
            return None
        entry_id = self._unread.popleft()
        entry = self._entries.get(entry_id)
        if entry is None:
            return None
        self._pending[entry_id] = consumer
        return entry

    async def ack_and_delete(self, entry_id: str) -> tuple[int, int]:
        acked = 1 if self._pending.pop(entry_id, None) is not None else 0
        deleted = 1 if self._entries.pop(entry_id, None) is not None else 0
        self._acked_deleted.append(entry_id)
        return acked, deleted

    async def get_queue_depth(self) -> tuple[int, int]:
        return len(self._entries), len(self._pending)

    async def close(self) -> None:
        self._event.set()
