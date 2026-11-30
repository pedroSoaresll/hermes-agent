"""Slack Code channels: one dedicated channel per agent task (ADR-0050, Slack agent-design guide).

What this module implements today:

* Start from the request. ``agents.conversations.create`` is sent with the origin channel and message,
  and the channel is named after the request. Slack sets the privacy from the origin; this module does
  not invite anyone itself.
* One channel per task. A task-to-channel map is keyed by ``session_id``; re-pickup of a task whose
  channel is open returns that channel without calling create. An ARCHIVED task is created again on
  pickup (its record is not reused). Slack documents ``session_id`` as an idempotency key for
  ``agents.conversations.create``.
* Work goes in artifacts. ``publish_view`` attaches named views (diff, html, canvas, block_kit).

NOT implemented here (stated so nobody reads this module as the whole lifecycle):

* Ask-and-wait before a choice that is a guess. No mechanism asks in the channel and waits.
* Summary then archive. ``archive`` needs a ``summary_message_ts``, but nothing posts the summary to
  the originating thread first, and no caller invokes ``archive``.
* Requester invite. Not requested and not verified.

The whole path is gated by ``platforms.slack.extra.code_channels.enabled`` (default false). With the
flag off, no method here calls Slack. Enabling it needs the ``code_channels:manage`` bot scope, which is
a founder-held grant.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

_SLUG_RE = re.compile(r"[^a-z0-9]+")
_MAX_NAME = 80


def code_channels_enabled(extra: dict[str, Any] | None) -> bool:
    """Opt-in gate. Anything but an explicit true value keeps the feature off."""
    block = (extra or {}).get("code_channels")
    if isinstance(block, dict):
        value = block.get("enabled", False)
    else:
        value = False
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return value is True


def channel_name_from_request(request: str, *, fallback: str = "agent-task") -> str:
    """Slack channel names are lowercase, hyphenated, at most 80 characters."""
    slug = _SLUG_RE.sub("-", (request or "").lower()).strip("-")
    slug = slug[:_MAX_NAME].strip("-")
    return slug or fallback


def session_id_for(origin_channel_id: str, origin_thread_ts: str) -> str:
    """Stable idempotency key for one task: the same origin thread always maps to one session."""
    digest = hashlib.sha256(
        f"{origin_channel_id}:{origin_thread_ts}".encode()
    ).hexdigest()
    return f"ses_{digest[:24]}"


@dataclass(frozen=True)
class CodeChannelRecord:
    session_id: str
    channel_id: str
    origin_channel_id: str
    origin_message_ts: str
    name: str
    archived: bool = False


class TaskChannelMap:
    """Atomic JSON map of session_id -> code channel, persisted before the first Slack write.

    Writes go to a temp file that is then renamed, so a crash never leaves a half-written map.
    A lock serializes the read-modify-write inside one process.
    """

    def __init__(self, path: Path):
        self._path = Path(path)
        self._lock = asyncio.Lock()
        # Per-session locks live on the store, not the per-call service: the adapter builds a new
        # CodeChannelService on every call, so a lock held there never coordinates two pickups.
        self._session_locks: dict[str, asyncio.Lock] = {}

    def session_lock(self, session_id: str) -> asyncio.Lock:
        return self._session_locks.setdefault(session_id, asyncio.Lock())

    def _read(self) -> dict[str, dict[str, Any]]:
        """Read the map. A missing file is an empty map (first use). An unreadable, corrupt, or
        wrong-shaped file raises CodeChannelMapError: treating it as empty would let the next write
        erase every existing mapping and open a second channel for a task that already has one."""
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as exc:
            raise CodeChannelMapError(
                f"code-channel map unreadable at {self._path}: {exc}"
            ) from exc
        if not isinstance(data, dict) or not all(
            isinstance(v, dict) for v in data.values()
        ):
            raise CodeChannelMapError(
                f"code-channel map at {self._path} has an unexpected shape; not overwriting it"
            )
        for key, entry in data.items():
            # Every record must carry exactly the fields CodeChannelRecord needs. A record with
            # missing or extra fields would otherwise fail later with TypeError, not the map error.
            try:
                CodeChannelRecord(**entry)
            except TypeError as exc:
                raise CodeChannelMapError(
                    f"code-channel map entry {key!r} at {self._path} is malformed ({exc}); "
                    "not overwriting it"
                ) from exc
        return data

    def _write(self, data: dict[str, dict[str, Any]]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(
            dir=str(self._path.parent), prefix=".code-channels-", suffix=".json"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh, sort_keys=True, indent=2)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self._path)
        except BaseException:
            with _suppress_os():
                os.unlink(tmp)
            raise

    async def get(self, session_id: str) -> Optional[CodeChannelRecord]:
        async with self._lock:
            raw = self._read().get(session_id)
        return CodeChannelRecord(**raw) if raw else None

    async def put(self, record: CodeChannelRecord) -> None:
        async with self._lock:
            data = self._read()
            data[record.session_id] = record.__dict__.copy()
            self._write(data)

    async def mark_archived(self, session_id: str) -> None:
        async with self._lock:
            data = self._read()
            if session_id in data:
                data[session_id]["archived"] = True
                self._write(data)


class _suppress_os:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return exc_type is not None and issubclass(exc_type, OSError)


class CodeChannelService:
    """Owns the create / reuse / archive lifecycle for one Slack client.

    ``client`` is an ``AsyncWebClient``-shaped object with the ``agents_*`` methods. Every Slack
    call goes through ``_call`` so errors come back as ``CodeChannelError`` with Slack's code.
    """

    def __init__(self, client: Any, store: TaskChannelMap):
        self._client = client
        self._store = store

    async def open_or_resume(
        self,
        *,
        request_text: str,
        origin_channel_id: str,
        origin_message_ts: str,
        origin_thread_ts: str,
        is_private: Optional[bool] = None,
    ) -> CodeChannelRecord:
        """Return the task's channel, creating it only the first time."""
        session_id = session_id_for(origin_channel_id, origin_thread_ts)
        # Serialize get-create-put per session: two concurrent pickups of one thread must not both
        # reach agents_conversations_create. The lock is the store's, so it holds across services.
        async with self._store.session_lock(session_id):
            return await self._open_or_resume_locked(
                session_id=session_id,
                request_text=request_text,
                origin_channel_id=origin_channel_id,
                origin_message_ts=origin_message_ts,
                is_private=is_private,
            )

    async def _open_or_resume_locked(
        self,
        *,
        session_id: str,
        request_text: str,
        origin_channel_id: str,
        origin_message_ts: str,
        is_private: Optional[bool],
    ) -> CodeChannelRecord:
        # Fail closed: an unreadable map stops here, before any Slack create. Reading it first is what
        # prevents a second channel when the map exists but cannot be parsed.
        existing = await self._store.get(session_id)
        if existing is not None and not existing.archived:
            return existing
        name = channel_name_from_request(request_text)
        kwargs: dict[str, Any] = {
            "name": name,
            "session_id": session_id,
            "origin_channel_id": origin_channel_id,
            "origin_message_ts": origin_message_ts,
        }
        if is_private is not None:
            kwargs["is_private"] = is_private
        response = await self._call("agents_conversations_create", **kwargs)
        channel_id = str(
            response.get("channel_id")
            or (response.get("channel") or {}).get("id")
            or ""
        )
        if not channel_id:
            raise CodeChannelError(
                "create_no_channel_id", "Slack returned no channel id"
            )
        record = CodeChannelRecord(
            session_id=session_id,
            channel_id=channel_id,
            origin_channel_id=origin_channel_id,
            origin_message_ts=origin_message_ts,
            name=name,
        )
        try:
            await self._store.put(record)
        except (OSError, CodeChannelMapError) as exc:
            # The channel exists in Slack but is not recorded. Say so, with its id, so it can be
            # reconciled; a retry would otherwise open a second channel for the same task.
            raise CodeChannelMapError(
                f"channel {channel_id} was created but its task map entry could not be saved; "
                f"reconcile it before retrying ({exc})"
            ) from exc
        return record

    async def set_status(self, record: CodeChannelRecord, status: str) -> None:
        if status not in {"processing", "active", "suspended", "closed"}:
            raise ValueError(f"undocumented session status: {status!r}")
        await self._call(
            "agents_sessions_setStatus", channel_id=record.channel_id, status=status
        )

    async def set_context_bar(
        self, record: CodeChannelRecord, items: list[dict[str, str]]
    ) -> None:
        """Context bar: up to five items. The array replaces the previous set."""
        if len(items) > 5:
            raise ValueError("context bar takes at most five items")
        await self._call(
            "agents_conversations_setProperties",
            channel_id=record.channel_id,
            code_channel={"context_bar_items": items},
        )

    async def publish_view(
        self,
        record: CodeChannelRecord,
        *,
        view_key: str,
        name: str,
        view_type: str,
        content: Optional[str] = None,
        base_branch: Optional[str] = None,
        head_branch: Optional[str] = None,
        pr_url: Optional[str] = None,
    ) -> dict[str, Any]:
        """Named artifact: a stable ``view_key`` updates in place. Diff views are one per channel,
        so their label comes from the branch names, not from ``name``."""
        if view_type not in {"html", "diff", "block_kit", "canvas"}:
            raise ValueError(f"unknown view type {view_type!r}")
        kwargs: dict[str, Any] = {
            "channel_id": record.channel_id,
            "type": view_type,
            "view_key": view_key,
            "name": name,
        }
        if content is not None:
            kwargs["content"] = content
        if view_type == "diff":
            if base_branch:
                kwargs["base_branch"] = base_branch
            if head_branch:
                kwargs["head_branch"] = head_branch
            if pr_url:
                kwargs["pr_url"] = pr_url
        return await self._call("agents_conversations_setView", **kwargs)

    async def archive(
        self, record: CodeChannelRecord, *, summary_message_ts: str
    ) -> None:
        """Archive after the summary is posted. ``already_archived`` counts as done."""
        try:
            await self._call(
                "agents_conversations_archive",
                channel_id=record.channel_id,
                summary_message_ts=summary_message_ts,
            )
        except CodeChannelError as exc:
            if exc.code != "already_archived":
                raise
        await self._store.mark_archived(record.session_id)

    async def _call(self, method: str, **kwargs: Any) -> dict[str, Any]:
        try:
            response = await getattr(self._client, method)(**kwargs)
        except (
            Exception
        ) as exc:  # slack_sdk raises SlackApiError with response["error"]
            code = _error_code(exc) or "unknown"
            raise CodeChannelError(code, f"{method} failed: {code}") from exc
        data = response.data if hasattr(response, "data") else response
        if not isinstance(data, dict) or not data.get("ok", True):
            code = (
                (data or {}).get("error", "unknown")
                if isinstance(data, dict)
                else "unknown"
            )
            raise CodeChannelError(str(code), f"{method} failed: {code}")
        return data


class CodeChannelError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class CodeChannelMapError(RuntimeError):
    """The task map cannot be read or written. The caller must not open a channel while this holds."""


def _error_code(exc: BaseException) -> Optional[str]:
    response = getattr(exc, "response", None)
    if response is not None:
        data = getattr(response, "data", response)
        if isinstance(data, dict) and data.get("error"):
            return str(data["error"])
    return None
