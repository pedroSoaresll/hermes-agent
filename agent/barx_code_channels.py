"""Which Slack channels are code channels (opened for one piece of work) and which session opened them.

The Slack adapter feeds this in-process cache from ``conversations.info``: a code channel carries
``properties.record_channel = {record_type: "agent_channel", record_id: "AC:<n>:<n>:<session_id>"}``, where
``session_id`` is the key passed to ``agents.conversations.create``. The barx_agent runtime reads it to run a
code-channel turn in that origin session. A code channel stays one for the process life; "not one" expires.
"""

from __future__ import annotations

import time
from typing import Any

_NEGATIVE_TTL_S = 600.0
# Only keys Barx itself opens channels with may select a barx-agent session.
_TRUSTED_ORIGINS = ("jira:", "agent:main:slack:")
_now = time.monotonic
_cache: dict[str, tuple[bool, str | None, float]] = {}  # channel id -> (is code channel, origin key, expires at)


def _entry(chat_id: Any) -> tuple[bool, str | None, float] | None:
    """The live entry for a channel; thread-scoped ids (``C123:171.1``) count as their channel."""
    entry = _cache.get(str(chat_id or "").split(":", 1)[0])
    return entry if entry and _now() < entry[2] else None


def _trusted_origin(origin: str, channel: dict[str, Any], own_bot_user_id: str) -> bool:
    """The origin counts only on a channel this bot created, and a Slack key only for the channel's own workspace:
    another app's channel must not be able to pick which session a turn resumes."""
    if not own_bot_user_id or channel.get("creator") != own_bot_user_id or not origin.startswith(_TRUSTED_ORIGINS):
        return False
    if origin.startswith("jira:"):
        return True
    parts = origin.split(":")
    return len(parts) > 4 and parts[4] == channel.get("context_team_id")


def remember(channel_id: str, channel: dict[str, Any], own_bot_user_id: str) -> None:
    """Cache what a successful ``conversations.info`` said about ``channel_id``."""
    properties = channel.get("properties")
    record = properties.get("record_channel") if isinstance(properties, dict) else None
    if not isinstance(record, dict) or record.get("record_type") != "agent_channel":
        _cache[str(channel_id)] = (False, None, _now() + _NEGATIVE_TTL_S)
        return
    parts = str(record.get("record_id") or "").split(":", 3)  # the session id keeps its own colons
    origin = parts[3] if len(parts) == 4 and parts[0] == "AC" else ""
    _cache[str(channel_id)] = (True, origin if _trusted_origin(origin, channel, own_bot_user_id) else None, float("inf"))


def is_known(chat_id: Any) -> bool:
    return _entry(chat_id) is not None


def is_code_channel(chat_id: Any) -> bool:
    entry = _entry(chat_id)
    return bool(entry and entry[0])


def origin_key(chat_id: Any) -> str | None:
    """The trusted session key that opened this code channel, else None."""
    entry = _entry(chat_id)
    return entry[1] if entry else None


def clear() -> None:
    _cache.clear()
