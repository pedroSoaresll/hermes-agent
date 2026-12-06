"""Rows for tool calls an external process already ran (``executed_by``), handed from a provider to the turn loop.

``claude-cli`` in agent mode lets Claude Code run the shell, file and web tools itself. Those calls
reach Hermes only as history: a provider ``put``s the rows (an assistant row holding the calls and one
``tool`` row per call, each marked ``executed_by``) under the Hermes session id, and the turn loop
``take``s them right after the model response, persists them and never dispatches them again.
"""

from __future__ import annotations

import threading
from typing import Any

_LOCK = threading.Lock()
_ROWS: dict[str, list[dict[str, Any]]] = {}


def put(session_id: str, rows: list[dict[str, Any]]) -> None:
    """Replace what is waiting for ``session_id``. One turn has one model call in flight at a time."""
    with _LOCK:
        if rows:
            _ROWS[session_id] = list(rows)
        else:
            _ROWS.pop(session_id, None)


def take(session_id: str | None) -> list[dict[str, Any]]:
    if not session_id:
        return []
    with _LOCK:
        return _ROWS.pop(session_id, [])
