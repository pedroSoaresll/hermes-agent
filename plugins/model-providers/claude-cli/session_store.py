"""Which Claude Code session an agent-mode call may resume, and when it must start a fresh one.

A session is resumed only after a clean result, when Hermes has not compressed the transcript since
(G3): a killed, timed-out or compressed session could hold a half-run tool batch or a history
Hermes no longer has, and replaying that is how a tool runs twice. A fresh session reuses the same
id, so everything keyed on it (the MCP run id) stays stable, after its stale session file is removed.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import uuid
from pathlib import Path
from typing import Any

_STATE = "session-state.jsonl"
STATE_DIRNAME = "cc-state"  # beside cc-home and cc-work, never inside the run's reach by design (G2, G3)


def session_uuid(hermes_session_id: str) -> str:
    """G2: stable per Hermes session, distinct across sessions, valid as ``--session-id``."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "hermes-session:" + hermes_session_id))


def digest(messages: list[dict[str, Any]]) -> str:
    """Identity of a message prefix: role and content only, so tool-call ids and metadata do not matter."""
    canonical = [[str(m.get("role")), json.dumps(m.get("content"), sort_keys=True, default=str)]
                 for m in messages]
    return hashlib.sha256(json.dumps(canonical).encode("utf-8")).hexdigest()


def mark(home: Path, session: str, clean: bool, *, count: int = 0, prefix_digest: str = "") -> None:
    """Append one record. Written before spawn with ``clean=False``, and again with ``clean=True``
    after a clean result, so a process that dies in between leaves the unclean one last."""
    home.mkdir(parents=True, exist_ok=True)
    with open(home / _STATE, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"uuid": session, "clean": clean, "count": count, "digest": prefix_digest}) + "\n")


def last_record(home: Path, session: str) -> dict[str, Any] | None:
    try:
        lines = (home / _STATE).read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict) and record.get("uuid") == session:
            return record
    return None


def should_resume(home: Path, session: str, compressed: bool) -> bool:
    record = last_record(home, session)
    return bool(record and record.get("clean") is True and not compressed)


def _stored(home: Path, session: str) -> list[Path]:
    """The session's own transcript files (exact name, regular, not behind a link)."""
    return [p for p in (home / ".claude" / "projects").glob(f"*/{session}.jsonl")
            if p.is_file() and not p.is_symlink() and not p.parent.is_symlink()]


def discard(home: Path, session: str) -> None:
    """Remove the stored session so ``--session-id`` can create it again."""
    for path in _stored(home, session):
        with contextlib.suppress(OSError):
            path.unlink()


def session_exists(home: Path, session: str) -> bool:
    return bool(_stored(home, session))
