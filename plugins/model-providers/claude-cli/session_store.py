"""Which Claude Code session an agent-mode call may resume, and when it must start a fresh one.

G2: every record is signed (HMAC-SHA256) with a per-profile key kept in ``cc-state`` beside ``cc-home``,
and a clean record also seals the session transcript it describes. The run can write ``cc-home``, so
a line it appends or a transcript it plants carries no valid signature, and nothing unsigned is resumed.

A session is resumed only after a clean result, when Hermes has not compressed the transcript since
(G3): a killed, timed-out or compressed session could hold a half-run tool batch or a history
Hermes no longer has, and replaying that is how a tool runs twice. A fresh session reuses the same
id, so everything keyed on it (the MCP run id) stays stable, after its stale session file is removed.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
import stat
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


def _key(home: Path) -> bytes:
    """The profile's signing key: ``<profile>/cc-state/session.key``, 32 random bytes, mode 0600, created
    at first use. It is never put in an environment or a file the run is given. A key that is not a
    regular 32-byte file (a link, a truncation) is replaced, which invalidates every record signed
    before: those sessions start fresh."""
    directory = home.parent / STATE_DIRNAME
    if directory.is_symlink():
        directory.unlink()
    directory.mkdir(parents=True, exist_ok=True)
    directory.chmod(0o700)
    path = directory / "session.key"
    for _ in range(3):
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        except FileNotFoundError:
            pass
        except OSError:  # a link, or unreadable
            with contextlib.suppress(OSError):
                path.unlink()
        else:
            try:
                info = os.fstat(fd)
                data = os.read(fd, 64) if stat.S_ISREG(info.st_mode) and info.st_size == 32 else b""
            finally:
                os.close(fd)
            if len(data) == 32:
                return data
            with contextlib.suppress(OSError):
                path.unlink()
        temp = directory / f".key-{uuid.uuid4().hex}"
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.write(fd, os.urandom(32))
        finally:
            os.close(fd)
        try:
            os.link(temp, path)  # atomic and never replaces: two processes cannot end with two keys
        except FileExistsError:
            pass
        finally:
            temp.unlink(missing_ok=True)
    raise OSError(f"cannot establish the session key at {path}")


def _sign(home: Path, fields: dict[str, Any]) -> str:
    payload = json.dumps(fields, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hmac.new(_key(home), payload, hashlib.sha256).hexdigest()


def _transcript_mac(home: Path, session: str) -> str | None:
    """Signature of the session's transcript: "" when it has none, None when it is ambiguous (more
    than one copy) or unreadable."""
    stored = _stored(home, session)
    if not stored:
        return ""
    if len(stored) > 1:
        return None
    mac = hmac.new(_key(home), b"transcript:" + session.encode("utf-8") + b"\0", hashlib.sha256)
    try:
        with open(stored[0], "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                mac.update(chunk)
    except OSError:
        return None
    return mac.hexdigest()


def mark(home: Path, session: str, clean: bool, *, count: int = 0, prefix_digest: str = "") -> None:
    """Append one signed record. Written before spawn with ``clean=False``, and again with ``clean=True``
    after a clean result (sealing the transcript as it is then), so a process that dies in between
    leaves the unclean one last."""
    home.mkdir(parents=True, exist_ok=True)
    sealed = _transcript_mac(home, session) if clean else ""
    fields = {"uuid": session, "clean": clean, "count": count, "digest": prefix_digest,
              "jsonl": "!ambiguous" if sealed is None else sealed}
    with open(home / _STATE, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({**fields, "mac": _sign(home, fields)}) + "\n")


_SIGNED = ("uuid", "clean", "count", "digest", "jsonl")


def last_record(home: Path, session: str) -> dict[str, Any] | None:
    """The newest record of ``session``, or None when there is none or its signature does not verify:
    the newest line decides, so a forgery appended last gains nothing, and an earlier forged or legacy
    unsigned line costs nothing once a signed one follows. Dropping a trailing line to replay an older
    clean record fails the transcript seal, which no longer matches what the died run left."""
    try:
        lines = (home / _STATE).read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if not isinstance(record, dict) or record.get("uuid") != session:
            continue
        mac = record.get("mac")
        fields = {name: record.get(name) for name in _SIGNED}
        if not isinstance(mac, str) or not hmac.compare_digest(mac, _sign(home, fields)):
            return None
        return record
    return None


def should_resume(home: Path, session: str, compressed: bool) -> bool:
    record = last_record(home, session)
    if not (record and record.get("clean") is True and not compressed):
        return False
    current = _transcript_mac(home, session)
    return current is not None and hmac.compare_digest(current, str(record.get("jsonl")))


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
