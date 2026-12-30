"""Per-task worker log: rotation, per-run sections and the exit trailer, split out of
``hermes_cli.kanban_db_dispatch``."""

from __future__ import annotations

import contextlib
import errno
import logging
import os
import re
import shutil
import stat
import threading
from pathlib import Path
from typing import Optional

from hermes_cli.quiet_single_query import KANBAN_WORKER_EXIT_TRAILER

EXIT_TRAILER_RE = re.compile(
    r"^" + re.escape(KANBAN_WORKER_EXIT_TRAILER) + r"(\d+)\s*$", re.MULTILINE,
)

_log = logging.getLogger(__name__)

DEFAULT_LOG_ROTATE_BYTES = 2 * 1024 * 1024   # 2 MiB
DEFAULT_LOG_BACKUP_COUNT = 1

# Exact post-rotation byte offsets captured when ``_default_spawn`` opens a worker log,
# consumed once by ``_spawn_one`` so the respawn guard reads only the current attempt's slice.
_SPAWN_LOG_OFFSETS_LOCK = threading.Lock()
_SPAWN_LOG_OFFSETS: dict[tuple[str, str], int] = {}


def worker_log_rotation_config(kanban_cfg: Optional[dict] = None) -> tuple[int, int]:
    """Return ``(rotate_bytes, backup_count)`` for worker log rotation.
    Defaults: rotate at 2 MiB, keep one backup (``.log.1``); both overridable
    from ``config.yaml``.
    """
    if kanban_cfg is None:
        try:
            from hermes_cli.config import load_config

            kanban_cfg = (load_config().get("kanban") or {})
        except Exception:
            kanban_cfg = {}
    kanban_cfg = kanban_cfg or {}
    from hermes_cli.kanban_db_dispatch import _positive_int
    max_bytes = _positive_int(kanban_cfg.get("worker_log_rotate_bytes"), DEFAULT_LOG_ROTATE_BYTES, minimum=1)
    backup_count = _positive_int(kanban_cfg.get("worker_log_backup_count"), DEFAULT_LOG_BACKUP_COUNT, minimum=0)
    return max_bytes, backup_count


def _rotated_log_path(log_path: Path, generation: int) -> Path:
    return log_path.with_suffix(log_path.suffix + f".{generation}")


def _open_regular(path: Path, flags: int, mode: int = 0o660) -> int:
    """``os.open`` that never goes through a link and only returns a regular file with no second
    name: the logs folder is writable by more than the dispatcher, so a log name may be a planted
    symbolic or hard link. Where ``O_NOFOLLOW`` is missing, a creating open is made exclusive and
    the name is checked again."""
    try:
        before = os.lstat(path)
    except FileNotFoundError:
        before = None
    if before is not None and not stat.S_ISREG(before.st_mode):
        raise OSError(errno.ELOOP, "not a regular file", str(path))
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    if before is None and not nofollow and flags & os.O_CREAT:
        flags |= os.O_EXCL
    fd = os.open(path, flags | nofollow | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0), mode)
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode) or not (nofollow or stat.S_ISREG(os.lstat(path).st_mode)):
            raise OSError(errno.ELOOP, "not a regular file", str(path))
        if opened.st_nlink > 1:
            raise OSError(errno.EMLINK, "file has more than one hard link", str(path))
        if hasattr(os, "set_blocking") and hasattr(os, "O_NONBLOCK"):
            os.set_blocking(fd, True)  # only the open must not wait (a FIFO); the worker inherits this fd
    except BaseException:
        os.close(fd)
        raise
    return fd


def _is_sole_name_of(path: Path, info) -> bool:
    """True when ``path`` itself is still the file ``info`` describes and its only hard link."""
    try:
        named = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISREG(named.st_mode) and named.st_nlink <= 1 and os.path.samestat(named, info)


def _strip_other_bits(fd: int, path: Path) -> None:
    """Drop the world bits of the open file ``fd``, through the descriptor so a link swapped in at
    ``path`` is not chmodded. Only a platform without ``fchmod`` goes by name, and only while the
    name is still that file and its only one."""
    info = os.fstat(fd)
    if not info.st_mode & 0o007:
        return
    if hasattr(os, "fchmod"):
        os.fchmod(fd, info.st_mode & 0o7770)
    elif _is_sole_name_of(path, info):
        os.chmod(path, info.st_mode & 0o7770)


def open_log_for_read(path: Path):
    """Binary reader of a log file; ``OSError`` when it is missing, a symbolic or hard link or not a
    regular file."""
    fd = _open_regular(path, os.O_RDONLY)
    return os.fdopen(fd, "rb")


def rotate_worker_log(
    log_path: Path,
    max_bytes: int,
    backup_count: int = DEFAULT_LOG_BACKUP_COUNT,
) -> None:
    """Rotate ``<log>`` when it exceeds ``max_bytes``: ``<log>`` → ``<log>.1``,
    older generations shift up to ``backup_count``.
    """
    try:
        info = os.lstat(log_path)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink > 1 or info.st_size <= max_bytes:
            return  # a link or special file stays where it is: ``open_worker_log`` refuses it
        from hermes_cli.kanban_db_dispatch import _positive_int
        backup_count = _positive_int(backup_count, DEFAULT_LOG_BACKUP_COUNT, minimum=0)
        if backup_count == 0:
            log_path.unlink()
            return
        oldest = _rotated_log_path(log_path, backup_count)
        with contextlib.suppress(OSError):
            if oldest.exists():
                oldest.unlink()
        for generation in range(backup_count - 1, 0, -1):
            src = _rotated_log_path(log_path, generation)
            if not src.exists():
                continue
            with contextlib.suppress(OSError):
                src.rename(_rotated_log_path(log_path, generation + 1))
        rotated = _rotated_log_path(log_path, 1)
        log_path.rename(rotated)
        # A log written before worker logs were made private would carry its mode into the backup.
        with open_log_for_read(rotated) as f:
            _strip_other_bits(f.fileno(), rotated)
    except OSError:
        pass


def open_worker_log(log_path: Path):
    """Rotate ``log_path``, then open it for binary append as the worker's stdout/stderr."""
    rotate_worker_log(log_path, *worker_log_rotation_config())
    # Worker output is durable and may quote secrets: never world-readable. Only the other bits
    # are stripped (a shared-group home keeps group access), and a log created before this fix
    # is tightened on its next open.
    # A private log owned by another account (shared-group home) is reopened as is: chmod would
    # raise EPERM. One that is still world-readable fails closed, with the descriptor released.
    fd = _open_regular(log_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT)
    try:
        _strip_other_bits(fd, log_path)
    except BaseException:
        os.close(fd)
        raise
    return os.fdopen(fd, "ab")


# Opens each run's section of the append-mode task log, so a dead run is never read through an
# earlier run's exit trailer or output.
RUN_LOG_HEADER = "[kanban-worker-run] id="


def write_run_header(log_f, run_id) -> None:
    """Mark where run ``run_id``'s output starts. Written to the fd itself, before the worker
    inherits it, so nothing sits in a buffer behind the worker's own output."""
    os.write(log_f.fileno(), f"\n{RUN_LOG_HEADER}{run_id}\n".encode())


def latest_run_section(raw: str) -> str:
    """``raw`` from after the newest run header; all of it when the tail holds none (the newest
    run's output is longer than the tail, or the log predates the header)."""
    start = raw.rfind(f"\n{RUN_LOG_HEADER}")
    if start == -1:
        if not raw.startswith(RUN_LOG_HEADER):
            return raw
        start = 0
    else:
        start += 1
    return raw[start:].partition("\n")[2]


def worker_log_exit_code(task_id: str, board: Optional[str] = None) -> Optional[int]:
    """Exit code from the trailer the worker CLI wrote to its own log; None when absent.

    The durable twin of the dispatcher's reaped-exit registry: written by the worker itself
    (``hermes_cli.quiet_single_query.exit_single_query``), so it is there whether
    or not the process running this sweep ever reaped the worker. Only the newest
    run's section counts (the log is append-mode across re-runs); last trailer wins.
    """
    from hermes_cli import kanban_db as _kb
    try:
        raw = _kb.read_worker_log(task_id, tail_bytes=4000, board=board)
    except Exception:  # health: allow BLE001 -- moved best-effort read: one unreadable log must not abort the crash sweep
        return None
    matches = EXIT_TRAILER_RE.findall(latest_run_section(raw or ""))
    return int(matches[-1]) if matches else None


def _expected_account(info, folder) -> bool:
    """True when a log's owner or group is one this home writes logs with: this process's user or
    groups (a shared-group home), or the logs folder's owner or group."""
    if not hasattr(os, "geteuid"):
        return True  # no POSIX ownership to compare
    users = (os.geteuid(), folder.st_uid)  # windows-footgun: ok -- returned above without geteuid
    groups = {os.getegid(), *os.getgroups(), folder.st_gid}  # windows-footgun: ok -- same gate
    return info.st_uid in users or info.st_gid in groups


def _move_log_to_new_file(log_path: Path) -> None:
    """Move the log to ``<log>.prev`` and carry its history into a new file. An earlier run's process
    that is still alive keeps its descriptor on the moved file, so its late output and exit trailer
    cannot land in the new run's section. A symbolic or hard link or special file is neither moved nor
    copied."""
    rotate_worker_log(log_path, *worker_log_rotation_config())
    previous = log_path.with_name(log_path.name + ".prev")
    try:
        info = os.lstat(log_path)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink > 1:
            return  # ``open_worker_log`` refuses it
        os.replace(log_path, previous)
    except OSError:
        return  # no log yet, or it cannot be moved (Windows refuses while it is held open): append
    try:
        history = open_log_for_read(previous)
    except OSError:
        _log.warning("kanban: history of %s not carried over", log_path, exc_info=True)
        return
    with history:
        if not _expected_account(os.fstat(history.fileno()), os.stat(previous.parent)):
            _log.warning("kanban: history of %s belongs to an unexpected account; not carried over", log_path)
            return
        with contextlib.suppress(OSError):  # another account's file in a shared-group home
            _strip_other_bits(history.fileno(), previous)
        with open_worker_log(log_path) as fresh:
            shutil.copyfileobj(history, fresh)


def open_task_worker_log(task, board: Optional[str]):
    """Per-task log (a re-run on unblock appends to its history, never overwrites), one file
    per run so no earlier process writes into it, rotated first. Anchored at the board root (not the shared kanban root) so
    `hermes kanban log` reads its own file and boards sharing task ids don't
    collide. Reached as ``kanban_db_dispatch._open_worker_log``."""
    from hermes_cli import kanban_db as _kb
    log_path = _kb.worker_log_path(task.id, board=board)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    run_id = getattr(task, "current_run_id", None)
    if run_id is not None:
        _move_log_to_new_file(log_path)
    log_f = open_worker_log(log_path)
    if run_id is not None:
        write_run_header(log_f, run_id)
    return log_f


def worker_log_size(task_id: str, *, board: Optional[str] = None) -> int:
    """Current byte size of ``task_id``'s worker log, or 0 when missing/unreadable."""
    from hermes_cli import kanban_db as _kb
    try:
        return _kb.worker_log_path(task_id, board=board).stat().st_size
    except OSError:
        return 0


def record_spawn_log_offset(task_id: str, board: Optional[str], offset: int) -> None:
    """Stash the post-rotation launch byte offset for ``_spawn_one`` to persist."""
    with _SPAWN_LOG_OFFSETS_LOCK:
        _SPAWN_LOG_OFFSETS[(task_id, board or "")] = max(0, int(offset))


def consume_spawn_log_offset(
    task_id: str, board: Optional[str], *, fallback: Optional[int] = None,
) -> Optional[int]:
    """Pop the launch offset recorded by ``_default_spawn``, falling back to ``fallback``."""
    with _SPAWN_LOG_OFFSETS_LOCK:
        recorded = _SPAWN_LOG_OFFSETS.pop((task_id, board or ""), None)
    if recorded is not None:
        return recorded
    return max(0, int(fallback)) if fallback is not None else None


def read_worker_log_from_offset(
    task_id: str, offset: int, *, tail_bytes: int = 4000, board: Optional[str] = None,
) -> str:
    """Read only the bytes written at or after ``offset`` (never prior attempts' output).

    If the file rotated or shrank below ``offset``, reads from byte 0; if nothing was appended
    after ``offset``, returns ``""``. Caps reads at the final ``tail_bytes`` of the current
    attempt's slice so a large attempt log stays bounded without dipping below ``offset``.
    """
    from hermes_cli import kanban_db as _kb
    try:
        path = _kb.worker_log_path(task_id, board=board)
        with open(path, "rb") as f:
            size = os.fstat(f.fileno()).st_size
            start = 0 if offset < 0 or offset > size else offset
            if start >= size:
                return ""
            read_start = max(start, size - tail_bytes) if tail_bytes > 0 else start
            f.seek(read_start)
            if read_start > start:
                probe = f.tell()
                if not f.readline().endswith(b"\n") and f.tell() >= size:
                    f.seek(probe)
            return f.read().decode("utf-8", errors="replace")
    except (OSError, ValueError):  # ValueError: the id names no log file
        return ""
