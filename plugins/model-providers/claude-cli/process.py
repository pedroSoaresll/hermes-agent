"""Halt markers, host-wide slots and the ``claude`` child's process group (POSIX)."""

from __future__ import annotations

import contextlib
import logging
import os
import signal
import stat
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from hermes_cli.process_identity import release_process_group_once_empty, spawn_owned

from .errors import (
    ClaudeCLIBusyError, ClaudeCLIConfigError, ClaudeCLIError, ClaudeCLIHaltedError, ClaudeCLIInterruptedError,
    ClaudeCLITimeoutError)

logger = logging.getLogger("hermes.claude_cli")
_POLL_SECONDS = 0.05
_TERM_GRACE_SECONDS = 3.0
_CHILD_OOM_SCORE_ADJ = 1000
_POOL_PREFIX = {"chat": "slot", "exec": "exec"}
_SIGKILL = getattr(signal, "SIGKILL", signal.SIGTERM)


def prefer_as_oom_victim(pid: int, proc_root: Path = Path("/proc")) -> None:
    """The child inherits the gateway unit's negative OOMScoreAdjust; raise it so a global OOM ends
    the CLI before the host's pods. Never lowers it. Best effort: no /proc (macOS) leaves it."""
    with contextlib.suppress(OSError, ValueError):
        score = proc_root / str(pid) / "oom_score_adj"
        if int(score.read_text(encoding="ascii")) < _CHILD_OOM_SCORE_ADJ:
            score.write_text(str(_CHILD_OOM_SCORE_ADJ), encoding="ascii")


def require_not_halted(markers: tuple[Path, ...]) -> None:
    """Refuse while any marker exists. A marker that cannot be checked counts as present; nothing
    here ever creates or removes one."""
    for marker in markers:
        try:
            os.lstat(marker)  # a dangling link is a marker too
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise ClaudeCLIHaltedError(f"claude-cli halt: marker {marker} cannot be checked ({exc.strerror})") from exc
        raise ClaudeCLIHaltedError(f"claude-cli halt: marker {marker} is present")


def _try_lock(path: Path) -> IO[str] | None:
    import fcntl

    handle = open(path, "a", encoding="utf-8")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def open_lock_file(path: Path) -> IO[str]:
    """Open a lock file a same-uid run could have replaced, fail closed: never block (a FIFO would
    hang the open forever), never follow a symlink, and accept only a regular file. Anything else
    raises ``ClaudeCLIConfigError`` instead of wedging the profile or leaking a raw ``OSError``."""
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    except OSError as exc:
        raise ClaudeCLIConfigError(f"claude-cli: lock {path} cannot be opened safely ({exc.strerror})") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ClaudeCLIConfigError(f"claude-cli: lock {path} is not a regular file; refusing to use it")
        return os.fdopen(fd, "a", encoding="utf-8")
    except BaseException:
        os.close(fd)
        raise


def try_lock_regular(path: Path) -> IO[str] | None:
    """``_try_lock`` over :func:`open_lock_file`: ``None`` when another opener holds the lock."""
    import fcntl

    handle = open_lock_file(path)
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    except BaseException:
        handle.close()
        raise
    return handle


@contextlib.contextmanager
def slot(directory: Path, count: int, wait_seconds: float, interrupted: threading.Event, *,
         pool: str = "chat") -> Iterator[None]:
    """Hold one of ``count`` file locks. Locks are per open file, so the limit holds across threads,
    the gateway and every worker process, and a dead holder releases its slot by itself. Two pools
    share the directory: ``chat`` (``slot-N.lock``) and ``exec`` (``exec-N.lock``, agent mode and the
    cc-exec lane); one never takes the other's lock."""
    if pool not in _POOL_PREFIX:
        raise ValueError(f"unknown slot pool {pool!r}")
    prefix = _POOL_PREFIX[pool]
    take = try_lock_regular if pool == "exec" else _try_lock  # exec locks sit where agent runs may reach
    directory.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + wait_seconds
    while True:
        for index in range(count):
            if handle := take(directory / f"{prefix}-{index}.lock"):
                with handle:
                    yield
                return
        if time.monotonic() >= deadline:
            raise ClaudeCLIBusyError(f"claude-cli: no free slot among {count} within {wait_seconds:g}s")
        if interrupted.wait(_POLL_SECONDS):
            raise ClaudeCLIInterruptedError("claude-cli call interrupted while waiting for a slot")


def _signal_group(pgid: int, signum: int) -> None:
    # Nothing left in the group (macOS answers EPERM for a group of only zombies).
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, signum)  # windows-footgun: ok — the claude-cli provider is POSIX-only (module docstring); only the Linux host runs it


def _kill_group(proc: subprocess.Popen[bytes]) -> None:
    """Kill the CLI and everything it started; also run after a clean exit, for what it left behind."""
    if proc.poll() is None:
        _signal_group(proc.pid, signal.SIGTERM)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=_TERM_GRACE_SECONDS)
    _signal_group(proc.pid, _SIGKILL)
    with contextlib.suppress(subprocess.TimeoutExpired):  # stuck in the kernel: do not stall the turn
        proc.wait(timeout=_TERM_GRACE_SECONDS)


@dataclass(frozen=True)
class Finished:
    returncode: int
    stdout: str
    stderr: str


def descendants(leader: int, proc_root: Path = Path("/proc")) -> set[int]:
    """Pids of the live (non-zombie) descendants of ``leader``, found through parent links so a child
    that started its own session or group still counts. Empty when nothing can be listed."""
    parents: dict[int, int] = {}
    try:
        entries = [e for e in proc_root.iterdir() if e.name.isdigit()]
    except OSError:
        entries = None
    if entries is not None:
        for entry in entries:
            with contextlib.suppress(OSError, ValueError, IndexError):
                stat = (entry / "stat").read_text(encoding="ascii", errors="replace")
                state, ppid = stat[stat.rindex(")") + 2:].split()[:2]
                if state not in ("Z", "X"):
                    parents[int(entry.name)] = int(ppid)
    else:
        with contextlib.suppress(OSError, subprocess.SubprocessError, ValueError):  # no /proc (macOS)
            listing = subprocess.run(
                ["ps", "-A", "-o", "pid=,ppid=,stat="], capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=5, check=False).stdout
            for row in listing.splitlines():
                pid, ppid, state = row.split()[:3]
                if not state.startswith("Z"):
                    parents[int(pid)] = int(ppid)
    found: set[int] = set()
    frontier = {leader}
    while frontier:
        frontier = {pid for pid, ppid in parents.items() if ppid in frontier and pid not in found}
        found |= frontier
    return found


class _Tail:
    """New complete lines of a file another process is appending to."""

    def __init__(self, path: Path) -> None:
        self._path, self._offset, self._partial = path, 0, b""

    def read(self, final: bool = False) -> list[str]:
        try:
            with open(self._path, "rb") as fh:
                fh.seek(self._offset)
                data = fh.read()
        except OSError:
            return []
        self._offset += len(data)
        *lines, self._partial = (self._partial + data).split(b"\n")
        if final and self._partial:
            lines.append(self._partial)
            self._partial = b""
        return [line.decode("utf-8-sig", errors="replace") + "\n" for line in lines]


def run(argv: list[str], *, stdin: str, env: dict[str, str], cwd: Path, scratch: Path, timeout: float,
        interrupted: threading.Event, on_line: Callable[[str], None] | None = None,
        inactivity: float | None = None, hard_cap: float | None = None,
        alive: Callable[[], bool] | None = None, halt_files: tuple[Path, ...] = (),
        on_spawned: Callable[[], None] | None = None) -> Finished:
    """Run one CLI in its own session. Its streams are files, so a helper that keeps stdout open
    cannot stall the reply and a CLI that stops reading cannot block the writer.

    Agent mode adds: ``on_line`` (each stdout line, as it appears), ``inactivity`` (kill after that
    many seconds without a line, unless a process started since the first line is still running or ``alive()``), ``hard_cap`` (kill
    after that many seconds regardless) and ``halt_files`` (polled every second, a marker kills the
    group; nothing here writes one) and ``on_spawned`` (called once the process exists, before the
    wait: agent mode releases its profile guard there)."""
    paths = {name: scratch / name for name in ("stdin", "stdout", "stderr")}
    paths["stdin"].write_text(stdin, encoding="utf-8")
    started = time.monotonic()
    deadline = started + timeout
    with open(paths["stdin"], "rb") as source, open(paths["stdout"], "wb") as out, open(paths["stderr"], "wb") as err:
        try:
            # Owned: the CLI and its group die with the gateway however it dies, so no orphan keeps a slot.
            proc = spawn_owned(argv, purpose="claude-cli", stdin=source, stdout=out, stderr=err, env=env, cwd=cwd)
        except OSError as exc:
            raise ClaudeCLIError(f"claude-cli could not start {argv[0]}: {exc}") from exc
        if on_spawned is not None:
            try:
                on_spawned()
            except BaseException:
                _kill_group(proc)
                release_process_group_once_empty(proc.pid, proc=proc)
                raise
        tail = _Tail(paths["stdout"]) if on_line else None
        last_line = next_halt_check = started
        # What ran when the stream began (``claude`` keeps its stdio MCP servers alive for the whole
        # session): only a process that appears later is a tool at work. No line yet: nothing is spared.
        baseline: set[int] | None = None
        try:
            prefer_as_oom_victim(proc.pid)
            while proc.poll() is None:
                if interrupted.wait(_POLL_SECONDS):
                    raise ClaudeCLIInterruptedError("claude-cli call interrupted")
                now = time.monotonic()
                if hard_cap is not None and now - started >= hard_cap:
                    raise ClaudeCLITimeoutError(f"claude-cli call hit its hard cap of {hard_cap:g}s")
                if now >= deadline:
                    raise ClaudeCLITimeoutError(f"claude-cli call timed out after {timeout:g}s")
                if tail and (lines := tail.read()):
                    if baseline is None:
                        baseline = descendants(proc.pid)
                    last_line = now
                    _deliver(on_line, lines)
                if inactivity is not None and now - last_line > inactivity:
                    if (baseline is not None and descendants(proc.pid) - baseline) or (alive is not None and alive()):
                        last_line = now  # a long silent tool is working, not hung
                    else:
                        raise ClaudeCLITimeoutError(
                            f"claude-cli call silent for {inactivity:g}s with no tool running")
                if halt_files and now >= next_halt_check:
                    next_halt_check = now + 1.0
                    require_not_halted(halt_files)
        finally:
            _kill_group(proc)
            release_process_group_once_empty(proc.pid, proc=proc)
        if tail:
            _deliver(on_line, tail.read(final=True))
    return Finished(-_SIGKILL if proc.returncode is None else proc.returncode,
                    *(paths[n].read_text(encoding="utf-8-sig", errors="replace") for n in ("stdout", "stderr")))


def _deliver(on_line: Callable[[str], None], lines: list[str]) -> None:
    for line in lines:
        try:
            on_line(line)
        except Exception:  # a translator bug must never kill a running session
            logger.exception("claude-cli on_line callback failed")
