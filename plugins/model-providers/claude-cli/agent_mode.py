"""Agent mode (``claude_cli.execution: claude``): Claude Code runs the tools itself.

This module owns what the chat path never needed: a persistent per-profile ``cc-home`` (the session
store ``--resume`` reads), a per-call regenerated ``settings.json`` (the PreToolUse halt hook),
``mcp.json`` (the bridge servers, each with an explicit env) and the system-prompt addendum, and the
argv and environment that go with them. Nothing here is reachable while ``execution`` is ``hermes``.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import secrets
import shutil
import stat
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hermes_constants import get_hermes_home

from . import process, session_store
from .errors import ClaudeCLIBusyError, ClaudeCLIConfigError
from .settings import PROFILE_ENV_GRANTS, ClaudeCLISettings, tier_model_id

_NO_KUBE = "/dev/null"
# ``--resume`` needs exactly one file: ``projects/<cwd>/<session>.jsonl`` of the session being resumed.
# Everything else in the config directory (settings, agents, skills, other sessions, sidecars) goes.
_SESSION_FILE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\.jsonl")


@dataclass(frozen=True)
class RunDirs:
    home: Path
    work: Path
    settings: Path
    mcp: Path
    append: Path
    tmp: Path
    hook: Path | None = None


def default_mcp_servers() -> dict[str, Any]:
    """The Hermes tool bridge (kanban_*, web, skills ...), launched by Claude Code over stdio."""
    return {"hermes-tools": {"command": sys.executable, "args": ["-m", "agent.transports.hermes_tools_mcp_server"]}}


def _open_up(path: Path) -> None:
    """G4: give the owner access to every real directory under (and the parent of) ``path``. A run can
    chmod what it made to 0555 or 000; links are never followed or chmodded."""
    def real_dir(p: Path) -> bool:
        try:
            return stat.S_ISDIR(os.lstat(p).st_mode)
        except OSError:
            return False

    if real_dir(path.parent):
        with contextlib.suppress(OSError):
            os.chmod(path.parent, os.lstat(path.parent).st_mode | 0o700)
    stack = [path]
    while stack:
        current = stack.pop()
        if not real_dir(current):
            continue
        with contextlib.suppress(OSError):
            os.chmod(current, os.lstat(current).st_mode | 0o700)
        with contextlib.suppress(OSError):
            stack.extend(current / name for name in os.listdir(current))


def _remove(path: Path) -> None:
    """G4: remove ``path`` or fail closed. A refusal is retried once after chmod; an entry that is
    still there afterwards raises, so a run never starts next to something it was meant to lose."""
    for attempt in (0, 1):
        try:
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)
        except OSError:
            if attempt == 0:
                _open_up(path)
                continue
        break
    if os.path.lexists(path):
        raise ClaudeCLIConfigError(f"claude-cli agent mode: cannot remove {path}; refusing to run next to it")


# AGENTS.md is what Claude Code reads when no CLAUDE.md is found, so a run could plant it the same way.
_INSTRUCTION_NAMES = frozenset({"CLAUDE.md", "CLAUDE.local.md", ".claude", "AGENTS.md"})


def _raise(error: OSError) -> None:
    raise ClaudeCLIConfigError(
        f"claude-cli agent mode: cannot read {error.filename}: {error.strerror}; refusing to run next to it") from error


def _wipe_tree(root: Path) -> None:
    """F2: remove every instruction file and ``.claude`` entry at any depth under ``root``. Links are
    removed, never followed, so a planted link cannot point the wipe (or Claude) elsewhere."""
    _open_up(root)
    for current, dirnames, filenames in os.walk(root, topdown=True, followlinks=False, onerror=_raise):
        for name in [n for n in (*dirnames, *filenames) if n in _INSTRUCTION_NAMES]:
            _remove(Path(current) / name)
            if name in dirnames:
                dirnames.remove(name)


def _check_owned(profile_root: Path, paths: Iterable[Path]) -> None:
    """H1: every directory Hermes owns below the profile root (``cc-work``, the cwd and each level up
    to the root, ``cc-home``, ``run``, ``tmp``) must be a real directory inside the root. A run can
    swap any of them for a link to a folder it controls; ``mkdir(exist_ok=True)``, ``iterdir`` and
    Claude's own ancestor walk would all follow it. Each component is ``lstat``-ed from the root down
    (O_NOFOLLOW semantics); a link, a non-directory or a path outside the root refuses the run. The
    root itself is resolved: the operator may link the Hermes home, a run cannot replace it."""
    lexical, root = Path(os.path.abspath(profile_root)), profile_root.resolve()
    for path in paths:
        absolute = Path(os.path.abspath(path))
        for base in (lexical, root):
            if absolute == base or base in absolute.parents:
                rel = absolute.relative_to(base)
                break
        else:
            raise ClaudeCLIConfigError(
                f"claude-cli agent mode: {path} lies outside the profile root {profile_root}; refusing to run there")
        current = root
        for part in rel.parts:
            current = current / part
            try:
                mode = os.lstat(current).st_mode
            except FileNotFoundError:
                break  # created below, by us, with mkdir (which never follows a link it creates)
            except OSError as exc:
                raise ClaudeCLIConfigError(f"claude-cli agent mode: cannot inspect {current}: {exc.strerror}") from exc
            if stat.S_ISLNK(mode) or not stat.S_ISDIR(mode):
                kind = "a link" if stat.S_ISLNK(mode) else "not a directory"
                raise ClaudeCLIConfigError(
                    f"claude-cli agent mode: {current} is {kind}; a run may have replaced it, refusing to run")
        if os.path.lexists(absolute) and root not in (resolved := absolute.resolve()).parents and resolved != root:
            raise ClaudeCLIConfigError(f"claude-cli agent mode: {path} resolves outside the profile root; refusing")


def _owned_paths(profile_root: Path, home: Path, work: Path) -> list[Path]:
    return [profile_root / "cc-work", home, home / "run", home / "tmp", work]


def _work_dir(profile_root: Path, session_uuid: str) -> Path:
    """F2: a fresh directory for this run, so nothing a previous run (or anyone) left in the working
    directory is there at launch. Earlier directories of the same session are pruned: Hermes has one
    model call in flight per session."""
    root = profile_root / "cc-work"
    root.mkdir(parents=True, exist_ok=True)
    stale = re.compile(re.escape(session_uuid) + r"(?:-[0-9a-f]{16})?")
    for entry in root.iterdir():
        if stale.fullmatch(entry.name):
            _remove(entry)
    return root / f"{session_uuid}-{secrets.token_hex(8)}"


def _project_dir_name(work: Path) -> str:
    """How Claude Code names a working directory's folder under ``projects/``."""
    return re.sub(r"[^A-Za-z0-9]", "-", str(work.resolve()))


def _adopt_session(home: Path, session_uuid: str, work: Path) -> None:
    """``--resume`` reads ``projects/<cwd>/<session>.jsonl`` and every run has a new cwd: move the
    stored session under this run's."""
    projects = home / ".claude" / "projects"
    target = projects / _project_dir_name(work)
    for stored in projects.glob(f"*/{session_uuid}.jsonl"):
        if stored.parent == target or stored.parent.is_symlink() or stored.is_symlink() or not stored.is_file():
            continue
        target.mkdir(parents=True, exist_ok=True)
        shutil.move(str(stored), str(target / stored.name))


def _ancestor_levels(work: Path, profile_root: Path) -> tuple[list[Path], list[Path]]:
    """G1: Claude Code loads instructions from every ancestor of its working directory. Returns the
    levels at and below the profile root that Hermes owns (the root, and each directory from the work
    directory up to it) and the levels it does not own (everything above the root, and the chain of a
    work directory that lies elsewhere). Resolved, because Claude resolves its cwd."""
    root, leaf = profile_root.resolve(), work.resolve()
    chain = [leaf, *leaf.parents]
    owned = [root, leaf, *(p for p in chain if root in p.parents)]
    foreign = [*root.parents, *(p for p in chain[1:] if p != root and root not in p.parents and p not in root.parents)]
    return list(dict.fromkeys(owned)), list(dict.fromkeys(foreign))


# H2: what a ``.claude`` above the profile root may hold. Claude Code's runtime state of a user config
# directory: credentials, the account file and its backups, transcripts, todos, caches, history. None
# of it is read as instructions by a run whose CLAUDE_CONFIG_DIR is elsewhere. Anything not named here
# refuses the run unless it is an empty directory tree; links refuse wherever they are.
# Probed with the real binary (claude 2.1.333, agent-mode argv and env, 2026-12-07; no git, git at the
# ancestor, git above it): from an ancestor ``.claude`` Claude Code loads ``CLAUDE.md``, ``rules/**``,
# ``skills``, ``commands`` and ``agents`` (all still refused). It never read ``settings.json`` or
# ``settings.local.json`` (their hooks and env fired from the cwd, never from an ancestor, with or without
# ``--setting-sources project``) nor ``plugins`` (a plugin loads only from CLAUDE_CONFIG_DIR: the control
# loaded there, the same tree in an ancestor did not), so those three are allowed.
_ABOVE_ALLOWED = frozenset({
    ".credentials.json", "credentials.json", "projects", "todos", "statsig", "shell-snapshots", "sessions",
    "backups", ".last-cleanup", "history.jsonl", "ide", "session-env", "file-history", "debug", "telemetry",
    "cache", "paste-cache", "plans", "settings.json", "settings.local.json", "plugins"})


def _files_in(tree: Path) -> list[Path]:
    """Every file or link under ``tree`` (``tree`` itself when it is not a real directory), without
    following a link: a link is a finding, never a way in."""
    if os.path.islink(tree) or not os.path.isdir(tree):
        return [tree]
    found: list[Path] = []
    for current, dirnames, filenames in os.walk(tree, topdown=True, followlinks=False, onerror=_raise):
        for name in (*dirnames, *filenames):
            path = Path(current) / name
            if name in filenames or os.path.islink(path):
                found.append(path)
    return sorted(found)


def _loaded_above(directory: Path) -> list[Path]:
    """What could steer a run from a directory Hermes does not own: ``CLAUDE.md``, ``CLAUDE.local.md``,
    the ``AGENTS.md`` fallback, and in ``.claude`` anything but the runtime state in ``_ABOVE_ALLOWED``
    and empty directories (H2: ``CLAUDE.md``, ``rules/**``, ``skills``, ``commands``, ``agents`` and
    anything unprobed, checked recursively and fail closed). A ``.claude`` that is itself a link is a finding."""
    found = [directory / n for n in ("CLAUDE.md", "CLAUDE.local.md", "AGENTS.md") if os.path.lexists(directory / n)]
    config = directory / ".claude"
    if os.path.islink(config):
        return [*found, config]
    if not os.path.isdir(config):
        return found
    try:
        entries = sorted(os.listdir(config))
    except OSError as exc:
        _raise(exc)
    for name in entries:
        entry = config / name
        if (name in _ABOVE_ALLOWED or name.startswith(".claude.json")) and not os.path.islink(entry):
            continue
        found += _files_in(entry)
    return found


def _clear_ancestors(work: Path, profile_root: Path, *, remove: bool = True) -> None:
    """G1: a run can write ``<profile>/cc-work/CLAUDE.md`` or ``<profile>/CLAUDE.md`` and steer every
    later run that starts below it. Remove the instruction names at each owned level (not
    recursively) and refuse to start when one sits above the profile root: that directory is the
    operator's, so it is reported and never deleted."""
    owned, foreign = _ancestor_levels(work, profile_root)
    for directory in owned:
        for name in _INSTRUCTION_NAMES:
            candidate = directory / name
            if os.path.lexists(candidate):
                if not remove:
                    raise ClaudeCLIConfigError(
                        f"claude-cli agent mode: {candidate} appeared after the run was prepared; refusing to run")
                _remove(candidate)
    for directory in foreign:
        if found := _loaded_above(directory):
            raise ClaudeCLIConfigError(
                f"claude-cli agent mode: {found[0]} sits above the profile root and Claude Code would load it as "
                "instructions for this run; it is not Hermes' to delete, so the run is refused. Remove it or move "
                "the Hermes home out from under that directory")


def _wipe_instructions(home: Path, work: Path, session_uuid: str, live: set[str] = frozenset()) -> None:
    """G8/G15: a file planted in either directory by an earlier session must not steer this one."""
    for name in ("CLAUDE.md", "CLAUDE.local.md"):
        _remove(home / name)
    _wipe_tree(work)
    _wipe_config_dir(home / ".claude", session_uuid, live)


def state_dir(profile_root: Path) -> Path:
    """Where Hermes keeps what a run must not write: the session key and the run locks. A sibling of
    ``cc-home`` and ``cc-work``, never the run's HOME and never its cwd or an ancestor of either that
    Claude Code is told about; mode 0700."""
    path = profile_root / session_store.STATE_DIRNAME
    if path.is_symlink():
        path.unlink()
    path.mkdir(parents=True, exist_ok=True)
    path.chmod(0o700)
    return path


def _lock_path(profile_root: Path, session: str) -> Path:
    locks = state_dir(profile_root) / "locks"
    locks.mkdir(exist_ok=True)
    return locks / (re.sub(r"[^A-Za-z0-9._-]", "_", session) + ".lock")


@contextlib.contextmanager
def run_lock(profile_root: Path, session: str):
    """G3: held for the whole of a run of ``session``. ``flock`` conflicts between two opens even
    inside one process (the exec pool is global, so two sessions of a profile run side by side in the
    gateway), and a holder that dies releases it by itself. A second run of the same session is refused."""
    handle = process.try_lock_regular(_lock_path(profile_root, session))
    if handle is None:
        raise ClaudeCLIBusyError(f"claude-cli: session {session} already has a run in flight")
    try:
        yield
    finally:
        handle.close()


@contextlib.contextmanager
def profile_guard(profile_root: Path):
    """Serialises "decide whether to resume, then wipe" across the sessions of one profile, so a peer
    that takes its run lock a moment later cannot lose files to a wipe already in progress."""
    import fcntl  # POSIX only: the wipe lock is an flock

    with process.open_lock_file(state_dir(profile_root) / "wipe.lock") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


_SESSION_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def live_sessions(profile_root: Path, own: str) -> set[str]:
    """Sessions other than ``own`` whose run lock is held right now. H4: only a lock named by a full
    session uuid is a session; a run can create and hold ``CLAUDE.lock`` to make a prepare keep
    ``.claude/CLAUDE.md``, so any other name is deleted, held or not (a uuid lock never is: unlinking
    a held one would give the next opener a new inode and break the mutual exclusion)."""
    live: set[str] = set()
    locks = state_dir(profile_root) / "locks"
    if not locks.is_dir():
        return live
    for path in locks.iterdir():
        if not (path.suffix == ".lock" and _SESSION_UUID.fullmatch(path.stem)) or path.is_symlink():
            if path.stem != re.sub(r"[^A-Za-z0-9._-]", "_", own):
                _remove(path)
            continue
        if path.stem == own:
            continue
        handle = process.try_lock_regular(path)
        if handle is None:
            live.add(path.stem)
        else:
            handle.close()
    return live


# Written at the top of CLAUDE_CONFIG_DIR by a running ``claude -p`` (probed): not named by session.
_RUNTIME = frozenset({"sessions", "backups", ".last-cleanup"})


def _belongs_to(name: str, live: set[str]) -> bool:
    return any(name == peer or name.startswith(peer + ".") for peer in live)


def _wipe_config_dir(config: Path, session_uuid: str, live: set[str] = frozenset()) -> None:
    """F3: keep only ``projects/*/<session_uuid>.jsonl``, and only as a regular file. The name is
    checked against a uuid pattern; links (of the config directory, ``projects``, a project folder or
    the session file) are removed and never followed."""
    if config.is_symlink() or not config.is_dir():
        _remove(config)
        return
    _open_up(config)
    wanted = f"{session_uuid}.jsonl" if _SESSION_FILE.fullmatch(f"{session_uuid}.jsonl") else None
    for entry in config.iterdir():
        # While a peer runs its runtime state stays: ``.claude.json`` (shared by every run of the profile),
        # the pid registry, its backups, and anything named by the peer's id. None of it steers.
        if entry.name == "projects" or (live and not entry.is_symlink() and (
                _belongs_to(entry.name, live) or entry.name.startswith(".claude.json") or entry.name in _RUNTIME)):
            continue
        _remove(entry)
    projects = config / "projects"
    if projects.is_symlink() or not projects.is_dir():
        _remove(projects)
        return
    for folder in projects.iterdir():
        if folder.is_symlink() or not folder.is_dir():
            _remove(folder)
            continue
        for item in folder.iterdir():
            if item.is_symlink():
                _remove(item)
            elif _belongs_to(item.name, live):
                continue  # a run of another session is using it
            elif item.name != wanted or not item.is_file():
                _remove(item)
        if not any(folder.iterdir()):
            try:
                folder.rmdir()
            except OSError as exc:
                raise ClaudeCLIConfigError(
                    f"claude-cli agent mode: cannot remove {folder}: {exc.strerror}; refusing to run next to it") from exc


def _session_dir_name(session_uuid: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]", "_", session_uuid)
    if name in ("", ".", ".."):
        raise ClaudeCLIConfigError(f"claude-cli agent mode: {session_uuid!r} cannot name a run directory")
    return name


def _session_dirs(parent: Path, own: str, live: set[str]) -> Path:
    """H3: ``run/`` and ``tmp/`` hold one directory per session, so a peer's prepare never rewrites the
    files a running ``claude`` is about to read. A live peer's directory stays; this session's own is
    recreated empty; anything else (a finished session's, a non-directory, a link) goes."""
    for entry in parent.iterdir():
        if entry.name in live and not entry.is_symlink() and entry.is_dir():
            continue
        _remove(entry)
    path = parent / own
    path.mkdir()
    path.chmod(0o700)
    return path


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    path.chmod(0o600)


def _require_hook(hook: Path | str) -> Path:
    """The PreToolUse hook is the only halt check inside a run, and Claude Code treats a hook it cannot
    run as a non-blocking error: the tool runs. So agent mode starts only with an absolute path to an
    executable regular file, never a link (a link is retargetable after the check)."""
    path = Path(hook)
    try:
        mode = os.lstat(path).st_mode if path.is_absolute() else None
    except OSError as exc:
        raise ClaudeCLIConfigError(
            f"claude-cli agent mode: halt hook {path} is missing ({exc.strerror}); refusing to run") from exc
    if mode is None or stat.S_ISLNK(mode) or not stat.S_ISREG(mode) or not os.access(path, os.X_OK):
        raise ClaudeCLIConfigError(
            f"claude-cli agent mode: halt hook {path} is not an absolute path to an executable regular file; "
            "refusing to run")
    return path


def prepare_dirs(profile_root: Path, session_uuid: str, workdir: Path | None, mcp_servers: Mapping[str, Any],
                 agents: Path | None, append_text: str, hook: Path | str, *, hermes_session_id: str = "",
                 hermes_home: Path | None = None, allowed_tools: Iterable[str] = ()) -> RunDirs:
    """Create and refresh the run directories. Safe to call on every spawn: the generated files are
    rewritten and every instruction file is removed, so a tampered copy never survives a call.
    ``agents`` is only validated here; it is passed on the command line.

    F4: no ``allowed_tools`` means no run. The bridge would otherwise export every tool it has."""
    tools = [t.strip() for t in allowed_tools if isinstance(t, str) and t.strip()]
    if not tools:
        raise ClaudeCLIConfigError(
            "claude_cli.mcp_allowed_tools must name the bridge tools this profile may use: agent mode "
            "refuses to start without it")
    hook = _require_hook(hook)
    home = profile_root / "cc-home"
    _check_owned(profile_root, _owned_paths(profile_root, home, workdir or profile_root / "cc-work"))
    work = workdir if workdir is not None else _work_dir(profile_root, session_uuid)
    own = _session_dir_name(session_uuid)
    for path in (home, work, home / "run", home / "tmp"):
        path.mkdir(parents=True, exist_ok=True)
    _check_owned(profile_root, _owned_paths(profile_root, home, work))
    _clear_ancestors(work, profile_root)
    live = live_sessions(profile_root, session_uuid)
    # Adopt before the wipe: the wipe keeps only ``projects/`` and the session lives there.
    _wipe_instructions(home, work, session_uuid, live)
    run, tmp = _session_dirs(home / "run", own, live), _session_dirs(home / "tmp", own, live)
    _adopt_session(home, session_uuid, work)
    if agents is not None and not Path(agents).is_file():
        raise FileNotFoundError(f"claude-cli agents file {agents} does not exist")

    settings = {"hooks": {"PreToolUse": [{"matcher": "*", "hooks": [{"type": "command", "command": str(hook)}]}]}}
    identity = {
        "HERMES_HOME": str(hermes_home if hermes_home is not None else get_hermes_home()),
        "HERMES_SESSION_ID": hermes_session_id,
        "HERMES_MCP_RUN_ID": session_uuid,  # stable across the fresh session that follows a SIGKILL
        "HERMES_MCP_ALLOWED_TOOLS": ",".join(tools),
    }
    servers = {}
    for name, spec in mcp_servers.items():
        entry = dict(spec)
        # Explicit, never the parent env (F13): the identity keys come last so a server cannot override them.
        entry["env"] = {**(spec.get("env") or {}), **identity}
        servers[name] = entry
    dirs = RunDirs(home=home, work=work, settings=run / "settings.json", mcp=run / "mcp.json",
                   append=run / "append-system-prompt.txt", tmp=tmp, hook=hook)
    _write(dirs.settings, json.dumps(settings, indent=2))
    _write(dirs.mcp, json.dumps({"mcpServers": servers}, indent=2))
    _write(dirs.append, append_text)
    return dirs


def verify_before_exec(profile_root: Path, dirs: RunDirs) -> None:
    """H1/H6: the last check before ``claude`` starts, with the same functions ``prepare_dirs`` used.
    It only refuses, never deletes: whatever changed since the prepare is reported, not cleaned."""
    _check_owned(profile_root, [*_owned_paths(profile_root, dirs.home, dirs.work), dirs.mcp.parent, dirs.tmp])
    for path in (dirs.settings, dirs.mcp, dirs.append):
        try:
            regular = stat.S_ISREG(os.lstat(path).st_mode)
        except OSError:
            regular = False
        if not regular:
            raise ClaudeCLIConfigError(f"claude-cli agent mode: {path} is not a regular file; refusing to run")
    if dirs.hook is None:
        raise ClaudeCLIConfigError("claude-cli agent mode: no halt hook was prepared; refusing to run")
    _require_hook(dirs.hook)
    _clear_ancestors(dirs.work, profile_root, remove=False)


def build_agent_argv(command: str, model: str, dirs: RunDirs, session_uuid: str, resume: bool,
                     agents: Path | None, bare: bool) -> list[str]:
    """No ``--tools "" ``, no ``--no-session-persistence``: Claude Code has its own tools and its own
    session. Caller-supplied argv does not exist here (F2). ``bare`` is False in production: ``--bare``
    skips settings hooks, which would drop the halt hook (spike A-S2, F4)."""
    argv = [command, "-p"]
    if bare:
        argv.append("--bare")
    argv += [
        "--dangerously-skip-permissions", "--model", model,
        "--setting-sources", "project", "--settings", str(dirs.settings),
        "--strict-mcp-config", "--mcp-config", str(dirs.mcp),
        "--append-system-prompt-file", str(dirs.append),
    ]
    if agents is not None:
        argv += ["--agents", str(agents)]
    argv += ["--resume" if resume else "--session-id", session_uuid]
    argv += ["--input-format", "stream-json", "--output-format", "stream-json", "--verbose"]
    return argv


def build_agent_env(settings: ClaudeCLISettings, dirs: RunDirs, profile: str) -> dict[str, str]:
    from .client import _MODEL_ENV, build_env

    env = build_env(settings, dirs.home, dirs.tmp)
    # Compaction is Claude's own in agent mode: Hermes cannot compress while a call is running.
    for name in ("DISABLE_COMPACT", "DISABLE_AUTO_COMPACT"):
        env.pop(name, None)
    env.update(dict.fromkeys(_MODEL_ENV, tier_model_id(settings)))
    # F1: an allowlist per profile (built-in grant plus ``claude_cli.env_allow``), never the whole path set.
    granted = (*PROFILE_ENV_GRANTS.get(profile, ()), *settings.env_allow)
    env.update({name: os.environ[name] for name in dict.fromkeys(granted) if name in os.environ})
    if profile == "sre-ops":
        if kube := os.environ.get("KUBECONFIG"):
            env["KUBECONFIG"] = kube
        else:
            env["KUBECONFIG"] = _NO_KUBE
    else:
        env["KUBECONFIG"] = _NO_KUBE
    return env
