"""The OpenAI-client facade Hermes calls: one throwaway ``claude -p`` per completion."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
import math
import os
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from agent.acp_openai_bridge import completion_to_stream_chunks
from hermes_cli.auth import resolve_external_process_provider_credentials
from agent import executed_rows
from hermes_constants import get_hermes_home

from . import agent_mode, process, session_store, transcript
from .errors import ClaudeCLIBusyError, ClaudeCLIError, ClaudeCLIInterruptedError
from .settings import ClaudeCLISettings, load_settings, tier_model_id
from .wire import BUSY_LINE, RESIDUAL_TOOLS, Reply, build_agent_request, build_request, extract_tool_calls, parse_reply

# One line per call, no prompt or reply text: the rollout gates are read from it.
logger = logging.getLogger("hermes.claude_cli")

# The child gets none of Hermes' environment beyond what it needs to start and reach the endpoint.
_INHERITED_ENV = (
    "PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY",
    "http_proxy", "https_proxy", "no_proxy", "NODE_EXTRA_CA_CERTS", "SSL_CERT_FILE",
)
_MODEL_ENV = (
    "ANTHROPIC_MODEL", "ANTHROPIC_SMALL_FAST_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL",
    "ANTHROPIC_DEFAULT_SONNET_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL", "ANTHROPIC_DEFAULT_FABLE_MODEL",
    "CLAUDE_CODE_SUBAGENT_MODEL",
)
_SWITCHES = {
    # Without it an "@/path" anywhere in the conversation makes the CLI read that file into the request.
    "CLAUDE_CODE_DISABLE_ATTACHMENTS": "1",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
    "CLAUDE_CODE_MAX_RETRIES": "0",  # Hermes owns retries
    "DISABLE_AUTOUPDATER": "1",
    "DISABLE_COMPACT": "1",  # Hermes owns compression
    "DISABLE_AUTO_COMPACT": "1",
}


def build_argv(command: str, model: str, system_file: Path) -> list[str]:
    """No tool, MCP server, skill, hook or saved session: Hermes executes every tool itself. The
    permission skip is the owner's ruling of 2026-12-05 for headless sessions."""
    return [
        command, "-p", "--bare", "--dangerously-skip-permissions", "--model", model, "--tools", "",
        "--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence",
        "--system-prompt-file", str(system_file),
        "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
    ]


def build_env(settings: ClaudeCLISettings, home: Path, tmp: Path) -> dict[str, str]:
    env = {name: os.environ[name] for name in _INHERITED_ENV if name in os.environ}
    env.update(_SWITCHES)
    env.update(dict.fromkeys(_MODEL_ENV, settings.model))
    env.update(HOME=str(home), CLAUDE_CONFIG_DIR=str(home / ".claude"), TMPDIR=str(tmp),
               ANTHROPIC_BASE_URL=settings.base_url, ANTHROPIC_API_KEY=settings.api_key_placeholder)
    return env


def _seconds(timeout: Any, ceiling: float) -> float:
    """The shorter of the configured ceiling and the caller's timeout (a number or httpx.Timeout)."""
    if not isinstance(timeout, (int, float)):
        values = [getattr(timeout, name, None) for name in ("read", "write", "connect", "pool")]
        timeout = max((v for v in values if isinstance(v, (int, float))), default=ceiling)
    return min(float(timeout), ceiling)


def _completion(reply: Reply, model: str, tool_calls: list[Any], content: str) -> SimpleNamespace:
    prompt = reply.input_tokens + reply.cache_read_tokens + reply.cache_write_tokens
    message = SimpleNamespace(
        content=content, tool_calls=tool_calls or None, reasoning=reply.reasoning or None,
        reasoning_content=reply.reasoning or None, reasoning_details=None)
    finish = "tool_calls" if tool_calls else "length" if reply.truncated else "stop"
    usage = SimpleNamespace(
        prompt_tokens=prompt, completion_tokens=reply.output_tokens, total_tokens=prompt + reply.output_tokens,
        prompt_tokens_details=SimpleNamespace(
            cached_tokens=reply.cache_read_tokens, cache_write_tokens=reply.cache_write_tokens))
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish)], usage=usage, model=model)


class _ExecutionSlotsBusy(ClaudeCLIError):
    """Internal: no exec slot is free, so this turn runs in chat mode."""


def _activity_callback():
    """Hermes' per-thread activity heartbeat, so a long run never looks idle to the gateway."""
    with contextlib.suppress(Exception):
        from terminal_backends.environment import get_activity_callback

        if callback := get_activity_callback():
            return callback
    return lambda _text: None


class ClaudeCLIClient:
    # Already a complete chat-completions client: never wrap it in a wire adapter.
    HERMES_SKIP_TRANSPORT_WRAP = True

    def __init__(self, *, api_key: str | None = None, base_url: str | None = None, command: str | None = None,
                 **_: Any) -> None:
        self.api_key = api_key or "claude-cli"
        self.base_url = base_url or "process://claude-cli"
        self.settings = load_settings()
        self._home = get_hermes_home().name
        # ``args`` from a caller are ignored on purpose: extra argv could undo the model pin.
        self._command = command or resolve_external_process_provider_credentials("claude-cli")["command"]
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.is_closed = False
        self._running: set[threading.Event] = set()
        self._lock = threading.Lock()

    def cancel(self) -> None:
        """Kill every call in flight on this client (Hermes' interrupt and stale-call path)."""
        with self._lock:
            for interrupted in self._running:
                interrupted.set()

    def close(self) -> None:
        self.is_closed = True
        self.cancel()

    def _create(self, *, model: str | None = None, messages: list[dict[str, Any]] | None = None,
                tools: list[dict[str, Any]] | None = None, tool_choice: Any = None, timeout: Any = None,
                stream: bool = False, interrupted: threading.Event | None = None, **_: Any) -> Any:
        # ``model`` is deliberately unused: the wire model is the configured haiku pin.
        offered = None if tool_choice == "none" else tools
        interrupted = interrupted or threading.Event()
        session_id = self._agent_session(offered)
        busy = False
        if session_id:
            try:
                return self._create_agent(messages or [], offered, session_id, interrupted, stream, timeout)
            except _ExecutionSlotsBusy:
                busy = True  # spec section 6: file a card instead of waiting for a slot
        system, stdin = build_request(messages or [], offered)
        if busy:
            system += "\n\n" + BUSY_LINE
        with self._lock:
            self._running.add(interrupted)
            self.is_closed = False
        started, spawned, reply, calls = time.monotonic(), [], None, []
        outcome = "error"
        try:
            reply = self._run(system, stdin, _seconds(timeout, self.settings.timeout_seconds), interrupted, spawned)
            calls, content = extract_tool_calls(reply.text) if offered else ([], reply.text)
            outcome = "ok"
        except Exception as exc:
            outcome = type(exc).__name__
            raise
        finally:
            with self._lock:
                self._running.discard(interrupted)
            self._log(outcome, started, spawned, reply, len(calls))
        completion = _completion(reply, self.settings.model, calls, content)
        return completion_to_stream_chunks(completion) if stream else completion

    def _agent_session(self, offered: Any) -> str:
        """The Hermes session id when this call runs in agent mode, else "". Only the agent loop gets
        it: it offers tools and runs inside a session. Titles, compression and the goal judge do not."""
        if self.settings.execution != "claude" or not offered:
            return ""
        from gateway.session_context import get_session_env

        return get_session_env("HERMES_SESSION_ID").strip()

    def _create_agent(self, messages: list[dict[str, Any]], offered: Any, session_id: str,
                      interrupted: threading.Event, stream: bool, timeout: Any) -> Any:
        tier_model = tier_model_id(self.settings)
        with self._lock:
            self._running.add(interrupted)
            self.is_closed = False
        started, spawned, reply, calls, outcome = time.monotonic(), [], None, [], "error"
        try:
            reply, rows, text = self._run_agent(
                messages, offered, session_id, interrupted, spawned, _seconds(timeout, math.inf))
            calls, content = extract_tool_calls(text) if offered else ([], text)
            if dropped := [c for c in calls if c.function.name not in RESIDUAL_TOOLS]:
                logger.warning("claude-cli agent reply named tools Hermes does not run for it: %s",
                               ", ".join(c.function.name for c in dropped))
                calls = [c for c in calls if c.function.name in RESIDUAL_TOOLS]
            executed_rows.put(session_id, rows)
            outcome = "ok"
        except Exception as exc:
            outcome = type(exc).__name__
            raise
        finally:
            with self._lock:
                self._running.discard(interrupted)
            self._log(outcome, started, spawned, reply, len(calls))
        completion = _completion(reply, tier_model, calls, content)
        return completion_to_stream_chunks(completion) if stream else completion

    def _run_agent(self, messages: list[dict[str, Any]], offered: Any, session_id: str,
                   interrupted: threading.Event, spawned: list[float],
                   api_timeout: float) -> tuple[Reply, list[dict[str, Any]], str]:
        settings = self.settings
        # Hermes aborts a model call after its API timeout, heartbeat or not, and retries it: end the run
        # a little earlier ourselves so the rows of what ran survive.
        hard_cap = settings.hard_cap_seconds if math.isinf(api_timeout) else min(settings.hard_cap_seconds, api_timeout * 0.9)
        process.require_not_halted(settings.halt_files)
        stack = contextlib.ExitStack()
        try:
            # Zero wait: a full exec pool means "file a card", not a 120 s queue.
            stack.enter_context(process.slot(settings.slot_dir, settings.exec_pool, 0.0, interrupted, pool="exec"))
        except ClaudeCLIBusyError as exc:
            raise _ExecutionSlotsBusy(str(exc)) from exc
        with stack:
            profile_root = get_hermes_home()
            run_uuid = session_store.session_uuid(session_id)
            # G3: resume decision and wipe are one step against the other sessions of this profile. The run
            # lock is taken inside the guard, where no peer probe is holding it, and outlives it.
            # H6: the guard also spans the re-check and the spawn; process.run releases it as soon as claude
            # exists, and the stack releases it on any way out before that.
            guard = stack.enter_context(contextlib.ExitStack())
            guard.enter_context(agent_mode.profile_guard(profile_root))
            try:
                stack.enter_context(agent_mode.run_lock(profile_root, run_uuid))
            except ClaudeCLIBusyError as exc:
                raise _ExecutionSlotsBusy(str(exc)) from exc
            home = profile_root / "cc-home"
            record = session_store.last_record(home, run_uuid)
            probe = build_agent_request(messages, None, resume=False)
            # Compressed or edited history: what Claude holds no longer matches what Hermes sends.
            compressed = not (record and len(probe.prefix) >= record.get("count", 0)
                              and session_store.digest(probe.prefix[:record.get("count", 0)]) == record.get("digest"))
            resume = session_store.should_resume(home, run_uuid, compressed) and \
                session_store.session_exists(home, run_uuid)
            request = build_agent_request(messages, offered, resume=resume)
            if not resume:
                session_store.discard(home, run_uuid)
            agents = settings.slot_dir.parent / "agents" / f"{self._home}.json"
            agents = agents if agents.is_file() else None
            dirs = agent_mode.prepare_dirs(
                profile_root, run_uuid, None, settings.mcp_servers or agent_mode.default_mcp_servers(), agents,
                request.system, settings.halt_hook, hermes_session_id=session_id,
                allowed_tools=settings.mcp_allowed_tools)
            model = tier_model_id(settings)
            argv = agent_mode.build_agent_argv(self._command, model, dirs, run_uuid, resume, agents, bare=False)
            env = agent_mode.build_agent_env(settings, dirs, self._home)

            translator, events, in_flight = transcript.Translator(), [], set()
            beat = _activity_callback()

            def on_line(line: str) -> None:
                for event in translator.feed(line):
                    events.append(event)
                    if isinstance(event, transcript.ToolStarted):
                        in_flight.add(event.call_id)
                        beat(f"claude-cli: {event.name}")
                    elif isinstance(event, transcript.ToolFinished):
                        in_flight.discard(event.call_id)
                beat("claude-cli: working")

            try:
                with tempfile.TemporaryDirectory(prefix="claude-cli-", ignore_cleanup_errors=True) as directory:
                    process.require_not_halted(settings.halt_files)
                    agent_mode.verify_before_exec(profile_root, dirs)  # H1: nothing swapped since prepare
                    session_store.mark(home, run_uuid, False)  # a death from here on leaves the session unclean
                    spawned.append(time.monotonic())
                    done = process.run(
                        argv, stdin=request.stdin, env=env, cwd=dirs.work, scratch=Path(directory),
                        timeout=hard_cap + 1, interrupted=interrupted, on_line=on_line,
                        inactivity=settings.inactivity_seconds, hard_cap=hard_cap,
                        alive=lambda: bool(in_flight), halt_files=settings.halt_files, on_spawned=guard.close)
                process.require_not_halted(settings.halt_files)  # a halt during the call: its reply is not used
                reply = parse_reply(done.stdout, done.returncode, done.stderr, settings.allowed_model)
                results = [e for e in events if isinstance(e, transcript.Result)]
                for result in results:
                    transcript.check_models(result.model_usage, settings.allowed_model)
            except ClaudeCLIInterruptedError:
                raise
            except ClaudeCLIError as exc:
                if not any(isinstance(e, transcript.ToolStarted) for e in events):
                    raise  # nothing ran: Hermes' retry is safe
                return self._stopped(exc, events)
            usage = transcript.sum_usage(results)
            text = (results[-1].text if results else "") or "".join(
                e.text for e in events if isinstance(e, transcript.Text))
            reply = dataclasses.replace(
                reply, text=text, input_tokens=usage["input_tokens"], cache_read_tokens=usage["cache_read_input_tokens"],
                cache_write_tokens=usage["cache_creation_input_tokens"], output_tokens=usage["output_tokens"])
            session_store.mark(home, run_uuid, True, count=request.count,
                               prefix_digest=session_store.digest(request.prefix))
            return reply, transcript.to_rows(events), text

    @staticmethod
    def _stopped(error: ClaudeCLIError, events: list[Any]) -> tuple[Reply, list[dict[str, Any]], str]:
        """A run that ended badly after tools had run. Raising would make Hermes retry on a fresh
        session that never saw those calls, and Bash and Edit would run twice. The rows and a notice
        are the answer instead; the session stays unclean, so the next call starts fresh and seeded."""
        rows = transcript.to_rows(events)
        ran = len(rows) - 1 if rows else 0
        logger.warning("claude-cli agent run stopped after %d tool call(s): %s", ran, error)
        text = (f"[Claude Code stopped before it finished: {error}. {ran} tool call(s) ran before that and are "
                "recorded above; nothing was rolled back. Check their effects before repeating any of them.]")
        return Reply(text=text, reasoning="", truncated=False, input_tokens=0, cache_read_tokens=0,
                     cache_write_tokens=0, output_tokens=0), rows, text

    def _log(self, outcome: str, started: float, spawned: list[float], reply: Reply | None, calls: int) -> None:
        now = time.monotonic()
        at = spawned[0] if spawned else now
        logger.info(
            "claude-cli call outcome=%s model=%s queue_s=%.1f run_s=%.1f input=%d cache_read=%d output=%d "
            "tool_calls=%d home=%s", outcome, self.settings.model, at - started, now - at,
            reply.input_tokens if reply else 0, reply.cache_read_tokens if reply else 0,
            reply.output_tokens if reply else 0, calls, self._home)

    def _run(self, system: str, stdin: str, timeout: float, interrupted: threading.Event,
             spawned: list[float]) -> Reply:
        settings = self.settings
        process.require_not_halted(settings.halt_files)
        with process.slot(settings.slot_dir, settings.max_concurrent, settings.queue_timeout_seconds, interrupted), \
                tempfile.TemporaryDirectory(prefix="claude-cli-", ignore_cleanup_errors=True) as directory:
            scratch = Path(directory)
            home, work, tmp = (scratch / name for name in ("home", "work", "tmp"))
            for path in (home, work, tmp):
                path.mkdir()
            system_file = scratch / "system.txt"
            system_file.write_text(system, encoding="utf-8")
            argv = build_argv(self._command, settings.model, system_file)
            env = build_env(settings, home, tmp)
            process.require_not_halted(settings.halt_files)  # again: the wait for a slot can be long
            spawned.append(time.monotonic())
            done = process.run(argv, stdin=stdin, env=env, cwd=work, scratch=scratch, timeout=timeout,
                               interrupted=interrupted)
        process.require_not_halted(settings.halt_files)  # a halt during the call: nothing it proposed runs
        return parse_reply(done.stdout, done.returncode, done.stderr)


class AsyncClaudeCLIClient:
    """What async auxiliary callers get: the same calls on a worker thread."""

    def __init__(self, client: ClaudeCLIClient) -> None:
        self._client = client
        self.api_key, self.base_url = client.api_key, client.base_url
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> Any:
        interrupted = threading.Event()
        try:
            return await asyncio.to_thread(self._client.chat.completions.create, interrupted=interrupted, **kwargs)
        except asyncio.CancelledError:
            interrupted.set()
            raise

    def close(self) -> None:
        self._client.close()


ClaudeCLIClient.HERMES_ASYNC_CLIENT = AsyncClaudeCLIClient
