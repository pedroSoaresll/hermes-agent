"""The OpenAI-client facade Hermes calls: one throwaway ``claude -p`` per completion."""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from agent.acp_openai_bridge import completion_to_stream_chunks
from hermes_cli.auth import resolve_external_process_provider_credentials
from hermes_constants import get_hermes_home

from . import process
from .settings import ClaudeCLISettings, load_settings
from .wire import Reply, build_request, extract_tool_calls, parse_reply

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
        system, stdin = build_request(messages or [], offered)
        interrupted = interrupted or threading.Event()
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
