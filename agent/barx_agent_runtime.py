"""Hermes as an interface only: hand the whole turn to the Barx agent (headless Claude Code, its own home).

Opt-in with ``agent.runtime: barx_agent`` in a profile's config. Hermes then runs no model call and no tool for the
turn: it passes the message to ``barx-agent run --key <conversation>`` as the barx-agent user, streams Claude Code's
stream-json back into the live callbacks (typing, tool progress), stores the reply and returns it to the gateway.
The agent home owns tools, permissions, model (Haiku on GenPlat), halt and concurrency
(barx-infra ``terraform/environments/hostinger/agent-home``). One conversation key keeps one Claude Code session,
resumed on every later message. No fallback: a failed run is reported, never retried on another model.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import threading
import time
from contextlib import suppress
from typing import Any

logger = logging.getLogger(__name__)

RUNTIME = "barx_agent"
DEFAULT_COMMAND = ["sudo", "-n", "-u", "barx-agent", "-i", "--", "barx-agent"]
_FILE_PREFIX = "FILE:"
_BLOCKED_PREFIX = "BLOCKED:"
_CARD_NOTE = (
    "\n\n[Board card {card}. You have no kanban tools: the board is updated from your final reply. "
    "End with the handoff summary. If you cannot finish without a person's input, start the final reply "
    "with \"BLOCKED: <what you need>\".]"
)
_OUTBOX = "/var/lib/barx-agent/outbox"


def _agent_cfg() -> dict[str, Any]:
    try:
        from hermes_cli.config import load_config_readonly
        cfg = load_config_readonly().get("agent")
        return cfg if isinstance(cfg, dict) else {}
    except Exception:
        return {}


def runtime_enabled() -> bool:
    return _agent_cfg().get("runtime") == RUNTIME


def relay_only() -> bool:
    """True when Hermes is a pure relay: every user message goes to Claude Code and Hermes' own model, goal judge,
    kanban decomposer, slash-command layer and plugin vetoes stay out of the way. Same switch as the runtime."""
    return runtime_enabled()


# Gateway commands that stay Hermes' own because they steer the relay itself (stop the running turn, start a fresh
# Hermes session). Every other slash text goes to Claude Code like any message.
RELAY_CONTROL_COMMANDS = frozenset({"stop", "new", "reset"})


def _command() -> list[str]:
    cmd = (_agent_cfg().get("barx_agent") or {}).get("command")
    return [str(c) for c in cmd] if isinstance(cmd, list) and cmd else list(DEFAULT_COMMAND)


def conversation_key(agent: Any) -> tuple[str, str]:
    """(key, priority). A kanban card keeps its card, a Slack thread its session key, cron runs are batch."""
    if card := (os.environ.get("HERMES_KANBAN_TASK") or "").strip():
        return f"card:{card}", "batch"
    session_key = ""
    with suppress(Exception):
        from gateway.session_context import get_session_env
        session_key = get_session_env("HERMES_SESSION_KEY", "") or ""
    platform = str(getattr(agent, "platform", "") or "")
    priority = "batch" if platform in ("cron", "webhook") else "interactive"
    return (session_key or f"hermes:{getattr(agent, 'session_id', '') or 'default'}"), priority


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return str(content or "")


def _call_guarded(fn: Any, *args: Any, **kwargs: Any) -> None:
    if fn is None:
        return
    try:
        fn(*args, **kwargs)
    except Exception:
        logger.debug("barx-agent display callback raised", exc_info=True)


class _Projector:
    """stream-json events to live callbacks; collects the final text and usage."""

    def __init__(self, agent: Any) -> None:
        self.agent = agent
        self.final_text = ""
        self.result: dict[str, Any] | None = None
        self.tools = 0
        self._open: dict[str, tuple[str, float, dict[str, Any]]] = {}

    def feed(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        agent = self.agent
        if kind == "stream_event":
            delta = (event.get("event") or {}).get("delta") or {}
            if delta.get("type") == "text_delta" and delta.get("text"):
                _call_guarded(getattr(agent, "_fire_stream_delta", None), delta["text"])
        elif kind == "assistant":
            for block in (event.get("message") or {}).get("content") or []:
                if block.get("type") == "tool_use":
                    name, args = str(block.get("name") or "tool"), block.get("input") or {}
                    call_id = str(block.get("id") or "")
                    self._open[call_id] = (name, time.monotonic(), args)
                    self.tools += 1
                    _call_guarded(getattr(agent, "tool_progress_callback", None), "tool.started", name, None, args)
                    # Stable-ID card hook: native Slack task cards ignore the name-correlated events above.
                    _call_guarded(getattr(agent, "tool_start_callback", None), call_id, name, args)
        elif kind == "user":
            for block in (event.get("message") or {}).get("content") or []:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    call_id = str(block.get("tool_use_id") or "")
                    name, started, args = self._open.pop(call_id, ("tool", time.monotonic(), {}))
                    result = _text_of(block.get("content"))[:2000]
                    _call_guarded(getattr(agent, "tool_progress_callback", None), "tool.completed", name, None, None,
                                  duration=time.monotonic() - started, is_error=bool(block.get("is_error")),
                                  result=result)
                    _call_guarded(getattr(agent, "tool_complete_callback", None), call_id, name, args, result)
        elif kind == "result":
            self.result = event
            self.final_text = str(event.get("result") or "")
        with suppress(Exception):
            agent._touch_activity("barx-agent event")


def close_card(card: str, final: str, error: str | None, interrupted: bool) -> str:
    """Kanban worker protocol on Claude Code's behalf: done from the final reply, blocked on BLOCKED: or a
    failed run. An interrupted run leaves the card to the dispatcher. Returns the tool's JSON for the log."""
    if interrupted:
        return "interrupted: card left to the dispatcher"
    from tools.kanban_tools import _handle_block, _handle_complete
    text = (final or "").strip()
    if error or not text:
        return _handle_block({"reason": f"Barx agent run failed: {error or 'empty reply'}"[:2000],
                              "kind": "transient"})
    if text.upper().startswith(_BLOCKED_PREFIX):
        return _handle_block({"reason": text[len(_BLOCKED_PREFIX):].strip()[:2000] or "needs input",
                              "kind": "needs_input"})
    return _handle_complete({"summary": text[:4000]})


def deliverable_files(text: str) -> tuple[str, list[str]]:
    """`FILE: <name>` lines become Hermes `MEDIA:` lines for files in the agent's outbox (copied to Hermes' cache)."""
    lines, files = [], []
    for line in text.splitlines():
        if line.strip().startswith(_FILE_PREFIX):
            name = os.path.basename(line.strip()[len(_FILE_PREFIX):].strip())
            if name:
                files.append(name)
                continue
        lines.append(line)
    return "\n".join(lines).strip(), files


def _media_lines(key: str, files: list[str]) -> list[str]:
    out = []
    cache = "/var/lib/hermes/cache/documents"
    for name in files:
        for src in (os.path.join(_OUTBOX, name),):
            dst = os.path.join(cache, name)
            try:
                subprocess.run(["sudo", "-n", "install", "-o", "hermes", "-g", "hermes", "-m", "0644", src, dst],
                               check=True, capture_output=True, timeout=30)
                out.append(f"MEDIA:{dst}")
            except Exception as exc:
                logger.warning("barx-agent file %s not delivered: %s", name, exc)
    return out


def run_turn(agent: Any, *, user_message: Any, messages: list[dict[str, Any]], new_session: bool = False) -> dict[str, Any]:
    """Run one turn through barx-agent; returns the chat_completions result shape."""
    key, priority = conversation_key(agent)
    card = (os.environ.get("HERMES_KANBAN_TASK") or "").strip()
    argv = [*_command(), "run", "--key", key, "--priority", priority, *(["--new"] if new_session else [])]
    projector = _Projector(agent)
    started = time.monotonic()
    error: str | None = None
    interrupted = False
    try:
        child = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 text=True, encoding="utf-8", start_new_session=True)
    except OSError as exc:
        child, error = None, f"barx-agent could not start: {exc}"
    if child is not None:
        stop = threading.Event()

        def watch_interrupt() -> None:
            while not stop.wait(0.5):
                if getattr(agent, "_interrupt_requested", False):
                    with suppress(ProcessLookupError):
                        os.killpg(child.pid, signal.SIGTERM)
                    return

        watcher = threading.Thread(target=watch_interrupt, daemon=True)
        watcher.start()
        child.stdin.write(_text_of(user_message) + (_CARD_NOTE.format(card=card) if card else ""))
        child.stdin.close()
        for line in child.stdout:
            with suppress(ValueError):
                event = json.loads(line)
                if isinstance(event, dict):
                    projector.feed(event)
        code = child.wait()
        stop.set()
        stderr = child.stderr.read()[-2000:]
        interrupted = bool(getattr(agent, "_interrupt_requested", False))
        if projector.result is None or projector.result.get("is_error"):
            error = (f"barx-agent exited {code}: {stderr.strip() or (projector.result or {}).get('result', '')}"
                     if not interrupted else None)
    text, files = deliverable_files(projector.final_text)
    final = "\n".join([text, *_media_lines(key, files)]).strip() if files else text
    if error and not final:
        final = f"The Barx agent run failed: {error}"
    if final:
        from agent.message_metadata import append_message
        append_message(messages, {"role": "assistant", "content": final})
        with suppress(Exception):
            agent._flush_messages_to_session_db(messages)
    if interrupted:
        with suppress(Exception):
            agent.clear_interrupt()
    if card:
        try:
            outcome = close_card(card, text, error, interrupted)
        except Exception as exc:  # never lose the reply over the board write
            outcome = f"close failed: {exc}"
        logger.info("barx-agent card %s: %s", card, str(outcome)[:300])
    usage = (projector.result or {}).get("usage") or {}
    logger.info("barx-agent turn key=%s priority=%s outcome=%s run_s=%.1f tools=%d input=%s output=%s",
                key, priority, "interrupted" if interrupted else ("error" if error else "ok"),
                time.monotonic() - started, projector.tools, usage.get("input_tokens"), usage.get("output_tokens"))
    return {
        "final_response": final, "messages": messages, "api_calls": 1,
        "completed": not interrupted and error is None, "partial": interrupted or error is not None,
        "interrupted": interrupted, "error": error, "agent_persisted": True,
    }
