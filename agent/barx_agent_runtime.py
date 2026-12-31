"""Hermes as an interface only: hand the whole turn to the Barx agent (headless Claude Code, its own home).

Opt-in with ``agent.runtime: barx_agent`` in a profile's config. Hermes then runs no model call and no tool for the
turn: it passes the message to ``barx-agent run --key <conversation>`` as the barx-agent user, streams Claude Code's
stream-json back into the live callbacks (typing, tool progress), stores the reply and returns it to the gateway.
The agent home owns tools, permissions, model (Haiku on GenPlat), halt and concurrency
(barx-infra ``terraform/environments/hostinger/agent-home``). One conversation key keeps one Claude Code session,
resumed on every later message. No fallback: a failed run is reported, never retried on another model.
"""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import json
import logging
import os
import pwd  # windows-footgun: ok — barx-agent runtime is POSIX-only (pwd, killpg, process groups)
import re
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
_CODE_CHANNEL_NOTE = (
    "\n\n[This message comes from the Slack code channel opened for this work; your reply is posted there.]"
)
_FILE_NOTE = (
    "\n\n[To send a file to this Slack thread, save it in {outbox}/ and put one line "
    "\"FILE: <name>\" per file in your final reply (name only, no path). A file saved there during the turn is also sent; copying "
    "files elsewhere does nothing. The reply then ends with a line that says whether each file was attached: "
    "never say a file was shared unless it says so.]"
)
_FILE_TEXT = re.compile(r"(?i)\b(upload|attach|mockups?|screenshots?|files?|images?|pdf|arquivos?|imagens?|anexa\w*)\b")
# barx-agent intercepts an MCP sign-in command or callback only when nothing follows it, so these get no note.
_MCP_TEXT = re.compile(r"(?i)\bmcp\b|localhost:\d+/callback")
_OUTBOX = "/var/lib/barx-agent/outbox"
# A run that has produced no step this long (waiting for a slot, or only thinking) gets one anyway.
_ACK_AFTER_S = 3.0
_ACK_ID = "barx:working"
_ACK_TITLE = "Working on your request"
# A live run reports activity this often, so the turn watchdog does not read a long command, or a wait behind the
# key's live run, as a stall and kill it (2026-12-16: 20 of 51 Slack turns interrupted, most at 600s).
_HEARTBEAT_S = 30.0
_MAX_SILENT_S = 7200.0
# A run that has sent nothing yet is queued behind this key's live run or for a host slot; say so.
_QUEUE_NOTE_AFTER_S = 45.0
_QUEUE_NOTE_EVERY_S = 120.0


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
# The plan tools: Claude Code's TodoWrite and the barx-plan MCP server's todo_write, which share its input shape. Each
# becomes the Hermes todo tool, so its input feeds the card's plan; no other tool takes that path.
_PLAN_TOOL_NAMES = frozenset({"TodoWrite", "mcp__barx-plan__todo_write"})


def _max_run_s() -> float:
    """Wall-clock cap for one run, in seconds; 0 (default) means none. Opt in with ``agent.barx_agent.max_run_s``."""
    try:
        return max(0.0, float((_agent_cfg().get("barx_agent") or {}).get("max_run_s") or 0))
    except (TypeError, ValueError):
        return 0.0


def _max_silent_s() -> float:
    """How long a run may emit nothing and still count as alive (``agent.barx_agent.max_silent_s``). Past it the
    heartbeat stops, so the watchdog can end a hung run."""
    try:
        return max(0.0, float((_agent_cfg().get("barx_agent") or {}).get("max_silent_s") or _MAX_SILENT_S))
    except (TypeError, ValueError):
        return _MAX_SILENT_S


def _command() -> list[str]:
    cmd = (_agent_cfg().get("barx_agent") or {}).get("command")
    return [str(c) for c in cmd] if isinstance(cmd, list) and cmd else list(DEFAULT_COMMAND)


def conversation_key(agent: Any) -> tuple[str, str]:
    """(key, priority). A kanban card keeps its card, a Slack thread its session key, cron runs are batch."""
    if card := (os.environ.get("HERMES_KANBAN_TASK") or "").strip():
        return f"card:{card}", "batch"
    if origin := _code_channel_origin(agent):
        return origin, "interactive"
    session_key = ""
    with suppress(Exception):
        from gateway.session_context import get_session_env
        session_key = get_session_env("HERMES_SESSION_KEY", "") or ""
    platform = str(getattr(agent, "platform", "") or "")
    priority = "batch" if platform in ("cron", "webhook") else "interactive"
    return (session_key or f"hermes:{getattr(agent, 'session_id', '') or 'default'}"), priority


# barx-agent answers within its own ``side_forks.decide_seconds`` (90 s); past this it is not answering at all.
_SIDE_TIMEOUT_S = 150.0


def side_requests_enabled() -> bool:
    """``agent.barx_agent.side_requests: true``: a message sent while a Slack thread's turn runs is offered to a fork first."""
    return runtime_enabled() and (_agent_cfg().get("barx_agent") or {}).get("side_requests") is True


async def offer_side_request(session_key: str, chat_id: Any, text: str) -> bool:
    """True when a fork of the running session answers this message in the thread (``barx-agent side``), so it must not be
    queued. False on every other outcome: it belongs to the running work, or the offer failed. barx-agent owns the message
    from exit 0 on, also when the fork gives it back later."""
    from agent import barx_code_channels
    key = barx_code_channels.origin_key(chat_id) or session_key
    argv = [*_command(), "side", "--key", key, *(["--place", session_key] if key != session_key else [])]
    child = None
    try:
        child = await asyncio.create_subprocess_exec(
            *argv, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
        _, stderr = await asyncio.wait_for(child.communicate(text.encode("utf-8")), _SIDE_TIMEOUT_S)
    except (TimeoutError, OSError) as exc:
        logger.warning("barx-agent side offer for %s failed: %s", key, exc or type(exc).__name__)
        if child is not None and child.returncode is None:
            with suppress(ProcessLookupError):
                child.kill()
            await child.wait()
        return False  # queued: answered twice at worst, never lost
    logger.info("barx-agent side key=%s taken=%s %s", key, child.returncode == 0, stderr.decode(errors="replace").strip()[-200:])
    return child.returncode == 0


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return str(content or "")


def _code_channel_origin(agent: Any) -> str | None:
    """The session that opened the Slack code channel this turn comes from, else None."""
    if str(getattr(agent, "platform", "") or "") != "slack":
        return None
    from agent import barx_code_channels
    from gateway.session_context import get_session_env
    return barx_code_channels.origin_key(get_session_env("HERMES_SESSION_CHAT_ID", ""))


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
        self._open: dict[str, tuple[str, dict, float]] = {}
        self._plan_revision = 0
        # The "working" step is opened by the watcher thread and closed by the reader: one lock, once each.
        self._ack_lock = threading.Lock()
        self._ack_open = False
        self._moved = False
        # The newest status text of the main agent: relayed when it is superseded, never when it is the last (the
        # final reply carries that one).
        self._pending_text = ""
        self.last_event = time.monotonic()
        self.fed = False

    def _relay_pending(self) -> None:
        text, self._pending_text = self._pending_text.strip(), ""
        if text:
            # Narration that precedes more work is the agent's "thinking" step (a card row on Slack).
            _call_guarded(getattr(self.agent, "tool_progress_callback", None), "_thinking", " ".join(text.split())[:280])
            _call_guarded(getattr(self.agent, "interim_assistant_callback", None), text)

    def acknowledge(self) -> None:
        with self._ack_lock:
            if not (self._moved or self._ack_open):
                self._ack_open = True
                _call_guarded(getattr(self.agent, "tool_start_callback", None), _ACK_ID, _ACK_TITLE, {})

    def settle(self, *, failed: bool = False) -> None:
        with self._ack_lock:
            self._moved = True
            if self._ack_open:
                self._ack_open = False
                _call_guarded(getattr(self.agent, "tool_complete_callback", None), _ACK_ID, _ACK_TITLE, {},
                              json.dumps({"success": False, "error": "run failed"} if failed else {"success": True}))

    def close(self) -> None:
        """The run is over: no step stays running. A tool call that never got its result has failed."""
        self.settle(failed=self.result is None)
        for call_id in list(self._open):
            self._tool_finished({"tool_use_id": call_id, "is_error": True})

    def feed(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        self.last_event = time.monotonic()
        self.fed = True
        # A subagent's own events carry its parent's id; its single Agent step stands for all of them.
        if not event.get("parent_tool_use_id"):
            if kind == "stream_event":
                delta = (event.get("event") or {}).get("delta") or {}
                if delta.get("type") == "text_delta" and delta.get("text"):
                    _call_guarded(getattr(self.agent, "_fire_stream_delta", None), delta["text"])
            elif kind in ("assistant", "user"):
                if kind == "assistant":
                    self._relay_pending()
                for block in (event.get("message") or {}).get("content") or []:
                    if not isinstance(block, dict):
                        continue
                    if kind == "assistant" and block.get("type") == "text":
                        self._pending_text += str(block.get("text") or "")
                    if kind == "assistant" and block.get("type") == "tool_use":
                        self._tool_started(block)
                    elif kind == "user" and block.get("type") == "tool_result":
                        self._tool_finished(block)
            elif kind == "result":
                # A run that stayed open for background work yields a result per turn (the answer, then the report of
                # the work that finished). Only the last is the final reply, so an earlier one goes out as a status
                # message now: it must not be dropped when the next result replaces it (2026-12-12).
                if self.result is not None and self.final_text.strip() and not self.result.get("is_error"):
                    _call_guarded(getattr(self.agent, "interim_assistant_callback", None), self.final_text.strip())
                self.result = event
                self._pending_text = ""
                self.final_text = str(event.get("result") or "")
                self.settle(failed=bool(event.get("is_error")))
        with suppress(Exception):
            self.agent._touch_activity("barx-agent event")

    def _tool_started(self, block: dict[str, Any]) -> None:
        raw = str(block.get("name") or "tool")
        # Claude Code's own names reach every callback (a title mapper, e.g. gateway card titles, can key on them); the
        # plan tools alone (_PLAN_TOOL_NAMES) become the Hermes todo tool, so that their input feeds the plan.
        name, args = "todo_list" if raw in _PLAN_TOOL_NAMES else raw, block.get("input") or {}
        call_id = str(block.get("id") or "")
        self.settle()
        self._open[call_id] = (name, args, time.monotonic())
        self.tools += 1
        _call_guarded(getattr(self.agent, "tool_progress_callback", None), "tool.started", name, None, args)
        # A todo write is the plan itself, not a step: it reaches the card once, as a snapshot, on completion.
        if name != "todo_list":
            _call_guarded(getattr(self.agent, "tool_start_callback", None), call_id, name, args)

    def _tool_finished(self, block: dict[str, Any]) -> None:
        from agent.display import _detect_tool_failure

        call_id = str(block.get("tool_use_id") or "")
        name, args, started = self._open.pop(call_id, ("tool", {}, time.monotonic()))
        is_error = bool(block.get("is_error"))
        text = _text_of(block.get("content"))[:2000]
        _call_guarded(getattr(self.agent, "tool_progress_callback", None), "tool.completed", name, None, None,
                      duration=time.monotonic() - started, is_error=is_error, result=text)
        if name == "todo_list" and not is_error:
            result = self._plan_snapshot(args)
        elif is_error:
            result = json.dumps({"success": False, "error": text or "failed"})
        elif _detect_tool_failure(name, text)[0]:
            # Wrapped so output that merely mentions an error is not read as a failed step.
            result = json.dumps({"success": True, "output": text})
        else:
            result = text
        _call_guarded(getattr(self.agent, "tool_complete_callback", None), call_id, name, args, result)

    def _plan_snapshot(self, args: dict[str, Any]) -> str:
        """Plan-tool input in the shape Hermes' todo tool returns, which feeds the card's plan."""
        self._plan_revision += 1
        todos = [{"id": str(i), "content": str(t.get("content") or ""), "status": str(t.get("status") or "pending")}
                 for i, t in enumerate(args.get("todos") or []) if isinstance(t, dict)]
        return json.dumps({"todos": todos, "revision": self._plan_revision})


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


def outbox_dir(key: str) -> str:
    """The key's own outbox once barx-agent has made it, else the shared one. The shared one holds every
    thread's files, so a scan of it attaches other threads' work. The name is barx-agent's ``key_hash``."""
    own = os.path.join(_OUTBOX, hashlib.sha256(key.encode()).hexdigest()[:24])
    return own if os.path.isdir(own) else _OUTBOX


def new_outbox_files(since: float, limit: int = 8, *, directory: str | None = None) -> list[str]:
    """Files the agent saved in its outbox during this turn. The outbox is the delivery folder, so a file put
    there is sent even when the model forgets the `FILE:` line (a Haiku turn ended with the mockups staged and
    nothing said, 2026-12-15). Newest last, capped so a scratch dump cannot flood the thread."""
    try:
        with os.scandir(directory or _OUTBOX) as it:
            found = sorted((e.stat().st_mtime, e.name) for e in it
                           if e.is_file(follow_symlinks=False) and e.stat().st_mtime >= since - 1)
    except OSError:
        return []
    return [name for _, name in found[-limit:]]


def _cache_owner_args() -> list[str]:
    """`-o hermes -g hermes` only while that account exists. Agents run as root now (the hermes and barx-agent users
    were removed 2026-12-08), and `install -o hermes` then fails, so no file ever reached the thread."""
    try:
        pwd.getpwnam("hermes")
    except KeyError:
        return []
    return ["-o", "hermes", "-g", "hermes"]


def _media_lines(key: str, files: list[str]) -> list[str]:
    """MEDIA: lines for the files copied to Hermes' cache, plus one plain line per file that was not,
    so the reply never claims a delivery that did not happen."""
    out, failed = [], []
    cache = "/var/lib/hermes/cache/documents"
    outbox = outbox_dir(key)
    for name in files:
        src, dst = os.path.join(outbox, name), os.path.join(cache, name)
        if outbox != _OUTBOX and not os.path.isfile(src):
            src = os.path.join(_OUTBOX, name)
        try:
            subprocess.run(["sudo", "-n", "install", *_cache_owner_args(), "-m", "0644", src, dst],
                           check=True, capture_output=True, timeout=30)
            if not os.path.isfile(dst):
                raise FileNotFoundError(dst)
            out.append(f"MEDIA:{dst}")
        except Exception as exc:
            logger.warning("barx-agent file %s not delivered: %s", name, exc)
            failed.append(name)
    if failed:
        out.append(f"Not attached (not found in the outbox or the copy failed): {', '.join(failed)}. "
                   f"Save each file in {outbox}/ and send it again.")
    elif out:
        out.append(f"Attached: {', '.join(os.path.basename(m[6:]) for m in out)}.")
    return out


def _settle_steer(agent: Any) -> str | None:
    """Clear the turn's interrupt and take back any /steer sent while the run was going.

    The generic loop does this in its finalizer, which this runtime bypasses. A steer cannot reach a running
    ``claude -p`` (its input is closed once the message is written), so it comes back on the result as
    ``pending_steer`` and the gateway starts the next turn with it, resuming the same session. Without this a
    /steer, and the interrupt it triggers, killed the run and left nothing to answer it (2026-12-09 OPS-55)."""
    try:
        from agent.interrupt_control import settle_turn_end_steer
        return settle_turn_end_steer(agent)
    except Exception as exc:  # never lose the reply over the steer bookkeeping
        logger.warning("barx-agent steer settlement failed: %s", exc)
        with suppress(Exception):
            agent.clear_interrupt()
        return None


def run_turn(agent: Any, *, user_message: Any, messages: list[dict[str, Any]], new_session: bool = False) -> dict[str, Any]:
    """Run one turn through barx-agent; returns the chat_completions result shape."""
    key, priority = conversation_key(agent)
    card = (os.environ.get("HERMES_KANBAN_TASK") or "").strip()
    outbox = outbox_dir(key)  # for the note; the scan re-resolves after the run (barx-agent makes the dir in it)
    argv = [*_command(), "run", "--key", key, "--priority", priority, *(["--new"] if new_session else [])]
    projector = _Projector(agent)
    started = time.monotonic()
    started_wall = time.time()
    max_run = _max_run_s()
    max_silent = _max_silent_s()
    capped = threading.Event()
    error: str | None = None
    interrupted = False
    from hermes_cli.process_identity import release_process_group_once_empty, spawn_owned
    try:
        child = spawn_owned(argv, purpose="barx-agent run", stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, encoding="utf-8")
    except OSError as exc:
        child, error = None, f"barx-agent could not start: {exc}"
    if child is not None:
        stop = threading.Event()

        def watch_run() -> None:
            beat = time.monotonic()
            queue_note = 0.0
            while not stop.wait(min(0.5, _HEARTBEAT_S)):
                if getattr(agent, "_interrupt_requested", False):
                    with suppress(ProcessLookupError):
                        os.killpg(child.pid, signal.SIGTERM)  # windows-footgun: ok — POSIX only (spawn_owned group)
                    return
                if max_run and time.monotonic() - started >= max_run:
                    capped.set()
                    with suppress(ProcessLookupError):
                        os.killpg(child.pid, signal.SIGTERM)  # windows-footgun: ok — POSIX only (spawn_owned group)
                    return
                if time.monotonic() - started >= _ACK_AFTER_S:
                    projector.acknowledge()
                now = time.monotonic()
                if (not projector.fed and now - started >= _QUEUE_NOTE_AFTER_S
                        and now - queue_note >= _QUEUE_NOTE_EVERY_S):
                    queue_note = now
                    waited = int((now - started) // 60) or 1
                    _call_guarded(getattr(agent, "tool_progress_callback", None), "_thinking",
                                  f"Waiting for the previous run or a free agent slot, {waited} min so far")
                if now - beat >= _HEARTBEAT_S and child.poll() is None and now - projector.last_event < max_silent:
                    beat = now
                    with suppress(Exception):
                        agent._touch_activity("barx-agent run alive")

        # The callbacks read the turn's context (session, profile scope), which a new thread does not inherit.
        watcher = threading.Thread(target=contextvars.copy_context().run, args=(watch_run,), daemon=True)
        watcher.start()
        try:
            text = _text_of(user_message)
            note = _CARD_NOTE.format(card=card) if card else ""
            if not card and key == _code_channel_origin(agent) and not _MCP_TEXT.search(text):
                note = _CODE_CHANNEL_NOTE
            if _FILE_TEXT.search(text):
                note += _FILE_NOTE.format(outbox=outbox)
            child.stdin.write(text + note)
            child.stdin.close()
            for line in child.stdout:
                with suppress(ValueError):
                    event = json.loads(line)
                    if isinstance(event, dict):
                        projector.feed(event)
            code = child.wait()
            release_process_group_once_empty(child.pid, proc=child)
        finally:
            stop.set()
            projector.close()
        stderr = child.stderr.read()[-2000:]
        interrupted = bool(getattr(agent, "_interrupt_requested", False))
        if projector.result is None or projector.result.get("is_error"):
            error = (f"barx-agent exited {code}: {stderr.strip() or (projector.result or {}).get('result', '')}"
                     if not interrupted else None)
            if capped.is_set():
                error = f"the run exceeded the {max_run:g}s run-time cap and was stopped; its commits and pushed work stay"
    text, files = deliverable_files(projector.final_text)
    files = [*files, *(n for n in new_outbox_files(started_wall, directory=outbox_dir(key)) if n not in files)]
    final = "\n".join([text, *_media_lines(key, files)]).strip() if files else text
    if error and not final:
        final = f"The Barx agent run failed: {error}"
    if final:
        from agent.message_metadata import append_message
        append_message(messages, {"role": "assistant", "content": final})
        with suppress(Exception):
            agent._flush_messages_to_session_db(messages)
    leftover_steer = _settle_steer(agent)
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
    result = {
        "final_response": final, "messages": messages, "api_calls": 1,
        "completed": not interrupted and error is None, "partial": interrupted or error is not None,
        "interrupted": interrupted, "error": error, "agent_persisted": True,
    }
    if leftover_steer:
        # The gateway runs this as the next turn on the same key, which resumes the same Claude Code session.
        result["pending_steer"] = leftover_steer
    return result
