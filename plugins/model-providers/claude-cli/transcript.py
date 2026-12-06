"""Agent mode's stream-json reader: ``claude -p`` output, line by line, to tool events and Hermes rows.

Shapes follow the golden capture ``tests/plugins/model_providers/fixtures/claude_cli_agent_stream.jsonl``
(CLI 2.1.333): ``assistant`` events carry ``tool_use`` and ``text`` blocks, ``user`` events carry
``tool_result`` blocks, a sub-agent's events carry ``parent_tool_use_id``, and a ``result`` event closes
each run. Everything else (``system``, unknown types and blocks) is ignored, so a newer CLI that adds
an event never breaks a call.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Iterable

from .errors import ClaudeCLIModelError
from .settings import model_allowed

EXECUTED_BY = "claude-cli"
_USAGE_SUMS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")


@dataclass
class ToolStarted:
    call_id: str
    name: str
    args: dict[str, Any]
    parent: str | None


@dataclass
class ToolFinished:
    call_id: str
    output: str
    is_error: bool


@dataclass
class Text:
    text: str


@dataclass
class Result:
    text: str
    usage: dict[str, Any]
    model_usage: dict[str, Any]
    is_error: bool


Event = ToolStarted | ToolFinished | Text | Result


def _output_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [b.get("text", "") if b.get("type") == "text" else json.dumps(b, ensure_ascii=False)
                 for b in content if isinstance(b, dict)]
        return "\n".join(parts)
    return "" if content is None else json.dumps(content, ensure_ascii=False)


class Translator:
    """Line-at-a-time. ``feed`` takes any chunk of stdout: a partial line is held until its newline
    arrives; a complete JSON object without a newline is taken as it is."""

    def __init__(self) -> None:
        self._buffer = ""

    def feed(self, chunk: str) -> list[Event]:
        self._buffer += chunk
        *lines, self._buffer = self._buffer.split("\n")
        events: list[Event] = []
        for line in lines:
            events.extend(self._line(line))
        if self._buffer.strip():
            try:
                json.loads(self._buffer)
            except ValueError:
                pass  # incomplete: wait for the rest
            else:
                events.extend(self._line(self._buffer))
                self._buffer = ""
        return events

    def _line(self, line: str) -> list[Event]:
        try:
            event = json.loads(line)
        except ValueError:
            return []
        if not isinstance(event, dict):
            return []
        kind = event.get("type")
        if kind == "assistant":
            return self._assistant(event)
        if kind == "user":
            return self._user(event)
        if kind == "result":
            return [Result(
                text=str(event.get("result") or ""),
                usage=event.get("usage") if isinstance(event.get("usage"), dict) else {},
                model_usage=event.get("modelUsage") if isinstance(event.get("modelUsage"), dict) else {},
                is_error=bool(event.get("is_error")) or event.get("subtype") != "success")]
        return []

    @staticmethod
    def _blocks(event: dict[str, Any]) -> list[dict[str, Any]]:
        content = (event.get("message") or {}).get("content")
        return [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []

    def _assistant(self, event: dict[str, Any]) -> list[Event]:
        parent = event.get("parent_tool_use_id")
        out: list[Event] = []
        for block in self._blocks(event):
            if block.get("type") == "tool_use" and block.get("id") and block.get("name"):
                args = block.get("input")
                out.append(ToolStarted(str(block["id"]), str(block["name"]),
                                       args if isinstance(args, dict) else {}, parent))
            elif block.get("type") == "text" and parent is None and block.get("text"):
                out.append(Text(str(block["text"])))
        return out

    def _user(self, event: dict[str, Any]) -> list[Event]:
        return [ToolFinished(str(b["tool_use_id"]), _output_text(b.get("content")), bool(b.get("is_error")))
                for b in self._blocks(event) if b.get("type") == "tool_result" and b.get("tool_use_id")]


def to_rows(events: Iterable[Event], budget: Any = None) -> list[dict[str, Any]]:
    """Hermes rows for the calls Claude Code already ran: one assistant row holding every top-level
    call, then one ``tool`` row per call, all marked ``executed_by``. A sub-agent's own calls are
    inside its parent call's result and get no row. Outputs go through the same spill helper as
    Hermes' own tools, so a huge ``docker logs`` never rides every later request inline."""
    from tools.budget_config import DEFAULT_BUDGET
    from tools.tool_result_storage import maybe_persist_tool_result

    config = budget or DEFAULT_BUDGET
    calls: dict[str, ToolStarted] = {}
    results: dict[str, ToolFinished] = {}
    for event in events:
        if isinstance(event, ToolStarted) and event.parent is None:
            calls.setdefault(event.call_id, event)
        elif isinstance(event, ToolFinished):
            results.setdefault(event.call_id, event)
    if not calls:
        return []
    assistant = {"role": "assistant", "content": "", "tool_calls": [
        {"id": c.call_id, "type": "function",
         "function": {"name": c.name, "arguments": json.dumps(c.args, ensure_ascii=False)}}
        for c in calls.values()]}
    rows = [assistant]
    for call in calls.values():
        finished = results.get(call.call_id)
        output = finished.output if finished else "(no result: the run ended before this tool finished)"
        rows.append({
            "role": "tool", "tool_call_id": call.call_id, "name": call.name, "executed_by": EXECUTED_BY,
            "content": maybe_persist_tool_result(content=output, tool_name=call.name, tool_use_id=call.call_id,
                                                 env=None, config=config)})
    return rows


def check_models(model_usage: dict[str, Any], tier: str) -> None:
    """G13: every model a run used, sub-agents included, must be the configured tier."""
    if others := [m for m in model_usage if not model_allowed(m, tier)]:
        raise ClaudeCLIModelError(f"claude CLI used a model other than {tier}: {', '.join(others)}")


def sum_usage(results: list[Result]) -> dict[str, int]:
    return {key: sum(int(r.usage.get(key) or 0) for r in results) for key in _USAGE_SUMS}
