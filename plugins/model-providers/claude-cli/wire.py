"""Hermes messages and tools to ``claude -p`` input, and its stream-json output back to a reply.

Claude Code runs with no tools of its own. Hermes' tool schemas travel in the system prompt and a
call comes back as text inside a tag that carries a per-process random suffix, so markup quoted from
a web page or a message is never a call. The transcript is one content block per message: earlier
blocks stay byte-identical between calls, which is what lets the upstream cache the prefix.
"""

from __future__ import annotations

import json
import re
import secrets
from dataclasses import dataclass
from typing import Any

from agent.acp_openai_bridge import build_openai_tool_call, tool_specs_from_openai_tools

from .errors import ClaudeCLIAPIError, ClaudeCLIError, ClaudeCLIModelError, ClaudeCLIToolCallError
from .settings import model_allowed

TOOL_TAG = f"hermes_tool_call_{secrets.token_hex(4)}"
_OPEN, _CLOSE = f"<{TOOL_TAG}>", f"</{TOOL_TAG}>"

_PREAMBLE = (
    "You are the language model behind the Hermes agent. You have no tools, shell, files or network of "
    "your own. The user turn is the conversation transcript, one labelled block per message; reply with "
    "the next Assistant message only, without a label. Never write a Tool result yourself and never "
    "claim an action happened unless a Tool result in the transcript shows it."
)
_TOOL_CONTRACT = (
    f"Hermes runs tools for you. To call one, write {_OPEN}{{\"name\": \"<tool>\", \"arguments\": "
    f"{{...}}}}{_CLOSE} with a single JSON object, one tag per call, and end your reply after the last "
    "call. The results arrive in the next transcript. Only this exact tag calls a tool. Available tools:"
)
# First block of every transcript: claude treats input that starts with "/" as one of its own commands.
_HEADER = "Conversation transcript:"
_LABELS = {"user": "User", "assistant": "Assistant", "system": "System", "developer": "System"}
_DATA_URL = re.compile(r"^data:(image/(?:png|jpeg|gif|webp));base64,(.+)$", re.DOTALL)


# ── Request ────────────────────────────────────────────────────────────────────


def _image_block(part: dict[str, Any]) -> dict[str, Any] | None:
    if isinstance(source := part.get("source"), dict):
        return {"type": "image", "source": source}
    url = part.get("image_url")
    url = str(url.get("url") if isinstance(url, dict) else url or "")
    if match := _DATA_URL.match(url):
        return {"type": "image", "source": {"type": "base64", "media_type": match[1], "data": match[2]}}
    if url.startswith(("https://", "http://")):
        return {"type": "image", "source": {"type": "url", "url": url}}
    return None


def _split_content(content: Any) -> tuple[str, list[dict[str, Any]]]:
    """``(text, image blocks)``. A part that cannot be carried is named in the text, never dropped."""
    if content is None:
        return "", []
    if not isinstance(content, list):
        if isinstance(content, dict):
            return str(content.get("text") or json.dumps(content, ensure_ascii=False)), []
        return str(content), []
    texts: list[str] = []
    images: list[dict[str, Any]] = []
    for part in content:
        if isinstance(part, str):
            texts.append(part)
            continue
        kind = str(part.get("type") or "text") if isinstance(part, dict) else type(part).__name__
        if kind in ("text", "input_text", "output_text"):
            texts.append(str(part.get("text") or ""))
        elif kind in ("image", "image_url", "input_image") and (image := _image_block(part)):
            images.append(image)
        else:
            texts.append(f"[content of type {kind} cannot be sent to this model]")
    return "\n".join(texts), images


def _field(obj: Any, name: str) -> Any:
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _history_call(call: Any, names: dict[str, str]) -> str:
    function = _field(call, "function")
    call_id, name = str(_field(call, "id") or ""), str(_field(function, "name") or "")
    names[call_id] = name
    arguments = _field(function, "arguments") or "{}"
    try:
        arguments = json.loads(arguments)
    except (TypeError, ValueError):
        pass  # shown as the string the model produced
    return _OPEN + json.dumps({"id": call_id, "name": name, "arguments": arguments}, ensure_ascii=False) + _CLOSE


def _message_blocks(message: dict[str, Any], names: dict[str, str], tool_json: bool = True) -> list[dict[str, Any]]:
    role = str(message.get("role") or "user")
    text, images = _split_content(message.get("content"))
    if role == "tool":
        call_id = str(message.get("tool_call_id") or "")
        label = f"Tool result (call {call_id}, {names.get(call_id) or message.get('name') or 'tool'})"
    else:
        label = _LABELS.get(role, "Context")
        calls = [_history_call(call, names) for call in message.get("tool_calls") or []] if tool_json else []
        text = "\n".join(part for part in (text, *calls) if part)
        if not text and not images:
            return []
    return [{"type": "text", "text": f"\n\n{label}:\n{text or '(empty)'}"}, *images]


def build_request(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> tuple[str, str]:
    """``(system prompt, stdin line)``. Leading system messages replace Claude Code's own prompt."""
    system = [_PREAMBLE]
    rest = [m for m in messages if isinstance(m, dict)]
    while rest and rest[0].get("role") in ("system", "developer"):
        system.append(_split_content(rest.pop(0).get("content"))[0])
    if specs := tool_specs_from_openai_tools(tools):
        system.append(_TOOL_CONTRACT + "\n" + json.dumps(specs, ensure_ascii=False))
    names: dict[str, str] = {}
    blocks = [{"type": "text", "text": _HEADER}]
    for message in rest:
        blocks.extend(_message_blocks(message, names))
    line = json.dumps({"type": "user", "message": {"role": "user", "content": blocks}}, ensure_ascii=False)
    return "\n\n".join(system), line + "\n"


# ── Agent-mode request ─────────────────────────────────────────────────────────

# What Hermes still runs in agent mode (spec section 3, Q3): everything else is Claude Code's own.
RESIDUAL_TOOLS = ("memory", "clarify", "session_search", "send_message")
BUSY_LINE = "Execution slots are busy: file a cc-exec card (kanban_create) for any work that needs a shell or files."
_AGENT_PREAMBLE = (
    "You are the language model behind the Hermes agent, running as Claude Code with its own tools "
    "(shell, files, web, git). Do the work yourself with them and report what you did. The user turn "
    "carries the conversation so far, one labelled block per message; reply with the next Assistant "
    "message only, without a label. Never claim an action happened unless a tool result shows it."
)


@dataclass(frozen=True)
class AgentRequest:
    system: str
    stdin: str
    count: int  # non-system messages this call carried or already had in its session
    prefix: list[dict[str, Any]]  # those messages, for the next call's compression check


def build_agent_request(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, *,
                        resume: bool) -> AgentRequest:
    """``--append-system-prompt-file`` text and the stdin line. A fresh session gets the whole
    transcript as text (no tool-call JSON: Claude Code never made those calls); a resumed one only
    what follows its own last reply, since the rest is already in its session."""
    system = [_AGENT_PREAMBLE]
    rest = [m for m in messages if isinstance(m, dict)]
    while rest and rest[0].get("role") in ("system", "developer"):
        system.append(_split_content(rest.pop(0).get("content"))[0])
    if specs := tool_specs_from_openai_tools(tools, allowlist=RESIDUAL_TOOLS):
        system.append(_TOOL_CONTRACT + "\n" + json.dumps(specs, ensure_ascii=False))
    start = 0
    if resume:
        start = next((i + 1 for i in range(len(rest) - 1, -1, -1) if rest[i].get("role") == "assistant"), 0)
    names: dict[str, str] = {}
    blocks = [{"type": "text", "text": _HEADER}]
    for message in rest[start:]:
        blocks.extend(_message_blocks(message, names, tool_json=False))
    line = json.dumps({"type": "user", "message": {"role": "user", "content": blocks}}, ensure_ascii=False)
    return AgentRequest("\n\n".join(system), line + "\n", len(rest), rest)


# ── Reply ──────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Reply:
    text: str
    reasoning: str
    truncated: bool
    input_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    output_tokens: int


def _events(stdout: str) -> list[dict[str, Any]]:
    events = []
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def _checked_result(events: list[dict[str, Any]], returncode: int, stderr: str,
                    tier: str = "haiku") -> dict[str, Any]:
    result = next((e for e in reversed(events) if e.get("type") == "result"), None)
    if result is None:
        raise ClaudeCLIError(f"claude CLI exited {returncode} without a result: {stderr.strip()[-2000:]}")
    said = str(result.get("result") or "; ".join(map(str, result.get("errors") or [])))
    # An upstream refusal arrives as subtype "success" with is_error set.
    if result.get("is_error") or result.get("subtype") != "success":
        status = result.get("api_error_status")
        raise ClaudeCLIAPIError(f"claude CLI call failed ({result.get('subtype')}): {said[:2000]}",
                                status if isinstance(status, int) else None)
    if not result.get("num_turns"):
        raise ClaudeCLIError(f"claude CLI answered without calling the model: {said[:500]}")
    if others := [m for m in result.get("modelUsage") or {} if not model_allowed(m, tier)]:
        raise ClaudeCLIModelError(f"claude CLI used a model other than {tier}: {', '.join(others)}")
    return result


def parse_reply(stdout: str, returncode: int, stderr: str, tier: str = "haiku") -> Reply:
    events = _events(stdout)
    result = _checked_result(events, returncode, stderr, tier)
    blocks = [block for e in events if e.get("type") == "assistant"
              for block in (e.get("message") or {}).get("content") or []]
    # Every assistant event counts: after a max-tokens continuation ``result`` holds only the last part.
    text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
    usage = result.get("usage") or {}
    return Reply(
        text=text or str(result.get("result") or ""),
        reasoning="".join(b.get("thinking", "") for b in blocks if b.get("type") == "thinking"),
        truncated=result.get("stop_reason") == "max_tokens",
        input_tokens=int(usage.get("input_tokens") or 0),
        cache_read_tokens=int(usage.get("cache_read_input_tokens") or 0),
        cache_write_tokens=int(usage.get("cache_creation_input_tokens") or 0),
        output_tokens=int(usage.get("output_tokens") or 0),
    )


def _one_call(text: str, start: int) -> tuple[Any, int]:
    """The call whose JSON begins at ``start``, and where its closing tag ends."""
    while start < len(text) and text[start].isspace():
        start += 1
    try:
        body, end = json.JSONDecoder().raw_decode(text, start)
    except ValueError as exc:
        raise ClaudeCLIToolCallError(f"claude-cli reply holds a malformed tool call: {exc}") from exc
    tail = text[end:].lstrip()
    name = body.get("name") if isinstance(body, dict) else None
    if not tail.startswith(_CLOSE) or not isinstance(name, str) or not name.strip():
        raise ClaudeCLIToolCallError("claude-cli reply holds a malformed tool call: missing name or closing tag")
    arguments = body.get("arguments", {})
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments, ensure_ascii=False)
    call = build_openai_tool_call(call_id=f"claude_{secrets.token_hex(8)}", name=name.strip(), arguments=arguments)
    return call, len(text) - len(tail) + len(_CLOSE)


def extract_tool_calls(text: str) -> tuple[list[Any], str]:
    """``(calls, content)``. Text after the first call is dropped: nothing has run yet, so anything
    written there about results is invented."""
    first = text.find(_OPEN)
    if first < 0:
        return [], text
    calls: list[Any] = []
    position = first
    while position >= 0:
        call, position = _one_call(text, position + len(_OPEN))
        calls.append(call)
        position = text.find(_OPEN, position)
    return calls, text[:first].strip()
