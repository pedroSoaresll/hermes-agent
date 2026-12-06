"""The stream-json translator of agent mode (plan 2026-12-06 Task 17), driven by the golden capture
``fixtures/claude_cli_agent_stream.jsonl`` (real CLI 2.1.333 output, A-S3)."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

from providers import get_provider_profile

pytestmark = [pytest.mark.platforms("posix"), pytest.mark.live_system_guard_bypass]

FIXTURE = Path(__file__).parent / "fixtures" / "claude_cli_agent_stream.jsonl"
SUBAGENT_BASH = "toolu_bdrk_015ahRqHWVWiwrrztM9k2Hzt"
AGENT = "toolu_bdrk_015g6ddkt5KNunGcZKFUSaGi"


def _module(name: str):
    return importlib.import_module(f"{type(get_provider_profile('claude-cli')).__module__}.{name}")


def _lines() -> list[str]:
    return FIXTURE.read_text(encoding="utf-8").splitlines()


def _events(lines=None):
    translator = _module("transcript").Translator()
    events = []
    for line in lines if lines is not None else _lines():
        events.extend(translator.feed(line + "\n"))
    return events


def _kind(events, name):
    cls = getattr(_module("transcript"), name)
    return [e for e in events if isinstance(e, cls)]


def test_fixture_parses_every_tool_pair():
    events = _events()
    started, finished = _kind(events, "ToolStarted"), _kind(events, "ToolFinished")
    uses = sum(1 for line in _lines() for b in (json.loads(line).get("message") or {}).get("content") or []
               if isinstance(b, dict) and b.get("type") == "tool_use")
    assert uses == len(started) == len(finished) == 10
    assert {s.call_id for s in started} == {f.call_id for f in finished}
    assert [s.name for s in started][:5] == ["Bash", "Read", "Edit", "ToolSearch", "mcp__hermes-tools__kanban_show"]
    assert started[0].args["command"] == "echo hello-spike"
    assert next(f for f in finished if f.call_id == started[0].call_id).output == "hello-spike"
    # A tool_result whose content is a list of blocks still becomes text.
    assert all(isinstance(f.output, str) for f in finished)


def test_subagent_events_carry_parent():
    events = _events()
    nested = next(e for e in _kind(events, "ToolStarted") if e.call_id == SUBAGENT_BASH)
    assert nested.parent == AGENT
    assert next(e for e in _kind(events, "ToolStarted") if e.call_id == AGENT).parent is None


def test_hook_denial_is_error_result():
    denied = next(f for f in _kind(_events(), "ToolFinished") if f.call_id == SUBAGENT_BASH)
    assert denied.is_error is True and "blocked by spike hook" in denied.output


def test_results_carry_usage_and_every_model_key():
    results = _kind(_events(), "Result")
    assert len(results) == 2
    assert all(r.is_error is False and list(r.model_usage) == ["claude-haiku-5.5-bedrock"] for r in results)
    total = _module("transcript").sum_usage(results)
    assert total["output_tokens"] == sum(r.usage["output_tokens"] for r in results)
    assert total["cache_read_input_tokens"] == sum(r.usage["cache_read_input_tokens"] for r in results)
    assert results[-1].text.startswith("The workflow from step 5 finished")


def test_unknown_event_type_ignored():
    translator = _module("transcript").Translator()
    assert translator.feed(json.dumps({"type": "telemetry_v9", "x": 1}) + "\n") == []
    assert translator.feed("not json at all\n") == []
    assert translator.feed(json.dumps({"type": "assistant", "message": {"content": [{"type": "hologram"}]}}) + "\n") == []
    assert translator.feed("\n") == []


def test_partial_line_buffered():
    translator = _module("transcript").Translator()
    line = next(raw for raw in _lines() if '"name": "Bash"' in raw and '"tool_use"' in raw)
    assert translator.feed(line[:40]) == []
    assert translator.feed(line[40:100]) == []
    (started,) = translator.feed(line[100:] + "\n")
    assert started.name == "Bash"
    # A complete object without its newline is not held back either.
    assert len(translator.feed(line)) == 1


def test_rows_marked_executed_by_claude_cli():
    transcript = _module("transcript")
    rows = transcript.to_rows(_events())
    assistant, *tools = rows
    assert assistant["role"] == "assistant" and assistant["tool_calls"]
    ids = [c["id"] for c in assistant["tool_calls"]]
    assert [t["tool_call_id"] for t in tools] == ids
    assert all(t["role"] == "tool" and t["executed_by"] == "claude-cli" for t in tools)
    # Sub-agent calls are inside the Agent call's result: they get no row of their own.
    assert SUBAGENT_BASH not in ids and AGENT in ids
    call = assistant["tool_calls"][0]
    assert call["type"] == "function" and call["function"]["name"] == "Bash"
    assert json.loads(call["function"]["arguments"])["command"] == "echo hello-spike"
    assert tools[0]["content"] == "hello-spike" and tools[0]["name"] == "Bash"
    assert transcript.to_rows([]) == []


def test_check_models_rejects_any_non_tier_key():
    transcript, errors = _module("transcript"), _module("errors")
    transcript.check_models({"claude-haiku-5.5-bedrock": {}}, "haiku")
    transcript.check_models({"claude-sonnet-5.5-bedrock": {}}, "sonnet")
    for usage, tier in [({"claude-haiku-5.5-bedrock": {}, "claude-opus-5.5-bedrock": {}}, "haiku"),
                        ({"claude-haiku-5.5-bedrock": {}}, "sonnet"),
                        ({"claude-sonnet-5.5-bedrock": {}}, "haiku")]:
        with pytest.raises(errors.ClaudeCLIModelError):
            transcript.check_models(usage, tier)


def test_large_output_spilled_by_budget_helper():
    from tools.budget_config import BudgetConfig

    transcript = _module("transcript")
    big = "x" * 5000
    events = [transcript.ToolStarted("c1", "Bash", {"command": "yes"}, None),
              transcript.ToolFinished("c1", big, False)]
    rows = transcript.to_rows(events, budget=BudgetConfig(default_result_size=1000, preview_size=200))
    content = rows[1]["content"]
    assert "Full output saved to:" in content and len(content) < len(big)
    assert big not in content
    # The default budget leaves an ordinary result untouched.
    assert transcript.to_rows(events)[1]["content"] == big
