"""Tool calls an external process already ran (``claude-cli`` agent mode, ``executed_by``) are
persisted as history and never handed to Hermes' tool executor (plan 2026-12-06 Task 19)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from agent import executed_rows
from agent.turn_tool_round import persist_executed_rows


def _rows():
    return [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "toolu_1", "type": "function", "function": {"name": "Bash", "arguments": '{"command": "ls"}'}},
            {"id": "toolu_2", "type": "function", "function": {"name": "Read", "arguments": '{"file_path": "/x"}'}}]},
        {"role": "tool", "tool_call_id": "toolu_1", "name": "Bash", "executed_by": "claude-cli", "content": "a b"},
        {"role": "tool", "tool_call_id": "toolu_2", "name": "Read", "executed_by": "claude-cli", "content": "1\tx"},
    ]


@pytest.fixture
def agent():
    agent = MagicMock()
    agent.session_id = "s-1"
    agent._flush_messages_to_session_db.return_value = True
    return agent


@pytest.fixture(autouse=True)
def _clean_registry():
    executed_rows.take("s-1")
    yield
    executed_rows.take("s-1")


def test_executed_row_not_redispatched(agent):
    executed_rows.put("s-1", _rows())
    messages = [{"role": "user", "content": "go"}]
    assert persist_executed_rows(agent, messages=messages, conversation_history=[]) == 3
    assert [m["role"] for m in messages] == ["user", "assistant", "tool", "tool"]
    agent._execute_tool_calls.assert_not_called()
    agent._invoke_tool.assert_not_called()


def test_executed_row_persisted_once(agent):
    executed_rows.put("s-1", _rows())
    messages: list[dict] = []
    persist_executed_rows(agent, messages=messages, conversation_history=[])
    assert persist_executed_rows(agent, messages=messages, conversation_history=[]) == 0
    assert len(messages) == 3 and agent._flush_messages_to_session_db.call_count == 1


def test_progress_is_reported_per_tool_and_not_for_nothing(agent):
    persist_executed_rows(agent, messages=[], conversation_history=[])  # nothing waiting
    agent.tool_progress_callback.assert_not_called()
    executed_rows.put("s-1", _rows())
    persist_executed_rows(agent, messages=[], conversation_history=[])
    events = [(c.args[0], c.args[1]) for c in agent.tool_progress_callback.call_args_list]
    assert events == [("tool.started", "Bash"), ("tool.completed", "Bash"),
                      ("tool.started", "Read"), ("tool.completed", "Read")]


def test_a_failed_flush_ends_nothing_silently(agent):
    agent._flush_messages_to_session_db.return_value = False
    executed_rows.put("s-1", _rows())
    with pytest.raises(RuntimeError, match="persist"):
        persist_executed_rows(agent, messages=[], conversation_history=[])


def test_rows_are_per_session(agent):
    executed_rows.put("s-other", _rows())
    try:
        assert persist_executed_rows(agent, messages=[], conversation_history=[]) == 0
    finally:
        executed_rows.take("s-other")
