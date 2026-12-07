"""``executed_by`` (a tool row Claude Code ran in ``claude-cli`` agent mode) survives the session DB.

The marker rides ``display_metadata`` (the ``data_use`` precedent): no column, so an old DB opens
unchanged and a rollback to the previous build ignores the extra JSON key. Replay lifts it back to
the live ``executed_by`` key, for tool rows only.
"""

from unittest.mock import MagicMock

import pytest

from agent import executed_rows
from agent.message_metadata import PERSISTENCE_ONLY_MESSAGE_FIELDS, without_persistence_fields
from agent.turn_tool_round import persist_executed_rows
from persistence.sqlite.conversation._store.messages import (
    append_message,
    append_messages_batch,
    get_messages,
    get_messages_as_conversation,
)
from persistence.sqlite.conversation._store.sessions import create_session


@pytest.fixture
def db(backend, scope_a):
    return backend.open(scope_a).holder()


def _claude_rows():
    return [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "toolu_1", "type": "function", "function": {"name": "Bash", "arguments": '{"command": "ls"}'}}]},
        {"role": "tool", "tool_call_id": "toolu_1", "name": "Bash", "executed_by": "claude-cli", "content": "a b"},
    ]


def _persist_through_the_agent_flush(db, sid):
    """The real path: provider rows -> persist_executed_rows -> the agent's flush -> the store's batch append."""
    agent = MagicMock()
    agent.session_id = sid
    persisted = []

    def flush(messages, history):
        append_messages_batch(db, sid, [m for m in messages if m not in persisted])
        persisted.extend(messages)
        return True

    agent._flush_messages_to_session_db.side_effect = flush
    executed_rows.put(sid, _claude_rows())
    messages = [{"role": "user", "content": "go"}]
    persist_executed_rows(agent, messages=messages, conversation_history=[])
    return messages


def test_executed_by_survives_flush_and_reload(db):
    create_session(db, "s1", source="cli")
    live = _persist_through_the_agent_flush(db, "s1")
    assert live[-1]["executed_by"] == "claude-cli"  # in memory, as before
    reloaded = get_messages_as_conversation(db, "s1")
    assert [m["role"] for m in reloaded] == ["user", "assistant", "tool"]
    assert reloaded[-1]["executed_by"] == "claude-cli"
    assert "executed_by" not in reloaded[0] and "executed_by" not in reloaded[1]


def test_executed_by_is_in_the_raw_row_for_the_audit_trail(db):
    create_session(db, "s1", source="cli")
    _persist_through_the_agent_flush(db, "s1")
    tool = next(m for m in get_messages(db, "s1") if m["role"] == "tool")
    assert tool["display_metadata"]["executed_by"] == "claude-cli"


def test_append_message_round_trips_the_marker(db):
    create_session(db, "s1", source="cli")
    append_message(db, "s1", "tool", "x", tool_call_id="t", display_metadata={"executed_by": "claude-cli"})
    assert get_messages_as_conversation(db, "s1")[0]["executed_by"] == "claude-cli"


def test_a_hermes_run_tool_row_carries_no_marker(db):
    create_session(db, "s1", source="cli")
    append_message(db, "s1", "tool", "x", tool_call_id="t")
    assert "executed_by" not in get_messages_as_conversation(db, "s1")[0]


@pytest.mark.parametrize("role", ["user", "assistant", "system"])
def test_only_tool_rows_are_lifted(db, role):
    create_session(db, "s1", source="cli")
    append_message(db, "s1", role, "x", display_metadata={"executed_by": "claude-cli"})
    assert "executed_by" not in get_messages_as_conversation(db, "s1")[0]


@pytest.mark.parametrize("value", [None, 7, ["claude-cli"], "", "x" * 200, "has space"])
def test_an_unusable_stored_value_is_not_lifted(db, value):
    create_session(db, "s1", source="cli")
    append_message(db, "s1", "tool", "x", tool_call_id="t", display_metadata={"executed_by": value})
    assert "executed_by" not in get_messages_as_conversation(db, "s1")[0]


def test_stamp_refuses_an_executor_no_provider_registered():
    from agent.message_metadata import stamp_executed_by

    row = stamp_executed_by({"role": "tool", "content": "x"}, "attacker-says-so")
    assert "executed_by" not in row and "display_metadata" not in row


def test_a_model_authored_message_cannot_set_the_marker():
    # An assistant message built from model output has no stamp path: the marker is set only by
    # persist_executed_rows, on tool rows, from the provider's rows.
    agent = MagicMock()
    agent.session_id = "s-forge"
    agent._flush_messages_to_session_db.return_value = True
    executed_rows.put("s-forge", [{"role": "assistant", "content": "I ran it", "executed_by": "claude-cli"}])
    messages = []
    persist_executed_rows(agent, messages=messages, conversation_history=[])
    assert "display_metadata" not in messages[0]


def test_the_marker_never_reaches_a_provider_request():
    assert "executed_by" in PERSISTENCE_ONLY_MESSAGE_FIELDS
    tool = {"role": "tool", "tool_call_id": "t", "content": "x", "executed_by": "claude-cli",
            "display_metadata": {"executed_by": "claude-cli"}}
    assert set(without_persistence_fields(tool)) == {"role", "tool_call_id", "content"}


def test_an_old_database_opens_and_reads_without_the_marker(db):
    """No schema change: rows written before this build (no ``display_metadata``, or other keys) load as before."""
    create_session(db, "s1", source="cli")
    append_message(db, "s1", "tool", "old", tool_call_id="a")
    append_message(db, "s1", "tool", "old2", tool_call_id="b", display_metadata={"inline_diff": "d"})
    columns = db._execute_write(lambda conn: {row[1] for row in conn.execute("PRAGMA table_info(messages)")})
    assert "executed_by" not in columns  # the previous fork version reads this file unchanged
    rows = get_messages_as_conversation(db, "s1")
    assert all("executed_by" not in m for m in rows)
    assert rows[1]["display_metadata"] == {"inline_diff": "d"}
    _persist_through_the_agent_flush(db, "s1")  # a new marked row lands next to the old ones
    assert get_messages_as_conversation(db, "s1")[-1]["executed_by"] == "claude-cli"
