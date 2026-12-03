"""A tool-loop guardrail halt inside a dispatcher-owned kanban worker settles the run.

The halt ends the turn with a reply asking a human how to proceed and no terminal board call;
the worker then exited ``rc=0`` with the run still open and the dispatcher booked a protocol
violation. The finalizer now records a terminal outcome (as it does for budget exhaustion), so
the board shows why the run ended and the failure counts toward the breaker.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent.tool_guardrails import ToolCallSignature, ToolGuardrailDecision
from agent.turn_finalizer import finalize_turn
from tests.agent.test_turn_finalizer_iteration_limit_exit import _LimitAgent

_DECISION = ToolGuardrailDecision(
    action="block", code="idempotent_no_progress_block",
    message="Blocked skill_view: this read-only call returned the same result 5 times.",
    tool_name="skill_view", count=5, signature=ToolCallSignature.from_call("skill_view", {"name": "x"}),
)
_HALT_REPLY = "I stopped retrying because I kept running skill_view 5 times without making progress."


@pytest.fixture
def record(monkeypatch):
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_halt")
    record = MagicMock(name="record_task_failure")
    record.conn = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr("hermes_cli.kanban_db_connect.connect", lambda: record.conn)
    monkeypatch.setattr("hermes_cli.kanban_db_dispatch._record_task_failure", record)
    return record


def _finalize_halt(messages=None, exit_reason="guardrail_halt"):
    agent = _LimitAgent(budget_remaining=50)  # not a budget exit: only the halt can settle the run
    agent._tool_guardrail_halt_decision = _DECISION
    messages = list(messages or [{"role": "user", "content": "work the card"}])
    messages.append({"role": "assistant", "content": _HALT_REPLY})
    return finalize_turn(
        agent, final_response=_HALT_REPLY, api_call_count=7, interrupted=False, failed=False,
        messages=messages, conversation_history=[], effective_task_id="task", turn_id="turn",
        user_message="work the card", original_user_message="work the card",
        _should_review_memory=False, _turn_exit_reason=exit_reason,
    )


def test_guardrail_halt_records_a_terminal_outcome_for_the_worker(record):
    result = _finalize_halt()

    assert result["turn_exit_reason"] == "guardrail_halt"
    record.assert_called_once()
    args, kwargs = record.call_args
    assert args == (record.conn, "t_halt")
    assert kwargs["outcome"] == "crashed"
    assert kwargs["release_claim"] is True and kwargs["end_run"] is True
    # The retry worker and the board see which loop was stopped, not a bare protocol violation.
    assert "idempotent_no_progress_block" in kwargs["error"] and "skill_view" in kwargs["error"]
    assert kwargs["event_payload_extra"] == {"guardrail": _DECISION.to_metadata()}


def test_other_exits_do_not_record_a_guardrail_outcome(record):
    _finalize_halt(exit_reason="text_response(1)")
    record.assert_not_called()


def test_worker_that_already_ended_its_card_is_not_settled_again(record):
    called_block = [
        {"role": "user", "content": "work the card"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "kanban_block", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "kanban_block", "content": "{\"ok\": true}"},
    ]
    _finalize_halt(messages=called_block)
    record.assert_not_called()


@pytest.mark.parametrize("scope", ["child", "non-owner"])
def test_child_halt_does_not_settle_the_parent_card(record, scope):
    """An in-process delegate child inherits ``HERMES_KANBAN_TASK`` but owns no card (#112817)."""
    from agent.delegation_context import delegated_child_context, non_dispatcher_owned_context

    with (delegated_child_context if scope == "child" else non_dispatcher_owned_context)():
        _finalize_halt()
    record.assert_not_called()


def test_halt_settles_the_real_run_and_stops_the_goal_loop(tmp_path, monkeypatch):
    """Against a real board: the run ends ``crashed``, the claim is released for a fresh retry, and
    the goal loop's run-scoped status reads ``superseded`` so no judge or model turn follows."""
    from pathlib import Path

    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc

    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for var in ("HERMES_DELEGATED_CHILD_CONTEXT", "HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD"):
        monkeypatch.delenv(var, raising=False)
    kb._INITIALIZED_PATHS.discard(str(kb.kanban_db_path(board="default").resolve()))
    kb.init_db()
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="loops on a skill", assignee="coder")
        assert kb.claim_task(conn, tid, claimer=kb._claimer_id()) is not None
        run_id = kb._current_run_id(conn, tid)
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)

    _finalize_halt()

    with kbc.connect() as conn:
        run = conn.execute("SELECT outcome, ended_at, error FROM task_runs WHERE id = ?", (run_id,)).fetchone()
        task = conn.execute("SELECT status, claim_lock, consecutive_failures FROM tasks WHERE id = ?", (tid,)).fetchone()
        assert run["outcome"] == "crashed" and run["ended_at"] is not None
        assert "idempotent_no_progress_block" in run["error"]
        assert (task["status"], task["claim_lock"], task["consecutive_failures"]) == ("ready", None, 1)
        assert kb.goal_run_status(conn, tid, run_id) == "superseded"
