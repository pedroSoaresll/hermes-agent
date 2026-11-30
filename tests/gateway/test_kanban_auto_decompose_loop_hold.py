"""A card the block-loop breaker parked in triage stays held: the auto-decomposer leaves it alone.

Regression for the 2026-11-29 incident: a card routed to triage by ``block_loop_detected`` was moved
back to ``todo`` and ``ready`` by the auto-decomposer (t_4982a09e, 11:38Z and 11:51Z), which ran the
aux LLM on it each time. Every test here uses its own temp board (``HERMES_HOME`` in ``tmp_path``);
the decomposer is a stub that counts calls, so no LLM and no live board are touched.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import hermes_cli
from gateway import kanban_watchers_dispatcher as kwd
from gateway.kanban_watchers_common import _to_thread_process_service
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc


@pytest.fixture
def board(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_BOARD", raising=False)
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kb.init_db()
    with kbc.connect() as conn:
        yield conn


def _loop_held_triage_card(conn, title="held by the loop breaker"):
    """A triage card with the breaker's marks: ``block_recurrences`` at the limit, status triage."""
    tid = kb.create_task(conn, title=title, assignee="coder", triage=True)
    with kb.write_txn(conn):
        conn.execute(
            "UPDATE tasks SET block_recurrences = ? WHERE id = ?",
            (kb.BLOCK_RECURRENCE_LIMIT, tid),
        )
    assert kb.get_task(conn, tid).status == "triage"
    return tid


def _plain_triage_card(conn, title="ordinary triage card"):
    return kb.create_task(conn, title=title, assignee="coder", triage=True)


def _dispatcher(per_tick=5):
    settings = kwd._DispatcherSettings(60.0, None, None, 2, 0, True, None, None)
    return kwd._KanbanDispatcher(SimpleNamespace(DEFAULT_BOARD="default"), settings)


def _run_tick(monkeypatch, triage_ids, per_tick, calls):
    """Run one real auto-decompose tick with ``triage_ids`` listed and a counting decomposer."""

    def fake_decompose(task_id, author=None):
        calls.append(task_id)
        return SimpleNamespace(ok=True, fanout=False, child_ids=None, reason=None)

    fake = SimpleNamespace(list_triage_ids=lambda: list(triage_ids), decompose_task=fake_decompose)
    monkeypatch.setitem(sys.modules, "hermes_cli.kanban_decompose", fake)
    monkeypatch.setattr(hermes_cli, "kanban_decompose", fake, raising=False)
    monkeypatch.setattr(kwd, "_board_slugs", lambda kb_: ["default"])
    return asyncio.run(_to_thread_process_service(_dispatcher().auto_decompose_tick, per_tick))


def test_loop_held_card_gets_no_aux_call_across_ticks(board, monkeypatch):
    conn = board
    held = _loop_held_triage_card(conn)
    calls = []
    for _ in range(3):
        _run_tick(monkeypatch, [held], per_tick=5, calls=calls)
    assert calls == []
    assert kb.get_task(conn, held).status == "triage"


def test_loop_held_card_does_not_use_the_per_tick_budget(board, monkeypatch):
    """A held card at the head of the list must not starve a later, ordinary card."""
    conn = board
    held = _loop_held_triage_card(conn)
    ordinary = _plain_triage_card(conn)
    calls = []
    decomposed = _run_tick(monkeypatch, [held, ordinary], per_tick=1, calls=calls)
    assert calls == [ordinary]
    assert decomposed == 1
    assert kb.get_task(conn, held).status == "triage"


def test_ordinary_triage_card_is_still_auto_decomposed(board, monkeypatch):
    conn = board
    ordinary = _plain_triage_card(conn)
    calls = []
    decomposed = _run_tick(monkeypatch, [ordinary], per_tick=5, calls=calls)
    assert calls == [ordinary]
    assert decomposed == 1


def test_one_block_recurrence_is_not_a_loop_hold(board):
    """Only the breaker's mark holds a card: a single block (recurrences 1) is not held."""
    conn = board
    tid = kb.create_task(conn, title="one block", assignee="coder", triage=True)
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET block_recurrences = 1 WHERE id = ?", (tid,))
    assert kb.is_loop_held(conn, tid) is False


def test_is_loop_held_is_false_outside_triage(board):
    """A loop mark on a card that is no longer in triage does not hold it (the hold is a triage fact)."""
    conn = board
    tid = _loop_held_triage_card(conn)
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET status = 'todo' WHERE id = ?", (tid,))
    assert kb.is_loop_held(conn, tid) is False


def test_human_specify_releases_the_hold_to_todo(board):
    """A human ``specify`` is the release: it moves a held card to todo, as it does any triage card."""
    conn = board
    held = _loop_held_triage_card(conn)
    assert kb.specify_triage_task(conn, held, title="reworded by a human", author="human") is True
    assert kb.get_task(conn, held).status in ("todo", "ready")


def test_recompute_ready_never_promotes_a_triage_card(board):
    """The promotion path that the incident used never touches a triage card, held or not."""
    conn = board
    held = _loop_held_triage_card(conn)
    for _ in range(3):
        kb.recompute_ready(conn)
    assert kb.get_task(conn, held).status == "triage"
