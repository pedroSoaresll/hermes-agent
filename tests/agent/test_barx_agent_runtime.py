"""agent.runtime: barx_agent hands the whole turn to the Barx agent home (headless Claude Code)."""

from __future__ import annotations

import json
import sys
import textwrap
from types import SimpleNamespace

import pytest

from agent import barx_agent_runtime as rt

FAKE = textwrap.dedent('''
    import json, os, sys, time
    log = sys.argv[-1]
    argv = sys.argv[1:-1]
    text = sys.stdin.read()
    open(log, "w").write(json.dumps({"argv": argv, "stdin": text}))
    mode = os.environ.get("FAKE_MODE", "ok")
    def out(e): print(json.dumps(e), flush=True)
    if mode == "fail":
        sys.stderr.write("halted: /var/lib/barx-agent/halt exists\\n"); sys.exit(75)
    if mode == "hang":
        out({"type": "system", "subtype": "init"}); time.sleep(60); sys.exit(0)
    out({"type": "stream_event", "event": {"delta": {"type": "text_delta", "text": "Hel"}}})
    out({"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}}]}})
    out({"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "t1", "content": "a.txt"}]}})
    print("not json")
    out({"type": "result", "subtype": "success", "is_error": False, "result": "Hello\\nFILE: report.md",
         "usage": {"input_tokens": 10, "output_tokens": 2}})
''')


class FakeAgent:
    def __init__(self) -> None:
        self.platform = "slack"
        self.session_id = "s1"
        self._interrupt_requested = False
        self.deltas: list[str] = []
        self.progress: list[tuple] = []
        self.cards: list[tuple] = []
        self.flushed: list[list] = []
        self.cleared = False

    def _fire_stream_delta(self, text: str) -> None:
        self.deltas.append(text)

    def tool_progress_callback(self, *args, **kwargs) -> None:
        self.progress.append((args, kwargs))

    def tool_start_callback(self, *args) -> None:
        self.cards.append(("start", *args))

    def tool_complete_callback(self, *args) -> None:
        self.cards.append(("complete", *args))

    def _flush_messages_to_session_db(self, messages) -> None:
        self.flushed.append(list(messages))

    def clear_interrupt(self) -> None:
        self.cleared = True
        self._interrupt_requested = False


@pytest.fixture
def fake(tmp_path, monkeypatch):
    script = tmp_path / "fake_barx_agent.py"
    script.write_text(FAKE)
    log = tmp_path / "call.json"
    monkeypatch.setattr(rt, "_media_lines", lambda key, files: [f"MEDIA:/cache/{f}" for f in files])
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    return SimpleNamespace(script=script, log=log)


def _run(fake, monkeypatch, agent, mode="ok", messages=None):
    monkeypatch.setenv("FAKE_MODE", mode)
    monkeypatch.setattr(rt, "_command", lambda: [sys.executable, str(fake.script)])
    # the fake reads its log path from its last argv entry
    real_popen = rt.subprocess.Popen
    monkeypatch.setattr(rt.subprocess, "Popen", lambda argv, **kw: real_popen([*argv, str(fake.log)], **kw))
    messages = messages if messages is not None else [{"role": "user", "content": "hi"}]
    return rt.run_turn(agent, user_message="do the thing", messages=messages), messages


def test_runtime_off_by_default(monkeypatch):
    monkeypatch.setattr(rt, "_agent_cfg", dict)
    assert rt.runtime_enabled() is False
    assert rt._command() == rt.DEFAULT_COMMAND


def test_turn_runs_in_barx_agent_and_projects_events(fake, monkeypatch):
    agent = FakeAgent()
    result, messages = _run(fake, monkeypatch, agent)
    call = json.loads(fake.log.read_text())
    assert call["stdin"] == "do the thing"
    assert call["argv"][:4] == ["run", "--key", "hermes:s1", "--priority"]
    assert call["argv"][4] == "interactive" and "--new" not in call["argv"]
    assert result["completed"] and not result["partial"] and result["error"] is None
    assert result["agent_persisted"] is True
    assert result["final_response"] == "Hello\nMEDIA:/cache/report.md"
    assert messages[-1]["role"] == "assistant" and messages[-1]["content"] == "Hello\nMEDIA:/cache/report.md"
    assert agent.flushed, "the reply is persisted by the runtime"
    assert agent.deltas == ["Hel"]
    events = [p[0][0] for p in agent.progress]
    assert events == ["tool.started", "tool.completed"]
    assert agent.progress[0][0][1] == "Bash" and agent.progress[1][1]["result"] == "a.txt"
    # stable-ID card hooks fire too (native Slack task cards ignore the name-correlated events)
    assert [c[0] for c in agent.cards] == ["start", "complete"]
    assert agent.cards[0][1] == agent.cards[1][1] and agent.cards[0][2] == "Bash"
    assert agent.cards[1][4] == "a.txt"


def test_failed_run_is_reported_not_retried(fake, monkeypatch):
    agent = FakeAgent()
    result, messages = _run(fake, monkeypatch, agent, mode="fail")
    assert not result["completed"] and result["partial"]
    assert "exited 75" in result["error"] and "halted" in result["error"]
    assert result["final_response"].startswith("The Barx agent run failed")
    assert messages[-1]["role"] == "assistant"


def test_interrupt_stops_the_run(fake, monkeypatch):
    agent = FakeAgent()
    import threading
    threading.Timer(1.0, lambda: setattr(agent, "_interrupt_requested", True)).start()
    result, _ = _run(fake, monkeypatch, agent, mode="hang")
    assert result["interrupted"] and not result["completed"]
    assert result["error"] is None and agent.cleared


def test_conversation_key(monkeypatch):
    agent = FakeAgent()
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_42")
    assert rt.conversation_key(agent) == ("card:t_42", "batch")
    monkeypatch.delenv("HERMES_KANBAN_TASK")
    agent.platform = "cron"
    assert rt.conversation_key(agent) == ("hermes:s1", "batch")


def test_deliverable_files():
    text, files = rt.deliverable_files("Done.\nFILE: ../../etc/passwd\n  FILE: out.csv\nbye")
    assert text == "Done.\nbye"
    assert files == ["passwd", "out.csv"]


def test_loop_hands_turn_to_barx_agent(monkeypatch):
    from agent import conversation_loop
    calls = []
    monkeypatch.setattr(rt, "runtime_enabled", lambda: True)
    monkeypatch.setattr(rt, "run_turn", lambda agent, **kw: calls.append(kw) or {"final_response": "x"})
    s = SimpleNamespace(user_message="u", messages=[{"role": "user", "content": "u"}])
    agent = SimpleNamespace(api_mode="chat_completions")
    assert conversation_loop._turn_without_loop(agent, s, "") == {"final_response": "x"}
    assert calls == [{"user_message": "u", "messages": s.messages}]


def test_loop_untouched_when_off(monkeypatch):
    from agent import conversation_loop
    monkeypatch.setattr(rt, "runtime_enabled", lambda: False)
    s = SimpleNamespace(user_message="u", messages=[])
    assert conversation_loop._turn_without_loop(SimpleNamespace(api_mode="chat_completions"), s, "") is None


@pytest.fixture
def board(monkeypatch):
    import tools.kanban_tools as kt
    calls = []
    monkeypatch.setattr(kt, "_handle_complete", lambda args, **kw: calls.append(("complete", args)) or "{}")
    monkeypatch.setattr(kt, "_handle_block", lambda args, **kw: calls.append(("block", args)) or "{}")
    return calls


def test_close_card_from_final_reply(board):
    rt.close_card("t_1", "All done.", None, False)
    rt.close_card("t_1", "BLOCKED: need the API key", None, False)
    rt.close_card("t_1", "", "barx-agent exited 75: halted", False)
    assert rt.close_card("t_1", "x", None, True).startswith("interrupted")
    assert board[0] == ("complete", {"summary": "All done."})
    assert board[1] == ("block", {"reason": "need the API key", "kind": "needs_input"})
    assert board[2][0] == "block" and "halted" in board[2][1]["reason"] and board[2][1]["kind"] == "transient"
    assert len(board) == 3


def test_card_turn_tells_the_agent_and_closes_the_card(fake, monkeypatch, board):
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_7e5c89e5")
    result, _ = _run(fake, monkeypatch, FakeAgent())
    call = json.loads(fake.log.read_text())
    assert call["argv"][:5] == ["run", "--key", "card:t_7e5c89e5", "--priority", "batch"]
    assert call["stdin"].startswith("do the thing") and "no kanban tools" in call["stdin"]
    assert board == [("complete", {"summary": "Hello"})]
    assert result["completed"]


def test_card_closed_as_blocked_when_the_run_fails(fake, monkeypatch, board):
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_9")
    result, _ = _run(fake, monkeypatch, FakeAgent(), mode="fail")
    assert board[0][0] == "block" and "exited 75" in board[0][1]["reason"]
    assert not result["completed"]
