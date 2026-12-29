"""agent.runtime: barx_agent hands the whole turn to the Barx agent home (headless Claude Code)."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import textwrap
import threading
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
    def use(i, name, args, **extra):
        out({"type": "assistant", "message": {"content": [{"type": "tool_use", "id": i, "name": name, "input": args}]}, **extra})
    def done(i, content, **block):
        extra = {k: block.pop(k) for k in ("parent_tool_use_id",) if k in block}
        out({"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": i, "content": content, **block}]}, **extra})
    def finish():
        out({"type": "result", "subtype": "success", "is_error": False, "result": "ok"})
    if mode == "cards":
        use("b1", "Bash", {"command": "false"}); done("b1", "boom", is_error=True)
        use("r1", "Read", {"file_path": "/x"}); done("r1", "Error codes are listed below")
        use("a1", "Agent", {"prompt": "look"})
        use("sub1", "Grep", {"pattern": "p"}, parent_tool_use_id="a1")
        done("sub1", "hit", parent_tool_use_id="a1")
        done("a1", "found")
        use("p1", "TodoWrite", {"todos": [{"content": "Read the alert", "status": "completed", "activeForm": "Reading"},
                                          {"content": "Check pod logs", "status": "in_progress", "activeForm": "Checking"}]})
        done("p1", "Todos have been modified successfully.")
        finish(); sys.exit(0)
    if mode == "crash":
        use("c1", "Bash", {"command": "make"}); sys.stderr.write("killed\\n"); sys.exit(137)
    if mode == "garbled":
        use("g1", "Bash", {"command": "make"}); time.sleep(0.5); sys.stdout.buffer.write(b"\\xff\\n"); sys.stdout.flush(); sys.exit(0)
    if mode == "slow":
        # silent until the test releases it, like a run waiting for a slot
        deadline = time.monotonic() + 20
        while not os.path.exists(log + ".go") and time.monotonic() < deadline:
            time.sleep(0.05)
        open(log + ".seen", "w").write(str(os.path.exists(log + ".go")))
        finish(); sys.exit(0)
    if mode == "talky":
        # status replies between steps, the way a long review loop talks, then the final reply
        def say(t): out({"type": "assistant", "message": {"content": [{"type": "text", "text": t}]}})
        say("Reviewing PR 573"); use("t1", "Bash", {"command": "ls"}); done("t1", "a")
        say("Fixing the findings"); say("   ")
        use("t2", "Agent", {"prompt": "x"}); use("s1", "Bash", {"command": "ls"}, parent_tool_use_id="t2")
        out({"type": "assistant", "message": {"content": [{"type": "text", "text": "subagent chatter"}]}, "parent_tool_use_id": "t2"})
        say("All done")
        out({"type": "result", "subtype": "success", "is_error": False, "result": "All done"}); sys.exit(0)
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


def _run(fake, monkeypatch, agent, mode="ok", messages=None, text="do the thing"):
    monkeypatch.setenv("FAKE_MODE", mode)
    monkeypatch.setattr(rt, "_command", lambda: [sys.executable, str(fake.script)])
    # the fake reads its log path from its last argv entry
    real_popen = rt.subprocess.Popen
    monkeypatch.setattr(rt.subprocess, "Popen", lambda argv, **kw: real_popen([*argv, str(fake.log)], **kw))
    messages = messages if messages is not None else [{"role": "user", "content": "hi"}]
    return rt.run_turn(agent, user_message=text, messages=messages), messages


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


def _started(agent):
    return [c[1:] for c in agent.cards if c[0] == "start"]


def _completed(agent):
    return [c[1:] for c in agent.cards if c[0] == "complete"]


def test_tool_calls_reach_the_card_callbacks_with_raw_names(fake, monkeypatch):
    from agent.display import _detect_tool_failure
    from gateway import local_viewer_events

    agent = FakeAgent()
    _run(fake, monkeypatch, agent, mode="cards")
    # Claude Code's own names and call ids; only the plan tools are renamed, and a subagent's inner calls stay out.
    assert [(c, n) for c, n, _ in _started(agent)] == [("b1", "Bash"), ("r1", "Read"), ("a1", "Agent")]
    assert [p[0][1] for p in agent.progress if p[0][0] == "tool.started"] == ["Bash", "Read", "Agent", "todo_list"]
    done = {c: (n, a, r) for c, n, a, r in _completed(agent)}
    assert sorted(done) == ["a1", "b1", "p1", "r1"]
    assert done["b1"][1] == {"command": "false"}
    assert _detect_tool_failure(done["b1"][0], done["b1"][2])[0] is True
    assert _detect_tool_failure(done["r1"][0], done["r1"][2])[0] is False
    todo = local_viewer_events.todo_state(done["p1"][0], done["p1"][2])
    assert [(t["content"], t["status"]) for t in todo["todos"]] == [
        ("Read the alert", "completed"), ("Check pod logs", "in_progress")]


PLAN_INPUT = {"todos": [{"content": "Read the alert", "status": "completed", "activeForm": "Reading"},
                        {"content": "Check pod logs", "status": "in_progress", "activeForm": "Checking"}]}


@pytest.mark.parametrize("name", ["TodoWrite", "mcp__barx-plan__todo_write"])
def test_a_plan_write_becomes_the_todo_list_and_its_completion_is_the_plan(name):
    from gateway import local_viewer_events

    agent = FakeAgent()
    projector = rt._Projector(agent)
    projector.feed({"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": "p1", "name": name, "input": PLAN_INPUT}]}})
    projector.feed({"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": "p1", "content": "Todos have been modified successfully."}]}})
    assert [p[0][1] for p in agent.progress] == ["todo_list", "todo_list"]
    assert _started(agent) == [], "the plan is not a step on the card"
    [(call_id, reported, args, result)] = _completed(agent)
    assert (call_id, reported, args) == ("p1", "todo_list", PLAN_INPUT)
    snapshot = json.loads(result)
    assert [(t["content"], t["status"]) for t in snapshot["todos"]] == [
        ("Read the alert", "completed"), ("Check pod logs", "in_progress")]
    card = local_viewer_events.todo_state("todo_list", result)
    assert [(t["content"], t["status"]) for t in card["todos"]] == [
        ("Read the alert", "completed"), ("Check pod logs", "in_progress")]


@pytest.mark.parametrize("name", ["mcp__slack__slack_send_message", "mcp__other-server__todo_write"])
def test_a_tool_that_is_not_a_plan_tool_keeps_its_name_and_its_card(name):
    agent = FakeAgent()
    projector = rt._Projector(agent)
    projector.feed({"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": "m1", "name": name, "input": PLAN_INPUT}]}})
    projector.feed({"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": "m1", "content": "ok"}]}})
    assert [p[0][1] for p in agent.progress] == [name, name]
    assert _started(agent) == [("m1", name, PLAN_INPUT)]
    assert _completed(agent) == [("m1", name, PLAN_INPUT, "ok")]


@pytest.mark.parametrize("name", ["Bash", "Read", "Write", "Edit", "Grep", "WebFetch", "Agent", "mcp__x__y"])
@pytest.mark.parametrize("content", ["nope", ""])
def test_a_failed_tool_is_marked_failed_whatever_its_name(name, content):
    from agent.display import _detect_tool_failure

    agent = FakeAgent()
    projector = rt._Projector(agent)
    projector.feed({"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "t", "name": name}]}})
    projector.feed({"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": "t", "content": content, "is_error": True}]}})
    _, reported, _, result = _completed(agent)[0]
    assert reported == name
    assert _detect_tool_failure(reported, result)[0] is True


@pytest.mark.parametrize("name", ["Bash", "Read", "mcp__x__y"])
@pytest.mark.parametrize("content", ["Error codes are listed below", '{"error": "none seen"}', '{"success": false}',
                                     'log line {"error": "boom"}'])
def test_successful_output_that_mentions_an_error_is_not_a_failed_step(name, content):
    from agent.display import _detect_tool_failure

    agent = FakeAgent()
    projector = rt._Projector(agent)
    projector.feed({"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "t", "name": name}]}})
    projector.feed({"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "t",
                                                            "content": content}]}})
    assert _detect_tool_failure(name, _completed(agent)[0][3])[0] is False


def test_a_run_that_dies_mid_tool_leaves_no_step_running(fake, monkeypatch):
    from agent.display import _detect_tool_failure

    agent = FakeAgent()
    result, _ = _run(fake, monkeypatch, agent, mode="crash")
    assert result["error"]
    assert [(c, n) for c, n, _, _ in _completed(agent)] == [("c1", "Bash")]
    assert _detect_tool_failure("Bash", _completed(agent)[0][3])[0] is True


def test_a_reader_that_raises_still_closes_steps_and_stops_the_watcher(fake, monkeypatch):
    from agent.display import _detect_tool_failure

    agent = FakeAgent()
    before = set(threading.enumerate())
    with pytest.raises(UnicodeDecodeError):
        _run(fake, monkeypatch, agent, mode="garbled")
    assert [(c, n) for c, n, _, _ in _completed(agent)] == [("g1", "Bash")]
    assert _detect_tool_failure("Bash", _completed(agent)[0][3])[0] is True
    watchers = set(threading.enumerate()) - before
    for thread in watchers:
        thread.join(3)
    assert not any(thread.is_alive() for thread in watchers), "the watcher thread was not stopped"


def test_a_silent_run_shows_a_working_step_until_it_moves(fake, monkeypatch):
    monkeypatch.setattr(rt, "_ACK_AFTER_S", 0.2, raising=False)
    agent = FakeAgent()
    release = fake.log.with_name(fake.log.name + ".go")
    agent.tool_start_callback = lambda *a: (agent.cards.append(("start", *a)), release.touch())
    _run(fake, monkeypatch, agent, mode="slow")
    assert fake.log.with_name(fake.log.name + ".seen").read_text() == "True", "no step while the run was silent"
    assert [a[1] for a in _started(agent)] == ["Working on your request"]
    assert [c[0] for c in _completed(agent)] == [_started(agent)[0][0]]


def test_a_quick_run_shows_no_working_step(fake, monkeypatch):
    agent = FakeAgent()
    _run(fake, monkeypatch, agent)
    assert [a[1] for a in _started(agent)] == ["Bash"]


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


class SteerableAgent(FakeAgent):
    """The real agent buffers a /steer; the gateway reads it back off the turn result as the next turn."""

    def __init__(self, steer: str | None = None) -> None:
        super().__init__()
        self.steer = steer
        self.stopped = False

    def _settle_turn_end_steer(self):
        leftover, self.steer = self.steer, None
        self.clear_interrupt()
        return leftover


def test_a_steer_sent_during_the_run_is_handed_back_as_the_next_turn(fake, monkeypatch):
    agent = SteerableAgent(steer="also check OPS-55")
    result, _ = _run(fake, monkeypatch, agent)
    assert result["completed"]
    assert result["pending_steer"] == "also check OPS-55"
    assert agent.steer is None, "the buffer is drained so the steer runs once"


def test_a_steer_that_interrupted_the_run_is_not_lost(fake, monkeypatch):
    agent = SteerableAgent(steer="try again when the changes are applied")
    import threading
    threading.Timer(1.0, lambda: setattr(agent, "_interrupt_requested", True)).start()
    result, _ = _run(fake, monkeypatch, agent, mode="hang")
    assert result["interrupted"] and not result["completed"]
    assert result["pending_steer"] == "try again when the changes are applied"
    assert agent.cleared


def test_no_steer_leaves_the_result_without_one(fake, monkeypatch):
    result, _ = _run(fake, monkeypatch, SteerableAgent())
    assert not result.get("pending_steer")


def test_a_user_stop_drops_the_steer_and_settlement_errors_still_clear_the_interrupt(fake, monkeypatch):
    class Broken(FakeAgent):
        def _settle_turn_end_steer(self):
            raise RuntimeError("lock gone")
    agent = Broken()
    import threading
    threading.Timer(1.0, lambda: setattr(agent, "_interrupt_requested", True)).start()
    result, _ = _run(fake, monkeypatch, agent, mode="hang")
    assert result["interrupted"] and agent.cleared and not result.get("pending_steer")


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


def _ack_projector():
    agent = FakeAgent()
    done = []
    agent.tool_start_callback = lambda *a: None
    agent.tool_complete_callback = lambda *a: done.append(a)
    return rt._Projector(agent), done


def test_a_failed_result_marks_the_working_step_as_failed():
    from agent.display import _detect_tool_failure
    proj, done = _ack_projector()
    proj.acknowledge()
    proj.feed({"type": "result", "is_error": True})
    proj.close()
    assert len(done) == 1
    assert _detect_tool_failure("barx:working", done[0][-1])[0] is True


def test_a_crashed_run_marks_the_working_step_as_failed():
    from agent.display import _detect_tool_failure
    proj, done = _ack_projector()
    proj.acknowledge()
    proj.close()
    assert len(done) == 1
    assert _detect_tool_failure("barx:working", done[0][-1])[0] is True


def test_a_successful_run_leaves_the_working_step_succeeded():
    from agent.display import _detect_tool_failure
    proj, done = _ack_projector()
    proj.acknowledge()
    proj.feed({"type": "result", "is_error": False, "result": "ok"})
    proj.close()
    assert len(done) == 1
    assert _detect_tool_failure("barx:working", done[0][-1])[0] is False


def test_status_replies_reach_the_chat_before_the_run_ends(fake, monkeypatch):
    """A long run used to show only 'working' until exit: earlier replies are relayed as interim messages, the last
    one stays the final reply (never duplicated), blank text and a subagent's own chatter are not relayed."""
    agent = FakeAgent()
    agent.interim = []
    agent.interim_assistant_callback = lambda text, **kw: agent.interim.append(text)
    result, _ = _run(fake, monkeypatch, agent, mode="talky")
    assert agent.interim == ["Reviewing PR 573", "Fixing the findings"]
    assert result["final_response"] == "All done"


def test_runs_without_an_interim_callback_still_work(fake, monkeypatch):
    result, _ = _run(fake, monkeypatch, FakeAgent(), mode="talky")
    assert result["final_response"] == "All done"


def test_run_time_cap_stops_the_run_and_says_so(fake, monkeypatch):
    monkeypatch.setattr(rt, "_agent_cfg", lambda: {"barx_agent": {"max_run_s": 1}})
    agent = FakeAgent()
    result, _ = _run(fake, monkeypatch, agent, mode="hang")
    assert not result["completed"] and "exceeded" in result["error"] and "1s" in result["error"]
    assert not result["interrupted"]


def _code_channel(monkeypatch, record_id, chat_id="C_CODE"):
    from agent import barx_code_channels
    monkeypatch.setattr(barx_code_channels, "_cache", {})
    barx_code_channels.remember("C_CODE", {"properties": {"record_channel": {
        "record_type": "agent_channel", "record_id": record_id}}, "creator": "U_BOT", "context_team_id": "T1"}, "U_BOT")
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.setenv("HERMES_SESSION_KEY", "agent:main:slack:group:T1:C_CODE")
    monkeypatch.setenv("HERMES_SESSION_CHAT_ID", chat_id)


@pytest.mark.parametrize("origin", ["jira:OPS-52", "agent:main:slack:group:T1:C_HOME:1700000000.000001"])
def test_code_channel_turn_runs_in_the_origin_session(fake, monkeypatch, origin):
    _code_channel(monkeypatch, f"AC:1:2:{origin}")
    _run(fake, monkeypatch, FakeAgent())
    sent = json.loads(fake.log.read_text())
    assert sent["argv"][:5] == ["run", "--key", origin, "--priority", "interactive"]
    assert sent["stdin"] == "do the thing" + rt._CODE_CHANNEL_NOTE


@pytest.mark.parametrize("command", ["mcp status", "mcp login atlassian", "http://localhost:8787/callback?code=x"])
def test_mcp_sign_in_text_reaches_barx_agent_unchanged_in_a_code_channel(fake, monkeypatch, command):
    """barx-agent intercepts these only when nothing follows the command."""
    _code_channel(monkeypatch, "AC:1:2:agent:main:slack:group:T1:C_HOME:1700000000.000001")
    _run(fake, monkeypatch, FakeAgent(), text=command)
    assert json.loads(fake.log.read_text())["stdin"] == command


@pytest.mark.parametrize(("record_id", "chat_id", "platform"), [
    ("AC:1:2:card:t_1", "C_CODE", "slack"),       # untrusted prefix
    ("AC:1:2:", "C_CODE", "slack"),               # no origin
    ("AC:1:2:jira:OPS-52", "C_OTHER", "slack"),   # not a code channel
    ("AC:1:2:jira:OPS-52", "C_CODE", "cron"),     # not a Slack turn
])
def test_other_turns_keep_their_own_session(fake, monkeypatch, record_id, chat_id, platform):
    _code_channel(monkeypatch, record_id, chat_id)
    agent = FakeAgent()
    agent.platform = platform
    _run(fake, monkeypatch, agent)
    sent = json.loads(fake.log.read_text())
    assert sent["argv"][2] == "agent:main:slack:group:T1:C_CODE"
    assert sent["stdin"] == "do the thing"


def test_kanban_card_wins_over_the_code_channel(monkeypatch):
    _code_channel(monkeypatch, "AC:1:2:jira:OPS-52")
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_9")
    assert rt.conversation_key(FakeAgent()) == ("card:t_9", "batch")


def test_an_earlier_result_of_a_run_held_open_for_background_work_is_relayed_not_dropped():
    """The answer to the message and the later report of the background work are two results of one run. The last is
    the final reply; the first reaches the chat as a status message instead of being replaced (2026-12-12)."""
    agent = FakeAgent()
    agent.interim = []
    agent.interim_assistant_callback = lambda text, **kw: agent.interim.append(text)
    proj = rt._Projector(agent)
    proj.feed({"type": "result", "is_error": False, "result": "Running three checks in the background"})
    assert agent.interim == []  # the last result stays the final reply, never duplicated
    proj.feed({"type": "result", "is_error": False, "result": "All three checks passed"})
    assert agent.interim == ["Running three checks in the background"]
    assert proj.final_text == "All three checks passed"


def test_media_lines_report_files_that_were_not_attached(monkeypatch, tmp_path):
    cache = tmp_path / "documents"
    cache.mkdir()

    def fake_run(cmd, **kw):
        src, _dst = cmd[-2], cmd[-1]
        if src.endswith("missing.png"):
            raise rt.subprocess.CalledProcessError(1, cmd)
        (cache / src.rsplit("/", 1)[1]).write_text("x")

    monkeypatch.setattr(rt.subprocess, "run", fake_run)
    real_isfile = rt.os.path.isfile
    monkeypatch.setattr(rt.os.path, "isfile", lambda p: real_isfile(str(cache / p.rsplit("/", 1)[1])))
    out = rt._media_lines("k", ["a.png", "missing.png"])
    assert out[0] == "MEDIA:/var/lib/hermes/cache/documents/a.png"
    assert "Not attached" in out[-1] and "missing.png" in out[-1]
    ok = rt._media_lines("k", ["a.png"])
    assert ok[-1] == "Attached: a.png."


def test_file_note_only_for_file_requests():
    assert rt._FILE_TEXT.search("upload the mockups here")
    assert not rt._FILE_TEXT.search("deploy the lunch change")


def test_cache_owner_args_follow_the_hermes_account(monkeypatch):
    monkeypatch.setattr(rt.pwd, "getpwnam", lambda name: object())
    assert rt._cache_owner_args() == ["-o", "hermes", "-g", "hermes"]

    def missing(name):
        raise KeyError(name)

    monkeypatch.setattr(rt.pwd, "getpwnam", missing)
    assert rt._cache_owner_args() == []


def test_new_outbox_files_are_those_saved_this_turn(monkeypatch, tmp_path):
    import os, time
    monkeypatch.setattr(rt, "_OUTBOX", str(tmp_path))
    old = tmp_path / "old.png"
    old.write_text("x")
    os.utime(old, (time.time() - 3600, time.time() - 3600))
    since = time.time()
    (tmp_path / "new.png").write_text("x")
    (tmp_path / "sub").mkdir()
    assert rt.new_outbox_files(since) == ["new.png"]
    monkeypatch.setattr(rt, "_OUTBOX", str(tmp_path / "missing"))
    assert rt.new_outbox_files(since) == []


def test_outbox_dir_is_per_key_once_barx_agent_creates_it(monkeypatch, tmp_path):
    import time
    monkeypatch.setattr(rt, "_OUTBOX", str(tmp_path))
    assert rt.outbox_dir("slack:C1:1.0") == str(tmp_path)
    own = tmp_path / "0fd53ffac2e29b2d0a1f7c91"  # barx-agent's key_hash("slack:C1:1.0")
    own.mkdir()
    assert rt.outbox_dir("slack:C1:1.0") == str(own)
    since = time.time()
    (tmp_path / "other-thread.png").write_text("x")
    (own / "mine.png").write_text("x")
    assert rt.new_outbox_files(since, directory=rt.outbox_dir("slack:C1:1.0")) == ["mine.png"]


@pytest.mark.parametrize("per_key", [True, False])
def test_named_files_resolve_in_the_key_outbox_then_the_shared_one(monkeypatch, tmp_path, per_key):
    shared, cache = tmp_path / "outbox", tmp_path / "cache"
    shared.mkdir()
    cache.mkdir()
    monkeypatch.setattr(rt, "_OUTBOX", str(shared))
    own = shared / hashlib.sha256(b"k").hexdigest()[:24]
    if per_key:
        own.mkdir()
        (own / "both.png").write_text("own")
    (shared / "both.png").write_text("shared")
    (shared / "old.png").write_text("shared")
    sources = []

    def fake_run(cmd, **kwargs):
        src, dst = cmd[-2], cmd[-1]
        sources.append(src)
        with open(src) as f, open(cache / os.path.basename(dst), "w") as out:
            out.write(f.read())

    monkeypatch.setattr(rt.subprocess, "run", fake_run)
    real_isfile = os.path.isfile
    monkeypatch.setattr(rt.os.path, "isfile", lambda p: real_isfile(
        str(cache / os.path.basename(p)) if p.startswith("/var/lib/hermes/") else p))
    out = rt._media_lines("k", ["both.png", "old.png", "missing.png"])
    first = own if per_key else shared
    assert sources[:2] == [str(first / "both.png"), str(shared / "old.png")]
    assert f"Save each file in {own if per_key else shared}/ and send" in out[-1]


@pytest.mark.parametrize("per_key", [True, False])
def test_turn_names_and_scans_the_outbox_of_its_key(fake, monkeypatch, tmp_path, per_key):
    shared = tmp_path / "outbox"
    shared.mkdir()
    monkeypatch.setattr(rt, "_OUTBOX", str(shared))
    monkeypatch.setattr(rt, "conversation_key", lambda agent: ("k", "interactive"))
    own = shared / hashlib.sha256(b"k").hexdigest()[:24]
    if per_key:
        own.mkdir()
        (own / "mine.png").write_text("x")
    (shared / "other-thread.png").write_text("x")
    monkeypatch.setattr(rt.time, "time", lambda: 0.0)  # both files count as saved during the turn
    result, _ = _run(fake, monkeypatch, FakeAgent(), text="upload the mockups")
    note = json.loads(fake.log.read_text())["stdin"]
    assert f"save it in {own if per_key else shared}/ and put one line" in note
    assert ("mine.png" in result["final_response"]) is per_key
    assert ("other-thread.png" in result["final_response"]) is not per_key


def test_outbox_created_by_the_run_itself_is_the_one_scanned(fake, monkeypatch, tmp_path):
    """An upgraded barx-agent makes the key's directory during its first run. The note sent before it named the
    shared root, but the scan after it looks only in the key's directory: the root holds other threads' files.
    A file the model names (`FILE:`) still resolves in the root (see _media_lines)."""
    monkeypatch.setattr(rt, "_OUTBOX", str(tmp_path))
    monkeypatch.setattr(rt, "conversation_key", lambda agent: ("k", "interactive"))
    (tmp_path / "other-thread.png").write_text("x")
    monkeypatch.setattr(rt.time, "time", lambda: 0.0)
    own = tmp_path / hashlib.sha256(b"k").hexdigest()[:24]
    close = rt._Projector.close

    def close_after_mkdir(self):
        own.mkdir()
        (own / "mine.png").write_text("x")
        close(self)

    monkeypatch.setattr(rt._Projector, "close", close_after_mkdir)
    result, _ = _run(fake, monkeypatch, FakeAgent(), text="upload the mockups")
    assert f"save it in {tmp_path}/ and put one line" in json.loads(fake.log.read_text())["stdin"]
    assert "other-thread.png" not in result["final_response"]
    assert "mine.png" in result["final_response"] and "report.md" in result["final_response"]


def _silent_run(fake, monkeypatch, *, max_silent_s=None):
    """A live child that emits nothing until released; returns the activity stamps seen meanwhile."""
    agent = FakeAgent()
    log = fake.log
    monkeypatch.setattr(rt, "_HEARTBEAT_S", 0.1)
    if max_silent_s is not None:
        monkeypatch.setattr(rt, "_max_silent_s", lambda: max_silent_s)
    stamps: list[str] = []
    agent._touch_activity = stamps.append
    release = threading.Timer(2.0, lambda: open(str(log) + ".go", "w").close())
    release.start()
    try:
        _run(fake, monkeypatch, agent, mode="slow")
    finally:
        release.cancel()
    return stamps


def test_a_silent_live_run_keeps_reporting_activity(fake, monkeypatch):
    # The stall watchdog killed runs that were only quiet: a long command, or a wait behind the live run (2026-12-16).
    stamps = _silent_run(fake, monkeypatch)
    assert stamps.count("barx-agent run alive") >= 3


def test_the_heartbeat_stops_after_the_silence_limit(fake, monkeypatch):
    # A hung run must still reach the watchdog.
    stamps = _silent_run(fake, monkeypatch, max_silent_s=0.3)
    assert 1 <= stamps.count("barx-agent run alive") <= 4


def test_a_run_waiting_for_a_slot_says_so_on_the_card(fake, monkeypatch):
    # 2026-12-16: a thread sat on "Working on your request" for minutes because its run was queued for a host slot.
    monkeypatch.setattr(rt, "_QUEUE_NOTE_AFTER_S", 0.3)
    monkeypatch.setattr(rt, "_QUEUE_NOTE_EVERY_S", 0.3)
    agent = FakeAgent()
    release = threading.Timer(1.5, lambda: open(str(fake.log) + ".go", "w").close())
    release.start()
    try:
        _run(fake, monkeypatch, agent, mode="slow")
    finally:
        release.cancel()
    notes = [a[0][1] for a in agent.progress if a[0] and a[0][0] == "_thinking"]
    assert notes and all(n.startswith("Waiting for the previous run or a free agent slot") for n in notes)


def test_a_run_that_has_started_never_claims_to_wait(fake, monkeypatch):
    monkeypatch.setattr(rt, "_QUEUE_NOTE_AFTER_S", 0.0)
    agent = FakeAgent()
    _run(fake, monkeypatch, agent)
    assert not [a for a in agent.progress if a[0] and a[0][0] == "_thinking"]
