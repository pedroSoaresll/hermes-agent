"""The barx_agent relay shows live progress in Slack: Claude Code's stream-json, through the real gateway
turn and the real Slack adapter, ends up as ``chat.appendStream`` chunks while the run is still going."""

from __future__ import annotations

import sys
import textwrap
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent import barx_agent_runtime as rt
from gateway.config import Platform, PlatformConfig
from tests.gateway.test_run_progress_topics import _run_with_agent
from tests.gateway.test_slack import SlackAdapter

FAKE = textwrap.dedent('''
    import json, os, sys, time
    mode, gate = sys.argv[1], sys.argv[2]
    sys.stdin.read()
    def out(e): print(json.dumps(e), flush=True)
    def use(i, name, args): out({"type": "assistant", "message": {"content": [{"type": "tool_use", "id": i, "name": name, "input": args}]}})
    def done(i): out({"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": i, "content": "ok"}]}})
    def wait_for_card(name):
        deadline = time.monotonic() + 20
        while not os.path.exists(gate + name) and time.monotonic() < deadline:
            time.sleep(0.05)
        open(gate + name + ".seen", "w").write(str(os.path.exists(gate + name)))
    if mode == "tools":
        use("t1", "Bash", {"command": "cat /home/secret/file"}); done("t1")
        use("t2", "Read", {"file_path": "/home/secret/file"})
        wait_for_card(".rows")
        done("t2")
        use("p1", "TodoWrite", {"todos": [{"content": "Read the alert", "status": "completed"},
                                          {"content": "Check pod logs", "status": "in_progress"}]})
        done("p1")
        wait_for_card(".plan")
    else:
        wait_for_card(".rows")
    out({"type": "result", "subtype": "success", "is_error": False, "result": "All done"})
''')


def _release(path):
    """Tell the fake run that Slack has the card, so it may carry on."""
    open(path, "w").close()


async def _turn(monkeypatch, tmp_path, mode, fold=False):
    """One production-configured Slack DM turn; returns (appended chunk lists, result, gate path)."""
    script = tmp_path / "fake.py"
    script.write_text(FAKE)
    gate = str(tmp_path / "gate")
    monkeypatch.setattr(rt, "_command", lambda: [sys.executable, str(script), mode, gate])
    # run_turn appends "run --key ..." after the command; the fake only reads its first two arguments
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    appended: list[list[dict]] = []

    async def api_call(method, *, json):
        if method == "chat.appendStream":
            appended.append(json["chunks"])
            _release(gate + ".rows")
            if any(c.get("title") == "Check pod logs" or "Check pod logs" in str(c.get("details")) for c in json["chunks"]):
                _release(gate + ".plan")
        return {"ok": True, "ts": "111.222"}

    class ProdSlackAdapter(SlackAdapter):
        def __init__(self, platform=Platform.SLACK):
            super().__init__(PlatformConfig(enabled=True, token="***", extra={
                "native_task_cards": True, "native_task_cards_todo_plan": True, "native_task_cards_fold": fold,
                "assistant_thread_titles": True, "rich_blocks": True, "require_mention": True}))
            self._app = MagicMock()
            self._app.client = AsyncMock()
            self._app.client.api_call = AsyncMock(side_effect=api_call)
            self._running = True

    class RelayAgent:
        def __init__(self, **kwargs):
            self.tools, self.platform, self.session_id, self._interrupt_requested = [], "slack", "s", False

        def run_conversation(self, message, conversation_history=None, task_id=None, **kwargs):
            return rt.run_turn(self, user_message=message, messages=[])

    _, result = await _run_with_agent(
        monkeypatch, tmp_path, RelayAgent, session_id=f"barx-{mode}", platform=Platform.SLACK,
        chat_id="D1", chat_type="dm", thread_id="100.1", adapter_cls=ProdSlackAdapter, user_id="U1", scope_id="T1",
        config_data={
            "display": {"platforms": {"slack": {
                "streaming": False, "interim_assistant_messages": False, "thinking_progress": False,
                "live_status": "verb", "show_reasoning": False, "suppress_warning_notifications": True}}},
            "streaming": {"enabled": True},
        })
    return appended, result, tmp_path


def _rows(chunks):
    return [(c["title"], c["status"]) for c in chunks if c["type"] == "task_update"]


@pytest.mark.asyncio
async def test_tool_rows_and_todo_plan_are_published_while_the_run_is_going(monkeypatch, tmp_path):
    appended, result, tmp = await _turn(monkeypatch, tmp_path, "tools")
    assert result["final_response"] == "All done"
    assert (tmp / "gate.rows.seen").read_text() == "True", "no card while the second tool was running"
    assert (tmp / "gate.plan.seen").read_text() == "True", "no plan while the run was going"
    titles = [title for chunks in appended for title, _ in _rows(chunks)]
    assert "todo_list" not in titles and "TodoWrite" not in titles
    assert not any("secret" in title for title in titles)
    assert _rows(appended[-1]) == [("Read the alert", "complete"), ("Check pod logs", "in_progress")]
    assert {"type": "plan_update", "title": "Check pod logs"} in appended[-1]


@pytest.mark.asyncio
async def test_a_run_with_no_events_yet_still_shows_a_card(monkeypatch, tmp_path):
    appended, result, tmp = await _turn(monkeypatch, tmp_path, "silent")
    assert result["final_response"] == "All done"
    assert (tmp / "gate.rows.seen").read_text() == "True", "no card while the run was silent"
    assert _rows(appended[0]) == [("Working on your request", "in_progress")]
    assert _rows(appended[-1]) == [("Working on your request", "complete")]


@pytest.mark.asyncio
async def test_folded_turn_is_one_row_with_every_step_inside(monkeypatch, tmp_path):
    appended, result, _ = await _turn(monkeypatch, tmp_path, "tools", fold=True)
    assert result["final_response"] == "All done"
    rows = [r for chunks in appended for r in chunks if r["type"] == "task_update"]
    assert {r["id"] for r in rows} == {"barx:working"}, "a step opened its own top-level row"
    assert not any(c["type"] == "plan_update" for chunks in appended for c in chunks)
    last = rows[-1]
    assert last["title"] == "Working on your request"
    assert last["status"] == "complete"
    assert "Read the alert" in last["details"] or "Check pod logs" in last["details"]
    assert "secret" not in last["details"]


@pytest.mark.asyncio
async def test_folded_silent_turn_ends_complete(monkeypatch, tmp_path):
    appended, _, _ = await _turn(monkeypatch, tmp_path, "silent", fold=True)
    assert _rows(appended[0]) == [("Working on your request", "in_progress")]
    assert _rows(appended[-1]) == [("Working on your request", "complete")]
