"""The Slack task card renders the agent's todo plan behind ``native_task_cards_todo_plan``.

Harness copied from ``test_turn_card_mode.py``: the drain loop is cancelled while it sleeps, as
production does at turn cleanup. Each recorded publish is ``(mode, titles, statuses, card_title)``.
"""

import asyncio
import json
import queue

from gateway.platforms.base import SendResult
from gateway.run_turn_progress import GatewayTurnProgressMixin
from tests.waiting import async_wait_until


class _Adapter:
    def __init__(self, todo_plan):
        self.calls = []
        self._todo_plan = todo_plan
        self._app = object()
        self._running = True

    @staticmethod
    async def _start_native_task_card_stream(*args, **kwargs):
        return None

    def native_task_cards_todo_plan_enabled(self):
        return self._todo_plan

    async def send_native_task_card_progress(
        self, chat_id, tasks, *, title, reply_to=None, metadata=None,
        fallback_text=None, task_display_mode="plan",
    ):
        self.calls.append((
            task_display_mode,
            [t["title"] for t in tasks],
            [t["status"] for t in tasks],
            title,
        ))
        return SendResult(success=True, message_id="1.1")

    async def stop_native_task_card_progress(self, chat_id, *, reply_to=None, metadata=None):
        return None


class _Ctx:
    def __init__(self, events):
        self.progress_queue = queue.Queue()
        for event in events:
            self.progress_queue.put(event)
        self.source = type("S", (), {"chat_id": "C1"})()
        self._progress_reply_to = None
        self._progress_metadata = {"thread_id": "t"}
        self.tool_progress_enabled = True

    def _run_still_current(self):
        return True


class _Runner(GatewayTurnProgressMixin):
    def __init__(self, ctx):
        self._ctx = ctx

    def _agent_interrupted(self):
        return False


async def _drive_then_cancel(events, todo_plan):
    adapter = _Adapter(todo_plan)
    ctx = _Ctx(events)
    runner = _Runner(ctx)
    task = asyncio.ensure_future(runner._send_native_task_card_progress(adapter))
    await async_wait_until(ctx.progress_queue.empty, timeout=5)
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    return adapter.calls


def _publishes(todo_plan, events):
    return asyncio.run(_drive_then_cancel(events, todo_plan))


def _todo(rev, items):
    return {"type": "todo.updated", "todos": items, "revision": rev}


def _tool(call_id, name, kind):
    event = {"type": f"tool.{kind}", "tool_call_id": call_id, "tool_name": name}
    if kind == "completed":
        event["is_error"] = False
    return event


def _two_steps():
    return [
        _tool("a", "web_search", "started"),
        _tool("b", "read_file", "started"),
        _tool("a", "web_search", "completed"),
        _tool("b", "read_file", "completed"),
    ]


A3 = [
    {"id": "1", "content": "Read the alert", "status": "completed"},
    {"id": "2", "content": "Check pod logs", "status": "in_progress"},
    {"id": "3", "content": "Write the verdict", "status": "pending"},
]
A3_SECOND_DONE = [
    {"id": "1", "content": "Read the alert", "status": "completed"},
    {"id": "2", "content": "Check pod logs", "status": "completed"},
    {"id": "3", "content": "Write the verdict", "status": "in_progress"},
]


def test_plan_rows_replace_tool_rows_and_title_is_current_step():
    calls = _publishes(True, [
        _todo(1, A3), _tool("a", "terminal", "started"), _tool("a", "terminal", "completed"),
    ])
    mode, titles, statuses, title = calls[-1]
    assert mode == "plan"
    assert titles == ["Read the alert", "Check pod logs", "Write the verdict"]
    assert statuses == ["complete", "in_progress", "in_progress"]
    assert title == "Working on your request"


def test_pending_and_cancelled_map_to_statuses_the_card_api_accepts():
    # Slack task_update has no "pending"; unstarted rows deliberately render as in_progress.
    items = [
        {"id": "1", "content": "Not started", "status": "pending"},
        {"id": "2", "content": "Dropped", "status": "cancelled"},
    ]
    statuses = _publishes(True, [_todo(1, items)])[-1][2]
    assert statuses == ["in_progress", "error"]


def test_gate_off_is_identical_to_tool_rows():
    baseline = _publishes(False, _two_steps())
    with_todo = _publishes(False, [_todo(1, A3), *_two_steps()])
    assert baseline and with_todo == baseline


def test_labels_drop_paths_and_secrets_and_cap_60(monkeypatch):
    monkeypatch.setattr("agent.redact._redact_enabled", lambda: False)
    calls = _publishes(True, [_todo(1, [
        {"id": "1", "content": "Read /Users/x/secret.txt with sk-ant-api03-" + "a" * 40,
         "status": "in_progress"},
        {"id": "2", "content": "x" * 200, "status": "pending"},
    ])])
    titles = calls[-1][1]
    assert "/Users/" not in titles[0]
    assert "a" * 40 not in titles[0]
    assert all(len(t) <= 60 for t in titles)


def test_labels_drop_commands_and_urls():
    calls = _publishes(True, [_todo(1, [
        {"id": "1", "content": "Check `kubectl get pods -n prod` via https://user:pw@host.example/x",
         "status": "in_progress"},
    ])])
    label = calls[-1][1][0]
    assert "kubectl" not in label and "https://" not in label and "user:pw" not in label


def test_title_is_last_in_progress_item():
    calls = _publishes(True, [_todo(1, [
        {"id": "1", "content": "GOAL: ship X | DONE WHEN: deployed | LIMITS: none | STOP WHEN: done",
         "status": "in_progress"},
        {"id": "2", "content": "Read the alert", "status": "completed"},
        {"id": "3", "content": "Check pod logs", "status": "in_progress"},
        {"id": "4", "content": "Write the verdict", "status": "pending"},
    ])])
    assert calls[-1][3] == "Working on your request"


def test_higher_revision_replaces_rows_without_duplicates():
    calls = _publishes(True, [_todo(1, A3), _todo(2, A3_SECOND_DONE)])
    assert calls[-1][1] == ["Read the alert", "Check pod logs", "Write the verdict"]
    assert calls[-1][2] == ["complete", "complete", "in_progress"]


def test_stale_revision_is_ignored():
    calls = _publishes(True, [_todo(2, A3_SECOND_DONE), _todo(1, A3)])
    assert calls[-1][2] == ["complete", "complete", "in_progress"]


def test_cleared_plan_returns_to_tool_rows():
    calls = _publishes(True, [_todo(1, A3), _todo(2, []), *_two_steps()])
    assert calls[-1][1] == ["Searching the web", "Reading"]
    assert calls[-1][3] == "Working on your request"


def test_subtasks_are_not_rows_and_title_tracks_in_progress():
    items = [{"id": str(i), "content": f"step {i}", "status": "completed"} for i in range(1, 10)]
    items += [
        {"id": "10", "content": "step 10", "status": "in_progress"},
        {"id": "10a", "content": "sub", "status": "pending", "parent": "10"},
    ]
    calls = _publishes(True, [_todo(1, items)])
    assert "sub" not in calls[-1][1]
    assert len(calls[-1][1]) == 8
    assert calls[-1][3] == "Working on your request"


def test_cancelled_item_renders_as_error_row():
    calls = _publishes(True, [_todo(1, [
        {"id": "1", "content": "Try A", "status": "cancelled"},
        {"id": "2", "content": "Try B", "status": "in_progress"},
    ])])
    assert calls[-1][2] == ["error", "in_progress"]


def test_todo_tool_completion_queues_todo_updated():
    runner = _Runner(_Ctx([]))
    runner._native_card_gate = lambda: True
    result = json.dumps({
        "todos": [{"id": "1", "content": "Plan", "status": "in_progress"}],
        "revision": 3,
    })
    runner.native_tool_complete_callback("c1", "todo", {}, result)
    first, second = runner._ctx.progress_queue.get_nowait(), runner._ctx.progress_queue.get_nowait()
    assert first["type"] == "tool.completed"
    assert second["type"] == "todo.updated"
    assert second["revision"] == 3
    assert [i["content"] for i in second["todos"]] == ["Plan"]
    runner.native_tool_complete_callback("c2", "terminal", {}, "ok")
    assert runner._ctx.progress_queue.get_nowait()["type"] == "tool.completed"
    assert runner._ctx.progress_queue.empty()
