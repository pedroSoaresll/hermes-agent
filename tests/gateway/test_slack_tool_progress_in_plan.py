"""Founder ruling 2026-12-08: on Slack, tool progress lives in the thread plan (native task card).

It is never a separate editable progress chat message, titles are verb-only, and the Slack
agent-session title event is recorded without any outbound write.

Covered:
  * a failed native card is retried, never replaced by the editable text fallback (Slack only);
  * an un-cardable destination shows no tool progress for the turn (Slack only);
  * non-Slack progress still uses the editable fallback (the lane is Slack-only, so the gate is
    the Slack card flag);
  * step titles carry no arguments, previews or paths;
  * the live status line in ``full`` mode stays verb-only on the card lane;
  * ``agent_session_title_changed`` records the title and writes nothing.
"""

import asyncio
import queue
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.base import SendResult
from gateway.run_turn_progress import GatewayTurnProgressMixin
from tests.gateway.test_slack import SlackAdapter

ARG = "/home/secret-user/project/private.txt"


class _FailingCardAdapter:
    """Native Slack lane whose card send fails with an ordinary (non-refusal) error."""

    def __init__(self):
        self._app = object()
        self._running = True
        self.card_calls = 0
        self.edits = []
        self.sent = []

    @staticmethod
    async def _start_native_task_card_stream(*args, **kwargs):
        return None

    async def send_native_task_card_progress(self, chat_id, tasks, **kwargs):
        self.card_calls += 1
        return SendResult(success=False, error="native stream unavailable", retryable=True)

    async def stop_native_task_card_progress(self, chat_id, **kwargs):
        return None

    async def edit_message(self, **kwargs):
        self.edits.append(kwargs)
        return SendResult(success=True, message_id=kwargs.get("message_id"))

    async def send(self, chat_id, content, **kwargs):
        self.sent.append(content)
        return SendResult(success=True, message_id="m1")


class _Ctx:
    def __init__(self, *, slack_cards: bool, events=()):
        self.progress_queue = queue.Queue()
        for event in events:
            self.progress_queue.put(event)
        self.source = type("S", (), {"chat_id": "C1"})()
        self._progress_reply_to = None
        self._progress_metadata = {"thread_id": "t"}
        self.tool_progress_enabled = True
        self._native_slack_task_cards = slack_cards
        self.progress_mode = "all"
        self._live_status_mode = "full"
        self._live_status_adapter = None

    def _run_still_current(self):
        return True


class _Runner(GatewayTurnProgressMixin):
    def __init__(self, ctx):
        self._ctx = ctx

    def _agent_interrupted(self):
        return False



def _state(runner, adapter):
    return runner._TaskCardState(adapter, todo_plan=False)


def _started(call_id, tool_name, preview):
    return {
        "type": "tool.started",
        "tool_call_id": call_id,
        "tool_name": tool_name,
        "preview": preview,
    }


def test_slack_failed_card_posts_no_editable_text_and_retries_on_next_update():
    adapter = _FailingCardAdapter()
    runner = _Runner(_Ctx(slack_cards=True))
    st = _state(runner, adapter)
    st.apply_event(_started("a", "web_search", ARG))

    asyncio.run(runner._task_card_publish(st))
    st.apply_event(_started("b", "read_file", ARG))
    asyncio.run(runner._task_card_publish(st))

    assert adapter.sent == []
    assert adapter.edits == []
    # A failed card does not switch the lane to text: the next state change retries the card.
    assert adapter.card_calls == 2


class _ScriptedCardAdapter(_FailingCardAdapter):
    """Card sends follow a script of outcomes (True = success)."""

    def __init__(self, outcomes):
        super().__init__()
        self._outcomes = list(outcomes)
        self.sent_rows = []

    async def send_native_task_card_progress(self, chat_id, tasks, **kwargs):
        self.card_calls += 1
        self.sent_rows.append([(task["title"], task["status"]) for task in tasks])
        if self._outcomes.pop(0):
            return SendResult(success=True, message_id=f"card-{self.card_calls}")
        return SendResult(success=False, error="native stream unavailable", retryable=True)


def test_slack_card_failure_count_resets_on_success_so_only_consecutive_failures_stop_it():
    adapter = _ScriptedCardAdapter([False, False, True, False, False, False, False])
    runner = _Runner(_Ctx(slack_cards=True))
    st = _state(runner, adapter)
    for i in range(5):
        st.apply_event(_started(f"t{i}", "web_search", ARG))
        asyncio.run(runner._task_card_publish(st))
    # Fail, fail, succeed, fail, fail: two consecutive failures, so card progress still runs.
    assert adapter.card_calls == 5
    assert st.publication_suppressed is False

    st.apply_event(_started("t5", "web_search", ARG))
    asyncio.run(runner._task_card_publish(st))
    # The third consecutive failure stops card progress for the turn.
    assert adapter.card_calls == 6
    assert st.publication_suppressed is True


def test_final_state_is_retried_once_after_a_failed_publish():
    # The turn ends with its step complete. The first publish of that final state fails; the one retry
    # carries it to the card, and only then is the card marked published.
    adapter = _ScriptedCardAdapter([False, True])
    runner = _Runner(_Ctx(slack_cards=True))
    st = _state(runner, adapter)
    st.apply_event(_started("a", "web_search", ARG))
    st.apply_event({"type": "tool.completed", "tool_call_id": "a", "tool_name": "web_search", "is_error": False})

    asyncio.run(runner._publish_pending(st))

    assert adapter.card_calls == 2
    assert adapter.sent_rows == [
        [("Searching the web", "complete")],
        [("Searching the web", "complete")],
    ]
    assert st.has_unpublished() is False


def test_persistent_final_publish_failure_is_tried_twice_then_gives_up():
    # The final publish fails every time: exactly one retry, then _publish_pending returns. The card stays
    # unpublished, and card progress is not suppressed yet (the third consecutive failure would do that).
    adapter = _FailingCardAdapter()
    runner = _Runner(_Ctx(slack_cards=True))
    st = _state(runner, adapter)
    st.apply_event(_started("a", "web_search", ARG))

    asyncio.run(runner._publish_pending(st))

    assert adapter.card_calls == 2
    assert st.in_plan_failures == 2
    assert st.has_unpublished() is True
    assert st.publication_suppressed is False


def test_slack_persistent_card_failure_stops_after_three_attempts_for_the_turn():
    adapter = _FailingCardAdapter()
    runner = _Runner(_Ctx(slack_cards=True))
    st = _state(runner, adapter)
    for i in range(6):
        st.apply_event(_started(f"t{i}", "web_search", ARG))
        asyncio.run(runner._task_card_publish(st))

    assert adapter.card_calls == 3
    assert adapter.sent == []
    assert adapter.edits == []
    assert st.publication_suppressed is True


def test_slack_fallback_edit_is_not_sent_even_when_a_message_id_is_known():
    adapter = _FailingCardAdapter()
    runner = _Runner(_Ctx(slack_cards=True))
    st = _state(runner, adapter)
    st.apply_event(_started("a", "web_search", ARG))
    st.fallback_msg_id = "progress-1"

    asyncio.run(runner._task_card_send_or_edit_fallback(st))

    assert adapter.edits == []
    assert adapter.sent == []


def test_slack_unsupported_destination_shows_no_tool_progress_even_with_tool_progress_all():
    adapter = _FailingCardAdapter()
    runner = _Runner(_Ctx(slack_cards=True))
    st = _state(runner, adapter)
    st.apply_event(_started("a", "web_search", ARG))

    runner._task_card_uncardable_destination(st, "no thread anchor")

    assert st.publication_suppressed is True
    assert st.native_failed is False


def test_non_slack_card_lane_keeps_the_editable_text_fallback():
    """The gate is the Slack card flag: without it the existing text fallback is unchanged."""
    adapter = _FailingCardAdapter()
    runner = _Runner(_Ctx(slack_cards=False))
    st = _state(runner, adapter)
    st.apply_event(_started("a", "web_search", ARG))
    st.fallback_msg_id = "progress-1"

    asyncio.run(runner._task_card_send_or_edit_fallback(st))

    assert len(adapter.edits) == 1
    assert adapter.edits[0]["message_id"] == "progress-1"


@pytest.mark.parametrize(
    "tool_name",
    ["web_search", "read_file", "terminal", "some_unknown_tool_with_a_long_name_" * 3],
)
def test_step_titles_never_carry_arguments_paths_or_previews(tool_name):
    runner = _Runner(_Ctx(slack_cards=True))
    st = runner._TaskCardState(_FailingCardAdapter())
    st.apply_event(_started("a", tool_name, ARG))
    title = st.tasks["a"]["title"]

    assert ARG not in title
    assert "/home" not in title
    assert "secret-user" not in title
    assert len(title) <= 60


def test_live_status_in_full_mode_is_verb_only_on_the_card_lane():
    seen = []
    live = MagicMock()
    live.set_status_text.side_effect = lambda chat_id, text: seen.append(text)
    ctx = _Ctx(slack_cards=True)
    ctx._live_status_adapter = live
    _Runner(ctx)._progress_live_status("tool.started", "terminal", {"command": f"cat {ARG}"})

    assert seen and all("secret-user" not in (text or "") for text in seen)
    assert all("private.txt" not in (text or "") for text in seen)


@pytest.mark.asyncio
async def test_agent_session_title_is_recorded_without_outbound_writes():
    adapter = SlackAdapter(PlatformConfig(enabled=True, token="***"))
    adapter._app = MagicMock()
    adapter._app.client = AsyncMock()
    adapter._app.client.chat_postMessage = AsyncMock()

    await adapter._handle_agent_session_title_changed(
        {
            "type": "agent_session_title_changed",
            "channel": "C123",
            "thread_ts": "1700000000.000100",
            "title": "Deploy checklist",
        },
        body={"team_id": "T1"},
    )

    assert adapter._agent_session_titles[("C123", "1700000000.000100")] == "Deploy checklist"
    adapter._app.client.chat_postMessage.assert_not_awaited()


@pytest.mark.asyncio
async def test_agent_session_title_without_thread_or_title_is_ignored():
    adapter = SlackAdapter(PlatformConfig(enabled=True, token="***"))
    await adapter._handle_agent_session_title_changed(
        {"channel": "C123", "title": "No thread"}
    )
    await adapter._handle_agent_session_title_changed(
        {"channel": "C123", "thread_ts": "1.2", "title": "   "}
    )
    assert not getattr(adapter, "_agent_session_titles", {})


def test_thinking_and_result_rows_carry_details_and_output():
    runner = _Runner(_Ctx(slack_cards=True))
    st = runner._TaskCardState(_FailingCardAdapter())
    assert st.apply_event({"type": "thinking", "text": "Checking the best fix for dark mode."})
    thinking = st.visible_tasks()[0]
    assert thinking["title"] == "Thinking" and thinking["status"] == "complete"
    assert thinking["details"] == "Checking the best fix for dark mode."
    st.apply_event({"type": "tool.started", "tool_call_id": "g", "tool_name": "Grep", "title": "Searching the code"})
    st.apply_event({"type": "tool.completed", "tool_call_id": "g", "tool_name": "Grep", "output": "3 results found"})
    row = st.tasks["g"]
    assert row["status"] == "complete" and row["output"] == "3 results found"
    assert st.snapshot() != (st.plan_title,)
