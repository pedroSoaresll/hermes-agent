"""Regression: a Slack turn's task card must publish exactly as production delivers it.

Production ends a turn by CANCELLING the progress task while it sleeps (turn cleanup in
gateway/run_turn.py), not by the run predicate turning false. These tests drive that path:

  * the run stays current (as in production) and the task is cancelled after the events are queued;
  * a one-step turn must post exactly one timeline card (the earlier version posted nothing);
  * a two-step turn must post a plan, live, and never re-send an unchanged card.

The earlier version ended the loop through the predicate, which production never does, so it could
not catch the dropped card.
"""

import asyncio
from types import SimpleNamespace
import queue

from agent.barx_agent_runtime import _ACK_ID, _ACK_TITLE
from gateway.platforms.base import SendResult
from gateway.run_turn_progress import GatewayTurnProgressMixin

PREVIEW_ONE = "PREVIEW_ARG_ONE"
PREVIEW_TWO = "PREVIEW_ARG_TWO"


class _Adapter:
    """A connected native Slack lane: the hold applies only here (the relay connector has neither
    ``_app`` nor ``_start_native_task_card_stream``)."""

    def __init__(self):
        self.calls = []
        self.statuses = []
        self._app = object()  # connected
        self._running = True  # live connection (review C: _app alone is not enough)

    @staticmethod
    async def _start_native_task_card_stream(
        *args, **kwargs
    ):  # marker of the native Slack lane
        return None

    async def send_native_task_card_progress(
        self,
        chat_id,
        tasks,
        *,
        title,
        reply_to=None,
        metadata=None,
        fallback_text=None,
        task_display_mode="plan",
    ):
        self.calls.append((task_display_mode, [t["title"] for t in tasks]))
        self.statuses.append([t["status"] for t in tasks])
        return SendResult(success=True, message_id="1.1")

    async def stop_native_task_card_progress(
        self, chat_id, *, reply_to=None, metadata=None
    ):
        return None


class _Ctx:
    """Production-shaped context: the run stays current until cleanup cancels the progress task."""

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


async def _drive_then_cancel(events, *, settle=0.35):
    """Run the drain loop as production does: let it consume the queue, then cancel the task."""
    adapter = _Adapter()
    runner = _Runner(_Ctx(events))
    task = asyncio.ensure_future(runner._send_native_task_card_progress(adapter))
    await asyncio.sleep(settle)  # the loop drains the queue and then sleeps in its poll
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    return adapter.calls


def _publishes(events):
    return asyncio.run(_drive_then_cancel(events))


def _one_step():
    return [
        {
            "type": "tool.started",
            "tool_call_id": "a",
            "tool_name": "web_search",
            "preview": PREVIEW_ONE,
        },
        {
            "type": "tool.completed",
            "tool_call_id": "a",
            "tool_name": "web_search",
            "is_error": False,
        },
    ]


def _two_steps():
    return [
        {
            "type": "tool.started",
            "tool_call_id": "a",
            "tool_name": "web_search",
            "preview": PREVIEW_ONE,
        },
        {
            "type": "tool.started",
            "tool_call_id": "b",
            "tool_name": "read_file",
            "preview": PREVIEW_TWO,
        },
        {
            "type": "tool.completed",
            "tool_call_id": "a",
            "tool_name": "web_search",
            "is_error": False,
        },
        {
            "type": "tool.completed",
            "tool_call_id": "b",
            "tool_name": "read_file",
            "is_error": False,
        },
    ]


def test_one_step_turn_posts_exactly_one_timeline_card_on_cancel():
    calls = _publishes(_one_step())
    assert calls, (
        "a single-step turn must not be dropped when cleanup cancels the progress task"
    )
    assert {mode for mode, _ in calls} == {"timeline"}
    assert calls[-1] == ("timeline", ["Searching the web"])


def test_one_step_turn_does_not_resend_an_unchanged_card():
    calls = _publishes(_one_step())
    assert len(calls) == 1, f"the card was published {len(calls)} times; expected once"


def test_two_step_turn_posts_a_plan_with_both_steps():
    calls = _publishes(_two_steps())
    assert calls
    assert {mode for mode, _ in calls} == {"plan"}
    assert calls[-1] == ("plan", ["Searching the web", "Reading"])


def test_shared_titles_never_carry_arguments_or_paths():
    for calls in (_publishes(_one_step()), _publishes(_two_steps())):
        titles = [title for _, row_titles in calls for title in row_titles]
        assert titles
        for title in titles:
            assert PREVIEW_ONE not in title
            assert PREVIEW_TWO not in title


def _last_status(calls):
    """The status of the last published row (the completion must reach it, not stay in progress)."""
    return _LAST["statuses"][-1][0]


_LAST = {}


async def _cancel_with_completion_unread(started, completed):
    """Cancel the progress task while the completion is still unread in the queue.

    The loop has drained the start and is asleep in its poll. The completion is queued and the task
    is cancelled before the loop wakes again, so the cancel branch is the only thing that can apply
    it. This is the deterministic version of cleanup racing the last event.
    """
    adapter = _Adapter()
    _LAST["statuses"] = adapter.statuses
    ctx = _Ctx(started)
    runner = _Runner(ctx)
    task = asyncio.ensure_future(runner._send_native_task_card_progress(adapter))
    await asyncio.sleep(0)  # let the task start and drain `started`
    await asyncio.sleep(0)
    ctx.progress_queue.put(completed[0])  # unread: the loop is in its sleep
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    return adapter.calls


def test_completion_unread_at_cancel_is_applied_before_publish():
    # Regression (review): the cancel branch must apply events still in the queue. Without the drain
    # the card publishes with the step still in progress and the completion is lost.
    started = [
        {
            "type": "tool.started",
            "tool_call_id": "a",
            "tool_name": "web_search",
            "preview": "x",
        }
    ]
    completed = [
        {
            "type": "tool.completed",
            "tool_call_id": "a",
            "tool_name": "web_search",
            "is_error": False,
        }
    ]
    calls = asyncio.run(_cancel_with_completion_unread(started, completed))
    assert calls, "the step must publish when cleanup cancels the progress task"
    # The published state must carry the completion, not the in-progress snapshot.
    adapter_titles = calls[-1][1]
    assert adapter_titles == ["Searching the web"]
    assert _last_status(calls) == "complete"


async def _drive_until_superseded(events, *, supersede_after_start=True, settle=0.35):
    """The run is superseded (a /stop or a newer run took the session) while the card is pending."""
    adapter = _Adapter()
    ctx = _Ctx(events)
    state = {"current": True}
    ctx._run_still_current = lambda: state["current"]
    runner = _Runner(ctx)
    task = asyncio.ensure_future(runner._send_native_task_card_progress(adapter))
    await asyncio.sleep(0.05)
    state["current"] = False  # the generation moved: /stop or supersede
    await asyncio.sleep(settle)
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    return adapter.calls


def test_superseded_run_posts_no_card_after_the_stop():
    # Review A.3: a stopped or superseded run must not publish again.
    started = [
        {
            "type": "tool.started",
            "tool_call_id": "a",
            "tool_name": "web_search",
            "preview": "x",
        }
    ]
    calls = asyncio.run(_drive_until_superseded(started))
    assert calls == [], (
        f"a superseded run published {len(calls)} card(s) after the stop"
    )


def test_hold_requires_a_live_connection_not_just_a_client():
    # Review C: _app is assigned before connect can fail. A client that is set but not running must
    # not hold the card; the hold is only for a live native lane.
    from gateway.run_turn_progress import GatewayTurnProgressMixin as M

    class _Lane:
        async def _start_native_task_card_stream(self, *a, **k):
            return None

    st = M._TaskCardState(adapter=None)
    lane = _Lane()
    lane._app = object()
    lane._running = False  # assigned client, not connected
    assert M._hold_single_step_card(None, st, lane) is False
    lane._running = True  # live
    assert M._hold_single_step_card(None, st, lane) is True
    lane._app = None
    assert M._hold_single_step_card(None, st, lane) is False


def test_cancel_helper_publishes_the_completed_state():
    # Review: the post-loop publish was dead, and its removal must not lose a finished turn's card.
    # A turn that completes its step and ends (cleanup cancels the sleeping task) must still post the
    # completed state (the cancel helper; not the real cleanup, see the real-cleanup test below).
    started = [
        {
            "type": "tool.started",
            "tool_call_id": "a",
            "tool_name": "web_search",
            "preview": "x",
        }
    ]
    completed = [
        {
            "type": "tool.completed",
            "tool_call_id": "a",
            "tool_name": "web_search",
            "is_error": False,
        }
    ]
    calls = asyncio.run(_cancel_with_completion_unread(started, completed))
    assert calls, "a finished turn must publish its final card"
    assert _last_status(calls) == "complete"


def test_hold_is_skipped_when_the_destination_cannot_host_a_card():
    # Review: the hold must consult destination eligibility. A live native lane whose destination is
    # refused (native_task_card_destination_supported is False) has nothing to hold for.
    from gateway.run_turn_progress import GatewayTurnProgressMixin as M

    class _Lane(_Adapter):
        def native_task_card_destination_supported(self, chat_id, **kwargs):
            return False

    class _Eligible(_Adapter):
        def native_task_card_destination_supported(self, chat_id, **kwargs):
            return True

    class _Ctx2:
        progress_queue = None
        source = SimpleNamespace(chat_id="C1")
        _progress_reply_to = None
        _progress_metadata = {"thread_id": "t"}

    class _Runner2(M):
        def __init__(self):
            self._ctx = _Ctx2()

    st = M._TaskCardState(adapter=None)
    runner = _Runner2()
    assert runner._hold_single_step_card(st, _Lane()) is False, (
        "refused destination must not hold"
    )
    assert runner._hold_single_step_card(st, _Eligible()) is True, (
        "eligible live lane must hold"
    )


def test_real_turn_cleanup_publishes_the_final_state():
    """Drive the REAL GatewayTurnMixin._run_agent_cleanup_turn_tasks: an unread completion is applied
    by the progress task's cancel branch and the final state publishes.

    Scope (not the production object graph): production runs cleanup on GatewayRunner and progress on a
    separate TurnRunner (gateway/run_turn.py:2109, 2143). This test merges both mixins into one object so
    the real cleanup method can cancel the progress task. It proves the drain under real cleanup, nothing more.
    """
    from types import SimpleNamespace as NS

    from gateway.run_turn import GatewayTurnMixin
    from gateway.run_turn_progress import GatewayTurnProgressMixin

    adapter = _Adapter()
    q = queue.Queue()
    q.put(
        {
            "type": "tool.started",
            "tool_call_id": "a",
            "tool_name": "web_search",
            "preview": "x",
        }
    )
    ctx = _Ctx([])  # empty: the test fills the queue itself, after the loop has started
    ctx.progress_queue = q
    ctx._run_still_current = lambda: True

    # One object carrying both mixins, so the real cleanup can cancel the progress task. Production
    # splits these across GatewayRunner and TurnRunner; see the scope note in the docstring.
    class R(GatewayTurnProgressMixin, GatewayTurnMixin):
        def __init__(self):
            self._ctx = ctx
            self._draining = False

        def _agent_interrupted(self):
            return False

        def _release_running_agent_state(self, *a, **k):
            return None

        def _update_runtime_status(self, *a, **k):
            return None

    async def scenario():
        runner = R()
        progress = asyncio.ensure_future(
            runner._send_native_task_card_progress(adapter)
        )
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        q.put(
            {
                "type": "tool.completed",
                "tool_call_id": "a",
                "tool_name": "web_search",
                "is_error": False,
            }
        )
        turn_ctx = NS(
            stream_consumer_holder=[None],
            session_key=None,
            streaming_tts_consumer_holder=[None],
            run_generation=None,
        )
        tasks = [asyncio.ensure_future(asyncio.sleep(10)) for _ in range(4)]
        await runner._run_agent_cleanup_turn_tasks(
            turn_ctx,
            progress_task=progress,
            log_task=tasks[0],
            interrupt_monitor=tasks[1],
            _notify_task=tasks[2],
            tracking_task=tasks[3],
            stream_task=None,
        )

    asyncio.run(scenario())
    assert adapter.calls, "cleanup must publish the finished step"
    # calls holds (mode, titles); statuses holds each row's status. The final card must be complete.
    assert adapter.calls[-1][1] == ["Searching the web"]
    assert adapter.statuses[-1] == ["complete"]


def test_supersede_with_a_held_unpublished_step_posts_nothing():
    # The cancel-branch currency guard is the only thing that stops this post. A single step is held
    # (applied, not published); the run is then superseded and cancelled. Without the guard, the held
    # step publishes after the supersede. The earlier supersede test never created this state.
    started = [
        {
            "type": "tool.started",
            "tool_call_id": "a",
            "tool_name": "web_search",
            "preview": "x",
        }
    ]

    async def scenario():
        adapter = _Adapter()
        ctx = _Ctx(started)
        ctx.progress_queue = queue.Queue()
        ctx.progress_queue.put(started[0])
        state = {"current": True}
        ctx._run_still_current = lambda: state["current"]
        runner = _Runner(ctx)
        task = asyncio.ensure_future(runner._send_native_task_card_progress(adapter))
        await asyncio.sleep(0.15)  # the held start is applied and is not published
        before = len(adapter.calls)
        state["current"] = False  # superseded while the held state is unpublished
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        return before, len(adapter.calls)

    before, after = asyncio.run(scenario())
    assert before == 0, (
        "a single step must be held, not published, before the supersede"
    )
    assert after == 0, (
        f"a superseded run posted {after - before} card(s) after the supersede"
    )


def test_cancel_during_an_in_flight_publish_does_not_resend_the_same_state():
    # Review (independent, reproduced): the snapshot was recorded after the awaited send, so a cancel
    # that landed mid-send saw the state as unpublished and re-sent it. The fix records the attempt
    # before the await. This test cancels a two-step plan while its send is in flight.
    class _SlowLane(_Adapter):
        def __init__(self):
            super().__init__()
            self.sent_states = []

        async def send_native_task_card_progress(self, chat_id, tasks, **kwargs):
            self.sent_states.append(tuple((t["title"], t["status"]) for t in tasks))
            await asyncio.sleep(0.5)  # the send is in flight here
            return SendResult(success=True, message_id="1.1")

    started = [
        {
            "type": "tool.started",
            "tool_call_id": "a",
            "tool_name": "web_search",
            "preview": "x",
        }
    ]
    done = [
        {
            "type": "tool.completed",
            "tool_call_id": "a",
            "tool_name": "web_search",
            "is_error": False,
        }
    ]
    second = [
        {
            "type": "tool.started",
            "tool_call_id": "b",
            "tool_name": "read_file",
            "preview": "y",
        }
    ]

    async def scenario():
        adapter = _SlowLane()
        ctx = _Ctx(started + done + second)
        ctx.progress_queue = queue.Queue()
        for event in started + done + second:
            ctx.progress_queue.put(event)
        runner = _Runner(ctx)
        task = asyncio.ensure_future(runner._send_native_task_card_progress(adapter))
        for _ in range(200):
            if adapter.sent_states:
                break
            await asyncio.sleep(0.005)
        await asyncio.sleep(0.02)  # the send is now in flight
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        return adapter.sent_states

    sent = asyncio.run(scenario())
    assert sent, "the plan must have been sent at least once"
    repeats = len(sent) - len(set(sent))
    assert repeats == 0, (
        f"an in-flight cancel re-sent the same state {repeats} time(s): {sent}"
    )


def test_cancel_during_an_in_flight_fallback_edit_does_not_resend_the_edit():
    # Review (independent): after a native failure the fallback edits the same message. A cancel that
    # lands during an in-flight fallback edit re-sent the identical edit. The attempt is now recorded
    # before the edit await. Two steps are used so the native lane publishes first and fails.
    class _FallbackLane(_Adapter):
        def __init__(self):
            super().__init__()
            self.edits = []
            self.native_refused = False

        async def send_native_task_card_progress(self, chat_id, tasks, **kwargs):
            self.native_refused = True
            return SendResult(success=False, error="slack 500")

        async def send(self, chat_id, content, **kwargs):
            return SendResult(success=True, message_id="F1")

        async def edit_message(self, chat_id, message_id, content, **kwargs):
            self.edits.append(content)
            await asyncio.sleep(0.6)  # the fallback edit is in flight
            return SendResult(success=True, message_id=message_id)

    def started(cid, name):
        return {
            "type": "tool.started",
            "tool_call_id": cid,
            "tool_name": name,
            "preview": "x",
        }

    async def scenario():
        adapter = _FallbackLane()
        ctx = _Ctx([])
        ctx._cleanup_progress = (
            False  # the fallback reads it, as the real turn context does
        )
        ctx.progress_queue = queue.Queue()
        ctx.progress_queue.put(started("a", "web_search"))
        ctx.progress_queue.put(started("b", "read_file"))
        runner = _Runner(ctx)
        task = asyncio.ensure_future(runner._send_native_task_card_progress(adapter))
        for _ in range(300):
            if adapter.native_refused:
                break
            await asyncio.sleep(0.01)
        await asyncio.sleep(
            0.1
        )  # the fallback send has run and recorded its message id
        ctx.progress_queue.put(
            {
                "type": "tool.completed",
                "tool_call_id": "a",
                "tool_name": "web_search",
                "is_error": False,
            }
        )
        for _ in range(300):
            if adapter.edits:
                break
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)  # the fallback edit is in flight
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        return adapter.edits

    edits = asyncio.run(scenario())
    assert edits, "the fallback must have edited the card at least once"
    repeats = len(edits) - len(set(edits))
    assert repeats == 0, (
        f"an in-flight cancel re-sent the same fallback edit {repeats} time(s)"
    )


def test_a_failed_fallback_send_is_retried_on_the_next_event():
    # A fallback text send that FAILS must be retried on the next event. This test does NOT cancel a
    # send in flight, so it does not guard the duplicate; that is
    # test_cancel_during_an_in_flight_fallback_text_send_does_not_repost_it.
    class _FlakySend(_Adapter):
        def __init__(self):
            super().__init__()
            self.sends = 0
            self.native_refused = False

        async def send_native_task_card_progress(self, chat_id, tasks, **kwargs):
            self.native_refused = True
            return SendResult(success=False, error="slack 500")

        async def send(self, chat_id, content, **kwargs):
            self.sends += 1
            if self.sends == 1:
                return SendResult(
                    success=False, error="transient"
                )  # the first send fails
            return SendResult(success=True, message_id="F1")

        async def edit_message(self, chat_id, message_id, content, **kwargs):
            return SendResult(success=False, error="message_not_found")

    def started(cid, name):
        return {
            "type": "tool.started",
            "tool_call_id": cid,
            "tool_name": name,
            "preview": "x",
        }

    async def scenario():
        adapter = _FlakySend()
        ctx = _Ctx([])
        ctx._cleanup_progress = False
        ctx.progress_queue = queue.Queue()
        ctx.progress_queue.put(started("a", "web_search"))
        ctx.progress_queue.put(started("b", "read_file"))
        runner = _Runner(ctx)
        task = asyncio.ensure_future(runner._send_native_task_card_progress(adapter))
        for _ in range(300):
            if adapter.sends >= 1:
                break
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)
        ctx.progress_queue.put(
            {
                "type": "tool.completed",
                "tool_call_id": "a",
                "tool_name": "web_search",
                "is_error": False,
            }
        )
        for _ in range(300):
            if adapter.sends >= 2:
                break
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        return adapter.sends

    sends = asyncio.run(scenario())
    # Exactly two sends in this non-cancel flow: the failed one, then the retry that lands.
    assert sends == 2, f"expected one failed send and one retry, got {sends} sends"


def test_cancel_during_an_in_flight_fallback_text_send_does_not_repost_it():
    # Review (independent, reproduced): on a destination that cannot host a card (no thread anchor), with
    # tool progress on, the first fallback text send is in flight when the turn cancels. Before the fix
    # the identical text was posted twice; HEAD posts it once. The attempt is now recorded before the await.
    class _NoThreadLane(_Adapter):
        def __init__(self):
            super().__init__()
            self.texts = []

        def native_task_card_destination_supported(self, chat_id, **kwargs):
            return False  # no thread anchor: the card cannot be hosted here

        async def send_native_task_card_progress(self, chat_id, tasks, **kwargs):
            return SendResult(success=False, error="slack 500")

        async def send(self, chat_id, content, **kwargs):
            self.texts.append(content)
            await asyncio.sleep(0.5)  # in flight at cancel
            return SendResult(success=True, message_id="F1")

    def started(cid, name):
        return {
            "type": "tool.started",
            "tool_call_id": cid,
            "tool_name": name,
            "preview": "x",
        }

    async def scenario():
        adapter = _NoThreadLane()
        ctx = _Ctx([])
        ctx._cleanup_progress = False
        ctx.tool_progress_enabled = True
        ctx.progress_queue = queue.Queue()
        ctx.progress_queue.put(started("a", "web_search"))
        runner = _Runner(ctx)
        task = asyncio.ensure_future(runner._send_native_task_card_progress(adapter))
        for _ in range(200):
            if adapter.texts:
                break
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)  # the first fallback text send is in flight
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        return adapter.texts

    texts = asyncio.run(scenario())
    assert texts, "the fallback text must have been sent at least once"
    repeats = len(texts) - len(set(texts))
    assert repeats == 0, (
        f"an in-flight cancel re-posted the same progress text {repeats} time(s): {texts}"
    )


class _CardCtx(_Ctx):
    """A run on the Slack card lane: its progress reaches the card through the native callbacks."""

    def __init__(self, thread):
        super().__init__([])
        self._native_slack_task_cards = True
        self._thinking_enabled = True
        self._progress_metadata = {"thread_id": thread} if thread else {}
        self.log_queue = None
        self._live_status_adapter = None
        self._live_status_mode = "off"


async def _run_on_card(runner, adapter, settle=0.35):
    """Drain one run's queued progress onto the card, as production does, then cancel at turn end."""
    task = asyncio.ensure_future(runner._send_native_task_card_progress(adapter))
    await asyncio.sleep(settle)
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


def test_ack_row_appears_once_per_card():
    # A Slack thread keeps one card. Two runs in that thread show the working row once, on the first run.
    async def scenario():
        adapter = _Adapter()
        for _ in range(2):
            runner = _Runner(_CardCtx("ack-once-card"))
            runner.native_tool_start_callback(_ACK_ID, _ACK_TITLE, {})
            runner.native_tool_complete_callback(_ACK_ID, _ACK_TITLE, {}, '{"success": true}')
            await _run_on_card(runner, adapter)
        return adapter.calls

    calls = asyncio.run(scenario())
    frames_with_ack = [titles for _, titles in calls if _ACK_TITLE in titles]
    assert len(frames_with_ack) == 1, (
        f"the working row was shown in {len(frames_with_ack)} card frame(s) of one card: {calls}"
    )


def test_thinking_row_appears_once_per_card():
    # The Thinking row is shown once per card: a later run in the same thread does not add it again.
    async def scenario():
        adapter = _Adapter()
        for narration in ("Checking the schema first.", "Now the migration."):
            runner = _Runner(_CardCtx("thinking-once-card"))
            runner.progress_callback("_thinking", narration)
            await _run_on_card(runner, adapter)
        return adapter.calls

    calls = asyncio.run(scenario())
    frames_with_thinking = [titles for _, titles in calls if "Thinking" in titles]
    assert len(frames_with_thinking) == 1, (
        f"the Thinking row was shown in {len(frames_with_thinking)} card frame(s) of one card: {calls}"
    )


def test_superseded_first_step_leaves_the_card_slot_free():
    # Run 1's working row is held as a lone step, and a follow-up supersedes it before it is shown. Nothing
    # reached the card, so the slot stays free: run 2's first visible card carries the working row and the
    # Thinking row.
    async def scenario():
        adapter = _Adapter()
        state = {"current": True}
        first = _CardCtx("slot-superseded-card")
        first._run_still_current = lambda: state["current"]
        runner = _Runner(first)
        runner.native_tool_start_callback(_ACK_ID, _ACK_TITLE, {})
        task = asyncio.ensure_future(runner._send_native_task_card_progress(adapter))
        await asyncio.sleep(0.15)  # held, not shown
        state["current"] = False  # the follow-up supersedes run 1
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        shown_by_first_run = len(adapter.calls)

        follow_up = _Runner(_CardCtx("slot-superseded-card"))
        follow_up.native_tool_start_callback(_ACK_ID, _ACK_TITLE, {})
        follow_up.progress_callback("_thinking", "Checking the plan.")
        await _run_on_card(follow_up, adapter)
        return shown_by_first_run, adapter.calls

    shown_by_first_run, calls = asyncio.run(scenario())
    assert shown_by_first_run == 0, "a superseded run must not show its held step"
    assert calls, "the follow-up run must show its card"
    titles = calls[0][1]
    assert _ACK_TITLE in titles and "Thinking" in titles, (
        f"the first visible card of the next run lacks the working or Thinking row: {calls}"
    )


def test_flat_runs_in_one_channel_each_show_the_ack_row():
    # A flat message has no thread, so there is no card to share: every run in the channel shows its working row.
    async def scenario():
        adapter = _Adapter()
        for _ in range(2):
            runner = _Runner(_CardCtx(None))
            runner.native_tool_start_callback(_ACK_ID, _ACK_TITLE, {})
            runner.native_tool_complete_callback(_ACK_ID, _ACK_TITLE, {}, '{"success": true}')
            await _run_on_card(runner, adapter)
        return adapter.calls

    calls = asyncio.run(scenario())
    frames_with_ack = [titles for _, titles in calls if _ACK_TITLE in titles]
    assert len(frames_with_ack) == 2, (
        f"flat runs in one channel showed the working row {len(frames_with_ack)} time(s): {calls}"
    )


def test_thinking_rows_collapse_to_one_row_in_a_projection():
    st = GatewayTurnProgressMixin._TaskCardState(adapter=None)
    st.apply_event({"type": "thinking", "text": "first narration"})
    st.apply_event({"type": "thinking", "text": "second narration"})

    rows = [task for task in st.visible_tasks() if task["title"] == "Thinking"]
    assert len(rows) == 1, f"a projection held {len(rows)} Thinking rows"
    assert rows[0]["details"] == "second narration"
