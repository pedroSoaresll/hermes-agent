"""Long results go to a canvas with a summary + link (Slack agent-design guide, task completion)."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig
from tests.gateway.test_slack import SlackAdapter

CHAT, THREAD = "C123", "1700000000.000100"


def _adapter(**extra):
    a = SlackAdapter(PlatformConfig(enabled=True, token="***", extra=extra))
    a._app = MagicMock()
    client = AsyncMock()
    client.api_call = AsyncMock(side_effect=lambda method, **kw: {
        "canvases.create": {"ok": True, "canvas_id": "F0CANVAS"},
        "canvases.access.set": {"ok": True},
        "files.info": {"ok": True, "file": {"permalink": "https://x.slack.com/docs/T1/F0CANVAS"}},
    }[method])
    client.chat_postMessage = AsyncMock(return_value={"ok": True, "ts": "1.2"})
    a._app.client = client
    a._team_clients = {}
    return a, client


@pytest.mark.asyncio
async def test_long_output_becomes_canvas_with_link():
    a, client = _adapter(canvas_long_output=True, canvas_threshold=100)
    text = "# Cluster health\n" + "line of detail\n" * 500
    res = await a._post_long_output_as_canvas(CHAT, "", text, THREAD)
    assert res["ts"] == "1.2"
    created = client.api_call.await_args_list[0]
    assert created.args[0] == "canvases.create" and created.kwargs["json"]["title"] == "Cluster health"
    posted = client.chat_postMessage.await_args.kwargs
    assert "https://x.slack.com/docs/T1/F0CANVAS" in posted["text"] and posted["thread_ts"] == THREAD
    assert len(posted["text"]) < len(text)


@pytest.mark.asyncio
async def test_disabled_short_or_unthreaded_stays_normal():
    a, client = _adapter(canvas_threshold=100)
    assert await a._post_long_output_as_canvas(CHAT, "", "x" * 500, THREAD) is None
    a, client = _adapter(canvas_long_output=True, canvas_threshold=100)
    assert await a._post_long_output_as_canvas(CHAT, "", "short", THREAD) is None
    assert await a._post_long_output_as_canvas(CHAT, "", "x" * 500, None) is None
    client.api_call.assert_not_awaited()


@pytest.mark.asyncio
async def test_canvas_failure_falls_back_without_losing_content():
    a, client = _adapter(canvas_long_output=True, canvas_threshold=100)
    client.api_call = AsyncMock(side_effect=RuntimeError("missing_scope"))
    assert await a._post_long_output_as_canvas(CHAT, "", "x" * 500, THREAD) is None
    client.chat_postMessage.assert_not_awaited()


def test_completion_actions_and_disclaimer_blocks():
    a, _ = _adapter(completion_actions=True, ai_disclaimer=True, feedback_buttons=True)
    text = "Done. https://github.com/o/r/pull/12 and https://barx.atlassian.net/browse/IAM-2."
    out = a._append_feedback_block([{"type": "section"}], text)
    assert [b["type"] for b in out] == ["section", "actions", "context", "context_actions"]
    btns = out[1]["elements"]
    assert [b["text"]["text"] for b in btns] == ["View PR", "View card"]
    assert btns[0]["url"] == "https://github.com/o/r/pull/12" and btns[1]["url"].endswith("IAM-2")
    assert "AI-generated" in out[2]["elements"][0]["text"]


def test_blocks_untouched_when_flags_off_and_no_links():
    a, _ = _adapter()
    assert a._append_feedback_block([{"type": "section"}], "x https://github.com/o/r/pull/1") == [{"type": "section"}]
    a, _ = _adapter(completion_actions=True)
    assert a._append_feedback_block([{"type": "section"}], "no links") == [{"type": "section"}]


def test_task_update_chunk_carries_result_summary_and_sources():
    chunk = SlackAdapter._task_update_chunk({
        "id": "t1", "title": "Searched the code", "status": "complete", "output": "3 results found",
        "sources": [{"type": "url", "text": "example.com", "url": "https://example.com/x"}]})
    assert chunk["output"] == "3 results found"
    assert chunk["sources"] == [{"type": "url", "text": "example.com", "url": "https://example.com/x"}]
    bare = SlackAdapter._task_update_chunk({"id": "t2", "title": "x"})
    assert "output" not in bare and "sources" not in bare


@pytest.mark.asyncio
async def test_task_card_rotation_edits_in_place_without_new_stream():
    a, client = _adapter()
    calls = []

    async def api(method, **kw):
        calls.append((method, kw.get("json", {})))
        return {"ok": True, "ts": f"9.{len(calls)}"}

    client.api_call = AsyncMock(side_effect=api)
    a._channel_team = {}
    tasks = [{"id": "a", "title": "Step", "status": "pending"}]
    meta = {"thread_id": THREAD}
    await a.send_native_task_card_progress(CHAT, tasks, reply_to=THREAD, metadata=meta)
    assert [m for m, _ in calls] == ["chat.startStream", "chat.appendStream"]
    assert calls[1][1]["chunks"][-1]["status"] == "pending"
    stream = next(iter(a._native_task_card_streams.values()))
    stream.started_at -= a._STREAM_ROTATE_SECONDS + 1
    await a.send_native_task_card_progress(CHAT, tasks, reply_to=THREAD, metadata=meta)
    # Rotation edits the same card: one chat.update on its ts, no stopStream and no second startStream.
    assert [m for m, _ in calls] == ["chat.startStream", "chat.appendStream", "chat.update"]
    assert calls[2][1]["ts"] == "9.1"
    assert stream.edit_mode is True


@pytest.mark.asyncio
async def test_rotated_task_card_is_stopped_on_its_ts_when_the_run_ends():
    # Rotation edits the card in place but does not seal it: the run's stop must still stop that stream.
    a, client = _adapter()
    calls = []

    async def api(method, **kw):
        calls.append((method, kw.get("json", {})))
        return {"ok": True, "ts": f"9.{len(calls)}"}

    client.api_call = AsyncMock(side_effect=api)
    a._channel_team = {}
    tasks = [{"id": "a", "title": "Step", "status": "pending"}]
    meta = {"thread_id": THREAD}
    await a.send_native_task_card_progress(CHAT, tasks, reply_to=THREAD, metadata=meta)
    stream = next(iter(a._native_task_card_streams.values()))
    stream.started_at -= a._STREAM_ROTATE_SECONDS + 1
    await a.send_native_task_card_progress(CHAT, tasks, reply_to=THREAD, metadata=meta)
    await a.stop_native_task_card_progress(CHAT, reply_to=THREAD, metadata=meta)

    assert [m for m, _ in calls] == [
        "chat.startStream", "chat.appendStream", "chat.update", "chat.stopStream"]
    assert calls[3][1]["ts"] == "9.1"
    assert stream.sealed is True


@pytest.mark.asyncio
async def test_failed_turn_offers_retry_and_replays_the_message_once():
    from types import SimpleNamespace

    a, client = _adapter(error_next_steps=True)
    sent = []

    async def post(chat_id, text, blocks, metadata, **kw):
        sent.append((text, blocks, metadata))
        return {"ts": "5.5"}

    a._post_interactive_blocks = post
    a.handle_message = AsyncMock()
    event = SimpleNamespace(source=SimpleNamespace(chat_id=CHAT, thread_id=THREAD))
    await a._offer_retry(event, CHAT, "4.4", "T1")
    assert sent and sent[0][1][1]["elements"][0]["action_id"] == "hermes_retry"
    assert sent[0][2]["thread_id"] == THREAD and a._retry_events["5.5"] is event

    async def begin(ack, body, action, kind, **kw):
        return ("T1", "hermes_retry", "4.4", {"blocks": []}, "5.5", CHAT, "pedro", "U1")

    a._begin_interaction = begin
    a._finalize_interactive_message = AsyncMock()
    await a._handle_retry_action(AsyncMock(), {}, {})
    a.handle_message.assert_awaited_once_with(event)
    await a._handle_retry_action(AsyncMock(), {}, {})  # second click is a no-op
    assert a.handle_message.await_count == 1
