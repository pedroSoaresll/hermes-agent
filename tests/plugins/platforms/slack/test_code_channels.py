"""Code channels (conversations.info ``record_channel``): free-response, one flat session and flat replies."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent import barx_code_channels
from gateway.config import PlatformConfig
from gateway.session import build_session_key
from plugins.platforms.slack.adapter import SlackAdapter

CODE, OTHER, TS, ROOT = "C_CODE", "C_OTHER", "1700000000.000100", "1699999999.000001"
ORIGIN = "agent:main:slack:group:T1:C_HOME:1700000000.000001"


def _info():
    """conversations.info: only CODE carries an agent_channel record."""
    async def call(channel):
        properties = {"record_channel": {"record_type": "agent_channel", "record_id": f"AC:1:2:{ORIGIN}"}}
        return {"ok": True, "channel": {"id": channel, "name": "n", "creator": "U_BOT", "context_team_id": "T1",
                                        "properties": properties if channel == CODE else {}}}
    return AsyncMock(side_effect=call)


@pytest.fixture(autouse=True)
def _empty_cache():
    barx_code_channels.clear()
    yield
    barx_code_channels.clear()


def _client():
    client = AsyncMock()
    client.users_info = AsyncMock(return_value={"user": {"is_bot": False, "profile": {"display_name": "Founder"}}})
    client.conversations_info = _info()
    client.conversations_replies = AsyncMock(return_value={"messages": []})
    client.chat_postMessage = AsyncMock(return_value={"ok": True, "ts": "1700000001.000000"})
    return client


@pytest.fixture()
def adapter():
    a = SlackAdapter(PlatformConfig(
        enabled=True, token="***", extra={"require_mention": True, "thread_require_mention": False}))
    a._app = MagicMock()
    a._app.client = _client()
    a._bot_user_id = "U_BOT"
    a._running = True
    a.handle_message = AsyncMock()
    return a


async def _deliver(adapter, channel=CODE, ts=TS, thread_ts=None, channel_type="group", team="T1"):
    event = {"type": "message", "channel": channel, "channel_type": channel_type, "user": "U_USER",
             "text": "ship it", "ts": ts, "team": team, "client_msg_id": ts}
    if thread_ts:
        event["thread_ts"] = thread_ts
    adapter.handle_message.reset_mock()
    await adapter._handle_slack_message(event)
    call = adapter.handle_message.await_args
    return call.args[0] if call else None


async def _learn(adapter):
    """Outbound tests: both channels are known from earlier inbound messages."""
    await _deliver(adapter)
    await _deliver(adapter, channel=OTHER, ts="1700000000.000200")


# -- detection ----------------------------------------------------------------------------------

def _channel(record_id, creator="U_BOT", team="T1"):
    return {"creator": creator, "context_team_id": team, "properties": {"record_channel": {
        "record_type": "agent_channel", "record_id": record_id}}}


@pytest.mark.parametrize("record_id,origin", [
    ("AC:1:2:jira:OPS-52", "jira:OPS-52"),
    (f"AC:1:2:{ORIGIN}", ORIGIN),
    ("AC:1:2:card:t_1", None),
    ("AC:1:2:agent:main:telegram:dm:1", None),
    ("AC:1:2:", None),
    ("AC:1", None),
    ("XX:1:2:jira:OPS-52", None),
])
def test_origin_comes_from_a_trusted_session_id_only(record_id, origin):
    barx_code_channels.remember(CODE, _channel(record_id), "U_BOT")
    assert barx_code_channels.is_code_channel(CODE)
    assert barx_code_channels.is_code_channel(f"{CODE}:{ROOT}")
    assert barx_code_channels.origin_key(CODE) == origin


@pytest.mark.parametrize("record_id,creator,team,own", [
    ("AC:1:2:jira:OPS-52", "U_OTHER_APP", "T1", "U_BOT"),
    ("AC:1:2:jira:OPS-52", None, "T1", ""),
    (f"AC:1:2:{ORIGIN}", "U_BOT", "T2", "U_BOT"),
])
def test_foreign_channel_or_workspace_cannot_pick_the_session(record_id, creator, team, own):
    barx_code_channels.remember(CODE, _channel(record_id, creator, team), own)
    assert barx_code_channels.is_code_channel(CODE)
    assert barx_code_channels.origin_key(CODE) is None


@pytest.mark.parametrize("channel", [
    {}, {"properties": None}, {"properties": {"record_channel": "x"}},
    {"properties": {"record_channel": {"record_type": "list", "record_id": "AC:1:2:jira:OPS-1"}}},
])
def test_other_channels_are_not_code_channels(channel):
    barx_code_channels.remember(CODE, channel, "U_BOT")
    assert not barx_code_channels.is_code_channel(CODE)
    assert barx_code_channels.origin_key(CODE) is None


@pytest.mark.asyncio
async def test_positive_is_cached_for_the_process_and_negative_briefly(adapter, monkeypatch):
    now = [0.0]
    monkeypatch.setattr(barx_code_channels, "_now", lambda: now[0])
    info = adapter._app.client.conversations_info

    def asked(channel):
        return sum(c.kwargs["channel"] == channel for c in info.await_args_list)

    for when, negative_lookups in [(0.0, 1), (599.0, 1), (601.0, 2)]:
        now[0] = when
        await adapter._refresh_code_channel(OTHER, "T1")
        await adapter._refresh_code_channel(CODE, "T1")
        assert (asked(OTHER), asked(CODE)) == (negative_lookups, 1), when


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [RuntimeError("ratelimited"), {"ok": False, "error": "missing_scope"}])
async def test_api_failure_keeps_the_mention_gate_and_is_not_cached(adapter, failure):
    adapter._app.client.conversations_info = AsyncMock(side_effect=[failure, failure])
    assert await _deliver(adapter) is None
    assert await _deliver(adapter, ts="1700000002.000100") is None
    assert adapter._app.client.conversations_info.await_count == 2
    adapter._app.client.conversations_info = _info()
    assert await _deliver(adapter, ts="1700000003.000100") is not None


@pytest.mark.asyncio
async def test_lookup_uses_the_workspace_client(adapter):
    adapter._team_clients = {"T2": _client()}
    assert await _deliver(adapter, team="T2") is not None
    adapter._app.client.conversations_info.assert_not_called()
    adapter._team_clients["T2"].conversations_info.assert_any_await(channel=CODE)


@pytest.mark.asyncio
async def test_dms_are_never_looked_up(adapter):
    adapter._resolve_channel_name = AsyncMock(return_value="dm")
    await _deliver(adapter, channel="D_ONE", channel_type="im")
    await _deliver(adapter, channel="G_MPIM", channel_type="mpim", ts="1700000002.000100")
    adapter._app.client.conversations_info.assert_not_called()


@pytest.mark.asyncio
async def test_unauthorized_sender_is_dropped_without_a_lookup(adapter):
    adapter._early_reject_unauthorized = lambda *a, **k: True
    assert await _deliver(adapter) is None
    adapter._app.client.conversations_info.assert_not_called()


# -- inbound ------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_unmentioned_top_level_messages_share_one_channel_session(adapter):
    first = await _deliver(adapter)
    second = await _deliver(adapter, ts="1700000002.000100")
    assert first.source.thread_id is None
    assert first.reply_to_message_id is None
    assert build_session_key(first.source) == build_session_key(second.source)
    assert build_session_key(first.source) == f"agent:main:slack:group:T1:{CODE}"


@pytest.mark.asyncio
async def test_normal_channel_still_needs_a_mention(adapter):
    assert await _deliver(adapter, channel=OTHER) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["require_mention_channels", "ignored_channels"])
async def test_stronger_channel_gates_still_win(adapter, key):
    adapter.config.extra[key] = [CODE]
    assert await _deliver(adapter) is None


@pytest.mark.asyncio
async def test_real_thread_reply_keeps_its_thread(adapter):
    event = await _deliver(adapter, thread_ts=ROOT)
    assert event.source.thread_id == ROOT


@pytest.mark.asyncio
async def test_slash_command_addresses_the_channel_session(adapter):
    flat = await _deliver(adapter)
    adapter.handle_message.reset_mock()
    await adapter._handle_slash_command(
        {"command": "/stop", "text": "", "user_id": "U_USER", "channel_id": CODE, "team_id": "T1"})
    slash = adapter.handle_message.await_args.args[0]
    assert build_session_key(slash.source) == build_session_key(flat.source)


# -- outbound -----------------------------------------------------------------------------------

def _posted(adapter):
    return adapter._app.client.chat_postMessage.await_args.kwargs


@pytest.mark.asyncio
async def test_final_reply_is_top_level_only_in_code_channels(adapter):
    await _learn(adapter)
    await adapter.send(CODE, "done", reply_to=TS)
    assert "thread_ts" not in _posted(adapter)
    await adapter.send(OTHER, "done", reply_to=TS)
    assert _posted(adapter)["thread_ts"] == TS


@pytest.mark.asyncio
async def test_thread_replies_stay_in_their_thread(adapter):
    await _learn(adapter)
    await adapter.send(CODE, "done", reply_to=TS, metadata={"thread_id": ROOT})
    assert _posted(adapter)["thread_ts"] == ROOT


def test_streams_and_task_cards_have_no_synthetic_thread(adapter):
    asyncio.run(_learn(adapter))
    md = {"message_id": TS, "slack_team_id": "T1"}
    assert adapter._stream_key(CODE, md) is None
    assert adapter.supports_draft_streaming(chat_id=CODE, metadata=md) is False
    assert adapter.native_task_card_destination_supported(CODE, reply_to=None, metadata=md) is False
    # A real thread keeps native streaming.
    assert adapter.supports_draft_streaming(chat_id=CODE, metadata={"thread_id": ROOT}) is True
    assert adapter.supports_draft_streaming(chat_id=OTHER, metadata=md) is True


@pytest.mark.parametrize("chat_id,thread_id", [(CODE, None), (OTHER, TS)])
def test_progress_lane_does_not_synthesise_a_thread(adapter, chat_id, thread_id):
    from gateway.run_turn import GatewayTurnMixin

    asyncio.run(_learn(adapter))
    runner = MagicMock()
    runner._delivery_adapter_for.return_value = adapter
    source = adapter.build_source(chat_id=chat_id, chat_type="group", user_id="U_USER", scope_id="T1")
    runner._thread_metadata_for_progress = lambda src, event_id, thread, relay: (
        {"thread_id": thread} if thread else None)
    progress, _reply_to, status = GatewayTurnMixin._run_agent_progress_threading(runner, source, TS, False)
    assert (status or {}).get("thread_id") == thread_id
    assert (progress or {}).get("thread_id") == thread_id


@pytest.mark.asyncio
async def test_streamed_answer_is_edited_in_place_at_top_level(adapter):
    from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig

    await _learn(adapter)
    adapter._app.client.chat_update = AsyncMock(return_value={"ok": True, "ts": "1700000001.000000"})
    consumer = GatewayStreamConsumer(
        adapter, CODE, StreamConsumerConfig(transport="auto", edit_interval=0.01, buffer_threshold=1),
        initial_reply_to_id=TS)
    consumer.on_delta("Working on it. ")
    task = asyncio.create_task(consumer.run())
    await asyncio.sleep(0.1)
    consumer.on_delta("Done, the change is committed.")
    consumer.finish()
    await asyncio.wait_for(task, 5)

    adapter._app.client.chat_startStream.assert_not_called()
    adapter._app.client.chat_postMessage.assert_awaited_once()
    assert "thread_ts" not in _posted(adapter)
    assert "committed" in adapter._app.client.chat_update.await_args.kwargs["text"]


# -- restart ------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_startup_resume_learns_the_code_channel_before_the_turn_runs(adapter):
    """Auto-resume builds its event from the stored source, so the Slack inbound handler never fills the cache."""
    from gateway.platforms.base import MessageEvent
    from gateway.run_startup import GatewayStartupMixin
    from gateway.session import SessionSource

    stored = (await _deliver(adapter)).source.to_dict()
    barx_code_channels.clear()  # the restart
    del adapter.handle_message  # the real dispatch from here on
    seen = []

    async def handler(event):
        seen.append(barx_code_channels.origin_key(event.source.chat_id))

    adapter.set_message_handler(handler)
    source = SessionSource.from_dict(stored)
    event = MessageEvent(text="", source=source, internal=True)
    await GatewayStartupMixin._run_startup_resume_event(
        MagicMock(), adapter, event, build_session_key(source))
    assert seen == [ORIGIN]
