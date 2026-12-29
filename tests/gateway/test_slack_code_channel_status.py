"""Code channels are flat: the session status is channel-level (no thread_ts), and the stop button stops the whole
channel, including a Jira poller run (docs.slack.dev agents.sessions.setStatus, agent_session_stopped)."""

import asyncio
import fcntl
import hashlib
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent import barx_code_channels
from gateway.config import PlatformConfig
from gateway.platforms.base import MessageEvent
from gateway.session import build_session_key
from plugins.platforms.slack import adapter as adapter_module
from tests.gateway.test_slack import SlackAdapter, _slack_mod

CODE, OTHER, TS = "C_CODE", "C_OTHER", "1700000000.000100"
SLACK_ORIGIN = "agent:main:slack:group:T1:C_HOME:1700000000.000001"
BASE = f"agent:barx:slack:group:T1:{CODE}"


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    (tmp_path / "registry").mkdir()
    (tmp_path / "locks").mkdir()
    for var in ("SLACK_ALLOWED_USERS", "SLACK_ALLOW_ALL_USERS", "GATEWAY_ALLOW_ALL_USERS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("GATEWAY_ALLOWED_USERS", "U_FOUNDER")
    # The module the adapter class really reads its globals from.
    for module in (_slack_mod, adapter_module):
        monkeypatch.setattr(module, "_AGENT_SESSIONS_SUPPORTED", True)
        monkeypatch.setattr(module, "_CODE_CHANNEL_REGISTRY", str(tmp_path / "registry"), raising=False)
        monkeypatch.setattr(module, "_BARX_AGENT_LOCKS_DIR", str(tmp_path / "locks"), raising=False)
    barx_code_channels.clear()
    yield
    barx_code_channels.clear()


def _channel(origin):
    properties = {"record_channel": {"record_type": "agent_channel", "record_id": f"AC:1:2:{origin}"}}
    return {"creator": "U_BOT", "context_team_id": "T1", "properties": properties}


def _adapter(origin=SLACK_ORIGIN):
    """CODE is a code channel as conversations.info reports it; every other channel is not."""
    async def info(channel):
        return {"ok": True, "channel": _channel(origin) if channel == CODE else {"properties": {}}}

    a = SlackAdapter(PlatformConfig(enabled=True, token="***"))
    a._app = MagicMock()
    a._app.client = AsyncMock()
    a._app.client.conversations_info = AsyncMock(side_effect=info)
    a._app.client.agents_sessions_setStatus = AsyncMock(return_value={"ok": True})
    a._bot_user_id = "U_BOT"
    return a


def _statuses(a):
    return [c.kwargs for c in a._app.client.agents_sessions_setStatus.await_args_list]


def _event(channel=CODE, user="U_FOUNDER", **extra):
    return {"type": "agent_session_stopped", "channel": channel, "user": user,
            "event_ts": "1700000001.000000", "streaming_message_ts": [], **extra}


class _Runner:
    """Runner keys carry a profile namespace and, for a flat channel session, end at the channel id."""

    def __init__(self, *running):
        self._running_agents = {key: object() for key in running}
        self.interrupted = []

    def _session_key_for_source(self, source):
        return ":".join(p for p in ("agent:barx:slack", source.chat_type, source.scope_id, source.chat_id,
                                    source.thread_id) if p)

    async def _interrupt_and_clear_session(self, key, source, **kw):
        self.interrupted.append((key, source, kw))


# -- status -------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_processing_and_active_are_sent_without_a_thread():
    a = _adapter()
    clock = [1000.0]
    a._status_clock = lambda: clock[0]
    for _ in range(3):
        await a.send_typing(CODE)
    assert _statuses(a) == [{"channel_id": CODE, "status": "processing"}]
    clock[0] += a._PROCESSING_REFRESH_SECONDS + 1
    await a.send_typing(CODE)
    await a.stop_typing(CODE)
    assert _statuses(a)[1:] == [{"channel_id": CODE, "status": "processing"}, {"channel_id": CODE, "status": "active"}]
    assert not a._active_status_threads


@pytest.mark.asyncio
async def test_a_thread_reply_in_a_code_channel_drives_the_channel_status():
    a = _adapter()
    await a._refresh_code_channel(CODE, "T1")
    await a.send_typing(CODE, metadata={"thread_id": TS})
    await a.stop_typing(CODE, metadata={"thread_id": TS})
    assert [s["status"] for s in _statuses(a)] == ["processing", "active"]
    assert all("thread_ts" not in s for s in _statuses(a))


@pytest.mark.asyncio
async def test_flat_message_in_a_normal_channel_still_has_no_status():
    a = _adapter()
    await a.send_typing(OTHER)
    await a.stop_typing(OTHER)
    assert _statuses(a) == []


@pytest.mark.asyncio
async def test_a_rejected_active_is_not_retried_over_a_new_turn():
    a = _adapter()
    a._app.client.agents_sessions_setStatus = AsyncMock(side_effect=[RuntimeError("no"), {"ok": True}, {"ok": True}])
    a._retry_delay_from = lambda exc: 0.01
    await a._refresh_code_channel(CODE, "T1")
    await a.stop_typing(CODE)
    await a.send_typing(CODE)
    await asyncio.sleep(0.05)
    assert [s["status"] for s in _statuses(a)] == ["active", "processing"]


@pytest.mark.asyncio
async def test_waiting_on_the_user_suspends_and_the_answer_resumes():
    a = _adapter()
    await a._refresh_code_channel(CODE, "T1")  # as the inbound handler does before a turn
    await a.send_typing(CODE, metadata={"thread_id": TS})
    await a._suspend_status(CODE, {"thread_id": TS})
    a._resume_status(CODE, TS)
    await a.send_typing(CODE)
    assert [s["status"] for s in _statuses(a)][-2:] == ["suspended", "processing"]


@pytest.mark.asyncio
async def test_sealing_a_thread_stream_makes_the_channel_send_processing_again():
    a = _adapter()
    await a._refresh_code_channel(CODE, "T1")
    await a.send_typing(CODE)
    a._app.client.chat_stopStream = AsyncMock(return_value={"ok": True})
    await a._seal_stream(("T1", CODE, TS), {"ts": TS, "sent": "x"})
    await a.send_typing(CODE)
    assert [s["status"] for s in _statuses(a)] == ["processing", "processing"]


@pytest.mark.asyncio
async def test_a_real_flat_turn_ends_on_active_and_interim_posts_keep_processing():
    """Through the base message pipeline: interim posts leave the status alone, the turn's end clears it."""
    a = _adapter()
    a._app.client.chat_postMessage = AsyncMock(return_value={"ok": True, "ts": "1700000001.000000"})
    await a._refresh_code_channel(CODE, "T1")
    source = a.build_source(chat_id=CODE, chat_type="group", user_id="U_FOUNDER", thread_id=None, scope_id="T1")
    source.shared_session = True
    mid_turn = []

    async def handler(event):
        await asyncio.sleep(0.1)  # the first keep-typing tick
        await a.send(CODE, "still working", metadata={"_interim_send": True})
        mid_turn.extend(s["status"] for s in _statuses(a))
        return "done"

    a.set_message_handler(handler)
    await a.handle_message(MessageEvent(text="hi", source=source, message_id=TS))
    for _ in range(100):
        await asyncio.sleep(0.05)
        if not a._active_sessions:
            break
    assert mid_turn == ["processing"]
    assert _statuses(a)[-1] == {"channel_id": CODE, "status": "active"}
    assert all("thread_ts" not in s for s in _statuses(a))


@pytest.mark.asyncio
async def test_a_thread_stop_leaves_a_running_channel_session_able_to_show_processing_again():
    a = _adapter()
    a.gateway_runner = _Runner()
    await a.send_typing(CODE)
    await a._handle_agent_session_stopped(_event(thread_ts=TS), body={"team_id": "T1"})
    await a.send_typing(CODE)  # the still-running session's next tick
    assert [s["status"] for s in _statuses(a)] == ["processing", "active", "processing"]


# -- stop ---------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_stop_interrupts_the_channel_session_and_its_threads_only():
    running = [BASE, f"{BASE}:{TS}", f"{BASE}:{TS}:U_X", f"{BASE}X", f"{BASE}X:{TS}", f"{BASE}:U_X",
               f"agent:barx:slack:group:T1:{OTHER}:{TS}", f"agent:barx:slack:group:T2:{CODE}"]
    a = _adapter()
    a.gateway_runner = runner = _Runner(*running)
    await a._handle_agent_session_stopped(_event(), body={"team_id": "T1"})
    assert sorted(k for k, _s, _kw in runner.interrupted) == [BASE, f"{BASE}:{TS}", f"{BASE}:{TS}:U_X"]
    assert {s.thread_id for _k, s, _kw in runner.interrupted} == {None, TS}
    assert all(kw["invalidation_reason"] == "agent_session_stopped" for _k, _s, kw in runner.interrupted)
    a._app.client.chat_postMessage.assert_awaited_once_with(channel=CODE, text="Stopped.")
    assert _statuses(a) == [{"channel_id": CODE, "status": "active"}]


@pytest.mark.asyncio
async def test_stop_key_equals_the_inbound_flat_message_key():
    a = _adapter()
    await a._refresh_code_channel(CODE, "T1")
    source = a.build_source(chat_id=CODE, chat_type="group", user_id="U_SOMEONE", thread_id=None, scope_id="T1")
    source.shared_session = True  # as _build_message_event does for a code channel
    key = a._event_session_key(MessageEvent(text="hi", source=source))
    assert key == build_session_key(source)
    a.gateway_runner = runner = _Runner(key)
    await a._handle_agent_session_stopped(_event(), body={"team_id": "T1"})
    assert [k for k, _s, _kw in runner.interrupted] == [key]


@pytest.mark.asyncio
async def test_stop_with_nothing_running_only_sets_active():
    a = _adapter()
    a.gateway_runner = _Runner()
    await a._handle_agent_session_stopped(_event(), body={"team_id": "T1"})
    a._app.client.chat_postMessage.assert_not_awaited()
    assert _statuses(a) == [{"channel_id": CODE, "status": "active"}]


@pytest.mark.asyncio
async def test_stop_without_a_thread_in_a_normal_channel_is_ignored():
    a = _adapter()
    a.gateway_runner = runner = _Runner(f"agent:barx:slack:group:T1:{OTHER}")
    await a._handle_agent_session_stopped(_event(OTHER), body={"team_id": "T1"})
    assert runner.interrupted == [] and _statuses(a) == []


# The contract the Jira poller and `barx-slack session stop` share: <registry>/<sha256(session)>.stop, and the
# run is alive while barx-agent holds <locks>/<sha256(session)[:24]>.lock.
MARKER = hashlib.sha256(b"jira:OPS-52").hexdigest() + ".stop"


def _run_lock(tmp_path):
    fh = open(tmp_path / "locks" / (hashlib.sha256(b"jira:OPS-52").hexdigest()[:24] + ".lock"), "w")
    fcntl.flock(fh, fcntl.LOCK_EX)
    return fh


@pytest.mark.asyncio
async def test_stop_asks_the_live_jira_poller_run_to_stop(tmp_path, caplog):
    a = _adapter("jira:OPS-52")
    a.gateway_runner = _Runner()
    with _run_lock(tmp_path):
        await a._handle_agent_session_stopped(_event(), body={"team_id": "T1"})
    assert [p.name for p in (tmp_path / "registry").iterdir()] == [MARKER]
    a._app.client.chat_postMessage.assert_awaited_once_with(channel=CODE, text="Stop requested.")
    assert "found no running turn" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("lock_file_left", [False, True])
async def test_stop_with_no_live_poller_run_does_not_claim_anything_stopped(lock_file_left, tmp_path, caplog):
    if lock_file_left:
        _run_lock(tmp_path).close()
    a = _adapter("jira:OPS-52")
    a.gateway_runner = _Runner()
    await a._handle_agent_session_stopped(_event(), body={"team_id": "T1"})
    # Still written: the poller may be between claiming the card and starting the run; it drops stale ones.
    assert [p.name for p in (tmp_path / "registry").iterdir()] == [MARKER]
    a._app.client.chat_postMessage.assert_not_awaited()
    assert "found no running turn" in caplog.text
    assert _statuses(a) == [{"channel_id": CODE, "status": "active"}]


@pytest.mark.asyncio
async def test_a_stopped_gateway_turn_in_a_card_channel_with_no_poller_run_says_stopped(tmp_path):
    a = _adapter("jira:OPS-52")
    a.gateway_runner = _Runner(BASE)
    await a._handle_agent_session_stopped(_event(), body={"team_id": "T1"})
    a._app.client.chat_postMessage.assert_awaited_once_with(channel=CODE, text="Stopped.")


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", ["jira:../../etc/x", "jira:OPS-1/../x", "jira:ops-1", "jira:", SLACK_ORIGIN])
async def test_only_a_well_formed_jira_key_writes_a_marker(origin, tmp_path):
    a = _adapter(origin)
    a.gateway_runner = _Runner()
    await a._handle_agent_session_stopped(_event(), body={"team_id": "T1"})
    assert list((tmp_path / "registry").iterdir()) == []
    a._app.client.chat_postMessage.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_marker_that_cannot_be_written_is_not_reported_as_requested(tmp_path, monkeypatch):
    missing = tmp_path / "absent"  # never created here: barx-slack owns the registry and its mode
    for module in (_slack_mod, adapter_module):
        monkeypatch.setattr(module, "_CODE_CHANNEL_REGISTRY", str(missing))
    a = _adapter("jira:OPS-52")
    a.gateway_runner = _Runner()
    with _run_lock(tmp_path):
        await a._handle_agent_session_stopped(_event(), body={"team_id": "T1"})
    assert not missing.exists()
    a._app.client.chat_postMessage.assert_not_awaited()
    assert _statuses(a) == [{"channel_id": CODE, "status": "active"}]


@pytest.mark.asyncio
async def test_unauthorized_stop_writes_nothing(tmp_path):
    a = _adapter("jira:OPS-52")
    a.gateway_runner = runner = _Runner(BASE)
    await a._handle_agent_session_stopped(_event(user="U_OTHER"), body={"team_id": "T1"})
    assert runner.interrupted == [] and _statuses(a) == [] and list((tmp_path / "registry").iterdir()) == []
    a._app.client.chat_postMessage.assert_not_awaited()
    a._app.client.conversations_info.assert_not_awaited()


# -- title --------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_code_channel_title_is_recorded_without_a_thread_and_writes_nothing():
    a = _adapter()
    for channel in (CODE, OTHER):
        await a._handle_agent_session_title_changed(
            {"channel": channel, "title": "Fix login", "user": "U_FOUNDER"}, body={"team_id": "T1"})
    assert a._agent_session_titles == {(CODE, ""): "Fix login"}
    a._app.client.chat_postMessage.assert_not_awaited()
    assert _statuses(a) == []
