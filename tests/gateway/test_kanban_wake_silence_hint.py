"""A no-op kanban wake can end ``[SILENT]`` and post nothing on a Slack DM."""

from datetime import datetime
from unittest.mock import AsyncMock, MagicMock

import pytest

import gateway.run as gateway_run
from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent
from gateway.session import SessionEntry, SessionSource
from gateway.wake import deliver_wake

SESSION_KEY = "agent:main:slack:dm:D1"


def _source():
    return SessionSource(platform=Platform.SLACK, chat_id="D1", chat_type="dm", user_id="U1")


class _PushAdapter:
    """Push-capable adapter with no gateway_runner: deliver_wake takes the synthetic-event path."""

    def __init__(self):
        self.send = AsyncMock()
        self.events = []

    async def handle_message(self, event):
        self.events.append(event)
        event._gateway_accepted = True


def _runner(monkeypatch, tmp_path):
    runner = gateway_run.GatewayRunner(GatewayConfig())
    runner.adapters = {}
    runner._running_agents = {}
    runner._pending_messages = {}
    runner._is_user_authorized = lambda _source: True
    runner._set_session_env = lambda _context: None
    runner._handle_active_session_busy_message = AsyncMock(return_value=False)
    runner._session_db = MagicMock()
    runner._recover_telegram_topic_thread_id = lambda _source: None
    runner._cache_session_source = lambda _key, _source: None
    runner._is_session_run_current = lambda _key, _gen: True
    runner._reply_anchor_for_event = lambda _event: None
    runner._get_guild_id = lambda _event: None
    runner._should_send_voice_reply = lambda *_a, **_kw: False
    runner.hooks = MagicMock()
    runner.hooks.emit = AsyncMock()
    runner.session_store = MagicMock()
    runner.session_store.get_or_create_session.return_value = SessionEntry(
        session_key=SESSION_KEY, session_id="sess-slack-dm",
        created_at=datetime.now(), updated_at=datetime.now(),
        platform=Platform.SLACK, chat_type="dm",
    )
    runner.session_store.load_transcript.return_value = []
    runner.session_store.append_to_transcript = MagicMock()
    runner.session_store.update_session = MagicMock()
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "fake"})
    monkeypatch.setattr("agent.model_metadata.get_model_context_length", lambda *_a, **_k: 100_000)
    runner._run_agent = AsyncMock(return_value={
        "final_response": "[SILENT]",
        "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "[SILENT]"}],
        "tools": [], "history_offset": 0, "last_prompt_tokens": 0, "api_calls": 1, "failed": False,
    })
    return runner


def test_wake_guidance_offers_silent_marker():
    from agent.i18n import t

    assert "[SILENT]" in t("gateway.kanban.wake.guidance", lang="en")


@pytest.mark.asyncio
async def test_slack_dm_kanban_wake_silent_final_sends_nothing(monkeypatch, tmp_path):  # guard
    adapter = _PushAdapter()
    await deliver_wake(adapter, text="kanban t_x: no change", source=_source())
    (event,) = adapter.events
    assert event.internal is True
    runner = _runner(monkeypatch, tmp_path)
    response = await runner._handle_message_with_agent(event, _source(), SESSION_KEY, 1)
    assert response == ""
    adapter.send.assert_not_called()


@pytest.mark.asyncio
async def test_slack_dm_human_silent_final_is_not_silent(monkeypatch, tmp_path):  # contrast
    runner = _runner(monkeypatch, tmp_path)
    human = MessageEvent(text="hi", source=_source(), message_id="m1", internal=False)
    response = await runner._handle_message_with_agent(human, _source(), SESSION_KEY, 1)
    assert response != ""
