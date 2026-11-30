"""Slack streams nothing before the final when the platform's streaming is off.

Pins the decision point, ``TurnRunner._setup_stream_consumer``: with the live display keys set, no
stream consumer exists, so no pre-final segment can be posted and then re-sent as the final.
"""

import copy
from types import SimpleNamespace

import pytest

from gateway import stream_consumer as stream_consumer_mod
from gateway.config import Platform, StreamingConfig
from gateway.display_config import resolve_display_setting
from gateway.run_turn_runner import TurnRunner


class _FakeConsumer:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.stream_deltas_enabled = True


@pytest.fixture(autouse=True)
def _patches(monkeypatch):
    monkeypatch.setattr(stream_consumer_mod, "GatewayStreamConsumer", _FakeConsumer)
    monkeypatch.setattr("gateway.run_turn_runner.stream_held", lambda: False)
    monkeypatch.setattr("gateway.run_turn_runner._finite_viewer_turn", lambda: False)


def _turn_runner(*, user_config, interim):
    adapter = SimpleNamespace(SUPPORTS_MESSAGE_EDITING=True, SUPPORTS_NATIVE_STREAMING=False)
    runner = SimpleNamespace(
        config=SimpleNamespace(streaming=StreamingConfig(enabled=True)),
        _delivery_adapter_for=lambda _source: adapter,
        _build_stream_consumer_config=lambda *_a, **_kw: (object(), None),
    )
    ctx = SimpleNamespace(
        mute_notification_reply=False,
        streaming_tts_consumer_holder=[None],
        stream_consumer_holder=[None],
        user_config=user_config,
        interim_assistant_messages_enabled=interim,
        scheduled_heartbeat=False,
        resolve_display_setting=resolve_display_setting,
        source=SimpleNamespace(platform=Platform.SLACK, chat_id="D1"),
        _status_thread_metadata=None,
        progress_queue=None,
        event_message_id=None,
        _run_still_current=lambda: True,
    )
    turn = object.__new__(TurnRunner)
    turn._runner = runner
    turn._ctx = ctx
    turn._approval_owner = None
    return turn


LIVE_DISPLAY = {"display": {"platforms": {"slack": {
    "interim_assistant_messages": False, "show_reasoning": False,
    "live_status": "verb", "streaming": False}}}}


def test_slack_turn_builds_no_stream_consumer_with_live_display():  # guard
    consumer, delta_cb, _interim_cb, want_interim = _turn_runner(
        user_config=LIVE_DISPLAY, interim=False)._setup_stream_consumer("slack")
    assert consumer is None and delta_cb is None and want_interim is False


@pytest.mark.xfail(
    strict=True,
    reason="needs display.platforms.slack.streaming: false; the slack streaming default is not "
    "merged into the effective config",
)
def test_slack_turn_builds_no_stream_consumer_without_platform_key():
    cfg = copy.deepcopy(LIVE_DISPLAY)
    del cfg["display"]["platforms"]["slack"]["streaming"]
    consumer, delta_cb, *_ = _turn_runner(user_config=cfg, interim=False)._setup_stream_consumer("slack")
    assert consumer is None and delta_cb is None
