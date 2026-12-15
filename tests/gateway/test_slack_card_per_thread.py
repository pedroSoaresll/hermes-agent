"""One Slack task card per thread: a later run in the same thread edits that card in place.

The card is keyed by (team, channel, thread_ts). The first run starts it with chat.startStream.
When that run stops, the card keeps its ts, and the next run publishes with chat.update on that ts
instead of starting a new card.
"""

from unittest.mock import MagicMock

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.slack.adapter import SlackAdapter


class _Client:
    """Records every api_call. chat.startStream returns a new card ts each time."""

    def __init__(self):
        self.calls = []
        self.starts = 0

    async def api_call(self, method, *, json=None, **_):
        self.calls.append((method, dict(json or {})))
        if method == "chat.startStream":
            self.starts += 1
            return {"ok": True, "ts": f"card-{self.starts}"}
        return {"ok": True}

    def methods(self):
        return [method for method, _ in self.calls]


def _adapter():
    adapter = SlackAdapter(PlatformConfig(
        enabled=True, token="xoxb-fake", extra={"native_task_cards": "true"}))
    adapter._app = MagicMock()
    client = _Client()
    adapter._get_client = MagicMock(return_value=client)
    return adapter, client


META = {"thread_id": "111.000", "slack_team_id": "T1"}
RUNNING = [{"id": "call-1", "title": "Searching the web", "status": "in_progress"}]
READING = [{"id": "call-2", "title": "Reading file", "status": "in_progress"}]


@pytest.mark.asyncio
async def test_second_run_in_thread_edits_the_existing_card_and_starts_no_stream():
    adapter, client = _adapter()
    first = await adapter.send_native_task_card_progress(
        "C1", RUNNING, metadata=META, fallback_text="Plan\nSearching the web")
    await adapter.stop_native_task_card_progress("C1", metadata=META)

    first_run_calls = len(client.calls)
    second = await adapter.send_native_task_card_progress(
        "C1", READING, metadata=META, fallback_text="Plan\nReading file")
    await adapter.stop_native_task_card_progress("C1", metadata=META)

    assert first.success and second.success
    assert first.message_id == "card-1"
    assert second.message_id == "card-1"
    second_run = client.calls[first_run_calls:]
    assert "chat.startStream" not in [method for method, _ in second_run]
    assert ("chat.update", {"channel": "C1", "ts": "card-1", "text": "Plan\nReading file"}) in second_run
    assert client.starts == 1


@pytest.mark.asyncio
async def test_overlapping_run_on_a_streaming_card_edits_the_same_ts():
    adapter, client = _adapter()
    first = await adapter.send_native_task_card_progress("C1", RUNNING, metadata=META)
    second = await adapter.send_native_task_card_progress("C1", READING, metadata=META)
    await adapter.stop_native_task_card_progress("C1", metadata=META)

    assert first.message_id == second.message_id == "card-1"
    assert client.starts == 1
