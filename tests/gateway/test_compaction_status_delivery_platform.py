"""Routine compaction status never reaches a Slack chat."""

import pytest

from agent.compaction.conversation_compression import ROUTINE_COMPRESSION_STATUS_SAMPLES
from gateway.config import Platform
from gateway.run import _prepare_gateway_status_message


@pytest.mark.parametrize("message", ROUTINE_COMPRESSION_STATUS_SAMPLES)
@pytest.mark.parametrize("event_type", ["lifecycle", "compacting", "compacted"])
def test_slack_status_drops_every_routine_compaction_template(message, event_type):  # guard
    assert _prepare_gateway_status_message(Platform.SLACK, event_type, message, "dm") is None
