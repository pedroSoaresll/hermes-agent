"""A conflicting copy of a message whose turn is still running is not answered with "send it again".

2026-12-07: a Slack DM with a link was admitted; 4 s later a second event for the same ts (the unfurl) conflicted,
Hermes told the owner to resend, and the resend interrupted the turn that was answering the first copy.
"""
from types import SimpleNamespace

import pytest

from gateway import session_ingress
from persistence.authority.vocabulary import ADMITTED_REQUEST_CONFLICT
from persistence.core.errors import AuthorityRefusal


def _authority(running: set):
    async def admit_native(event):
        raise AuthorityRefusal('admission_conflict', **ADMITTED_REQUEST_CONFLICT)
    store = SimpleNamespace(_generate_session_key=lambda source: f"key:{source}")
    runner = SimpleNamespace(session_store=store, _running_agents={k: object() for k in running})
    return SimpleNamespace(admit_native=admit_native, runner=runner)


@pytest.mark.asyncio
async def test_conflict_is_silent_while_the_admitted_turn_runs():
    event = SimpleNamespace(source="dm-thread", message_id="1796603741.397729")
    assert await session_ingress.admit_message(_authority({"key:dm-thread"}), event) is None


@pytest.mark.asyncio
async def test_conflict_stays_visible_when_no_turn_runs():
    event = SimpleNamespace(source="dm-thread", message_id="1796603741.397729")
    reply = await session_ingress.admit_message(_authority({"key:other"}), event)
    assert reply == session_ingress.ALREADY_ADMITTED_REPLY
