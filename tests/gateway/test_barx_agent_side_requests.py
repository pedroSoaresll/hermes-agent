"""A message sent while a Slack thread's Barx agent turn runs is offered to a fork of the session (``barx-agent side``):
taken, it never becomes a turn of its own; anything else queues it as before."""
from __future__ import annotations

import asyncio
import json
import sys
import textwrap
from dataclasses import replace
from types import SimpleNamespace

import pytest

from agent import barx_agent_runtime as rt
from agent import barx_code_channels
from gateway.config import Platform
from gateway.platforms.event import MessageEvent, MessageType
from tests.gateway.test_authority_busy_preempt_parity import _setup

FAKE = textwrap.dedent('''
    import json, sys, time
    log, code = sys.argv[1], int(sys.argv[2])
    open(log, "a").write(json.dumps({"argv": sys.argv[3:], "stdin": sys.stdin.read()}) + "\\n")
    time.sleep(30 if code == 99 else 0)
    sys.exit(code)
''')


async def _thread(tmp_path, monkeypatch, code, mode="queue", on=True):
    """A Slack thread with a running turn, and a barx-agent that ends every offer with ``code``."""
    runner, authority, source, agent, _sent, _turn = await _setup(tmp_path, monkeypatch, mode)
    script, log = tmp_path / "fake.py", tmp_path / "offers"
    script.write_text(FAKE)
    monkeypatch.setattr(rt, "_command", lambda: [sys.executable, str(script), str(log), str(code)])
    monkeypatch.setattr(rt, "_agent_cfg", lambda: {"runtime": rt.RUNTIME, "barx_agent": {"side_requests": on}})
    source = replace(source, platform=Platform.SLACK, chat_id="C1", thread_id="17.1", user_id="U1", user_name="Pedro", chat_type="group")
    key = runner._session_key_for_source(source)
    runner._session_state(key).turn.agent = agent
    monkeypatch.setattr(runner, "_delivery_adapter_for", lambda _source: SimpleNamespace(_pending_messages={}))
    monkeypatch.setattr(runner, "_effective_busy_text_mode", lambda _source: "queue")
    monkeypatch.setattr(runner, "_is_user_authorized_for_source", lambda *a, **k: True)

    def offers():
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    return SimpleNamespace(runner=runner, authority=authority, source=source, key=key, agent=agent, offers=offers)


def _message(thread, text="please draw the architecture", **fields):
    return MessageEvent(text=text, source=thread.source, message_id="18.1", **fields)


@pytest.mark.asyncio
@pytest.mark.parametrize("code, taken", [(0, True), (10, False), (2, False), (1, False)])
async def test_only_exit_zero_takes_the_message(tmp_path, monkeypatch, code, taken):
    thread = await _thread(tmp_path, monkeypatch, code)
    try:
        assert await thread.runner._hm_busy_preempt(_message(thread), thread.source, thread.key) is taken
        assert await thread.runner._handle_active_session_busy_message(_message(thread), thread.key) is taken  # the in-process path
        assert len(thread.offers()) == 2
        offer = thread.offers()[0]
        assert offer["argv"] == ["side", "--key", thread.key]
        assert offer["stdin"].endswith("please draw the architecture")
        assert thread.agent.interrupts == [] and thread.agent.steers == []  # the turn goes on
    finally:
        thread.runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_taken_message_is_not_admitted_and_a_refused_one_is(tmp_path, monkeypatch):
    from gateway import session_ingress
    admitted = []

    async def admit(_authority, event):
        admitted.append(event.text)

    monkeypatch.setattr(session_ingress, "admit_message", admit)
    for code, queued in ((0, []), (10, ["please draw the architecture"])):
        folder = tmp_path / str(code)
        folder.mkdir()
        thread = await _thread(folder, monkeypatch, code)
        try:
            assert await thread.runner._hm_admit_to_fifo(
                thread.authority, _message(thread), thread.source, thread.key, True) == (True, None)
            assert admitted == queued
        finally:
            thread.runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_what_is_never_offered(tmp_path, monkeypatch):
    thread = await _thread(tmp_path, monkeypatch, 0)
    offer = thread.runner._barx_side_answers
    try:
        assert await offer(_message(thread), thread.key, "queue", thread.agent) is True
        for event, mode, agent in (
            (_message(thread, "/stop"), "queue", thread.agent), (_message(thread, "  "), "queue", thread.agent),
            (_message(thread), "steer", thread.agent), (_message(thread), "interrupt", thread.agent), (_message(thread), "queue", None),
            (_message(thread, message_type=MessageType.PHOTO, media_urls=["/a.png"], media_types=["image/png"]), "queue", thread.agent),
            (_message(thread, internal=True), "queue", thread.agent),
        ):
            assert await offer(event, thread.key, mode, agent) is False
        bot, other = _message(thread), _message(thread)
        bot.source, other.source = replace(thread.source, is_bot=True), replace(thread.source, platform=Platform.WHATSAPP)
        assert await offer(bot, thread.key, "queue", thread.agent) is False
        assert await offer(other, thread.key, "queue", thread.agent) is False
        monkeypatch.setattr(rt, "_agent_cfg", lambda: {"runtime": rt.RUNTIME, "barx_agent": {}})
        assert await offer(_message(thread), thread.key, "queue", thread.agent) is False
        assert len(thread.offers()) == 1
    finally:
        thread.runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_code_channel_asks_its_origin_and_gets_the_answer_itself(tmp_path, monkeypatch):
    thread = await _thread(tmp_path, monkeypatch, 0)
    try:
        monkeypatch.setattr(barx_code_channels, "origin_key", lambda chat_id: "agent:main:slack:group:T1:C9:1.1" if chat_id == "C1" else None)
        assert await thread.runner._hm_busy_preempt(_message(thread), thread.source, thread.key) is True
        assert thread.offers()[0]["argv"] == ["side", "--key", "agent:main:slack:group:T1:C9:1.1", "--place", thread.key]
    finally:
        thread.runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_an_offer_that_hangs_or_cannot_start_queues_the_message(tmp_path, monkeypatch):
    thread = await _thread(tmp_path, monkeypatch, 99)
    try:
        monkeypatch.setattr(rt, "_SIDE_TIMEOUT_S", 1.0)
        assert await asyncio.wait_for(thread.runner._hm_busy_preempt(_message(thread), thread.source, thread.key), 10) is False
        monkeypatch.setattr(rt, "_command", lambda: [str(tmp_path / "missing")])
        assert await thread.runner._hm_busy_preempt(_message(thread), thread.source, thread.key) is False
    finally:
        thread.runner.session_store.close_all_db_handles()
