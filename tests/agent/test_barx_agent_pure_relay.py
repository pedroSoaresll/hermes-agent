"""Pure relay: with agent.runtime: barx_agent Hermes' own model, goal judge, decomposer and slash layer stay out."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from agent import barx_agent_runtime as rt


@pytest.fixture
def relay(monkeypatch):
    monkeypatch.setattr(rt, "_agent_cfg", lambda: {"runtime": rt.RUNTIME})


@pytest.fixture
def off(monkeypatch):
    monkeypatch.setattr(rt, "_agent_cfg", lambda: {})


def test_relay_only_follows_runtime(relay):
    assert rt.relay_only()


def test_relay_only_off_by_default(off):
    assert not rt.relay_only()


def test_only_control_commands_are_hermes(relay):
    from hermes_cli.commands import is_gateway_known_command
    assert is_gateway_known_command("stop")
    assert is_gateway_known_command("new")
    for name in ("goal", "model", "help", "compress", "claude-code", "anything"):
        assert not is_gateway_known_command(name)


def test_commands_unchanged_when_not_relay(off):
    from hermes_cli.commands import is_gateway_known_command
    assert is_gateway_known_command("goal")


def test_goal_judge_never_runs(relay):
    from gateway.run_goals import GatewayGoalsMixin
    calls = []

    class Host(GatewayGoalsMixin):
        async def _post_turn_manager(self, *a, **k):
            calls.append(a)

    asyncio.run(Host()._post_turn_goal_continuation(session_entry=SimpleNamespace(), source=None, final_response="x"))
    assert calls == []


def test_kanban_triage_model_never_runs(relay):
    from gateway.kanban_watchers_dispatcher import _KanbanDispatcher
    assert _KanbanDispatcher.auto_decompose_tick(object.__new__(_KanbanDispatcher), 3) == 0


def test_skill_slash_rewrite_is_skipped(relay):
    from gateway.run_inbound import GatewayInboundMixin
    host = object.__new__(GatewayInboundMixin)
    assert GatewayInboundMixin._hm_skill_slash_rewrite(host, SimpleNamespace(), SimpleNamespace(), "k", "whatever") is None
