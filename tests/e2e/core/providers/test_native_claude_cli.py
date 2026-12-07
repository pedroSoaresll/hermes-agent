"""The ``claude-cli`` provider through each way a turn starts.

``hermes chat -q``, a real gateway receiving a platform message (the path Slack and webhook turns
take), a delegated child, a cron job run by that gateway and a Kanban card claimed by the real
dispatcher and run by its profile's owner. Only the
``claude`` binary is faked; runtime resolution from ``config.yaml``, the agent loop, the tools and
``state.db`` are real: Claude proposes, Hermes executes.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import hermes_yaml as yaml
from tests.fakes.fake_llm_provider import MODEL_ID, FakeLLMServer
from tests.e2e.core.delivery._fake_platform import GatewayProcess
from tests.e2e.core.kanban._helpers import Board
from tests.e2e.core.providers._native_helpers import NativeHome, latest_session, make_home, messages, run_chat
from tests.fakes.providers.fake_claude_cli import PINNED, ClaudeFake, tool_call
from tests.waiting import wait_until

pytestmark = [pytest.mark.platforms("posix"), pytest.mark.live_system_guard_bypass]

CANARY = "CANARY-7731-claude-cli"


@pytest.fixture(autouse=True)
def installed_claude_is_unreachable(tmp_path, monkeypatch):
    """A child that loses ``HERMES_CLAUDE_CLI_COMMAND`` resolves ``claude`` from PATH: that is a fake
    too, which no test reads, so the scripted one comes up short."""
    shadow = ClaudeFake(tmp_path / "path-shadow")
    monkeypatch.setenv("PATH", f"{shadow.state}{os.pathsep}{os.environ['PATH']}")


def _home(root: Path, turns: list[dict]) -> tuple[NativeHome, ClaudeFake]:
    fake = ClaudeFake(root, turns)
    nh = make_home(root, {"provider": "claude-cli", "default": PINNED},
                   env_file={"HERMES_CLAUDE_CLI_COMMAND": str(fake.command)},
                   extra_config={"claude_cli": {"base_url": "http://127.0.0.1:9"}})
    (nh.project / "canary.txt").write_text(CANARY + "\n", encoding="utf-8")
    return nh, fake


def _transcript(call: dict) -> str:
    content = json.loads(call["stdin"])["message"]["content"]
    return "\n".join(block.get("text", "") for block in content)


def test_chat_turn_runs_a_real_hermes_tool_between_two_claude_calls(tmp_path):
    nh, fake = _home(tmp_path, [
        {"text": tool_call("read_file", {"path": "canary.txt"})},
        {"text": "FINAL-ANSWER-claude-cli"},
    ])
    result = run_chat(nh, "Read canary.txt (Q-marker).", env={"HERMES_CLAUDE_CLI_COMMAND": str(fake.command)},
                      args=("--toolsets", "file"))
    assert result.returncode == 0, result.describe()
    assert "FINAL-ANSWER-claude-cli" in result.stdout, result.describe()

    first, second = fake.calls()
    assert CANARY not in _transcript(first)
    assert CANARY in _transcript(second)  # Hermes ran read_file and returned the result
    rows = messages(nh, latest_session(nh))
    assert [r["role"] for r in rows] == ["user", "assistant", "tool", "assistant"], rows
    assert CANARY in rows[2]["content"]
    assert all(c["argv"][c["argv"].index("--model") + 1] == PINNED for c in fake.calls())


def test_a_halted_turn_starts_nothing_and_does_not_move_to_the_fallback(tmp_path):
    nh, fake = _home(tmp_path, [{"text": "MUST-NOT-ANSWER"}])
    marker = nh.hermes_home / "claude-cli.halt"
    marker.touch()
    with FakeLLMServer(default_text="FALLBACK-ANSWER") as other:
        config = yaml.safe_load((nh.hermes_home / "config.yaml").read_text(encoding="utf-8"))
        config["fallback_providers"] = [{"provider": "custom", "model": MODEL_ID, "base_url": other.base_url,
                                         "api_key": "sk-fake-e2e"}]
        (nh.hermes_home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
        result = run_chat(nh, "hello", env={"HERMES_CLAUDE_CLI_COMMAND": str(fake.command)},
                          args=("--toolsets", "file"))
        assert fake.calls() == [], result.describe()
        assert not other.requests, f"a halt moved the turn to the fallback: {result.describe()}"
    assert "halt" in (result.stdout + result.stderr).lower(), result.describe()
    assert marker.exists()


def _turn_with_a_fallback_ready(nh: NativeHome, fake: ClaudeFake, **claude_cli):
    """One chat turn with another provider configured as fallback: ``(result, requests it received)``."""
    with FakeLLMServer(default_text="FALLBACK-ANSWER") as other:
        path = nh.hermes_home / "config.yaml"
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        config["fallback_providers"] = [{"provider": "custom", "model": MODEL_ID, "base_url": other.base_url,
                                         "api_key": "sk-fake-e2e"}]
        # Four attempts, past the second retry where an overload would move early; no parking afterwards.
        config["agent"] = {**(config.get("agent") or {}), "api_max_retries": 4, "auto_recovery_cycles": 0}
        config["claude_cli"].update(claude_cli)
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        result = run_chat(nh, "Read canary.txt.", env={"HERMES_CLAUDE_CLI_COMMAND": str(fake.command)},
                          args=("--toolsets", "file"))
        return result, list(other.requests)


def test_a_garbled_tool_call_is_retried_on_claude_and_never_moves_to_the_fallback(tmp_path):
    nh, fake = _home(tmp_path, [{"text": "<{TAG}>{not json</{TAG}>"}] * 40)
    result, elsewhere = _turn_with_a_fallback_ready(nh, fake)
    assert not elsewhere, f"a garbled tool call moved the turn to the fallback: {result.describe()}"
    assert len(fake.calls()) >= 2, result.describe()  # asked claude again


def test_a_turn_that_finds_no_free_slot_never_moves_to_the_fallback(tmp_path):
    import fcntl  # POSIX only, like the provider

    nh, fake = _home(tmp_path, [{"text": "MUST-NOT-ANSWER"}])
    slots = nh.hermes_home / "claude-cli" / "slots"
    slots.mkdir(parents=True)
    with open(slots / "slot-0.lock", "w", encoding="utf-8") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        result, elsewhere = _turn_with_a_fallback_ready(nh, fake, max_concurrent=1, queue_timeout_seconds=0.2)
    assert not elsewhere, f"a busy host moved the turn to the fallback: {result.describe()}"
    assert fake.calls() == [] and "no free slot" in result.stdout + result.stderr, result.describe()


def test_delegated_children_also_run_on_claude(tmp_path):
    nh, fake = _home(tmp_path, [
        {"text": tool_call("delegate_task", {"goal": "CHILD-GOAL-marker: say hello"})},
        {"text": "CHILD-REPLY-marker"},
        {"text": "PARENT-FINAL-marker"},
    ])
    result = run_chat(nh, "Delegate a greeting.", env={"HERMES_CLAUDE_CLI_COMMAND": str(fake.command)},
                      args=("--toolsets", "delegation"))
    assert result.returncode == 0, result.describe()
    transcripts = [_transcript(c) + c["system"] for c in fake.calls()]
    assert len(transcripts) >= 3, result.describe()
    assert "CHILD-GOAL-marker" in transcripts[1]
    assert any("CHILD-REPLY-marker" in t for t in transcripts[2:]), result.describe()


_CRON_FIRE = """
from cron.jobs import create_job
from cron.scheduler import run_job
job = create_job(prompt="CRON-PROMPT-marker", schedule="every 1h", name="greet", deliver="local")
ok, _doc, reply, error = run_job(job)
print("CRON", ok, reply, error)
"""


def test_gateway_and_cron_turns_run_on_claude_and_hermes_runs_the_tool(tmp_path):
    fake = ClaudeFake(tmp_path, [
        {"text": tool_call("terminal", {"command": "echo GATEWAY-TOOL-$((6 * 7))"})},
        {"text": "GATEWAY-FINAL-claude-cli"},
        {"text": "CRON-REPLY-claude-cli"},
    ])
    gateway = GatewayProcess(tmp_path / "gw", platforms={"fk_ne": "noedit"}, llm_base_url="http://127.0.0.1:9/v1")
    (gateway.hermes_home / "config.yaml").write_text(yaml.safe_dump({
        "model": {"provider": "claude-cli", "default": PINNED},
        "claude_cli": {"base_url": "http://127.0.0.1:9"},
        "auxiliary": {"title_generation": {"enabled": False}},
        "memory": {"memory_enabled": False, "user_profile_enabled": False},
        "approvals": {"mode": "off"},
        "display": {"platforms": {"fk_ne": {"streaming": False}}},
    }), encoding="utf-8")
    (gateway.hermes_home / ".env").write_text(f"HERMES_CLAUDE_CLI_COMMAND={fake.command}\n", encoding="utf-8")
    gateway.start()
    try:
        gateway.inject("fk_ne", "run the echo", "m1", chat_id="c1")
        wait_until(lambda: any("GATEWAY-FINAL-claude-cli" in op.get("content", "") for op in gateway.ops()),
                   timeout=120, what="the reply to reach the platform")
        gateway.wait_idle(["c1"], "the platform turn to finish")
        fired = subprocess.run([sys.executable, "-c", _CRON_FIRE], env=gateway.env(), capture_output=True,
                               text=True, timeout=120, check=False)
    finally:
        gateway.stop()
    first, second, cron = fake.calls()[:3]
    assert "run the echo" in _transcript(first)
    assert "GATEWAY-TOOL-42" in _transcript(second)  # the gateway's Hermes ran the command
    assert "CRON True CRON-REPLY-claude-cli" in fired.stdout, fired.stdout[-2000:] + fired.stderr[-4000:]
    assert "CRON-PROMPT-marker" in _transcript(cron)


def test_a_kanban_card_runs_on_claude_in_its_profile_owner(tmp_path):
    fake = ClaudeFake(tmp_path, [
        {"text": tool_call("kanban_complete", {"summary": "CARD-SUMMARY-claude-cli"})},
        {"text": "CARD-FINAL-claude-cli"},
    ])
    board = Board(tmp_path / "board", "http://127.0.0.1:9/v1",
                  env_extra={"HERMES_CLAUDE_CLI_COMMAND": str(fake.command)})
    (board.hermes_home / "config.yaml").write_text(yaml.safe_dump({
        "model": {"provider": "claude-cli", "default": PINNED},
        "claude_cli": {"base_url": "http://127.0.0.1:9"},
        "auxiliary": {"title_generation": {"enabled": False}},
        "memory": {"memory_enabled": False, "user_profile_enabled": False},
        "kanban": {"dispatch_in_gateway": False},
        "updates": {"check": False},
    }), encoding="utf-8")
    try:
        tid = board.create("CARD-TITLE-marker")
        board.dispatch()
        # The trailer is the submitter's exit: stopping the owner earlier makes it start another.
        wait_until(lambda: "[kanban-worker-exit] rc=" in board.worker_log(tid), timeout=120,
                   what="the card attempt to finish through claude")
    finally:
        board.kill_workers()
        subprocess.run([sys.executable, "-m", "hermes_cli.main", "gateway", "stop"], env=board.env(),
                       capture_output=True, text=True, timeout=60, check=False)
    first = fake.calls()[0]
    assert tid in _transcript(first) + first["system"]
    assert first["argv"][first["argv"].index("--model") + 1] == PINNED
    assert board.task(tid)["status"] == "done", board.diag(tid)
    assert board.runs(tid)[-1]["summary"] == "CARD-SUMMARY-claude-cli", board.diag(tid)


def _halt_hook(root: Path) -> Path:
    """Agent mode refuses to start without an executable halt hook; this one allows every tool."""
    hook = root / "cc-halt-hook.sh"
    hook.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    hook.chmod(0o755)
    return hook


def test_agent_mode_turn_records_what_claude_code_ran_and_hermes_runs_nothing_twice(tmp_path):
    """``execution: claude``: Claude Code ran Bash, Read, Edit and more inside the call (the golden capture).
    The session holds those rows once and the reply is Claude's own text; Hermes' ``terminal`` never ran."""
    capture = Path(__file__).resolve().parents[3] / "plugins/model_providers/fixtures/claude_cli_agent_stream.jsonl"
    fake = ClaudeFake(tmp_path, [{"stream": str(capture)}])
    nh = make_home(tmp_path, {"provider": "claude-cli", "default": PINNED},
                   env_file={"HERMES_CLAUDE_CLI_COMMAND": str(fake.command)},
                   extra_config={"claude_cli": {"base_url": "http://127.0.0.1:9", "execution": "claude",
                                                "mcp_allowed_tools": "kanban_show",
                                                "halt_hook": str(_halt_hook(tmp_path))}})
    result = run_chat(nh, "Run the checks.", env={"HERMES_CLAUDE_CLI_COMMAND": str(fake.command)},
                      args=("--toolsets", "terminal,file"))
    assert result.returncode == 0, result.describe()
    assert "The workflow from step 5 finished" in result.stdout, result.describe()

    (call,) = fake.calls()
    assert "--settings" in call["argv"] and "--tools" not in call["argv"]
    rows = messages(nh, latest_session(nh))
    roles = [r["role"] for r in rows]
    assert roles[0] == "user" and roles[-1] == "assistant", rows
    assistant = next(r for r in rows if r["role"] == "assistant" and r.get("tool_calls"))
    tool_rows = [r for r in rows if r["role"] == "tool"]
    calls = json.loads(assistant["tool_calls"]) if isinstance(assistant["tool_calls"], str) else assistant["tool_calls"]
    assert len(calls) == len(tool_rows) == 9
    assert any(r["content"] == "hello-spike" for r in tool_rows)
    assert [r for r in rows if r["role"] == "assistant"].count(assistant) == 1


def test_agent_run_longer_than_the_api_timeout_ends_itself_before_hermes_cuts_it(tmp_path):
    """Hermes' stale-call watchdog aborts a model call after the API timeout whatever the heartbeat says, and
    a retried agent turn would repeat Bash and Edit. The provider ends its own run a little earlier, keeps
    the rows of what ran and answers with a notice: one claude call, no retry."""
    capture = Path(__file__).resolve().parents[3] / "plugins/model_providers/fixtures/claude_cli_agent_stream.jsonl"
    fake = ClaudeFake(tmp_path, [{"stream": str(capture), "line_delay": 0.3}, {}])
    nh = make_home(tmp_path, {"provider": "claude-cli", "default": PINNED},
                   env_file={"HERMES_CLAUDE_CLI_COMMAND": str(fake.command)},
                   extra_config={"claude_cli": {"base_url": "http://127.0.0.1:9", "execution": "claude",
                                                "mcp_allowed_tools": "kanban_show",
                                                "halt_hook": str(_halt_hook(tmp_path))}})
    result = run_chat(nh, "Run the checks.", env={"HERMES_CLAUDE_CLI_COMMAND": str(fake.command),
                                                  "HERMES_API_TIMEOUT": "6"}, args=("--toolsets", "terminal,file"))
    assert result.returncode == 0, result.describe()
    assert len(fake.calls()) == 1, result.describe()
    assert "Claude Code stopped before it finished" in result.stdout, result.describe()
    rows = messages(nh, latest_session(nh))
    assert any(r["role"] == "tool" for r in rows), rows
