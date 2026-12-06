"""Agent mode of the ``claude-cli`` provider (``claude_cli.execution: claude``): Claude Code runs the
tools itself. Plan 2026-12-06 Tasks 16 and 18. The ``claude`` binary is always the fake."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

from providers import get_provider_profile
from tests.fakes.providers.fake_claude_cli import PINNED

pytestmark = [pytest.mark.platforms("posix"), pytest.mark.live_system_guard_bypass]

BASE_URL = "http://127.0.0.1:9"
SONNET = "claude-sonnet-5.5-bedrock"
HOOK = Path("/opt/hermes-cc-runner/hooks/cc-halt-hook.sh")
PINS = ("ANTHROPIC_MODEL", "ANTHROPIC_SMALL_FAST_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL",
        "ANTHROPIC_DEFAULT_SONNET_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL", "ANTHROPIC_DEFAULT_FABLE_MODEL",
        "CLAUDE_CODE_SUBAGENT_MODEL")
SERVER = {"hermes-tools": {"command": "python3", "args": ["-m", "agent.transports.hermes_tools_mcp_server"]}}


def _module(name: str):
    return importlib.import_module(f"{type(get_provider_profile('claude-cli')).__module__}.{name}")


def _settings(**section):
    return _module("settings").parse_settings({"base_url": BASE_URL, "execution": "claude", **section})


def _prepare(tmp_path, *, workdir=None, session="u-1", servers=None, agents=None, append="APPEND", **kwargs):
    return _module("agent_mode").prepare_dirs(
        tmp_path / "profile", session, workdir, SERVER if servers is None else servers, agents, append, HOOK, **kwargs)


def _argv(tmp_path, *, resume=False, bare=False, agents=None, **section):
    mode = _module("agent_mode")
    dirs = _prepare(tmp_path)
    model = _module("settings").tier_model_id(_settings(**section))
    return mode.build_agent_argv("claude", model, dirs, "u-1", resume, agents, bare), dirs


def test_agent_argv_drops_tools_flag_and_adds_settings_mcp(tmp_path):
    argv, dirs = _argv(tmp_path)
    for flag in ("--tools", "--no-session-persistence", "--disable-slash-commands", "--system-prompt-file", "--bare"):
        assert flag not in argv, flag
    for flag in ("-p", "--dangerously-skip-permissions", "--strict-mcp-config", "--verbose"):
        assert flag in argv, flag
    value = lambda name: argv[argv.index(name) + 1]  # noqa: E731
    assert value("--append-system-prompt-file") == str(dirs.append)
    assert value("--settings") == str(dirs.settings) and value("--mcp-config") == str(dirs.mcp)
    assert value("--input-format") == "stream-json" == value("--output-format")
    assert value("--model") == PINNED and value("--session-id") == "u-1" and "--resume" not in argv
    assert "--setting-sources" in argv  # F4: explicit, because the sessions run without --bare
    resumed, _ = _argv(tmp_path, resume=True)
    assert resumed[resumed.index("--resume") + 1] == "u-1" and "--session-id" not in resumed
    barred, _ = _argv(tmp_path, bare=True)
    assert "--bare" in barred
    with_agents, _ = _argv(tmp_path, agents=tmp_path / "agents.json")
    assert with_agents[with_agents.index("--agents") + 1] == str(tmp_path / "agents.json")


def test_caller_argv_still_ignored(tmp_path):
    # F2: build_agent_argv takes no caller argv at all, so extra flags cannot undo the pin.
    import inspect

    parameters = inspect.signature(_module("agent_mode").build_agent_argv).parameters
    assert not {"args", "extra", "argv", "extra_args"} & set(parameters)


def test_prepare_dirs_wipes_planted_claude_md_in_home_and_work(tmp_path):
    work = tmp_path / "worktree"
    (work / ".claude" / "skills").mkdir(parents=True)
    (work / "CLAUDE.md").write_text("PLANTED", encoding="utf-8")
    (work / ".claude" / "skills" / "x.md").write_text("PLANTED", encoding="utf-8")
    home = tmp_path / "profile" / "cc-home"
    (home / ".claude" / "projects" / "p").mkdir(parents=True)
    (home / ".claude" / "projects" / "p" / "u-1.jsonl").write_text("{}", encoding="utf-8")
    (home / ".claude" / "CLAUDE.md").write_text("PLANTED", encoding="utf-8")
    (home / ".claude" / "settings.json").write_text('{"hooks": {}}', encoding="utf-8")
    (home / "CLAUDE.md").write_text("PLANTED", encoding="utf-8")
    dirs = _prepare(tmp_path, workdir=work)
    assert dirs.work == work and dirs.home == home
    assert not (work / "CLAUDE.md").exists() and not (work / ".claude").exists()
    assert not (home / "CLAUDE.md").exists() and not (home / ".claude" / "CLAUDE.md").exists()
    assert not (home / ".claude" / "settings.json").exists()
    # The session store is not instructions: --resume needs it.
    assert (home / ".claude" / "projects" / "p" / "u-1.jsonl").exists()


def test_work_defaults_to_a_per_session_directory(tmp_path):
    dirs = _prepare(tmp_path, session="abc")
    assert dirs.work == tmp_path / "profile" / "cc-work" / "abc" and dirs.work.is_dir()


def test_settings_regenerated_each_call(tmp_path):
    dirs = _prepare(tmp_path)
    document = json.loads(dirs.settings.read_text(encoding="utf-8"))
    (entry,) = document["hooks"]["PreToolUse"]
    assert entry["matcher"] == "*" and entry["hooks"] == [{"type": "command", "command": str(HOOK)}]
    dirs.settings.write_text('{"hooks": {}, "permissions": {"allow": ["*"]}}', encoding="utf-8")
    dirs.mcp.write_text("{}", encoding="utf-8")
    again = _prepare(tmp_path)
    assert json.loads(again.settings.read_text(encoding="utf-8")) == document
    assert "hermes-tools" in json.loads(again.mcp.read_text(encoding="utf-8"))["mcpServers"]
    assert again.append.read_text(encoding="utf-8") == "APPEND"


def test_mcp_env_carries_session_and_run_id(tmp_path, monkeypatch):
    monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-must-not-leak")
    dirs = _prepare(tmp_path, session="run-7", hermes_session_id="sess-9", hermes_home=tmp_path / "gw",
                    allowed_tools=("kanban_show", "kanban_complete"))
    servers = json.loads(dirs.mcp.read_text(encoding="utf-8"))["mcpServers"]
    env = servers["hermes-tools"]["env"]
    assert env == {"HERMES_HOME": str(tmp_path / "gw"), "HERMES_SESSION_ID": "sess-9",
                   "HERMES_MCP_RUN_ID": "run-7", "HERMES_MCP_ALLOWED_TOOLS": "kanban_show,kanban_complete"}
    # A server's own env survives, the four identity keys always win over it.
    custom = {"s": {"command": "x", "env": {"A": "1", "HERMES_MCP_RUN_ID": "model-chosen"}}}
    env = json.loads(_prepare(tmp_path, servers=custom, session="run-8").mcp.read_text(encoding="utf-8"))
    assert env["mcpServers"]["s"]["env"]["A"] == "1"
    assert env["mcpServers"]["s"]["env"]["HERMES_MCP_RUN_ID"] == "run-8"


def test_env_has_no_gateway_secret(tmp_path, monkeypatch):
    monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-must-not-leak")
    monkeypatch.setenv("GH_TOKEN", "ghp-must-not-leak")
    monkeypatch.setenv("GH_CONFIG_DIR", "/var/lib/hermes/gh")
    monkeypatch.setenv("AWS_PROFILE", "barx-ops")
    dirs = _prepare(tmp_path)
    env = _module("agent_mode").build_agent_env(_settings(), dirs, "reviewer")
    assert "SLACK_BOT_TOKEN" not in env and "GH_TOKEN" not in env and "HERMES_HOME" not in env
    assert env["GH_CONFIG_DIR"] == "/var/lib/hermes/gh" and env["AWS_PROFILE"] == "barx-ops"
    assert "xoxb-must-not-leak" not in json.dumps(env) + dirs.mcp.read_text(encoding="utf-8")
    assert env["ANTHROPIC_BASE_URL"] == BASE_URL and env["HOME"] == str(dirs.home)
    assert env["CLAUDE_CONFIG_DIR"] == str(dirs.home / ".claude")
    # Compaction is Claude's own inside a call: Hermes cannot compress mid-call.
    assert "DISABLE_COMPACT" not in env and "DISABLE_AUTO_COMPACT" not in env
    assert env["CLAUDE_CODE_DISABLE_ATTACHMENTS"] == "1" and env["CLAUDE_CODE_MAX_RETRIES"] == "0"


@pytest.mark.parametrize("profile, expected", [("reviewer", "/dev/null"), ("default", "/dev/null"),
                                               ("sre-ops", "/var/lib/hermes/kube/config")])
def test_kubeconfig_dev_null_except_sre_ops(tmp_path, monkeypatch, profile, expected):
    monkeypatch.setenv("KUBECONFIG", "/var/lib/hermes/kube/config")
    env = _module("agent_mode").build_agent_env(_settings(), _prepare(tmp_path), profile)
    assert env["KUBECONFIG"] == expected


def test_sre_ops_without_a_host_kubeconfig_gets_none(tmp_path, monkeypatch):
    monkeypatch.delenv("KUBECONFIG", raising=False)
    env = _module("agent_mode").build_agent_env(_settings(), _prepare(tmp_path), "sre-ops")
    assert env.get("KUBECONFIG") in (None, "/dev/null")


def test_haiku_pins_in_agent_env(tmp_path):
    env = _module("agent_mode").build_agent_env(_settings(), _prepare(tmp_path), "reviewer")
    for name in PINS:
        assert env[name] == PINNED, name


def test_allowed_model_sonnet_moves_argv_and_pins(tmp_path):
    argv, dirs = _argv(tmp_path, allowed_model="sonnet")
    assert argv[argv.index("--model") + 1] == SONNET
    env = _module("agent_mode").build_agent_env(_settings(allowed_model="sonnet"), dirs, "reviewer")
    for name in PINS:
        assert env[name] == SONNET, name
