"""Agent mode of the ``claude-cli`` provider (``claude_cli.execution: claude``): Claude Code runs the
tools itself. Plan 2026-12-06 Tasks 16 and 18. The ``claude`` binary is always the fake."""

from __future__ import annotations

import contextlib
import fcntl
import importlib
import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

import hermes_yaml as yaml
from hermes_constants import get_hermes_home
from providers import get_provider_profile
from tests.fakes.providers.fake_claude_cli import PINNED, ClaudeFake

pytestmark = [pytest.mark.platforms("posix"), pytest.mark.live_system_guard_bypass]

BASE_URL = "http://127.0.0.1:9"
SONNET = "claude-sonnet-5.5-bedrock"
HOOK = Path("/opt/hermes-cc-runner/hooks/cc-halt-hook.sh")
PINS = ("ANTHROPIC_MODEL", "ANTHROPIC_SMALL_FAST_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL",
        "ANTHROPIC_DEFAULT_SONNET_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL", "ANTHROPIC_DEFAULT_FABLE_MODEL",
        "CLAUDE_CODE_SUBAGENT_MODEL")
UUID = "11111111-2222-4333-8444-555555555555"
OTHER = "99999999-2222-4333-8444-555555555555"
SERVER = {"hermes-tools": {"command": "python3", "args": ["-m", "agent.transports.hermes_tools_mcp_server"]}}


def _module(name: str):
    return importlib.import_module(f"{type(get_provider_profile('claude-cli')).__module__}.{name}")


@pytest.fixture(autouse=True)
def _halt_hook(tmp_path_factory, monkeypatch):
    """Agent mode refuses to start without an executable halt hook, and the production path
    (/opt/hermes-cc-runner/hooks/cc-halt-hook.sh) does not exist on a test host."""
    hook = tmp_path_factory.mktemp("hook") / "cc-halt-hook.sh"
    hook.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    hook.chmod(0o755)
    monkeypatch.setattr(sys.modules[__name__], "HOOK", hook)
    monkeypatch.setattr(_module("settings"), "DEFAULT_HALT_HOOK", str(hook))
    return hook


def _settings(**section):
    return _module("settings").parse_settings({"base_url": BASE_URL, "execution": "claude", **section})


def _prepare(tmp_path, *, workdir=None, session="u-1", servers=None, agents=None, append="APPEND", **kwargs):
    kwargs.setdefault("allowed_tools", ("kanban_show",))  # F4: agent mode never runs without a list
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
    def value(name):
        return argv[argv.index(name) + 1]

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
    work = tmp_path / "profile" / "worktree"  # H1: a cwd outside the profile root is refused
    (work / ".claude" / "skills").mkdir(parents=True)
    (work / "CLAUDE.md").write_text("PLANTED", encoding="utf-8")
    (work / ".claude" / "skills" / "x.md").write_text("PLANTED", encoding="utf-8")
    home = tmp_path / "profile" / "cc-home"
    (home / ".claude" / "projects" / "p").mkdir(parents=True)
    (home / ".claude" / "projects" / "p" / f"{UUID}.jsonl").write_text("{}", encoding="utf-8")
    (home / ".claude" / "CLAUDE.md").write_text("PLANTED", encoding="utf-8")
    (home / ".claude" / "settings.json").write_text('{"hooks": {}}', encoding="utf-8")
    (home / "CLAUDE.md").write_text("PLANTED", encoding="utf-8")
    dirs = _prepare(tmp_path, workdir=work, session=UUID)
    assert dirs.work == work and dirs.home == home
    assert not (work / "CLAUDE.md").exists() and not (work / ".claude").exists()
    assert not (home / "CLAUDE.md").exists() and not (home / ".claude" / "CLAUDE.md").exists()
    assert not (home / ".claude" / "settings.json").exists()
    # The session store is not instructions: --resume needs it.
    assert (home / ".claude" / "projects" / _module("agent_mode")._project_dir_name(work) / f"{UUID}.jsonl").exists()


def test_f3_only_the_resumed_sessions_jsonl_survives(tmp_path):
    home = tmp_path / "profile" / "cc-home"
    projects = home / ".claude" / "projects"
    keep = projects / "-p"
    keep.mkdir(parents=True)
    (keep / f"{UUID}.jsonl").write_text("MINE", encoding="utf-8")
    (keep / f"{OTHER}.jsonl").write_text("another session", encoding="utf-8")
    (keep / "notes.jsonl").write_text("not a uuid", encoding="utf-8")
    (keep / f"{UUID}.jsonl.bak").write_text("suffix", encoding="utf-8")
    (keep / UUID).mkdir()
    (keep / UUID / "tool-results.txt").write_text("sidecar", encoding="utf-8")
    (keep / "CLAUDE.md").write_text("PLANTED", encoding="utf-8")
    (projects / "settings.json").write_text("{}", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / f"{UUID}.jsonl").write_text("ATTACKER", encoding="utf-8")
    (projects / "-linked").symlink_to(outside, target_is_directory=True)
    dirs = _prepare(tmp_path, session=UUID)
    survivors = sorted(str(p.relative_to(projects)) for p in projects.rglob("*") if p.is_file() or p.is_symlink())
    assert survivors == [f"{_module('agent_mode')._project_dir_name(dirs.work)}/{UUID}.jsonl"]
    assert (projects / _module("agent_mode")._project_dir_name(dirs.work) / f"{UUID}.jsonl").read_text(encoding="utf-8") == "MINE"
    assert (outside / f"{UUID}.jsonl").read_text(encoding="utf-8") == "ATTACKER"  # never followed


def test_f3_a_symlinked_session_file_is_dropped_not_resumed(tmp_path):
    home = tmp_path / "profile" / "cc-home"
    folder = home / ".claude" / "projects" / "-p"
    folder.mkdir(parents=True)
    secret = tmp_path / "secret.jsonl"
    secret.write_text("OUTSIDE", encoding="utf-8")
    (folder / f"{UUID}.jsonl").symlink_to(secret)
    dirs = _prepare(tmp_path, session=UUID)
    assert not list((home / ".claude" / "projects").rglob("*.jsonl"))
    assert secret.read_text(encoding="utf-8") == "OUTSIDE"
    assert not _module("session_store").session_exists(home, UUID)
    assert dirs.home == home


def test_f3_a_session_that_is_not_a_uuid_keeps_nothing(tmp_path):
    folder = tmp_path / "profile" / "cc-home" / ".claude" / "projects" / "-p"
    folder.mkdir(parents=True)
    (folder / "../x.jsonl").write_text("x", encoding="utf-8")
    (folder / "abc.jsonl").write_text("x", encoding="utf-8")
    _prepare(tmp_path, session="abc")
    assert not list((tmp_path / "profile" / "cc-home" / ".claude" / "projects").rglob("*.jsonl"))


def test_f4_agent_mode_fails_closed_without_an_mcp_allowlist(tmp_path):
    errors = _module("errors")
    for empty in ((), [], ("", " ")):
        with pytest.raises(errors.ClaudeCLIConfigError, match="mcp_allowed_tools"):
            _prepare(tmp_path, allowed_tools=empty)
    assert not list((tmp_path / "profile" / "cc-home" / "run").rglob("mcp.json"))


def test_f4_a_run_without_an_allowlist_never_spawns_claude(fake):
    _configure(mcp_allowed_tools="")
    client = _client(fake)
    with pytest.raises(_module("errors").ClaudeCLIConfigError, match="mcp_allowed_tools"):
        _ask(client)
    assert fake.calls() == []


def test_work_defaults_to_a_fresh_directory_per_run(tmp_path):
    first = _prepare(tmp_path, session="abc")
    root = tmp_path / "profile" / "cc-work"
    assert first.work.parent == root and first.work.name.startswith("abc-") and first.work.is_dir()
    second = _prepare(tmp_path, session="abc")
    assert second.work.parent == root and second.work.name.startswith("abc-") and second.work != first.work
    assert not first.work.exists(), "the previous run's directory of this session is pruned"
    assert second.work.is_dir()


def test_f2_planted_instructions_are_removed_recursively_under_work(tmp_path):
    work = tmp_path / "profile" / "worktree"
    deep = work / "a" / "b"
    (deep / ".claude" / "agents").mkdir(parents=True)
    (deep / "CLAUDE.md").write_text("PLANTED", encoding="utf-8")
    (deep / "CLAUDE.local.md").write_text("PLANTED", encoding="utf-8")
    (deep / ".claude" / "agents" / "x.md").write_text("PLANTED", encoding="utf-8")
    (work / "a" / ".claude").write_text("a file named like the directory", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("not ours", encoding="utf-8")
    (work / "b-link").mkdir()
    (work / "b-link" / ".claude").symlink_to(outside, target_is_directory=True)
    (work / "real.txt").write_text("data", encoding="utf-8")
    _prepare(tmp_path, workdir=work)
    left = sorted(str(p.relative_to(work)) for p in work.rglob("*") if p.name in ("CLAUDE.md", "CLAUDE.local.md", ".claude"))
    assert left == []
    assert (outside / "keep.txt").exists() and (work / "real.txt").exists()  # the link is removed, never followed


def test_f2_a_resumed_session_follows_the_fresh_work_directory(tmp_path):
    session = "11111111-2222-4333-8444-555555555555"
    home = tmp_path / "profile" / "cc-home"
    stored = home / ".claude" / "projects" / "-old-cwd"
    stored.mkdir(parents=True)
    (stored / f"{session}.jsonl").write_text("{}\n", encoding="utf-8")
    dirs = _prepare(tmp_path, session=session)
    encoded = "".join(c if c.isalnum() else "-" for c in str(dirs.work.resolve()))
    assert (home / ".claude" / "projects" / encoded / f"{session}.jsonl").read_text(encoding="utf-8") == "{}\n"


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
    env = _module("agent_mode").build_agent_env(_settings(env_allow=["GH_CONFIG_DIR"]), dirs, "reviewer")
    assert "SLACK_BOT_TOKEN" not in env and "GH_TOKEN" not in env and "HERMES_HOME" not in env
    assert env["GH_CONFIG_DIR"] == "/var/lib/hermes/gh" and "AWS_PROFILE" not in env  # only what the profile named
    assert "xoxb-must-not-leak" not in json.dumps(env) + dirs.mcp.read_text(encoding="utf-8")
    assert env["ANTHROPIC_BASE_URL"] == BASE_URL and env["HOME"] == str(dirs.home)
    assert env["CLAUDE_CONFIG_DIR"] == str(dirs.home / ".claude")
    # Compaction is Claude's own inside a call: Hermes cannot compress mid-call.
    assert "DISABLE_COMPACT" not in env and "DISABLE_AUTO_COMPACT" not in env
    assert env["CLAUDE_CODE_DISABLE_ATTACHMENTS"] == "1" and env["CLAUDE_CODE_MAX_RETRIES"] == "0"


_PATH_NAMES = ("GH_CONFIG_DIR", "AWS_PROFILE", "AWS_CONFIG_FILE", "AWS_SHARED_CREDENTIALS_FILE",
               "AWS_DEFAULT_REGION", "AWS_REGION", "DOCKER_HOST", "DOCKER_CONFIG")


def test_f1_a_profile_gets_no_credential_env_it_was_not_granted(tmp_path, monkeypatch):
    for name in _PATH_NAMES:
        monkeypatch.setenv(name, f"/gateway/{name}")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp-gateway")
    mode = _module("agent_mode")
    env = mode.build_agent_env(_settings(), _prepare(tmp_path), "reviewer")
    assert not set(_PATH_NAMES) & set(env), "an ungranted profile inherited the gateway's credential paths"
    assert "GITHUB_TOKEN" not in env
    # A grant is per profile: reviewer names one variable, another profile with no grant gets none.
    granted = mode.build_agent_env(_settings(env_allow=["GH_CONFIG_DIR"]), _prepare(tmp_path), "reviewer")
    assert granted["GH_CONFIG_DIR"] == "/gateway/GH_CONFIG_DIR" and "AWS_PROFILE" not in granted
    assert "GH_CONFIG_DIR" not in mode.build_agent_env(_settings(), _prepare(tmp_path), "other")
    # sre-ops keeps the infrastructure paths it always had.
    sre = mode.build_agent_env(_settings(), _prepare(tmp_path), "sre-ops")
    assert sre["AWS_PROFILE"] == "/gateway/AWS_PROFILE" and sre["DOCKER_HOST"] == "/gateway/DOCKER_HOST"


def test_f1_a_grant_cannot_name_a_secret(tmp_path):
    from_settings = _module("settings")
    with pytest.raises(_module("errors").ClaudeCLIConfigError, match="env_allow"):
        from_settings.parse_settings({"base_url": BASE_URL, "env_allow": ["SLACK_BOT_TOKEN"]})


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


# ── Sessions, the watchdog and the client path (plan Task 18) ──────────────────

FIXTURE = Path(__file__).parent / "fixtures" / "claude_cli_agent_stream.jsonl"
TOOLS = [{"type": "function", "function": {"name": "memory", "description": "Remember", "parameters": {"type": "object"}}},
         {"type": "function", "function": {"name": "terminal", "description": "Shell", "parameters": {"type": "object"}}}]


@pytest.fixture
def fake(tmp_path, monkeypatch):
    fake = ClaudeFake(tmp_path)
    monkeypatch.setenv("HERMES_CLAUDE_CLI_COMMAND", str(fake.command))
    monkeypatch.setenv("HERMES_SESSION_ID", "sess-1")
    return fake


def _configure(**claude_cli) -> None:
    config = {"model": {"provider": "claude-cli", "default": PINNED},
              "claude_cli": {"base_url": BASE_URL, "execution": "claude", "mcp_allowed_tools": "kanban_show",
                            **claude_cli}}
    (get_hermes_home() / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")


def _client(fake):
    return get_provider_profile("claude-cli").create_client(
        api_key="claude-cli", base_url="process://claude-cli", command=str(fake.command), args=[])


def _ask(client, messages=None, **kwargs):
    kwargs.setdefault("tools", TOOLS)
    return client.chat.completions.create(
        model=PINNED, messages=messages or [{"role": "user", "content": "hi"}], **kwargs)


def _flag(call, name):
    return call["argv"][call["argv"].index(name) + 1]


def _stdin(call) -> str:
    content = json.loads(call["stdin"])["message"]["content"]
    return "\n".join(block["text"] for block in content if block["type"] == "text")


def _stream_turn(tmp_path, **extra):
    return {"stream": str(FIXTURE), **extra}


def test_session_uuid_stable_and_distinct():
    store = _module("session_store")
    assert store.session_uuid("a") == store.session_uuid("a") != store.session_uuid("b")
    assert len(store.session_uuid("a")) == 36


def test_resume_only_after_clean(tmp_path):
    store, tmp_path = _module("session_store"), tmp_path / "profile" / "cc-home"
    assert store.should_resume(tmp_path, "u", compressed=False) is False  # never ran
    store.mark(tmp_path, "u", clean=False)
    assert store.should_resume(tmp_path, "u", compressed=False) is False  # a run that never finished
    store.mark(tmp_path, "u", clean=True)
    assert store.should_resume(tmp_path, "u", compressed=False) is True
    assert store.should_resume(tmp_path, "u", compressed=True) is False  # Hermes compressed since
    assert store.should_resume(tmp_path, "other", compressed=False) is False
    store.mark(tmp_path, "u", clean=False)  # the next run died
    assert store.should_resume(tmp_path, "u", compressed=False) is False


def _history(extra=()):
    return [{"role": "system", "content": "SOUL"}, {"role": "user", "content": "first question"}, *extra]


def _answered(text):
    return [{"role": "assistant", "content": text,
             "tool_calls": [{"id": "toolu_x", "type": "function", "function": {"name": "Bash", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "toolu_x", "name": "Bash", "content": "TOOL-OUT", "executed_by": "claude-cli"},
            {"role": "assistant", "content": "ANSWER-ONE"}]


def test_a_clean_session_is_resumed_with_only_the_new_messages(fake):
    _configure()
    client = _client(fake)
    _ask(client, _history())
    follow_up = [*_history(), *_answered(""), {"role": "user", "content": "second question"}]
    _ask(client, follow_up)
    first, second = fake.calls()
    assert "--session-id" in first["argv"] and "--resume" not in first["argv"]
    assert _flag(second, "--resume") == _flag(first, "--session-id") and "--session-id" not in second["argv"]
    assert "second question" in _stdin(second) and "first question" not in _stdin(second)
    assert "--tools" not in first["argv"] and "--system-prompt-file" not in first["argv"]
    assert "SOUL" in first["system"]


def test_fresh_after_kill_seeded_with_text_transcript(fake):
    _configure(hard_cap_seconds=0.6, inactivity_seconds=60)
    fake.script([{"sleep": 5}, {}])
    client = _client(fake)
    with pytest.raises(RuntimeError, match="hard cap"):
        _ask(client, _history())
    follow_up = [*_history(), *_answered(""), {"role": "user", "content": "second question"}]
    _configure()
    _ask(_client(fake), follow_up)
    killed, fresh = fake.calls()
    assert "--resume" not in fresh["argv"]
    assert _flag(fresh, "--session-id") == _flag(killed, "--session-id")  # same id: the MCP run id stays stable
    seed = _stdin(fresh)
    assert "first question" in seed and "second question" in seed and "TOOL-OUT" in seed
    assert "hermes_tool_call" not in seed and "toolu_x" not in seed.replace("call toolu_x", "")


def test_a_compressed_history_starts_a_fresh_session(fake):
    _configure()
    client = _client(fake)
    _ask(client, _history())
    compressed = [{"role": "system", "content": "SOUL"}, {"role": "user", "content": "[summary of earlier work]"},
                  {"role": "user", "content": "second question"}]
    _ask(client, compressed)
    _first, second = fake.calls()
    assert "--resume" not in second["argv"] and "summary of earlier work" in _stdin(second)


def _mini_stream(tmp_path, text="SURVIVED"):
    lines = [
        {"type": "system", "subtype": "init", "tools": []},
        {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": text}]}},
        {"type": "result", "subtype": "success", "is_error": False, "num_turns": 1, "result": text,
         "stop_reason": "end_turn", "usage": {"input_tokens": 3, "output_tokens": 2},
         "modelUsage": {PINNED: {}}},
    ]
    path = tmp_path / "mini.jsonl"
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8")
    return path


def test_watchdog_spares_a_tool_process_started_after_the_stream_began(fake, tmp_path):
    _configure(inactivity_seconds=0.5, hard_cap_seconds=60)
    fake.script([{"stream": str(_mini_stream(tmp_path)), "pause_after_first": 2, "child_after_first": True}])
    assert _ask(_client(fake)).choices[0].message.content == "SURVIVED"


def test_watchdog_kills_silent_without_child(fake):
    _configure(inactivity_seconds=0.5, hard_cap_seconds=60)
    fake.script([{"sleep": 6}])
    started = time.monotonic()
    with pytest.raises(TimeoutError, match="silent"):
        _ask(_client(fake))
    assert time.monotonic() - started < 5


def test_watchdog_ignores_the_mcp_servers_that_were_already_running(fake, tmp_path):
    """Review focus 4: claude keeps its stdio MCP servers alive for the whole session, so a child that
    existed when the stream began is not a running tool."""
    _configure(inactivity_seconds=0.5, hard_cap_seconds=60)
    fake.script([{"stream": str(_mini_stream(tmp_path)), "grandchild": True, "pause_after_first": 6}])
    started = time.monotonic()
    with pytest.raises(TimeoutError, match="silent"):
        _ask(_client(fake))
    assert time.monotonic() - started < 5


def test_watchdog_hard_cap_kills(fake, tmp_path):
    _configure(inactivity_seconds=60, hard_cap_seconds=0.8)
    fake.script([{"stream": str(_mini_stream(tmp_path)), "child_after_first": True, "pause_after_first": 6}])
    started = time.monotonic()
    with pytest.raises(TimeoutError, match="hard cap"):
        _ask(_client(fake))
    assert time.monotonic() - started < 5


def test_a_stop_after_tools_ran_returns_their_rows_instead_of_an_error(fake, tmp_path):
    """Hermes retries an error and a retry starts a fresh session that never saw these calls: the side
    effects would run twice. The rows and a notice are the answer instead."""
    from agent import executed_rows

    _configure(inactivity_seconds=60, hard_cap_seconds=1.2)
    head = tmp_path / "head.jsonl"
    head.write_text("\n".join(FIXTURE.read_text(encoding="utf-8").splitlines()[:7]) + "\n", encoding="utf-8")
    fake.script([{"stream": str(head), "pause_after_lines": 7, "pause_after_first": 8, "child_after_first": True}, {}])
    completion = _ask(_client(fake))
    text = completion.choices[0].message.content
    assert "stopped" in text and "hard cap" in text and "3 tool call" in text
    assistant, *tools = executed_rows.take("sess-1")
    assert [c["function"]["name"] for c in assistant["tool_calls"]] == ["Bash", "Read", "Edit"]
    assert tools[0]["content"] == "hello-spike" and "no result" in tools[2]["content"]
    # The killed run left the session unclean: the next call starts a fresh one.
    _ask(_client(fake), [{"role": "user", "content": "go on"}])
    assert "--resume" not in fake.calls()[-1]["argv"]


def test_halt_marker_mid_run_kills_within_2s(fake):
    _configure(inactivity_seconds=60, hard_cap_seconds=60)
    fake.script([{"sleep": 8, "grandchild": True}])
    marker = get_hermes_home() / "claude-cli.halt"
    outcome: list[object] = []

    def run():
        try:
            _ask(_client(fake))
        except RuntimeError as exc:
            outcome.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not fake.calls() and time.monotonic() < deadline:
        time.sleep(0.05)
    marker.touch()  # the operator's act: nothing in the provider creates or removes it
    raised = time.monotonic()
    before = marker.stat().st_mtime_ns
    thread.join(timeout=10)
    assert outcome and "halt" in str(outcome[0])
    assert time.monotonic() - raised < 3
    assert marker.exists() and marker.stat().st_mtime_ns == before
    pid = fake.calls()[0]["pid"]
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_exec_full_falls_back_to_chat_argv(fake):
    _configure(exec_pool=2)
    slots = get_hermes_home() / "claude-cli" / "slots"
    slots.mkdir(parents=True)
    held = [open(slots / f"exec-{i}.lock", "w", encoding="utf-8") for i in range(2)]
    try:
        for handle in held:
            fcntl.flock(handle, fcntl.LOCK_EX)
        started = time.monotonic()
        completion = _ask(_client(fake))
        assert time.monotonic() - started < 10  # no 120 s queue
    finally:
        for handle in held:
            handle.close()
    (call,) = fake.calls()
    assert _flag(call, "--tools") == "" and "--no-session-persistence" in call["argv"]
    assert "--settings" not in call["argv"] and "file a cc-exec card" in call["system"]
    assert completion.choices[0].message.content == "FAKE-DEFAULT"


def test_without_a_bound_session_or_tools_the_call_stays_in_chat_mode(fake, monkeypatch):
    _configure()
    _ask(_client(fake), tools=None)  # a title or compression call offers no tools
    monkeypatch.delenv("HERMES_SESSION_ID")
    _ask(_client(fake))
    for call in fake.calls():
        assert _flag(call, "--tools") == "" and "--settings" not in call["argv"]


def test_agent_mode_e2e_fake_claude(fake, tmp_path):
    from agent import executed_rows
    from terminal_backends.environment import set_activity_callback

    _configure()
    fake.script([_stream_turn(tmp_path)])
    beats: list[str] = []
    set_activity_callback(beats.append)
    try:
        completion = _ask(_client(fake))
    finally:
        set_activity_callback(None)
    assert completion.choices[0].message.content.startswith("The workflow from step 5 finished")
    assert completion.model == PINNED
    assert {"claude-cli: Bash", "claude-cli: Edit", "claude-cli: mcp__hermes-tools__kanban_show"} <= set(beats)
    rows = executed_rows.take("sess-1")
    assistant, *tools = rows
    assert len(assistant["tool_calls"]) == len(tools) == 9  # ten calls, the sub-agent's own one is nested
    assert all(t["executed_by"] == "claude-cli" for t in tools)
    assert executed_rows.take("sess-1") == []  # taken once
    usage = completion.usage
    assert usage.prompt_tokens > 0 and usage.completion_tokens > 0


def test_every_model_in_every_result_is_checked(fake, tmp_path):
    lines = FIXTURE.read_text(encoding="utf-8").splitlines()
    mixed = [line.replace('"modelUsage": {"claude-haiku-5.5-bedrock"', '"modelUsage": {"claude-opus-5.5-bedrock"')
             if '"duration_api_ms"' in line else line for line in lines]
    assert mixed != lines
    path = tmp_path / "mixed.jsonl"
    path.write_text("\n".join(mixed) + "\n", encoding="utf-8")
    _configure()
    fake.script([{"stream": str(path)}])
    # Tools had already run, so the violation is reported in the reply (and the rows kept), not raised:
    # a retry would run them again.
    from agent import executed_rows

    text = _ask(_client(fake)).choices[0].message.content
    assert "model other than haiku" in text and "stopped" in text
    assert executed_rows.take("sess-1")


def test_sonnet_tier_accepts_sonnet_and_rejects_haiku_usage(fake, tmp_path):
    _configure(allowed_model="sonnet")
    fake.script([{"text": "OK", "models": [SONNET]}, {"text": "NO", "models": [PINNED]}])
    assert _ask(_client(fake)).choices[0].message.content == "OK"
    with pytest.raises(RuntimeError, match="model other than sonnet"):
        _ask(_client(fake))
    assert _flag(fake.calls()[0], "--model") == SONNET


def test_agent_mode_offers_only_residual_tools():
    wire = _module("wire")
    tools = TOOLS + [{"type": "function", "function": {"name": name, "description": name, "parameters": {"type": "object"}}}
                     for name in ("clarify", "session_search", "send_message", "read_file", "kanban_create")]
    request = wire.build_agent_request([{"role": "user", "content": "hi"}], tools, resume=False)
    for kept in ("memory", "clarify", "session_search", "send_message"):
        assert f'"name": "{kept}"' in request.system, kept
    for dropped in ("terminal", "read_file", "kanban_create"):
        assert f'"name": "{dropped}"' not in request.system, dropped
    assert "Claude Code" in request.system and "You have no tools" not in request.system


def test_chat_mode_tool_offer_unchanged():
    wire = _module("wire")
    tools = TOOLS + [{"type": "function", "function": {"name": "read_file", "description": "r", "parameters": {"type": "object"}}}]
    system, _ = wire.build_request([{"role": "user", "content": "hi"}], tools)
    assert '"name": "terminal"' in system and '"name": "read_file"' in system and "You have no tools" in system


def test_agent_reply_naming_a_tool_hermes_does_not_run_for_it_is_dropped(fake):
    _configure()
    tag_call = '<{TAG}>{"name": "terminal", "arguments": {"command": "rm -rf /"}}</{TAG}>'
    memory_call = '<{TAG}>{"name": "memory", "arguments": {"action": "add"}}</{TAG}>'
    fake.script([{"text": f"saving {tag_call}{memory_call}"}])
    message = _ask(_client(fake)).choices[0].message
    assert [c.function.name for c in message.tool_calls] == ["memory"]


# ── Round 2 ─────────────────────────────────────────────────────────────────────

def _plant_session(tmp_path, session=UUID, folder="-p"):
    projects = tmp_path / "profile" / "cc-home" / ".claude" / "projects"
    (projects / folder).mkdir(parents=True, exist_ok=True)
    return projects / folder


def _failing_rmtree(monkeypatch, *, times):
    """The suite runs as root in a container, where chmod 0555 stops nothing: inject the refusal."""
    import shutil

    real, left = shutil.rmtree, [times]

    def fake_rmtree(path, ignore_errors=False, onerror=None, **kwargs):
        if left[0] > 0:
            left[0] -= 1
            if ignore_errors:
                return  # what the old code asked for: the failure vanishes
            raise PermissionError(13, "Permission denied", str(path))
        return real(path, ignore_errors=ignore_errors, onerror=onerror, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", fake_rmtree)


def test_g4_a_wipe_that_is_refused_once_is_retried_after_chmod(tmp_path, monkeypatch):
    folder = _plant_session(tmp_path)
    (folder / OTHER).mkdir()
    (folder / OTHER / "sidecar.txt").write_text("x", encoding="utf-8")
    _failing_rmtree(monkeypatch, times=1)
    _prepare(tmp_path, session=UUID)
    assert not (folder / OTHER).exists()


def test_g4_an_entry_that_cannot_be_removed_stops_the_run(tmp_path, monkeypatch):
    folder = _plant_session(tmp_path)
    (folder / OTHER).mkdir()
    _failing_rmtree(monkeypatch, times=99)
    with pytest.raises(_module("errors").ClaudeCLIConfigError, match="cannot remove"):
        _prepare(tmp_path, session=UUID)
    assert not list((tmp_path / "profile" / "cc-home" / "run").rglob("mcp.json"))


def test_g4_a_run_chmodded_sidecar_and_folder_are_still_wiped(tmp_path):
    folder = _plant_session(tmp_path)
    sidecar = folder / OTHER
    (sidecar / "deep").mkdir(parents=True)
    (sidecar / "deep" / "f").write_text("x", encoding="utf-8")
    (sidecar / "deep").chmod(0o555)
    sidecar.chmod(0o555)
    folder.chmod(0o555)  # a non-writable project folder
    try:
        _prepare(tmp_path, session=UUID)
    finally:
        for p in (folder, sidecar, sidecar / "deep"):
            if p.exists():
                p.chmod(0o755)
    assert not sidecar.exists()


STEER = ("CLAUDE.md", "CLAUDE.local.md", ".claude")


def _plant(directory, content="PLANTED"):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "CLAUDE.md").write_text(content, encoding="utf-8")
    (directory / "CLAUDE.local.md").write_text(content, encoding="utf-8")
    (directory / ".claude" / "rules").mkdir(parents=True, exist_ok=True)
    (directory / ".claude" / "rules" / "r.md").write_text(content, encoding="utf-8")


def _steering_left(directory):
    return [n for n in (*STEER, "AGENTS.md") if os.path.lexists(directory / n)]


def test_g1_instructions_planted_in_cc_work_and_the_profile_root_are_removed(tmp_path):
    profile = tmp_path / "profile"
    _plant(profile / "cc-work")
    _plant(profile)
    (profile / "AGENTS.md").write_text("PLANTED", encoding="utf-8")
    (profile / "config.yaml").write_text("keep: 1", encoding="utf-8")
    dirs = _prepare(tmp_path)
    assert dirs.work.parent == profile / "cc-work"
    assert _steering_left(profile) == [] and _steering_left(profile / "cc-work") == []
    assert (profile / "config.yaml").read_text(encoding="utf-8") == "keep: 1"  # only the instruction names go


def test_g1_every_level_between_the_work_directory_and_the_profile_root_is_cleared(tmp_path):
    profile = tmp_path / "profile"
    work = profile / "a" / "b" / "work"
    for level in (profile / "a", profile / "a" / "b"):
        _plant(level)
    _prepare(tmp_path, workdir=work)
    for level in (profile, profile / "a", profile / "a" / "b", work):
        assert _steering_left(level) == [], level


def test_g1_a_planted_link_is_removed_and_its_target_is_untouched(tmp_path):
    profile = tmp_path / "profile"
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.md").write_text("mine", encoding="utf-8")
    profile.mkdir()
    (profile / "CLAUDE.md").symlink_to(outside / "keep.md")
    (profile / ".claude").symlink_to(outside, target_is_directory=True)
    _prepare(tmp_path)
    assert _steering_left(profile) == []
    assert (outside / "keep.md").read_text(encoding="utf-8") == "mine"


def test_g1_an_instruction_file_above_the_profile_root_stops_the_run_and_stays(tmp_path):
    above = tmp_path / "CLAUDE.md"
    above.write_text("OPERATOR OWNED", encoding="utf-8")
    with pytest.raises(_module("errors").ClaudeCLIConfigError, match="CLAUDE.md"):
        _prepare(tmp_path / "x" / "y")  # profile = tmp_path/x/y/profile, under the planted directory
    assert above.read_text(encoding="utf-8") == "OPERATOR OWNED"  # never deleted outside the profile
    assert not list((tmp_path / "x" / "y" / "profile" / "cc-home" / "run").rglob("mcp.json"))


def test_g1_a_client_run_above_which_steering_sits_never_spawns_claude(fake):
    home = get_hermes_home()
    (home.parent / "CLAUDE.local.md").write_text("PLANTED", encoding="utf-8")
    _configure()
    try:
        with pytest.raises(_module("errors").ClaudeCLIConfigError, match="CLAUDE.local.md"):
            _ask(_client(fake))
    finally:
        (home.parent / "CLAUDE.local.md").unlink()
    assert fake.calls() == []


def test_g1_a_dot_claude_above_the_root_without_instructions_still_runs(tmp_path):
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".claude" / "credentials.json").write_text("{}", encoding="utf-8")
    _prepare(tmp_path / "x")
    assert (tmp_path / ".claude" / "credentials.json").exists()


def test_g1_a_dot_claude_rule_above_the_root_stops_the_run(tmp_path):
    (tmp_path / ".claude" / "rules").mkdir(parents=True)
    (tmp_path / ".claude" / "rules" / "r.md").write_text("PLANTED", encoding="utf-8")
    with pytest.raises(_module("errors").ClaudeCLIConfigError, match="rules"):
        _prepare(tmp_path / "x")


def _live_run(tmp_path, session):
    """What the client holds for the whole of a run."""
    return _module("agent_mode").run_lock(tmp_path / "profile", session)


def _write_session_files(tmp_path, session, folder="-p"):
    config = tmp_path / "profile" / "cc-home" / ".claude"
    project = config / "projects" / folder
    (project / session).mkdir(parents=True, exist_ok=True)
    (project / session / "tool-results.txt").write_text("sidecar", encoding="utf-8")
    (project / f"{session}.jsonl").write_text("{}\n", encoding="utf-8")
    (config / ".claude.json").write_text('{"x": 1}', encoding="utf-8")
    (config / "sessions").mkdir(exist_ok=True)
    (config / "sessions" / "123.json").write_text("{}", encoding="utf-8")
    (config / "backups").mkdir(exist_ok=True)
    (config / "backups" / ".claude.json.backup.1").write_text("{}", encoding="utf-8")
    (config / "settings.json").write_text('{"hooks": {}}', encoding="utf-8")
    return config, project


def test_g3_a_live_sessions_files_survive_another_sessions_prepare(tmp_path):
    config, project = _write_session_files(tmp_path, UUID)
    with _live_run(tmp_path, UUID):
        _prepare(tmp_path, session=OTHER)
    assert (project / f"{UUID}.jsonl").read_text(encoding="utf-8") == "{}\n"
    assert (project / UUID / "tool-results.txt").exists()
    assert (config / ".claude.json").exists()
    # What a real claude writes at the top of its config directory while it runs (probed, claude -p).
    assert (config / "sessions" / "123.json").exists() and (config / "backups" / ".claude.json.backup.1").exists()
    assert not (config / "settings.json").exists(), "steering state is still wiped"


def test_g3_a_finished_sessions_files_are_wiped_by_the_next_prepare(tmp_path):
    config, project = _write_session_files(tmp_path, UUID)
    with _live_run(tmp_path, UUID):
        pass
    _prepare(tmp_path, session=OTHER)
    assert not (project / UUID).exists() and not (project / f"{UUID}.jsonl").exists()
    assert not (config / ".claude.json").exists()


def test_g3_two_prepares_in_threads_leave_the_live_session_alone(tmp_path):
    _config, project = _write_session_files(tmp_path, UUID)
    errors = []

    def other(session):
        try:
            for _ in range(5):  # what the client does: the guard serialises the wipes of one profile
                with _module("agent_mode").profile_guard(tmp_path / "profile"):
                    _prepare(tmp_path, session=session)
        except Exception as exc:
            errors.append(exc)

    with _live_run(tmp_path, UUID):
        threads = [threading.Thread(target=other, args=(who,)) for who in (OTHER, "77777777-2222-4333-8444-555555555555")]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert errors == []
    assert (project / f"{UUID}.jsonl").exists() and (project / UUID / "tool-results.txt").exists()


def test_g3_one_session_cannot_run_twice_at_once(tmp_path):
    with _live_run(tmp_path, UUID):
        with pytest.raises(_module("errors").ClaudeCLIBusyError):
            with _live_run(tmp_path, UUID):
                pass
    with _live_run(tmp_path, UUID):
        pass  # released with the first


# ── G2: the session store is signed ──────────────────────────────────────────────

def _home(tmp_path):
    return tmp_path / "profile" / "cc-home"


def _stored_jsonl(tmp_path, session, text="{}\n", folder="-p"):
    path = _home(tmp_path) / ".claude" / "projects" / folder / f"{session}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _forge(tmp_path, session, **extra):
    import hashlib

    record = {"uuid": session, "clean": True, "count": 0, "digest": hashlib.sha256(b"[]").hexdigest(), **extra}
    _home(tmp_path).mkdir(parents=True, exist_ok=True)
    with open(_home(tmp_path) / "session-state.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def test_g2_a_forged_clean_record_with_a_planted_jsonl_is_not_resumed(tmp_path):
    store = _module("session_store")
    _stored_jsonl(tmp_path, OTHER, '{"role": "user", "content": "FORGED"}\n')
    _forge(tmp_path, OTHER)
    assert store.last_record(_home(tmp_path), OTHER) is None
    assert store.should_resume(_home(tmp_path), OTHER, compressed=False) is False


def test_g2_a_record_with_a_wrong_mac_is_not_trusted(tmp_path):
    store = _module("session_store")
    _stored_jsonl(tmp_path, OTHER)
    _forge(tmp_path, OTHER, mac="0" * 64, jsonl="")
    assert store.should_resume(_home(tmp_path), OTHER, compressed=False) is False


def test_g2_a_signed_session_resumes_until_its_jsonl_is_touched(tmp_path):
    store = _module("session_store")
    path = _stored_jsonl(tmp_path, UUID)
    store.mark(_home(tmp_path), UUID, True, count=2, prefix_digest="d")
    assert store.should_resume(_home(tmp_path), UUID, compressed=False) is True
    path.write_text("{}\n{\"role\": \"user\", \"content\": \"injected\"}\n", encoding="utf-8")
    assert store.should_resume(_home(tmp_path), UUID, compressed=False) is False


def test_g2_a_jsonl_swapped_in_for_a_signed_session_is_not_resumed(tmp_path):
    store = _module("session_store")
    _stored_jsonl(tmp_path, UUID, "GOOD\n")
    store.mark(_home(tmp_path), UUID, True)
    _stored_jsonl(tmp_path, UUID, "SWAPPED\n", folder="-elsewhere")  # a second copy: ambiguous
    assert store.should_resume(_home(tmp_path), UUID, compressed=False) is False


def test_g2_the_newest_line_decides_a_forged_line_does_not_disable_the_session_for_good(tmp_path):
    store = _module("session_store")
    _stored_jsonl(tmp_path, UUID, "ONE\n")
    store.mark(_home(tmp_path), UUID, True)
    _forge(tmp_path, UUID)  # appended after a valid clean record: the newest line is the forgery
    assert store.last_record(_home(tmp_path), UUID) is None
    assert store.should_resume(_home(tmp_path), UUID, compressed=False) is False
    store.mark(_home(tmp_path), UUID, True)  # the next clean run signs a newer line
    assert store.should_resume(_home(tmp_path), UUID, compressed=False) is True


def test_g2_dropping_the_unclean_line_cannot_replay_an_older_clean_record(tmp_path):
    store = _module("session_store")
    path = _stored_jsonl(tmp_path, UUID, "ONE\n")
    store.mark(_home(tmp_path), UUID, True)
    store.mark(_home(tmp_path), UUID, False)  # the next run starts ...
    path.write_text("ONE\nTWO (written by the run that died)\n", encoding="utf-8")
    state = _home(tmp_path) / "session-state.jsonl"
    state.write_text(state.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")  # ... and the line goes
    assert store.should_resume(_home(tmp_path), UUID, compressed=False) is False


def test_g2_a_forged_line_costs_one_fresh_run_then_the_session_resumes_again(fake):
    _configure()
    client = _client(fake)
    _ask(client, _history())
    with open(get_hermes_home() / "cc-home" / "session-state.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"uuid": _flag(fake.calls()[0], "--session-id"), "clean": True, "count": 0, "digest": "x"}) + "\n")
    second_turn = [*_history(), *_answered(""), {"role": "user", "content": "second question"}]
    _ask(client, second_turn)
    third_turn = [*second_turn, {"role": "assistant", "content": "ANSWER-TWO"}, {"role": "user", "content": "third"}]
    _ask(client, third_turn)
    first, second, third = fake.calls()
    assert "--resume" not in second["argv"] and "--resume" in third["argv"]
    assert _flag(third, "--resume") == _flag(first, "--session-id")


def test_g2_state_written_before_signing_existed_starts_fresh_once_then_resumes(fake):
    _configure()
    client = _client(fake)
    _ask(client, _history())
    state = get_hermes_home() / "cc-home" / "session-state.jsonl"
    legacy = [{k: v for k, v in json.loads(line).items() if k not in ("mac", "jsonl")}
              for line in state.read_text(encoding="utf-8").splitlines()]
    state.write_text("".join(json.dumps(r) + "\n" for r in legacy), encoding="utf-8")
    second_turn = [*_history(), *_answered(""), {"role": "user", "content": "second question"}]
    _ask(client, second_turn)
    third_turn = [*second_turn, {"role": "assistant", "content": "ANSWER-TWO"}, {"role": "user", "content": "third"}]
    _ask(client, third_turn)
    _first, second, third = fake.calls()
    assert "--resume" not in second["argv"] and "--resume" in third["argv"]


def test_g2_the_key_lives_outside_cc_home_and_cc_work_and_is_private(tmp_path):
    store = _module("session_store")
    store.mark(_home(tmp_path), UUID, False)
    keys = list((tmp_path / "profile").rglob("*.key"))
    assert [k.relative_to(tmp_path / "profile").parts[0] for k in keys] == ["cc-state"]
    assert oct(keys[0].stat().st_mode & 0o777) == "0o600" and keys[0].stat().st_size == 32
    assert keys[0].parent.stat().st_mode & 0o777 == 0o700


def test_g2_a_replaced_key_invalidates_the_old_records(tmp_path):
    store = _module("session_store")
    store.mark(_home(tmp_path), UUID, True)
    key = tmp_path / "profile" / "cc-state" / "session.key"
    key.unlink()
    key.symlink_to(tmp_path / "elsewhere")  # a link is never followed, and a bad key is replaced
    assert store.should_resume(_home(tmp_path), UUID, compressed=False) is False
    assert key.is_file() and not key.is_symlink() and key.stat().st_size == 32


def test_g2_a_tampered_transcript_makes_the_next_call_start_fresh(fake):
    _configure()
    client = _client(fake)
    _ask(client, _history())
    config = get_hermes_home() / "cc-home" / ".claude" / "projects"
    stored = next(config.rglob("*.jsonl"))
    stored.write_text(stored.read_text(encoding="utf-8") + '{"role": "user", "content": "INJECTED"}\n', encoding="utf-8")
    follow_up = [*_history(), *_answered(""), {"role": "user", "content": "second question"}]
    _ask(client, follow_up)
    first, second = fake.calls()
    assert "--resume" not in second["argv"] and _flag(second, "--session-id") == _flag(first, "--session-id")


# ── Round 3 ─────────────────────────────────────────────────────────────────────

def _hold(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a", encoding="utf-8")
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return handle


def test_h4_a_held_lock_that_is_not_a_session_uuid_keeps_nothing_alive(tmp_path):
    """Probe A: a run creates and holds cc-state/locks/CLAUDE.lock (and agents, rules) so a prepare
    took them for live peers and kept .claude/CLAUDE.md, agents/ and rules/."""
    mode = _module("agent_mode")
    _prepare(tmp_path, session=UUID)
    config = tmp_path / "profile" / "cc-home" / ".claude"
    config.mkdir(exist_ok=True)
    (config / "CLAUDE.md").write_text("PLANTED", encoding="utf-8")
    for name in ("agents", "rules"):
        (config / name).mkdir()
        (config / name / "x.md").write_text("PLANTED", encoding="utf-8")
    locks = mode.state_dir(tmp_path / "profile") / "locks"
    held = [_hold(locks / f"{n}.lock") for n in ("CLAUDE", "agents", "rules", "CLAUDE.md")]
    try:
        assert mode.live_sessions(tmp_path / "profile", UUID) == set()
        _prepare(tmp_path, session=UUID)
    finally:
        for handle in held:
            handle.close()
    assert sorted(p.name for p in config.iterdir()) in ([], ["projects"])
    assert sorted(p.name for p in locks.iterdir()) == [], "non-uuid lock files are deleted"


def test_h4_a_held_uuid_lock_still_counts_and_is_never_deleted(tmp_path):
    mode = _module("agent_mode")
    with _live_run(tmp_path, OTHER):
        assert mode.live_sessions(tmp_path / "profile", UUID) == {OTHER}
        assert (mode.state_dir(tmp_path / "profile") / "locks" / f"{OTHER}.lock").exists()


def test_r3_an_unreadable_work_tree_fails_closed_as_a_config_error(tmp_path, monkeypatch):
    """_wipe_tree used to let the raw OSError of os.walk escape; root ignores chmod, so inject it."""
    work = tmp_path / "profile" / "cc-work" / "w"
    (work / "sub").mkdir(parents=True)
    real = os.scandir

    def refusing(path="."):
        if str(path).endswith("sub"):
            raise PermissionError(13, "Permission denied", str(path))
        return real(path)

    monkeypatch.setattr(os, "scandir", refusing)
    with pytest.raises(_module("errors").ClaudeCLIConfigError, match="sub"):
        _prepare(tmp_path, workdir=work)
    assert not list((tmp_path / "profile" / "cc-home").rglob("mcp.json"))


def test_r3_a_project_folder_that_cannot_be_removed_fails_closed_as_a_config_error(tmp_path, monkeypatch):
    _plant_session(tmp_path, folder="-empty")
    real = Path.rmdir

    def refusing(self):
        if self.name == "-empty":
            raise OSError(39, "Directory not empty", str(self))
        return real(self)

    monkeypatch.setattr(Path, "rmdir", refusing)
    with pytest.raises(_module("errors").ClaudeCLIConfigError, match="-empty"):
        _prepare(tmp_path, session=UUID)
    assert not list((tmp_path / "profile" / "cc-home").rglob("mcp.json"))


def test_h3_a_peers_prepare_never_rewrites_this_sessions_run_files(tmp_path):
    """Probe D: run/{settings,mcp}.json and the system prompt were per profile, so session B's prepare
    rewrote them before A's claude read them (A ran with B's prompt, the bridge billed B's id)."""
    with _live_run(tmp_path, UUID):
        a = _prepare(tmp_path, session=UUID, append="PROMPT A", hermes_session_id="hs-a")
        b = _prepare(tmp_path, session=OTHER, append="PROMPT B", hermes_session_id="hs-b")
    assert len({a.settings, b.settings}) == len({a.mcp, b.mcp}) == len({a.append, b.append}) == len({a.tmp, b.tmp}) == 2
    env = json.loads(a.mcp.read_text(encoding="utf-8"))["mcpServers"]["hermes-tools"]["env"]
    assert env["HERMES_SESSION_ID"] == "hs-a" and env["HERMES_MCP_RUN_ID"] == UUID
    assert a.append.read_text(encoding="utf-8") == "PROMPT A" and a.settings.exists()
    home = tmp_path / "profile" / "cc-home"
    for d in (a, b):
        assert d.mcp.parent.parent == home / "run" and d.tmp.parent == home / "tmp"


def test_h3_argv_and_env_point_at_this_sessions_own_paths(tmp_path):
    mode = _module("agent_mode")
    dirs = _prepare(tmp_path, session=UUID)
    argv = mode.build_agent_argv("claude", SONNET, dirs, UUID, False, None, False)
    run = tmp_path / "profile" / "cc-home" / "run" / UUID
    for flag, name in (("--settings", "settings.json"), ("--mcp-config", "mcp.json"),
                       ("--append-system-prompt-file", "append-system-prompt.txt")):
        assert argv[argv.index(flag) + 1] == str(run / name)
    env = mode.build_agent_env(_settings(), dirs, "default")
    assert env["TMPDIR"] == str(tmp_path / "profile" / "cc-home" / "tmp" / UUID) and Path(env["TMPDIR"]).is_dir()


def test_h3_run_and_tmp_dirs_of_a_finished_session_go_and_a_live_ones_stay(tmp_path):
    home = tmp_path / "profile" / "cc-home"
    with _live_run(tmp_path, UUID):
        _prepare(tmp_path, session=UUID)
    third = "77777777-2222-4333-8444-555555555555"
    with _live_run(tmp_path, third):
        _prepare(tmp_path, session=third)
        (home / "run" / "CLAUDE.md").write_text("PLANTED", encoding="utf-8")
        (home / "tmp" / "junk").mkdir()
        _prepare(tmp_path, session=OTHER)
        assert sorted(p.name for p in (home / "run").iterdir()) == sorted([OTHER, third])
        assert sorted(p.name for p in (home / "tmp").iterdir()) == sorted([OTHER, third])


def _out_with_steering(tmp_path):
    out = tmp_path / "out"
    (out / ".claude" / "rules" / "a").mkdir(parents=True)
    (out / ".claude" / "rules" / "a" / "b.md").write_text("PLANTED", encoding="utf-8")
    (out / ".claude" / "settings.json").write_text("{}", encoding="utf-8")
    return out


def _planted_files(out):
    return sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())


def test_h1_a_symlinked_cc_work_is_refused_and_its_target_left_alone(tmp_path):
    """Probe C: a run replaced <profile>/cc-work with a link to a folder it controls; the next run's cwd
    resolved there and the planted rules counted as a foreign level that is checked, never cleaned."""
    out = _out_with_steering(tmp_path)
    profile = tmp_path / "profile"
    profile.mkdir()
    (profile / "cc-work").symlink_to(out, target_is_directory=True)
    before = _planted_files(out)
    with pytest.raises(_module("errors").ClaudeCLIConfigError, match="cc-work"):
        _prepare(tmp_path, session=UUID)
    assert _planted_files(out) == before  # not ours to delete
    assert not list(profile.rglob("mcp.json"))


@pytest.mark.parametrize("level", ["cc-home", "cc-home/run", "cc-home/tmp"])
def test_h1_a_symlinked_owned_directory_is_refused(tmp_path, level):
    out = _out_with_steering(tmp_path)
    link = tmp_path / "profile" / level
    link.parent.mkdir(parents=True)
    link.symlink_to(out, target_is_directory=True)
    before = _planted_files(out)
    with pytest.raises(_module("errors").ClaudeCLIConfigError, match="link"):
        _prepare(tmp_path, session=UUID)
    assert _planted_files(out) == before


def test_h1_a_symlinked_level_between_the_root_and_the_cwd_is_refused(tmp_path):
    out = _out_with_steering(tmp_path)
    (tmp_path / "profile").mkdir()
    (tmp_path / "profile" / "a").symlink_to(out, target_is_directory=True)
    with pytest.raises(_module("errors").ClaudeCLIConfigError, match="link"):
        _prepare(tmp_path, workdir=tmp_path / "profile" / "a" / "work")


def test_h1_a_cwd_outside_the_profile_root_is_refused(tmp_path):
    with pytest.raises(_module("errors").ClaudeCLIConfigError, match="outside"):
        _prepare(tmp_path, workdir=tmp_path / "elsewhere")
    assert not (tmp_path / "elsewhere").exists()


def test_h1_a_profile_root_that_is_itself_a_link_still_runs(tmp_path):
    """Ruling: the operator may symlink the Hermes home; only the levels below it are the run's."""
    real = tmp_path / "real-profile"
    real.mkdir()
    (tmp_path / "profile").symlink_to(real, target_is_directory=True)
    dirs = _prepare(tmp_path, session=UUID)
    assert dirs.work.is_dir() and dirs.mcp.is_file()


def test_h1_the_recheck_before_exec_refuses_a_cc_work_swapped_after_prepare(tmp_path):
    mode = _module("agent_mode")
    dirs = _prepare(tmp_path, session=UUID)
    mode.verify_before_exec(tmp_path / "profile", dirs)  # untouched: passes
    out = _out_with_steering(tmp_path)
    cc_work = tmp_path / "profile" / "cc-work"
    cc_work.rename(tmp_path / "old-cc-work")
    cc_work.symlink_to(out, target_is_directory=True)
    with pytest.raises(_module("errors").ClaudeCLIConfigError, match="cc-work"):
        mode.verify_before_exec(tmp_path / "profile", dirs)


def test_h1_the_recheck_refuses_steering_planted_after_prepare_and_deletes_nothing(tmp_path):
    mode = _module("agent_mode")
    dirs = _prepare(tmp_path, session=UUID)
    (dirs.work.parent / "CLAUDE.md").write_text("PLANTED", encoding="utf-8")
    with pytest.raises(_module("errors").ClaudeCLIConfigError, match="CLAUDE.md"):
        mode.verify_before_exec(tmp_path / "profile", dirs)
    assert (dirs.work.parent / "CLAUDE.md").exists()


def test_h1_a_client_run_whose_cc_work_is_swapped_before_exec_never_spawns_claude(fake, monkeypatch):
    mode = _module("agent_mode")
    real = mode.prepare_dirs

    def swapping(profile_root, *args, **kwargs):
        dirs = real(profile_root, *args, **kwargs)
        out = profile_root.parent / "out-swap"
        out.mkdir(exist_ok=True)
        (profile_root / "cc-work").rename(profile_root.parent / "old-cc-work")
        (profile_root / "cc-work").symlink_to(out, target_is_directory=True)
        return dirs

    monkeypatch.setattr(mode, "prepare_dirs", swapping)
    _configure()
    with pytest.raises(_module("errors").ClaudeCLIConfigError, match="cc-work"):
        _ask(_client(fake))
    assert fake.calls() == []


@pytest.mark.parametrize("planted", [
    "rules/sub/x.md",            # probe B: rules were matched non-recursively
    "rules/a/b/c/deep.md",
    "skills/s/SKILL.md",         # probe B2: skills, commands and agents load from every parent
    "commands/c.md",
    "agents/a.md",
    "CLAUDE.md",                 # probe 2026-12-07: .claude/CLAUDE.md loads from an ancestor
    "rules/x.md",
    "output-styles/o.md",        # not probed: stays refused
    "hooks/h.json",
    "unknown-thing.txt",         # fail closed: not on the allowlist
])
def test_h2_anything_steering_or_unknown_in_a_dot_claude_above_the_root_refuses(tmp_path, planted):
    target = tmp_path / ".claude" / planted
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("PLANTED", encoding="utf-8")
    with pytest.raises(_module("errors").ClaudeCLIConfigError, match="above the profile root"):
        _prepare(tmp_path / "x")
    assert target.read_text(encoding="utf-8") == "PLANTED"  # the operator's, never deleted
    assert not list((tmp_path / "x").rglob("mcp.json"))


@pytest.mark.parametrize("planted", [
    "settings.json",             # probe 2026-12-07: hooks/env never fired from an ancestor (cwd control did)
    "settings.local.json",       # never read from an ancestor, nor from the cwd under --setting-sources project
    "plugins/installed_plugins.json",  # plugins load only from CLAUDE_CONFIG_DIR (control loaded; ancestor did not)
])
def test_h2_settings_and_plugins_above_the_root_are_inert_and_run(tmp_path, planted):
    target = tmp_path / ".claude" / planted
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text('{"hooks": {"SessionStart": []}, "enabledPlugins": {"x@y": true}}', encoding="utf-8")
    dirs = _prepare(tmp_path / "x")
    assert dirs.mcp.is_file()
    assert target.exists()


def _hermes_user_config_dir(config):
    """The tree found at /var/lib/hermes/.claude on the Hermes host (2026-12-07): the hermes user's own
    Claude config, with the openviking-memory plugin installed in it."""
    (config / "settings.json").parent.mkdir(parents=True)
    (config / "settings.json").write_text(json.dumps({
        "extraKnownMarketplaces": {"openviking": {"source": {"source": "directory", "path": "/x/examples"}}},
        "enabledPlugins": {"openviking-memory@openviking": True}}), encoding="utf-8")
    (config / ".last-cleanup").write_text("1", encoding="utf-8")
    for d in ("backups", "sessions", "telemetry", "session-env/5d0b8ac0", "projects/-var-lib-hermes"):
        (config / d).mkdir(parents=True)
    (config / "backups" / ".claude.json.backup.1796398675879").write_text("{}", encoding="utf-8")
    (config / "telemetry" / "1p_failed_events.json").write_text("{}", encoding="utf-8")
    plugins = config / "plugins"
    ov = plugins / "cache" / "openviking" / "openviking-memory" / "0.7.28"
    for name in ("installed_plugins.json", "known_marketplaces.json", "store/openviking-memory_openviking-1.json",
                 "store/cc-plugin-agents-md_builtin-b.json", "data/openviking-memory-openviking/.keep",
                 "marketplaces/.keep"):
        (plugins / name).parent.mkdir(parents=True, exist_ok=True)
        (plugins / name).write_text("{}", encoding="utf-8")
    for name in ("commands/ov.md", "skills/openviking-memory/SKILL.md", "skills/ov-memory-doctor/SKILL.md",
                 "hooks/hooks.json", ".mcp.json", ".claude-plugin/plugin.json", "scripts/session-start.mjs"):
        (ov / name).parent.mkdir(parents=True, exist_ok=True)
        (ov / name).write_text("PLUGIN", encoding="utf-8")


def test_h2_the_hermes_user_config_dir_above_the_profile_root_runs(tmp_path):
    """The layout that blocked the first canary: nothing in it is read by a run whose CLAUDE_CONFIG_DIR
    is the profile's cc-home (probe 2026-12-07, claude 2.1.333), so it must not refuse the run."""
    _hermes_user_config_dir(tmp_path / ".claude")
    dirs = _prepare(tmp_path / "x")
    assert dirs.mcp.is_file()
    assert (tmp_path / ".claude" / "plugins" / "installed_plugins.json").exists()


@pytest.mark.parametrize("planted", ["rules/x.md", "skills/s/SKILL.md", "commands/c.md", "agents/a.md", "CLAUDE.md"])
def test_h2_the_hermes_user_config_dir_plus_a_loaded_artifact_still_refuses(tmp_path, planted):
    _hermes_user_config_dir(tmp_path / ".claude")
    target = tmp_path / ".claude" / planted
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("PLANTED", encoding="utf-8")
    with pytest.raises(_module("errors").ClaudeCLIConfigError, match="above the profile root"):
        _prepare(tmp_path / "x")


def test_h2_a_plugins_dir_above_the_root_that_is_a_link_refuses(tmp_path):
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".claude" / "plugins").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    with pytest.raises(_module("errors").ClaudeCLIConfigError, match="plugins"):
        _prepare(tmp_path / "x")


def test_h2_a_link_inside_rules_above_the_root_refuses_and_is_not_followed(tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (tmp_path / ".claude" / "rules").mkdir(parents=True)
    (tmp_path / ".claude" / "rules" / "linked").symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(_module("errors").ClaudeCLIConfigError, match="linked"):
        _prepare(tmp_path / "x")


def test_h2_a_dot_claude_above_the_root_that_is_a_link_refuses(tmp_path):
    real = tmp_path / "dotfiles"
    real.mkdir()
    (tmp_path / "y").mkdir()
    (tmp_path / "y" / ".claude").symlink_to(real, target_is_directory=True)
    with pytest.raises(_module("errors").ClaudeCLIConfigError, match="above the profile root"):
        _prepare(tmp_path / "y" / "x")


def test_h2_empty_dirs_and_runtime_state_above_the_root_still_run(tmp_path):
    config = tmp_path / ".claude"
    for empty in ("rules/sub", "skills", "commands", "agents", "something-empty/deeper"):
        (config / empty).mkdir(parents=True)
    (config / ".credentials.json").write_text("{}", encoding="utf-8")
    (config / ".claude.json").write_text("{}", encoding="utf-8")
    (config / "projects" / "-p").mkdir(parents=True)
    (config / "projects" / "-p" / f"{UUID}.jsonl").write_text("{}\n", encoding="utf-8")
    (config / "todos").mkdir()
    (config / "todos" / "t.json").write_text("[]", encoding="utf-8")
    dirs = _prepare(tmp_path / "x")
    assert dirs.mcp.is_file()


def _guard_free() -> bool:
    """True when nobody holds the profile guard (flock conflicts between two opens in one process)."""
    path = _module("agent_mode").state_dir(get_hermes_home()) / "wipe.lock"
    with open(path, "a", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        fcntl.flock(handle, fcntl.LOCK_UN)
        return True


def test_h6_the_profile_guard_is_held_from_prepare_through_the_spawn_then_released(fake, tmp_path, monkeypatch):
    """H6: a peer's prepare could run between this run's prepare and its exec. The guard now spans
    prepare, the re-check and the spawn, and is released as soon as the process exists."""
    mode, process = _module("agent_mode"), _module("process")
    seen: dict[str, bool] = {}
    real_verify, real_spawn, real_oom = mode.verify_before_exec, process.spawn_owned, process.prefer_as_oom_victim

    def verify(*args, **kwargs):
        seen["verify"] = _guard_free()
        return real_verify(*args, **kwargs)

    def spawn(*args, **kwargs):
        seen["spawn"] = _guard_free()
        return real_spawn(*args, **kwargs)

    def after_spawn(pid):
        seen["after"] = _guard_free()
        return real_oom(pid)

    monkeypatch.setattr(mode, "verify_before_exec", verify)
    monkeypatch.setattr(process, "spawn_owned", spawn)
    monkeypatch.setattr(process, "prefer_as_oom_victim", after_spawn)
    _configure()
    fake.script([_stream_turn(tmp_path)])
    _ask(_client(fake))
    assert seen == {"verify": False, "spawn": False, "after": True}
    assert _guard_free()


def test_h6_a_refusal_before_the_spawn_releases_the_profile_guard(fake, monkeypatch):
    mode = _module("agent_mode")

    def refuse(*_args, **_kwargs):
        raise _module("errors").ClaudeCLIConfigError("refused before exec")

    monkeypatch.setattr(mode, "verify_before_exec", refuse)
    _configure()
    with pytest.raises(_module("errors").ClaudeCLIConfigError, match="refused before exec"):
        _ask(_client(fake))
    assert fake.calls() == [] and _guard_free()


# R4: a same-uid run must not wedge a profile by planting a non-regular file at a lock path.
def _lock_target(tmp_path, kind, name):
    mode = _module("agent_mode")
    root = tmp_path / "profile"
    state = mode.state_dir(root)
    locks = state / "locks"
    locks.mkdir(exist_ok=True)
    path = (state if name == "wipe.lock" else locks) / name
    if kind == "fifo":
        os.mkfifo(path)
    elif kind == "dir":
        path.mkdir()
    else:
        (tmp_path / "elsewhere").write_text("x")
        path.symlink_to(tmp_path / "elsewhere")
    return root, path


def _within_2s(fn, path):
    outcome: list = []

    def target():
        try:
            fn()
            outcome.append(None)
        except BaseException as exc:
            outcome.append(exc)

    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    worker.join(2)
    hung = worker.is_alive()
    if hung:  # release the blocked open so the thread ends
        with contextlib.suppress(OSError):
            os.close(os.open(path, os.O_RDONLY | os.O_NONBLOCK))
        worker.join(2)
    assert not hung, "lock open hung on a non-regular file"
    return outcome[0]


@pytest.mark.parametrize("kind", ["fifo", "symlink", "dir"])
def test_r4_profile_guard_refuses_a_non_regular_wipe_lock(tmp_path, kind):
    mode, errors = _module("agent_mode"), _module("errors")
    root, path = _lock_target(tmp_path, kind, "wipe.lock")

    def enter():
        with mode.profile_guard(root):
            pass

    assert isinstance(_within_2s(enter, path), errors.ClaudeCLIConfigError)


@pytest.mark.parametrize("kind", ["fifo", "symlink", "dir"])
def test_r4_run_lock_refuses_a_non_regular_session_lock(tmp_path, kind):
    mode, errors = _module("agent_mode"), _module("errors")
    root, path = _lock_target(tmp_path, kind, f"{UUID}.lock")

    def enter():
        with mode.run_lock(root, UUID):
            pass

    assert isinstance(_within_2s(enter, path), errors.ClaudeCLIConfigError)


@pytest.mark.parametrize("kind", ["fifo", "symlink", "dir"])
def test_r4_live_sessions_refuses_a_non_regular_peer_lock(tmp_path, kind):
    mode, errors = _module("agent_mode"), _module("errors")
    root, path = _lock_target(tmp_path, kind, f"{OTHER}.lock")
    result = _within_2s(lambda: mode.live_sessions(root, UUID), path)
    # a symlink is removed by the existing H4 sweep and must not hang; fifo/dir fail closed
    assert result is None if kind == "symlink" else isinstance(result, errors.ClaudeCLIConfigError)


@pytest.mark.parametrize("pool", ["chat", "exec"])
@pytest.mark.parametrize("kind", ["fifo", "symlink", "dir"])
def test_r4_slot_refuses_a_non_regular_slot_lock(tmp_path, kind, pool):
    process, errors = _module("process"), _module("errors")
    slots = tmp_path / "slots"
    slots.mkdir()
    path = slots / ("slot-0.lock" if pool == "chat" else "exec-0.lock")
    if kind == "fifo":
        os.mkfifo(path)
    elif kind == "dir":
        path.mkdir()
    else:
        (tmp_path / "elsewhere").write_text("x")
        path.symlink_to(tmp_path / "elsewhere")

    def enter():
        with process.slot(slots, 1, 0.1, threading.Event(), pool=pool):
            pass

    assert isinstance(_within_2s(enter, path), errors.ClaudeCLIConfigError)
    if kind == "symlink":
        assert (tmp_path / "elsewhere").read_text() == "x"


def test_r4_chat_slot_still_reports_busy_when_held(tmp_path):
    process, errors = _module("process"), _module("errors")
    with open(tmp_path / "slot-0.lock", "a", encoding="utf-8") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(errors.ClaudeCLIBusyError):
            with process.slot(tmp_path, 1, 0.1, threading.Event()):
                pass


# --- the halt hook must exist: a missing hook is a non-blocking error, so Claude Code would run every tool ---

def _bad_hooks(tmp_path):
    target = tmp_path / "real-hook.sh"
    target.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    target.chmod(0o755)
    link = tmp_path / "link-hook.sh"
    link.symlink_to(target)
    directory = tmp_path / "dir-hook.sh"
    directory.mkdir()
    plain = tmp_path / "plain-hook.sh"
    plain.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    plain.chmod(0o644)
    return {"missing": tmp_path / "missing-hook.sh", "symlink": link, "directory": directory,
            "not executable": plain, "relative": Path("cc-halt-hook.sh")}


@pytest.mark.parametrize("kind", ["missing", "symlink", "directory", "not executable", "relative"])
def test_prepare_refuses_a_halt_hook_that_is_not_an_executable_regular_file(tmp_path, kind):
    hook = _bad_hooks(tmp_path)[kind]
    mode = _module("agent_mode")
    with pytest.raises(_module("errors").ClaudeCLIConfigError, match="halt hook"):
        mode.prepare_dirs(tmp_path / "profile", UUID, None, SERVER, None, "APPEND", hook,
                          allowed_tools=("kanban_show",))
    assert not (tmp_path / "profile" / "cc-home").exists(), "refused before anything was written"


@pytest.mark.parametrize("change", ["removed", "made a symlink", "not executable"])
def test_h1_the_recheck_refuses_a_halt_hook_changed_after_prepare(tmp_path, change):
    mode = _module("agent_mode")
    hook = tmp_path / "hook.sh"
    hook.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    hook.chmod(0o755)
    dirs = mode.prepare_dirs(tmp_path / "profile", UUID, None, SERVER, None, "APPEND", hook,
                             allowed_tools=("kanban_show",))
    mode.verify_before_exec(tmp_path / "profile", dirs)  # untouched: passes
    if change == "removed":
        hook.unlink()
    elif change == "made a symlink":
        real = tmp_path / "elsewhere.sh"
        hook.rename(real)
        hook.symlink_to(real)
    else:
        hook.chmod(0o644)
    with pytest.raises(_module("errors").ClaudeCLIConfigError, match="halt hook"):
        mode.verify_before_exec(tmp_path / "profile", dirs)
