"""Tests for the hermes-tools-as-MCP server module surface.

We don't run a live MCP session in unit tests — that requires the codex
subprocess + client + an event loop. These tests pin the static
contract: the module imports, the EXPOSED_TOOLS list is sane, and the
build helper assembles a server when the SDK is present.
"""

from __future__ import annotations

import asyncio
import inspect

import pytest

from agent.transports.hermes_tools_mcp_server import (
    _signature_from_schema,
)


class TestSignatureFromSchema:
    """Test the JSON Schema -> Python signature conversion."""

    def test_simple_required_string_param(self):
        """A required string param becomes str with no default."""
        schema = {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        }
        sig, annots = _signature_from_schema(schema)

        assert len(sig.parameters) == 1
        param = sig.parameters["query"]
        assert param.name == "query"
        assert param.kind == inspect.Parameter.KEYWORD_ONLY
        assert annots["query"] is str
        assert param.default is inspect.Parameter.empty


    def test_skip_private_params(self):
        """Params starting with '_' are excluded from the signature."""
        schema = {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "_internal": {"type": "string"},
            },
            "required": ["query", "_internal"],
        }
        sig, annots = _signature_from_schema(schema)

        assert "_internal" not in sig.parameters
        assert "_internal" not in annots
        assert "query" in sig.parameters

    def test_all_json_types(self):
        """All JSON schema types map to correct Python types."""
        schema = {
            "type": "object",
            "properties": {
                "s": {"type": "string"},
                "i": {"type": "integer"},
                "n": {"type": "number"},
                "b": {"type": "boolean"},
                "a": {"type": "array"},
                "o": {"type": "object"},
            },
            "required": ["s", "i", "n", "b", "a", "o"],
        }
        _sig, annots = _signature_from_schema(schema)

        assert annots["s"] is str
        assert annots["i"] is int
        assert annots["n"] is float
        assert annots["b"] is bool
        assert annots["a"] is list
        assert annots["o"] is dict


class TestAdvertisedParameters:
    """What a Codex model reads about a parameter comes from the schema this server lists."""

    def test_listed_schema_keeps_each_parameter_description_and_limit(self):
        import asyncio

        from mcp.server import MCPServer

        schema = {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Text to search for."},
                "limit": {"type": "integer", "description": "Rows to return.", "default": 5, "minimum": 1, "maximum": 100},
                "urls": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
                "mode": {"type": "string", "enum": ["fast", "deep"]},
            },
            "required": ["query"],
        }
        sig, annots = _signature_from_schema(schema)

        def search(**arguments):
            return "{}"

        search.__signature__ = sig
        search.__annotations__ = {**annots, "return": str}
        server = MCPServer("probe")
        server.add_tool(search, name="search", description="Search.")
        listed = asyncio.run(server.list_tools())[0].model_dump()
        advertised = next(value for key, value in listed.items() if key.lower().startswith("input"))["properties"]

        assert advertised["query"]["description"] == "Text to search for."
        assert {key: advertised["limit"][key] for key in ("description", "default", "minimum", "maximum")} == {
            "description": "Rows to return.", "default": 5, "minimum": 1, "maximum": 100}
        assert advertised["urls"]["items"] == {"type": "string"} and advertised["urls"]["maxItems"] == 5
        assert advertised["mode"]["enum"] == ["fast", "deep"]

    def test_value_past_an_advertised_limit_still_reaches_the_tool(self):
        """Hermes's own handler cuts or refuses past a limit; the SDK must not refuse first."""
        import asyncio

        from mcp.server import MCPServer

        sig, annots = _signature_from_schema({
            "type": "object", "properties": {"limit": {"type": "integer", "maximum": 100}}, "required": ["limit"]})
        received = []

        def search(**arguments):
            received.append(arguments)
            return "{}"

        search.__signature__ = sig
        search.__annotations__ = {**annots, "return": str}
        server = MCPServer("probe")
        server.add_tool(search, name="search", description="Search.")
        asyncio.run(server.call_tool("search", {"limit": 500}))

        assert received == [{"limit": 500}]


class TestModuleSurface:

    def test_exposed_tools_are_safe_subset(self):
        """We MUST NOT expose tools codex already has, because codex'
        own builtins are better-integrated with its sandbox + approvals.
        Specifically: no terminal/shell, no read_file/write_file, no
        patch — those are codex's built-in tools."""
        from agent.transports.hermes_tools_mcp_server import EXPOSED_TOOLS
        forbidden = {
            "terminal", "shell", "read_file", "write_file", "patch",
            "search_files", "process",
        }
        leaked = forbidden & set(EXPOSED_TOOLS)
        assert not leaked, (
            f"these tools must NOT be exposed via the codex callback "
            f"because codex has built-in equivalents: {leaked}"
        )


    def test_every_exposed_tool_is_a_core_registered_tool(self):
        """Each exposed name must dispatch through handle_function_call in a plain Hermes process:
        a name only a plugin registers (the camofox plugin's browser_navigate & co.) is not core."""
        from tools import schemas as tool_schemas
        from agent.transports.hermes_tools_mcp_server import EXPOSED_TOOLS
        missing = set(EXPOSED_TOOLS) - set(tool_schemas.get_all_tool_names())
        assert not missing, f"EXPOSED_TOOLS names no core tool registers: {sorted(missing)}"


class TestMain:
    def test_main_returns_2_when_mcp_unavailable(self, monkeypatch):
        """When the mcp package isn't installed, main() should exit
        cleanly with code 2 and an install hint, not crash."""
        import agent.transports.hermes_tools_mcp_server as m

        def boom_build(*a, **kw):
            raise ImportError("mcp not installed")

        monkeypatch.setattr(m, "_build_server", boom_build)
        rc = m.main(["--verbose"])
        assert rc == 2

    def test_main_handles_keyboard_interrupt(self, monkeypatch):
        import agent.transports.hermes_tools_mcp_server as m

        class FakeServer:
            def run(self):
                raise KeyboardInterrupt()

        monkeypatch.setattr(m, "_build_server", lambda: FakeServer())
        rc = m.main([])
        assert rc == 0

    def test_main_returns_1_on_runtime_error(self, monkeypatch):
        import agent.transports.hermes_tools_mcp_server as m

        class CrashingServer:
            def run(self):
                raise RuntimeError("boom")

        monkeypatch.setattr(m, "_build_server", lambda: CrashingServer())
        rc = m.main([])
        assert rc == 1


class TestBridgeSet:
    """The per-profile exported set and the terminal-call idempotency used by claude-cli agent mode
    (plan 2026-12-06 Task 20). Identity comes from env the provider wrote, never from a tool argument."""

    def test_unset_env_keeps_full_set(self):
        from agent.transports.hermes_tools_mcp_server import EXPOSED_TOOLS, selected_tools
        assert selected_tools({}) == EXPOSED_TOOLS
        assert selected_tools({"HERMES_MCP_ALLOWED_TOOLS": ""}) == EXPOSED_TOOLS
        assert "cronjob_manage" not in EXPOSED_TOOLS  # the codex transport must keep today's set

    def test_allowed_tools_env_narrows_set(self):
        from agent.transports.hermes_tools_mcp_server import selected_tools
        env = {"HERMES_MCP_ALLOWED_TOOLS": " kanban_show, web_search ,kanban_show"}
        assert selected_tools(env) == ("web_search", "kanban_show")  # canonical order, no duplicates

    def test_cronjob_manage_exposed_only_when_named(self):
        from agent.transports.hermes_tools_mcp_server import selected_tools
        assert "cronjob_manage" not in selected_tools({"HERMES_MCP_ALLOWED_TOOLS": "kanban_show"})
        assert selected_tools({"HERMES_MCP_ALLOWED_TOOLS": "kanban_show,cronjob_manage"}) == \
            ("kanban_show", "cronjob_manage")

    def test_unknown_allowed_tool_is_startup_error(self, monkeypatch, capsys):
        import agent.transports.hermes_tools_mcp_server as m
        import pytest
        with pytest.raises(ValueError, match="terminal"):
            m.selected_tools({"HERMES_MCP_ALLOWED_TOOLS": "kanban_show,terminal"})
        monkeypatch.setenv("HERMES_MCP_ALLOWED_TOOLS", "terminal")
        assert m.main([]) == 2
        assert "terminal" in capsys.readouterr().err

    def test_run_id_not_a_tool_argument(self):
        import model_tools
        from agent.transports.hermes_tools_mcp_server import EXPOSED_TOOLS, OPTIONAL_TOOLS
        defs = {d["function"]["name"]: d["function"] for d in model_tools.get_tool_definitions(quiet_mode=True)
                if d.get("type") == "function"}
        exported = [defs[n] for n in (*EXPOSED_TOOLS, *OPTIONAL_TOOLS) if n in defs]
        assert exported
        for spec in exported:
            properties = set((spec.get("parameters") or {}).get("properties") or {})
            assert not properties & {"run_id", "session_id", "hermes_session_id", "mcp_run_id"}, spec["name"]

    def _dispatcher(self):
        calls = []

        def dispatch(name, args):
            calls.append((name, dict(args)))
            return f"done-{len(calls)}"
        return calls, dispatch

    def test_kanban_complete_idempotent_per_run_id(self, tmp_path):
        from agent.transports.hermes_tools_mcp_server import idempotent_dispatch
        env = {"HERMES_MCP_RUN_ID": "run-1", "HERMES_HOME": str(tmp_path)}
        calls, dispatch = self._dispatcher()
        first = idempotent_dispatch("kanban_complete", {"task_id": "t_1", "summary": "ok"}, dispatch, env)
        again = idempotent_dispatch("kanban_complete", {"task_id": "t_1", "summary": "ok again"}, dispatch, env)
        assert first == again == "done-1" and len(calls) == 1  # one completion
        # Another task, another tool and another run each get their own record.
        idempotent_dispatch("kanban_complete", {"task_id": "t_2"}, dispatch, env)
        idempotent_dispatch("kanban_block", {"task_id": "t_1", "reason": "x"}, dispatch, env)
        idempotent_dispatch("kanban_complete", {"task_id": "t_1"}, dispatch, {**env, "HERMES_MCP_RUN_ID": "run-2"})
        assert len(calls) == 4
        assert len(list((tmp_path / "mcp-idempotency").glob("*.json"))) == 4

    def test_other_tools_and_an_unset_run_id_are_untouched(self, tmp_path):
        from agent.transports.hermes_tools_mcp_server import idempotent_dispatch
        env = {"HERMES_MCP_RUN_ID": "run-1", "HERMES_HOME": str(tmp_path)}
        calls, dispatch = self._dispatcher()
        for _ in range(2):
            idempotent_dispatch("kanban_comment", {"task_id": "t_1", "body": "hi"}, dispatch, env)
            idempotent_dispatch("kanban_complete", {"task_id": "t_1"}, dispatch, {"HERMES_HOME": str(tmp_path)})
        assert len(calls) == 4 and not (tmp_path / "mcp-idempotency").exists()

    def test_a_claim_without_a_result_is_not_run_twice(self, tmp_path):
        """A kill between claim and result leaves the outcome unknown: the repeat is told to look, never re-run."""
        import hashlib
        from agent.transports.hermes_tools_mcp_server import idempotent_dispatch
        env = {"HERMES_MCP_RUN_ID": "run-1", "HERMES_HOME": str(tmp_path)}
        key = hashlib.sha256(b"run-1\0kanban_complete\0t_1").hexdigest()
        (tmp_path / "mcp-idempotency").mkdir()
        (tmp_path / "mcp-idempotency" / f"{key}.json").write_text("", encoding="utf-8")
        calls, dispatch = self._dispatcher()
        out = idempotent_dispatch("kanban_complete", {"task_id": "t_1"}, dispatch, env)
        assert not calls and "kanban_show" in out and "error" in out

    def test_a_failed_call_releases_its_claim(self, tmp_path):
        import pytest
        from agent.transports.hermes_tools_mcp_server import idempotent_dispatch
        env = {"HERMES_MCP_RUN_ID": "run-1", "HERMES_HOME": str(tmp_path)}

        def boom(name, args):
            raise RuntimeError("db locked")
        with pytest.raises(RuntimeError):
            idempotent_dispatch("kanban_complete", {"task_id": "t_1"}, boom, env)
        _calls, dispatch = self._dispatcher()
        assert idempotent_dispatch("kanban_complete", {"task_id": "t_1"}, dispatch, env) == "done-1"

    def test_a_released_claim_after_an_error_payload(self, tmp_path):
        """A transient tool error is not a completion: the same run may try again."""
        from agent.transports.hermes_tools_mcp_server import idempotent_dispatch
        env = {"HERMES_MCP_RUN_ID": "run-1", "HERMES_HOME": str(tmp_path)}
        answers = iter(['{"error": "database is locked"}', '{"ok": true}', '{"never": 1}'])

        def dispatch(name, args):
            return next(answers)

        assert "locked" in idempotent_dispatch("kanban_complete", {"task_id": "t_1"}, dispatch, env)
        assert idempotent_dispatch("kanban_complete", {"task_id": "t_1"}, dispatch, env) == '{"ok": true}'
        assert idempotent_dispatch("kanban_complete", {"task_id": "t_1"}, dispatch, env) == '{"ok": true}'


class TestBuiltServer:
    """What ``_build_server`` really registers (audit F1: kanban tools exist only behind the toolset)."""

    @staticmethod
    def _build(monkeypatch, tmp_path, allowed, defs=None):
        import contextvars
        import mcp.server
        import tools.schemas as model_tools
        import agent.transports.hermes_tools_mcp_server as m

        class Stub:
            def __init__(self, *a, **k):
                self.names = []

            def add_tool(self, fn, name=None, description=None):
                self.names.append(name)

        monkeypatch.setattr(mcp.server, "MCPServer", Stub, raising=False)
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        monkeypatch.setenv("HERMES_MCP_ALLOWED_TOOLS", allowed)
        monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
        monkeypatch.delenv("HERMES_GATEWAY_SESSION", raising=False)
        if defs is not None:
            monkeypatch.setattr(model_tools, "get_tool_definitions", lambda **kw: defs)
        return contextvars.copy_context().run(m._build_server)

    def test_kanban_and_cronjob_register_without_the_profile_toolset(self, monkeypatch, tmp_path):
        server = self._build(monkeypatch, tmp_path, "kanban_show,kanban_complete,cronjob_manage")
        assert sorted(server.names) == ["cronjob_manage", "kanban_complete", "kanban_show"]

    def test_a_named_tool_that_is_not_registered_is_a_startup_error(self, monkeypatch, tmp_path):
        import pytest
        defs = [{"type": "function", "function": {"name": "kanban_show", "description": "d", "parameters": {}}}]
        with pytest.raises(ValueError, match="web_search"):
            self._build(monkeypatch, tmp_path, "kanban_show,web_search", defs=defs)


class TestAllowlistEnforcement:
    """F4: the bridge itself enforces ``HERMES_MCP_ALLOWED_TOOLS``. Agent mode (a run id in the env) never
    serves without one, and a call outside the list is refused when it arrives."""

    @staticmethod
    def _build(monkeypatch, tmp_path, allowed, run_id="run-1"):
        import contextvars
        import mcp.server
        import agent.transports.hermes_tools_mcp_server as m

        class Stub:
            def __init__(self, *a, **k):
                self.handlers = {}

            def add_tool(self, fn, name=None, description=None):
                self.handlers[name] = fn

        monkeypatch.setattr(mcp.server, "MCPServer", Stub, raising=False)
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        monkeypatch.setenv("HERMES_MCP_ALLOWED_TOOLS", allowed)
        if run_id is None:
            monkeypatch.delenv("HERMES_MCP_RUN_ID", raising=False)
        else:
            monkeypatch.setenv("HERMES_MCP_RUN_ID", run_id)
        monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
        return contextvars.copy_context().run(m._build_server)

    @pytest.mark.parametrize("allowed", ["", "  ", " , "])
    def test_agent_mode_without_an_allowlist_refuses_to_start(self, monkeypatch, tmp_path, allowed):
        with pytest.raises(ValueError, match="HERMES_MCP_ALLOWED_TOOLS"):
            self._build(monkeypatch, tmp_path, allowed)

    def test_main_exits_2_for_agent_mode_without_an_allowlist(self, monkeypatch, capsys):
        import agent.transports.hermes_tools_mcp_server as m

        monkeypatch.setenv("HERMES_MCP_RUN_ID", "run-1")
        monkeypatch.setenv("HERMES_MCP_ALLOWED_TOOLS", "")
        assert m.main([]) == 2
        assert "HERMES_MCP_ALLOWED_TOOLS" in capsys.readouterr().err

    def test_the_codex_transport_without_a_run_id_keeps_today_set(self, monkeypatch, tmp_path):
        server = self._build(monkeypatch, tmp_path, "", run_id=None)
        assert "web_search" in server.handlers and "web_extract" in server.handlers

    def test_only_the_allowlist_is_served(self, monkeypatch, tmp_path):
        server = self._build(monkeypatch, tmp_path, "kanban_show")
        assert sorted(server.handlers) == ["kanban_show"]

    def test_a_call_outside_the_allowlist_is_refused_when_it_arrives(self, monkeypatch, tmp_path):
        import json
        import tools.calls as model_tools

        ran = []
        monkeypatch.setattr(model_tools, "handle_function_call", lambda *a, **k: ran.append(a) or "{}")
        server = self._build(monkeypatch, tmp_path, "kanban_show")
        monkeypatch.setenv("HERMES_MCP_ALLOWED_TOOLS", "web_search")  # the profile's list is what counts, at call time
        answer = json.loads(server.handlers["kanban_show"]())
        assert "not allowed" in answer["error"] and answer["tool"] == "kanban_show" and ran == []


@pytest.mark.parametrize("disabled", ["[web]", "web"])  # a YAML list, and the scalar string `hermes config set` may store
def test_disabled_toolsets_are_neither_listed_nor_callable(disabled, tmp_path, monkeypatch):
    """#165766: agent.disabled_toolsets applies to the hermes-tools server's tools/list and tools/call."""
    import tools.calls
    from tools.registry import invalidate_check_fn_cache
    from agent.transports.hermes_tools_mcp_server import _build_server

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(f"web:\n  backend: tavily\nagent:\n  disabled_toolsets: {disabled}\n")
    invalidate_check_fn_cache()
    dispatched = []
    monkeypatch.setattr(tools.calls, "handle_function_call", lambda name, args: dispatched.append(name) or "{}")

    server = _build_server()
    names = {t.name for t in asyncio.run(server.list_tools())}
    assert "skills_list" in names
    assert not {"web_search", "web_extract"} & names
    with pytest.raises(Exception):
        asyncio.run(server.call_tool("web_search", {"query": "release notes"}))
    assert dispatched == []


@pytest.mark.parametrize("disabled", ["[kanban, web]", "[all]"])
@pytest.mark.parametrize("child", [False, True])
def test_only_a_cards_worker_keeps_the_kanban_tools_its_profile_disables(disabled, child, tmp_path, monkeypatch):
    """A card's worker on the Codex runtime reports its result through this server; its subagents do not."""
    from agent.delegation_context import DELEGATED_CHILD_ENV_MARKER
    from tools.registry import invalidate_check_fn_cache
    from agent.transports.hermes_tools_mcp_server import _build_server

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_card")
    monkeypatch.setenv(DELEGATED_CHILD_ENV_MARKER, "1" if child else "")
    (tmp_path / "config.yaml").write_text(
        f"web:\n  backend: tavily\nagent:\n  disabled_toolsets: {disabled}\n"
        "tools:\n  tool_search:\n    defer: [kanban_complete]\n")  # Codex has no tool_search to find it with
    invalidate_check_fn_cache()

    names = {t.name for t in asyncio.run(_build_server().list_tools())}
    assert ({"kanban_complete", "kanban_block", "kanban_heartbeat"} <= names) is not child
    assert not {"web_search", "web_extract"} & names
    assert ("skills_list" in names) is (disabled != "[all]")
    if child:
        assert not any(name.startswith("kanban_") for name in names)
