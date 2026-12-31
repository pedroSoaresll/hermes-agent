"""Hermes-tools-as-MCP server for the codex_app_server runtime.

Codex owns the loop and tool list there, so a curated subset of Hermes tools is
exposed over stdio MCP; codex registers it via ``~/.codex/config.toml
[mcp_servers.hermes-tools]``. Run: ``python -m agent.transports.hermes_tools_mcp_server``.
"""

from __future__ import annotations

# First, like every entry point: stdio, import-path and environ-lifetime fixes (hermes_bootstrap).
# Only as ``python -m``: codex_runtime & co. import this module for a constant, and the
# bootstrap's scratch/TMPDIR exports must not fire in those library importers.
if __name__ == "__main__":
    try:
        import hermes_bootstrap
    except ModuleNotFoundError:
        pass  # a partial ``hermes update`` can leave the bootstrap unregistered

import hashlib
import inspect
import json
import logging
import os
import sys
from pathlib import Path
from typing import Annotated, Any, Callable, Mapping, Optional

logger = logging.getLogger(__name__)

# The ``[mcp_servers.<name>]`` key under which the runtime migration registers this server. Every
# codex-side reference to it (worker ``-c mcp_servers.<name>.env.*`` overrides, elicitation
# auto-accept, display-name stripping) must use this constant: a drifted name materialises a
# second env-only entry that codex rejects at bootstrap ("invalid transport").
HERMES_TOOLS_MCP_SERVER_NAME = "hermes-tools"

# JSON Schema type -> Python type mapping for signature generation
_JSON_TO_PY = {"string": str, "integer": int, "number": float, "boolean": bool, "array": list, "object": dict}


def _signature_from_schema(schema: dict | None) -> tuple[inspect.Signature, dict[str, type]]:
    """KEYWORD_ONLY signature + annotations from a JSON schema (optional params default to None)."""
    # Here, not at module top: the CLI imports this module for a constant and must not load pydantic.
    from pydantic import Field

    props = (schema or {}).get("properties") or {}
    required = set((schema or {}).get("required") or [])
    params, annots = [], {}
    for pname, pspec in props.items():
        if pname.startswith("_"):
            continue
        py = _JSON_TO_PY.get((pspec or {}).get("type"), Any)
        ann, default = (py, inspect.Parameter.empty) if pname in required else (Optional[py], None)
        # The SDK lists only what the annotation carries. Description, default, enum, limits and
        # item shape ride as schema text, never as a check: the Hermes handler applies its limits.
        advertised = {key: value for key, value in (pspec or {}).items() if key != "type"}
        if advertised:
            ann = Annotated[ann, Field(json_schema_extra=advertised)]
        annots[pname] = ann
        params.append(inspect.Parameter(pname, inspect.Parameter.KEYWORD_ONLY, annotation=ann, default=default))
    return inspect.Signature(params, return_annotation=str), annots


# Each name MUST match a registered Hermes tool ``tools.calls.handle_function_call()`` can dispatch.
# NOT exposed: terminal/file/search/process/clarify (codex built-ins + its own approval UI);
# delegate_task/memory/session_search/todo (need the running AIAgent context); browser_exec (runs
# model-written Python on the Hermes host, outside codex's sandbox and approval UI).
EXPOSED_TOOLS: tuple[str, ...] = (
    "web_search", "web_extract",
    "vision_analyze", "image_generate", "skill_view", "skills_list", "text_to_speech",
    # Kanban handoff tools: stateless (read HERMES_KANBAN_TASK, write kanban.db).
    # Without them a codex-runtime worker can't report completion and hangs.
    "kanban_complete", "kanban_block", "kanban_schedule", "kanban_request_review",
    "kanban_request_changes", "kanban_comment",
    "kanban_heartbeat", "kanban_show", "kanban_list",
    # Orchestrator-only (the kanban tool gates them on HERMES_KANBAN_TASK unset).
    "kanban_create", "kanban_unblock", "kanban_link",
)


# Exported only when a profile's ``HERMES_MCP_ALLOWED_TOOLS`` names it: the codex transport starts this
# server without that env and must keep today's set.
OPTIONAL_TOOLS: tuple[str, ...] = ("cronjob_manage",)

# Tools that end a kanban task. A fresh session after a kill repeats them: one completion per
# (run id, tool, task), the run id coming from the env the provider wrote, never from an argument.
_TERMINAL_TOOLS = frozenset({
    "kanban_complete", "kanban_block", "kanban_schedule", "kanban_request_review", "kanban_request_changes",
})


def _allowlist(env: Mapping[str, str]) -> list[str]:
    return [n.strip() for n in (env.get("HERMES_MCP_ALLOWED_TOOLS") or "").split(",") if n.strip()]


def explicit_selection(env: Mapping[str, str]) -> bool:
    """Whether the profile named its tools (``HERMES_MCP_ALLOWED_TOOLS``) rather than taking today's set."""
    return bool(_allowlist(env))


def require_allowlist_in_agent_mode(env: Mapping[str, str]) -> None:
    """F4: the claude-cli provider always writes a run id; a bridge started with one is serving agent mode
    and fails closed without a list rather than exporting today's full set. The codex transport sets no
    run id and keeps its set."""
    if (env.get("HERMES_MCP_RUN_ID") or "").strip() and not explicit_selection(env):
        raise ValueError("HERMES_MCP_ALLOWED_TOOLS is required in agent mode (HERMES_MCP_RUN_ID is set): "
                         "refusing to serve a tool set nobody named")


def call_allowed(tool_name: str, env: Mapping[str, str]) -> bool:
    """F4: with a list, only its tools run, checked again when the call arrives."""
    return not explicit_selection(env) or tool_name in _allowlist(env)


def selected_tools(env: Mapping[str, str] | None = None) -> tuple[str, ...]:
    """The tools to export. ``HERMES_MCP_ALLOWED_TOOLS`` (comma list) narrows today's set, plus the
    optional ones it names; unset or empty means exactly ``EXPOSED_TOOLS``. A name in neither set is an error."""
    env = os.environ if env is None else env
    names = _allowlist(env)
    if not names:
        return EXPOSED_TOOLS
    known = (*EXPOSED_TOOLS, *OPTIONAL_TOOLS)
    if unknown := sorted({n for n in names if n not in known}):
        raise ValueError(f"HERMES_MCP_ALLOWED_TOOLS names tools this server does not export: {', '.join(unknown)}")
    return tuple(n for n in known if n in names)


def idempotent_dispatch(tool_name: str, args: dict[str, Any], dispatch: Callable[[str, dict[str, Any]], str],
                        env: Mapping[str, str] | None = None) -> str:
    """Run ``dispatch`` once per (run id, tool, task) for a task-ending kanban tool; a repeat returns the
    recorded result. The claim is created ``O_EXCL`` before the call and filled after it, so a kill
    in between leaves a claim without a result: that repeat is told to check the task instead of
    running a second completion (at most once). A call that raises releases its claim."""
    env = os.environ if env is None else env
    run_id = (env.get("HERMES_MCP_RUN_ID") or "").strip()
    if not run_id or tool_name not in _TERMINAL_TOOLS:
        return dispatch(tool_name, args)
    task_id = str(args.get("task_id") or env.get("HERMES_KANBAN_TASK") or "")
    key = hashlib.sha256(f"{run_id}\0{tool_name}\0{task_id}".encode()).hexdigest()
    if env.get("HERMES_HOME"):
        home = Path(env["HERMES_HOME"])
    else:
        from hermes_constants import get_hermes_home
        home = get_hermes_home()
    directory = home / "mcp-idempotency"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{key}.json"
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        try:
            return str(json.loads(path.read_text(encoding="utf-8-sig"))["result"])
        except (OSError, ValueError, KeyError, TypeError):
            return json.dumps({"error": (
                f"an earlier {tool_name} for task {task_id or '(current)'} in this run started but never recorded "
                "its outcome; check the task with kanban_show before doing anything else"), "tool": tool_name})
    try:
        result = dispatch(tool_name, args)
    except BaseException:
        os.close(fd)
        path.unlink(missing_ok=True)
        raise
    if _is_error_payload(result):  # a refused or failed call is not a completion: a retry may try again
        os.close(fd)
        path.unlink(missing_ok=True)
        return result
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"result": result}))
        fh.flush()
        os.fsync(fh.fileno())
    return result


def _is_error_payload(result: Any) -> bool:
    try:
        body = json.loads(result) if isinstance(result, str) else result
    except ValueError:
        return False
    return isinstance(body, dict) and bool(body.get("error"))


def _build_server() -> Any:
    """Create the MCP server with Hermes tools attached (lazy imports: importable without ``mcp``)."""
    try:
        # mcp 2.0 renamed `mcp.server.fastmcp` to `mcp.server.MCPServer` (same surface).
        from mcp.server import MCPServer
    except ImportError as exc:  # pragma: no cover - install hint
        raise ImportError(f"hermes-tools MCP server requires the 'mcp' package: {exc}") from exc

    from agent.delegation_context import owned_kanban_task
    from agent.skill_utils import parse_config_string_list
    from hermes_cli.config import load_config_readonly
    from tools.schemas import get_tool_definitions
    from tools.calls import handle_function_call

    require_allowlist_in_agent_mode(os.environ)
    mcp = MCPServer(
        HERMES_TOOLS_MCP_SERVER_NAME,
        instructions=(
            "Hermes Agent's tool surface, exposed for use inside a Codex "
            "session. Use these for capabilities Codex's built-in toolset "
            "doesn't cover: web search/extract, "
            "subagent delegation, vision, image generation, persistent "
            "memory, skills, and cross-session search."
        ),
    )

    names = selected_tools()
    explicit = explicit_selection(os.environ)
    # Audit F1: kanban tools register only behind the ``kanban`` toolset, and ``cronjob_manage`` only in
    # an interactive or gateway session. A profile that names them asked for them, and this process is
    # that profile's bridge: it selects exactly the toolsets of the named tools (which is also how the
    # kanban opt-in reaches the schema build) and declares the gateway session for itself.
    toolsets = None
    if explicit:
        from tools.registry import invalidate_check_fn_cache, registry

        if "cronjob_manage" in names:
            os.environ.setdefault("HERMES_GATEWAY_SESSION", "1")
        invalidate_check_fn_cache()  # an earlier verdict was taken before this env existed

        toolsets = sorted({t for n in names if (t := registry.get_toolset_for_tool(n))})
    # Authoritative Hermes schemas so MCP clients see the same parameter docs the model does. A tool in
    # agent.disabled_toolsets is never registered, so it is neither listed nor callable (#165766).
    agent_cfg = load_config_readonly().get("agent") or {}
    disabled = parse_config_string_list(agent_cfg.get("disabled_toolsets")) or None
    # The exception is a card's own worker: without its Kanban tools it cannot report its result. They are
    # read without Tool Search deferral, since Codex has no tool_search to reach a deferred tool with.
    card_defs = get_tool_definitions(
        enabled_toolsets=["kanban"], quiet_mode=True, skip_tool_search_assembly=True) if owned_kanban_task() else []
    all_defs = {
        td["function"]["name"]: td["function"]
        for td in [*card_defs, *(get_tool_definitions(enabled_toolsets=toolsets, disabled_toolsets=disabled,
                                                     quiet_mode=True, skip_tool_search_assembly=explicit) or [])]
        if isinstance(td, dict) and td.get("type") == "function"
    }
    if explicit and (missing := [n for n in names if n not in all_defs]):
        raise ValueError(f"HERMES_MCP_ALLOWED_TOOLS names tools that are not registered in this process: {', '.join(missing)}")

    def _make_handler(tool_name: str, schema: dict | None, description: str):
        # The SDK derives the input schema from the callable's signature, so synthesize it from the JSON Schema.
        sig, annots = _signature_from_schema(schema)

        def _dispatch(**kwargs: Any) -> str:
            if not call_allowed(tool_name, os.environ):
                return json.dumps({"error": f"tool {tool_name} is not allowed by HERMES_MCP_ALLOWED_TOOLS",
                                   "tool": tool_name})
            try:
                # Drop None so unset optionals aren't forwarded to the handler.
                return idempotent_dispatch(
                    tool_name, {k: v for k, v in kwargs.items() if v is not None}, handle_function_call)
            except Exception as exc:
                logger.exception("tool %s raised", tool_name)
                return json.dumps({"error": str(exc), "tool": tool_name})

        _dispatch.__name__ = tool_name
        _dispatch.__doc__ = description
        _dispatch.__signature__ = sig
        _dispatch.__annotations__ = {**annots, "return": str}
        return _dispatch

    exposed_count = 0
    for name in names:
        spec = all_defs.get(name)
        if spec is None:
            logger.debug("skipping %s — not registered in this Hermes process", name)
            continue
        description = spec.get("description") or f"Hermes {name} tool"
        params_schema = spec.get("parameters") or {"type": "object", "properties": {}}
        try:
            mcp.add_tool(_make_handler(name, params_schema, description), name=name, description=description)
        except TypeError:
            # Older mcp SDK: decorator-style registration; __signature__ still drives schema.
            mcp.tool(name=name, description=description)(_make_handler(name, params_schema, description))
        exposed_count += 1

    logger.info("hermes-tools MCP server registered %d/%d tools", exposed_count, len(names))
    return mcp


def main(argv: Optional[list[str]] = None) -> int:
    """Entry point for `python -m agent.transports.hermes_tools_mcp_server`."""
    argv = argv or sys.argv[1:]
    verbose = "--verbose" in argv or "-v" in argv
    # Keep Hermes' own banners off stdout (the MCP wire).
    os.environ.setdefault("HERMES_QUIET", "1")
    os.environ.setdefault("HERMES_REDACT_SECRETS", "true")
    # Imported here: agent.redact reads HERMES_REDACT_SECRETS when it is imported.
    from agent.redact import RedactingFormatter, redact_log_urls, redact_sensitive_text
    stderr_handler = logging.StreamHandler(sys.stderr)  # MCP uses stdio for protocol — logs MUST go to stderr
    stderr_handler.setFormatter(RedactingFormatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, handlers=[stderr_handler])

    def _say(what: str, exc: Exception) -> None:
        # Not a log record, so the handler's formatter does not mask it.
        sys.stderr.write(f"hermes-tools MCP server {what}: {redact_log_urls(redact_sensitive_text(str(exc)))}\n")

    try:
        try:
            server = _build_server()
        except (ImportError, ValueError) as exc:
            _say("cannot start", exc)
            return 2
        server.run()  # defaults to stdio transport, which codex spawns us on
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        logger.exception("hermes-tools MCP server crashed")
        _say("error", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
