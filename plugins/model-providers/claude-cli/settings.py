"""The ``claude_cli:`` block of config.yaml, parsed once per client in the owning profile's scope."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hermes_constants import get_default_hermes_root

from .errors import ClaudeCLIConfigError

DEFAULT_MODEL = "claude-haiku-5.5-bedrock"
_PLACEHOLDER_KEY = "claude-cli-placeholder"
# The cc-exec lane's kill switch: one marker stops both. Configuration can only add markers.
_LANE_HALT_MARKER = Path("/var/lib/hermes-cc-runner/halt")
# An allow-list, not a prefix: after the family only version numbers, then the relay's own suffix.
_HAIKU_ID = re.compile(r"claude-haiku-[0-9]+(?:[.-][0-9]+)*(?:-bedrock)?")
_SONNET_ID = re.compile(r"claude-sonnet-[0-9]+(?:[.-][0-9]+)*(?:-bedrock)?")
# The only model tiers agent mode may run on (plan Q6): Haiku by default, Sonnet per profile.
TIERS = {"haiku": _HAIKU_ID, "sonnet": _SONNET_ID}
SONNET_MODEL = "claude-sonnet-5.5-bedrock"
EXECUTIONS = ("hermes", "claude")
# Parent variables an agent-mode child may be granted, by name: paths and profile names only, never a
# token. A profile receives none of them unless it names them in ``claude_cli.env_allow`` (or has a
# built-in grant below): the gateway's own AWS, GitHub and Docker locations are not every profile's.
GRANTABLE_ENV = ("GH_CONFIG_DIR", "AWS_PROFILE", "AWS_CONFIG_FILE", "AWS_SHARED_CREDENTIALS_FILE",
                 "AWS_DEFAULT_REGION", "AWS_REGION", "DOCKER_HOST", "DOCKER_CONFIG")
# Built-in grants by profile name; ``env_allow`` adds to them, never beyond ``GRANTABLE_ENV``.
PROFILE_ENV_GRANTS: Mapping[str, tuple[str, ...]] = {"sre-ops": GRANTABLE_ENV}
DEFAULT_HALT_HOOK = "/opt/hermes-cc-runner/hooks/cc-halt-hook.sh"


def is_haiku(model: str) -> bool:
    return _HAIKU_ID.fullmatch(model.lower()) is not None


def model_allowed(model: str, tier: str) -> bool:
    """Whether ``model`` is the configured tier's family. An unknown tier allows nothing."""
    pattern = TIERS.get(tier)
    return pattern is not None and pattern.fullmatch(model.lower()) is not None


@dataclass(frozen=True)
class ClaudeCLISettings:
    base_url: str
    api_key_placeholder: str
    model: str
    timeout_seconds: float
    max_concurrent: int
    queue_timeout_seconds: float
    halt_files: tuple[Path, ...]
    slot_dir: Path
    # Agent mode (``execution: claude``): Claude Code runs the tools itself. Off by default.
    execution: str = "hermes"
    allowed_model: str = "haiku"
    exec_pool: int = 2
    inactivity_seconds: float = 300
    hard_cap_seconds: float = 3600
    halt_hook: str = DEFAULT_HALT_HOOK
    mcp_allowed_tools: tuple[str, ...] = ()
    mcp_servers: Mapping[str, Any] | None = None
    env_allow: tuple[str, ...] = ()


def tier_model_id(settings: ClaudeCLISettings) -> str:
    """The one model id agent mode passes to ``--model`` and pins in every model env var."""
    return SONNET_MODEL if settings.allowed_model == "sonnet" else settings.model


def _positive(section: Mapping[str, Any], key: str, default: float) -> float:
    value = section.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ClaudeCLIConfigError(f"claude_cli.{key} must be a positive number, got {value!r}")
    return value


def _text(section: Mapping[str, Any], key: str, default: str) -> str:
    return str(section.get(key) or default).strip()


def parse_settings(section: Mapping[str, Any]) -> ClaudeCLISettings:
    base_url = _text(section, "base_url", "").rstrip("/")
    if not base_url.startswith(("http://", "https://")):
        raise ClaudeCLIConfigError(
            "claude_cli.base_url must name the Anthropic Messages endpoint claude should call (http:// or https://)")
    model = _text(section, "model", DEFAULT_MODEL)
    if not is_haiku(model):
        raise ClaudeCLIConfigError(f"claude_cli.model must be a haiku model, got {model!r}")
    max_concurrent = _positive(section, "max_concurrent", 2)
    if not isinstance(max_concurrent, int):
        raise ClaudeCLIConfigError(f"claude_cli.max_concurrent must be a whole number, got {max_concurrent!r}")
    execution = section.get("execution")
    execution = "hermes" if execution is None or execution == "" else execution
    if execution not in EXECUTIONS:
        raise ClaudeCLIConfigError(f"claude_cli.execution must be one of {', '.join(EXECUTIONS)}, got {execution!r}")
    allowed_model = _text(section, "allowed_model", "haiku")
    if allowed_model not in TIERS:
        raise ClaudeCLIConfigError(f"claude_cli.allowed_model must be one of {', '.join(TIERS)}, got {allowed_model!r}")
    exec_pool = _positive(section, "exec_pool", 2)
    if not isinstance(exec_pool, int):
        raise ClaudeCLIConfigError(f"claude_cli.exec_pool must be a whole number, got {exec_pool!r}")
    tools = section.get("mcp_allowed_tools") or ()
    tools = [t.strip() for t in tools.split(",")] if isinstance(tools, str) else tools
    if not isinstance(tools, (list, tuple)) or not all(isinstance(t, str) for t in tools):
        raise ClaudeCLIConfigError("claude_cli.mcp_allowed_tools must be a comma list of tool names")
    env_allow = section.get("env_allow") or ()
    env_allow = [n.strip() for n in env_allow.split(",")] if isinstance(env_allow, str) else env_allow
    if not isinstance(env_allow, (list, tuple)) or not all(isinstance(n, str) for n in env_allow) or \
            any(n.strip() and n.strip() not in GRANTABLE_ENV for n in env_allow):
        names = ", ".join(GRANTABLE_ENV)
        raise ClaudeCLIConfigError(f"claude_cli.env_allow must list names from: {names}")
    servers = section.get("mcp_servers")
    if servers is not None and not (isinstance(servers, Mapping) and all(
            isinstance(v, Mapping) and isinstance(v.get("command"), str) for v in servers.values())):
        raise ClaudeCLIConfigError("claude_cli.mcp_servers must map a name to a server with a command")
    extra = section.get("halt_files") or []
    if not isinstance(extra, list) or not all(isinstance(p, str) and Path(p).is_absolute() for p in extra):
        raise ClaudeCLIConfigError("claude_cli.halt_files must be a list of absolute paths")
    # The root home, not the profile's: halt and slots are shared by every profile on the host.
    root = get_default_hermes_root()
    return ClaudeCLISettings(
        base_url=base_url,
        api_key_placeholder=_text(section, "api_key_placeholder", _PLACEHOLDER_KEY),
        model=model,
        timeout_seconds=_positive(section, "timeout_seconds", 600),
        max_concurrent=max_concurrent,
        queue_timeout_seconds=_positive(section, "queue_timeout_seconds", 120),
        halt_files=(root / "claude-cli.halt", _LANE_HALT_MARKER, *map(Path, extra)),
        slot_dir=root / "claude-cli" / "slots",
        execution=execution,
        allowed_model=allowed_model,
        exec_pool=exec_pool,
        inactivity_seconds=_positive(section, "inactivity_seconds", 300),
        hard_cap_seconds=_positive(section, "hard_cap_seconds", 3600),
        halt_hook=_text(section, "halt_hook", DEFAULT_HALT_HOOK),
        mcp_allowed_tools=tuple(t for t in map(str.strip, tools) if t),
        mcp_servers=servers,
        env_allow=tuple(dict.fromkeys(n for n in map(str.strip, env_allow) if n)),
    )


def load_settings() -> ClaudeCLISettings:
    from hermes_cli.config import load_config_readonly

    section = load_config_readonly().get("claude_cli") or {}
    if not isinstance(section, Mapping):
        raise ClaudeCLIConfigError("claude_cli must be a mapping in config.yaml")
    return parse_settings(section)
