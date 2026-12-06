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


def is_haiku(model: str) -> bool:
    return _HAIKU_ID.fullmatch(model.lower()) is not None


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
    )


def load_settings() -> ClaudeCLISettings:
    from hermes_cli.config import load_config_readonly

    section = load_config_readonly().get("claude_cli") or {}
    if not isinstance(section, Mapping):
        raise ClaudeCLIConfigError("claude_cli must be a mapping in config.yaml")
    return parse_settings(section)
