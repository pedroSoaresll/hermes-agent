"""``claude-cli``: every model call of a profile that selects it runs on headless Claude Code.

``errors`` holds the failures and how the retry loop must treat them, ``settings`` parses the
``claude_cli:`` block of config.yaml, ``wire`` translates between Hermes messages and the CLI's
stream-json, ``process`` owns the halt markers, the host-wide slots and the child process group,
``client`` is the OpenAI-shaped facade Hermes calls.

Hidden and never auto-selected: a profile opts in with ``model.provider: claude-cli``. See README.md.
"""

from __future__ import annotations

from typing import Any

from providers import register_provider
from providers.base import ProviderProfile

from .errors import classify


class ClaudeCLIProfile(ProviderProfile):
    def create_client(self, **client_kwargs: Any) -> Any:
        # Lazy: discovery runs while hermes_cli.config is still initializing.
        from .client import ClaudeCLIClient

        return ClaudeCLIClient(**client_kwargs)


register_provider(ClaudeCLIProfile(
    name="claude-cli",
    display_name="Claude Code (headless)",
    description="Claude Code (headless claude -p; Hermes executes the tools)",
    auth_type="external_process",
    base_url="process://claude-cli",
    process_command="claude",
    process_command_env_vars=("HERMES_CLAUDE_CLI_COMMAND",),
    supports_streaming=False,
    supports_model_listing=False,
    supports_health_check=False,
    supports_vision=True,
    vision_fallthrough=False,  # another vision backend would leave the haiku pin and the halt
    hidden=True,
    fallback_models=("claude-haiku-5.5-bedrock",),
    classify_api_error=classify,
))
