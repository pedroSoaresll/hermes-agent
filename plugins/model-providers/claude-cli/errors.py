"""Failures of a ``claude-cli`` call, each carrying the verdict the retry loop should reach."""

from __future__ import annotations

from typing import Any

# Deterministic refusals: sending the same call again, elsewhere or with another key changes nothing.
_STOP = {"reason": "unknown", "retryable": False, "should_fallback": False, "should_rotate_credential": False}
_WAIT = {"reason": "overloaded", "retryable": True, "should_fallback": False, "should_rotate_credential": False}
# A reply the model garbled: ask the same route again, never another one.
_AGAIN = {"reason": "unknown", "retryable": True, "should_fallback": False, "should_rotate_credential": False}


class ClaudeCLIError(RuntimeError):
    """A call that produced no usable reply. ``claude_cli_verdict`` None leaves it to Hermes."""

    claude_cli_verdict: dict[str, Any] | None = None


class ClaudeCLIConfigError(ClaudeCLIError):
    claude_cli_verdict = _STOP


class ClaudeCLIHaltedError(ClaudeCLIError):
    claude_cli_verdict = _STOP


class ClaudeCLIModelError(ClaudeCLIError):
    """The CLI used a model other than haiku."""

    claude_cli_verdict = _STOP


class ClaudeCLIToolCallError(ClaudeCLIError):
    claude_cli_verdict = _AGAIN


class ClaudeCLIBusyError(ClaudeCLIError):
    claude_cli_verdict = _WAIT


class ClaudeCLITimeoutError(ClaudeCLIError, TimeoutError):
    pass


class ClaudeCLIInterruptedError(ClaudeCLIError):
    pass


class ClaudeCLIAPIError(ClaudeCLIError):
    """The upstream API refused the call; ``status_code`` lets Hermes classify it as its own."""

    def __init__(self, message: str, status_code: int | None) -> None:
        super().__init__(message)
        self.status_code = status_code


def classify(error: BaseException, **_: Any) -> dict[str, Any] | None:
    verdict = getattr(error, "claude_cli_verdict", None)
    # Every verdict of ours keeps the turn here, also after its retries are spent.
    return {**verdict, "error_context": {"stay_on_provider": True}} if verdict else None
