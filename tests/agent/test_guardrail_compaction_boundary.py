"""The tool-loop guardrail across a compaction boundary.

Compaction drops earlier skill_view / read_file results and its summary tells the model to reload
what it still needs. Those reloads are not a replay: the guardrail must forget the result-repeat
counts for what the compaction removed, or the 6th legitimate reload of a skill is blocked
(``idempotent_no_progress_steer``) and halts the turn. A loop with no boundary between the calls
must still be blocked.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent.tool_guardrails import ToolCallGuardrailConfig, ToolCallGuardrailController, _reset_read_dedup_caches

_CALLS = [
    ("skill_view", {"name": "demo-skill"}),
    ("read_file", {"path": "/x/big.txt"}),
]
_BODY = "skill or file body " * 64  # above IDENTICAL_RESULT_STUB_MIN_CHARS


def _call(ctl, tool, args):
    """One tool call the way the runtime drives the controller: before, run, after, observe."""
    decision = ctl.before_call(tool, args)
    if not decision.allows_execution:
        return decision, None
    ctl.after_call(tool, args, _BODY, failed=False)
    return decision, ctl.observe_call(tool, args, _BODY, tool_call_id="call")


def _compaction_boundary(ctl):
    """Cross the real post-compaction reset with ``ctl`` as the agent's guardrail."""
    agent = SimpleNamespace(session_id="sess", _tool_guardrails=ctl)
    _reset_read_dedup_caches(
        "guardrail-boundary-task", session_id="sess", agent=agent,
        messages=[{"role": "user", "content": "[CONTEXT COMPACTION] reload the skills you need"}],
    )


@pytest.fixture
def ctl():
    return ToolCallGuardrailController(ToolCallGuardrailConfig(hard_stop_enabled=True))


def _work(ctl, step):
    """Unrelated progress between reloads (distinct args, so no identical streak or cycle forms)."""
    _call(ctl, "browser_scroll", {"pixels": step + 1})  # not a progress-reset tool: a mutation would clear the records itself


@pytest.mark.parametrize("tool,args", _CALLS)
def test_reloads_without_a_boundary_are_still_blocked(ctl, tool, args):
    threshold = ctl.config.no_progress_block_after
    for step in range(threshold):
        assert _call(ctl, tool, args)[0].allows_execution
        _work(ctl, step)
    decision, _ = _call(ctl, tool, args)
    assert decision.code == "idempotent_no_progress_steer"


@pytest.mark.parametrize("tool,args", _CALLS)
def test_reload_after_each_compaction_is_never_blocked(ctl, tool, args):
    """One reload per compaction, as the summary asks: the 6th (and later) reload still runs."""
    for step in range(ctl.config.no_progress_block_after + 2):
        _compaction_boundary(ctl)
        decision, observation = _call(ctl, tool, args)
        assert decision.allows_execution, f"reload {step + 1} after compaction was {decision.code}"
        # The reload delivers the body, never a stub pointing at a result compaction removed.
        assert observation.stub is None
        _work(ctl, step)
    assert ctl.halt_decision is None


@pytest.mark.parametrize("tool,args", _CALLS)
def test_guard_rearms_after_the_boundary(ctl, tool, args):
    """Still bounded: a consecutive replay after the boundary halts at the same threshold."""
    threshold = ctl.config.no_progress_block_after
    for step in range(threshold):
        _call(ctl, tool, args)
        _work(ctl, step)
    _compaction_boundary(ctl)
    for step in range(threshold):
        assert _call(ctl, tool, args)[0].allows_execution
        _work(ctl, step)
    decision, _ = _call(ctl, tool, args)
    assert decision.code == "idempotent_no_progress_steer"


@pytest.mark.parametrize("tool,args", _CALLS)
def test_reload_right_after_the_boundary_is_not_stubbed(ctl, tool, args):
    """The result a byte-identical stub would point at is gone after compaction."""
    _call(ctl, tool, args)
    _compaction_boundary(ctl)
    assert _call(ctl, tool, args)[1].stub is None


def test_boundary_keeps_failure_streaks(ctl):
    """Compaction forgets results, not failures: an exact-args failure loop still blocks."""
    args = {"command": "false"}
    for _ in range(ctl.config.exact_failure_block_after):
        ctl.before_call("web_extract", args)
        ctl.after_call("web_extract", args, '{"error": "boom"}', failed=True)
    _compaction_boundary(ctl)
    assert ctl.before_call("web_extract", args).code == "repeated_exact_failure_steer"
