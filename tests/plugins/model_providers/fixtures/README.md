# claude_cli_agent_stream.jsonl

Golden `claude -p --output-format stream-json --verbose` capture for the claude-cli agent-mode translator
(plan 2026-12-06 Task 17, spike A-S3). Real output, not hand-written.

- Claude Code CLI: 2.1.333, model `claude-haiku-5.5-bedrock`, through the GenPlat relay.
- Captured: 2026-12-06 on the Hermes host, as `hermes`, against a scratch HERMES_HOME with one synthetic kanban card.
- Run without `--bare` (`--bare` skips settings hooks, spike A-S2), with `--strict-mcp-config`, a PreToolUse hook
  that exits 2 for `Bash(echo BLOCK-ME*)`, and `--max-turns 14`.
- Contents: a Bash tool_use and result; Read and Edit; an `mcp__hermes-tools__kanban_show` call; an `Agent`
  (Task) subagent whose nested `Bash echo BLOCK-ME` is denied by the hook (events carry `parent_tool_use_id`);
  a `Workflow` call that errors ("not found") and a second that launches in the background; two `result` events,
  both with `modelUsage`.
- Redaction: absolute `/var/lib/hermes...` paths, `sk-` tokens and `Bearer` tokens replaced by `<redacted>`.
  Nothing else was edited. The card id and body are synthetic.
- Do not regenerate by hand. Regenerate with
  `hermes-host/claude-cli/spikes/stage_a_spikes.py s3` in barx-infra and record the new CLI version here.
