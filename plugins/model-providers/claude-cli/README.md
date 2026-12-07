# claude-cli: Hermes model calls on headless Claude Code

Off by default and never auto-selected (the `/model` picker can still list it where a `claude`
binary resolves; without a `claude_cli.base_url` it refuses to start one). A profile that sets `model.provider: claude-cli` runs each model call as one
`claude -p` process. Claude Code gets no tools; Hermes executes every tool call itself.

## Opt a profile in

```yaml
model:
  provider: claude-cli
  default: claude-haiku-5.5-bedrock   # the wire model is claude_cli.model, whatever this says
claude_cli:
  base_url: http://10.42.0.44:47831   # required: the Anthropic Messages endpoint claude calls
  api_key_placeholder: placeholder    # non-secret value sent as ANTHROPIC_API_KEY
  model: claude-haiku-5.5-bedrock     # claude-haiku-<version>, optionally -bedrock; nothing else
  timeout_seconds: 600
  max_concurrent: 2                   # host-wide, across every profile and worker
  queue_timeout_seconds: 120
  halt_files: []                      # extra halt markers (absolute paths)
```

Remove `model.base_url` and `model.api_mode` left over from the previous route (they are ignored).
Name the binary with `HERMES_CLAUDE_CLI_COMMAND=/absolute/path/to/claude` in the environment of the
gateway process (a multiplexed profile's own `.env` is not read for it) unless `claude` is on PATH.
A changed `claude_cli` block applies to clients built afterwards: restart the gateway.

## Command line

`claude -p --bare --dangerously-skip-permissions --model <haiku> --tools "" --strict-mcp-config
--disable-slash-commands --no-session-persistence --system-prompt-file <tmp>
--input-format stream-json --output-format stream-json --verbose`

Each call gets a throwaway HOME, config directory and working directory, and an environment holding
only the endpoint, the haiku pins and a few non-secret variables.
`CLAUDE_CODE_DISABLE_ATTACHMENTS=1` matters: without it (and without `--bare`) an `@/path` anywhere
in a message makes the CLI read that file into the request.

Permissions are skipped by the owner's ruling of 2026-12-05, with no separate user and no
containment. With `--tools ""` Claude Code itself can act on nothing; whatever the model asks for is
run by Hermes under Hermes' own approval settings.

## Halt

No call starts while any of these exists: `<hermes root>/claude-cli.halt`,
`/var/lib/hermes-cc-runner/halt`, or a `claude_cli.halt_files` entry. A marker that cannot be
checked counts as present. A halt raised during a call discards the reply, so none of its tool calls
run. Nothing here creates or removes a marker. A halted call is not retried and does not move to a
fallback provider.

In agent mode (below) the contract is: after the marker appears, no new tool call starts; tools that
already ran stay run. A PreToolUse hook (`claude_cli.halt_hook`, default
`/opt/hermes-cc-runner/hooks/cc-halt-hook.sh`) blocks the next call, and the provider polls the
markers every second and kills the process group.

## Agent mode (`claude_cli.execution: claude`)

Off by default (`hermes`): the argv above stays byte-identical. With `claude`, a turn of the main
agent loop (tools offered, Hermes session bound) runs as one resumable `claude -p` session in which
Claude Code runs the shell, file, web, git, docker and kubectl tools itself, under the same model pin.

- `allowed_model`: `haiku` (default) or `sonnet`. `--model` and every model env var follow it, and
  every `modelUsage` key of every result must match it.
- Slots: runs take `exec-N.lock` (`exec_pool`, default 2), chat calls keep `slot-N.lock`. A full exec
  pool runs that turn in chat mode, with a line telling the model to file a cc-exec card.
- Sessions: `--session-id` / `--resume` on a uuid5 of the Hermes session id, resumed only after a clean
  result and an unchanged history prefix. After a kill, timeout or compression a fresh session starts
  under the same id, seeded with the text-only transcript.
- Dirs: `<profile>/cc-home` (session store) and a fresh `<profile>/cc-work/<session>-<nonce>` per run
  (earlier ones of the session are pruned). `settings.json`, `mcp.json` and the system-prompt addendum
  are rewritten on every call; planted `CLAUDE.md` and `.claude/` are removed at any depth, and the
  config dir keeps only `projects/*/<uuid>.jsonl` of the session being resumed (moved under the new
  work dir's folder). Sessions run without `--bare`, because `--bare` skips the halt hook.
- Env: the child gets a fixed base plus, per profile, only the credential-path variables granted by
  the profile's built-in grant (`sre-ops`) or `claude_cli.env_allow` (`GH_CONFIG_DIR`, `AWS_*`,
  `DOCKER_*`). `claude_cli.mcp_allowed_tools` is required in agent mode: without it nothing starts.
- Liveness: `inactivity_seconds` (300) without a stream line kills the group unless a process started
  since the stream began (a tool's, not a long-lived MCP server's) is still running or a tool call is
  in flight; `hard_cap_seconds` (3600) kills regardless. Hermes aborts a model call after its API
  timeout (`HERMES_API_TIMEOUT` or `providers.claude-cli.request_timeout_seconds`, default 1800 s)
  whatever the heartbeat says, so the run ends itself at 90% of that timeout: raise it together with
  `hard_cap_seconds` for runs longer than about 27 minutes.
- A run that ends badly after tools ran (timeout, halt, crash, wrong model) is answered with a notice
  and the rows of what ran, never raised: Hermes would retry on a fresh session that never saw them and
  repeat Bash and Edit. The session stays unclean, so the next call starts a seeded fresh one.
- Rows: what Claude Code ran reaches Hermes as history (`executed_by: claude-cli`, `agent/executed_rows.py`
  and `persist_executed_rows`) and is never dispatched again. Hermes still runs `memory`, `clarify`,
  `session_search` and `send_message`, through the tagged-text contract.

## Failures and evidence

Fallback providers (`fallback_providers`, a task's `fallback_chain`) leave claude.

- A failed call that never moves to them: a halt and a model other than haiku (neither is retried),
  no free slot and a malformed tool-call tag (both retried on this provider only, also once the
  retries are spent).
- Failures Hermes classifies itself, which can be retried and then move to a configured fallback: a
  run that ends without a result (any exit code, a crash or a kill), a reply that never called the
  model, a binary that cannot be started, a timeout, an upstream API error of any status (rate
  limit, overload, server error, refused key or request), and replies that stay empty.
- A client that cannot be built: when the `claude` binary is not found as a turn is set up, a
  configured fallback takes the turn, and no halt marker is consulted on that path. A refused
  `claude_cli` block fails a main turn instead, but an auxiliary call on `auto` can then use a
  configured fallback.

An auxiliary task has one more way out that needs no fallback configured: after a failure of the
second kind, Hermes can retry it on the main agent model. A task pinned to claude-cli stays on claude
only when the main model is claude-cli too.

So a profile that must stay on claude runs its main model on claude-cli, keeps `fallback_providers`
and `delegation.fallback_providers` empty and sets no `auxiliary.<task>.fallback_chain`. Vision auto-routing never leaves this provider: when claude
cannot serve a vision call (client not built, or the main model marked text-only) no other vision
backend is tried and the call fails, and the same holds for an `auxiliary.vision.provider:
claude-cli` pin.

Every call that reaches the provider writes one INFO line on the logger `hermes.claude_cli`
(outcome, model, queue and run seconds, token counts, tool call count, home directory name; never
prompt or reply text). Each `claude` child gets `oom_score_adj` 1000 where `/proc` allows it.

## What does not go through claude

- Any task, job or card that names its own provider or model: `auxiliary.<task>.provider`,
  `delegation.provider`, per-job cron pins, per-card kanban overrides, `/model` switches.
- Fallback providers, in the cases "Failures and evidence" above says can reach them.
- MoA presets, which name their own providers.
- Calls that are not chat completions (speech, image generation, embeddings) and model calls made
  by outside services such as a memory server.
- Plugin side questions (`plugin_session` forks) are refused for process providers.

## Not carried

Streaming (replies arrive whole), `reasoning_effort`, `temperature`, `max_tokens`,
`response_format` and other `extra_body` fields. Tool calls travel as tagged text, not as native
tool-use blocks; the tag carries a per-process random suffix so quoted markup is not a call. The
transcript is one user turn with a labelled block per message, so role separation is weaker than on
a native Messages API: text inside a message can imitate a label. POSIX only.
