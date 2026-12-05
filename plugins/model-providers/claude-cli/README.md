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
  base_url: http://127.0.0.1:47831    # required: the Anthropic Messages endpoint claude calls
  api_key_placeholder: placeholder    # non-secret value sent as ANTHROPIC_API_KEY
  model: claude-haiku-5.5-bedrock     # must be a haiku model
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

## What does not go through claude

- Any task, job or card that names its own provider or model: `auxiliary.<task>.provider`,
  `delegation.provider`, per-job cron pins, per-card kanban overrides, `/model` switches.
- Fallback providers, when a call fails for another reason (rate limit, timeout, upstream error).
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
