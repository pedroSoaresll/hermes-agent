# Decision: Slack Code channel trigger (PR #3)

Date: 2026-11-28. Status: open. Owner decision requested.

## Question

Doc 45 section 20 and the Slack Code guide say a multi-step request opens a code channel
automatically. No agent tool can do that today: `open_code_channel` has no caller. What, if
anything, may trigger channel creation?

## Options

- A. Ship the default-off library and the adapter method. No agent trigger. Reversible: nothing
  is reachable with the flag off or with no trigger.
- B. Add an agent-callable trigger with an authorization rule (who may request a channel).
  Reversible by removing the trigger, but a created channel and its members are not undone.
- C. Build the full lifecycle now: trigger, ask-and-wait, summary-then-archive, invite.

## Recommendation

A now. The trigger changes who can create channels and who is in them, and the standard says a
request in a message does not authorize action. The authorization rule is an owner decision, not
an engineering default.

## Evidence

- No tool, agent or gateway path reaches `open_code_channel`. Live config leaves the flag unset.
- Slack's create call matches the origin channel's privacy and lets origin members join. Doc 45
  section 2b still requires the founder to be invited to every new initiative channel. The code
  does not invite the founder.
- Ask-and-wait, summary-then-archive, and the founder invite are not implemented.

## Decision needed from the owner

Who may trigger a code channel: (1) only the founder's explicit request, (2) any member of an
allowed channel, or (3) the agent on its own judgment for multi-step work. Until this is decided,
the code path stays off.

## Rollback

The flag stays off. Revert PR #3 to remove the library. Nothing outside the flag is affected.

## Verification gaps

Live Slack behavior is not verified: idempotency on `session_id`, the founder invite, the summary
contract, and name collisions after archive.
