#!/usr/bin/env python3
"""Fake ``claude`` executable for the ``claude-cli`` model provider.

The provider spawns ``claude -p`` once per model call and reads ``stream-json`` from its stdout.
This module is that process. It records what it was given (argv, environment, stdin, the system
prompt file, cwd, pid, start and end time) to ``<state>/calls.jsonl`` and replays one scripted turn
per call from ``<state>/turns.json``. It never talks to a network or a model.

The result shapes follow what CLI 2.1.323 printed against a loopback Messages API: an upstream
error is ``subtype: success`` with ``is_error: true`` and ``api_error_status``; a max-tokens
continuation is several ``assistant`` events while ``result.result`` holds only the last one.

Test-side API: :class:`ClaudeFake` and :func:`tool_call`. ``{TAG}`` in scripted text is replaced
with the tool-call tag the provider announced in the system prompt.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

PINNED = "claude-haiku-5.5-bedrock"
TAG_RE = re.compile(r"<(hermes_tool_call_[0-9a-f]+)>")


def tool_call(name: str, arguments: dict[str, Any]) -> str:
    return "<{TAG}>" + json.dumps({"name": name, "arguments": arguments}) + "</{TAG}>"


class ClaudeFake:
    """A scripted ``claude`` binary under ``root``; ``command`` is its absolute path."""

    def __init__(self, root: Path, turns: list[dict[str, Any]] | None = None) -> None:
        self.state = Path(root) / "fake-claude"
        self.state.mkdir(parents=True, exist_ok=True)
        self.command = self.state / "claude"
        self.command.write_text(
            f"#!{sys.executable}\n"
            "import runpy, sys\n"
            f"sys.argv[1:1] = ['--fake-state', {str(self.state)!r}]\n"
            f"runpy.run_path({str(Path(__file__).resolve())!r}, run_name='__main__')\n",
            encoding="utf-8",
        )
        self.command.chmod(0o755)
        self.script(turns or [])

    def script(self, turns: list[dict[str, Any]]) -> None:
        (self.state / "turns.json").write_text(json.dumps(turns), encoding="utf-8")

    def calls(self) -> list[dict[str, Any]]:
        path = self.state / "calls.jsonl"
        if not path.exists():
            return []
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        calls = {row["index"]: row for row in rows if row["event"] == "start"}
        for row in rows:
            if row["event"] != "start":
                calls[row["index"]].update({k: v for k, v in row.items() if k not in ("event", "index")})
        return [calls[i] for i in sorted(calls)]


def _append(state: Path, row: dict[str, Any]) -> None:
    with open(state / "calls.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")


def _register(state: Path, record: dict[str, Any]) -> int:
    with open(state / "lock", "w", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        log = state / "calls.jsonl"
        rows = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
        index = sum(1 for line in rows if json.loads(line)["event"] == "start")
        _append(state, {"event": "start", "index": index, **record})
        return index


def _option(argv: list[str], flag: str) -> str | None:
    return argv[argv.index(flag) + 1] if flag in argv and argv.index(flag) + 1 < len(argv) else None


def _emit(event: dict[str, Any]) -> None:
    print(json.dumps(event), flush=True)


def _assistant(blocks: list[dict[str, Any]], tag: str) -> None:
    for block in blocks:
        for key in ("text", "thinking"):
            if key in block:
                block[key] = block[key].replace("{TAG}", tag)
        _emit({"type": "assistant", "message": {"role": "assistant", "content": [block]}})


def _replay_stream(turn: dict[str, Any]) -> int:
    """Agent mode: print a recorded stream-json capture line by line, as ``claude`` would.
    ``pause_after_lines`` lines in, go silent for ``pause_after_first`` seconds; ``child_after_first`` starts
    a sleeping child at that point (a tool's process), where ``grandchild`` starts one before any output
    (an MCP server)."""
    pause_at = int(turn.get("pause_after_lines", 1))
    for number, line in enumerate(Path(turn["stream"]).read_text(encoding="utf-8").splitlines(), start=1):
        print(line, flush=True)
        if number == pause_at:
            if turn.get("child_after_first"):
                time.sleep(0.4)  # health: allow HX013 -- the tool starts after the reader has seen the first line
                subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
            time.sleep(float(turn.get("pause_after_first", 0)))  # health: allow HX013 -- the scripted silence is the test
        time.sleep(float(turn.get("line_delay", 0)))  # health: allow HX013 -- pacing the replay is the point
    return int(turn.get("exit", 0))


def _replay(turn: dict[str, Any], tag: str) -> int:
    if turn.get("stream"):
        return _replay_stream(turn)
    _emit({"type": "system", "subtype": "init", "tools": []})
    parts = turn.get("parts") or [turn.get("text", "FAKE-DEFAULT")]
    if "thinking" in turn:
        _assistant([{"type": "thinking", "thinking": turn["thinking"]}], tag)
    for part in parts:
        _assistant([{"type": "text", "text": part}], tag)
    if turn.get("no_result"):
        sys.stderr.write(turn.get("stderr", "boom\n"))
        return int(turn.get("exit", 1))
    usage = turn.get("usage", {"input_tokens": 11, "cache_read_input_tokens": 22,
                               "cache_creation_input_tokens": 3, "output_tokens": 7})
    result = {
        "type": "result", "subtype": "success", "is_error": False, "num_turns": len(parts),
        "result": parts[-1].replace("{TAG}", tag), "stop_reason": "end_turn", "api_error_status": None,
        "usage": usage, "modelUsage": {model: {} for model in turn.get("models", [PINNED])},
    }
    result.update(turn.get("result", {}))
    _emit(result)
    return int(turn.get("exit", 1 if result["is_error"] else 0))


def main(argv: list[str]) -> int:
    state = Path(argv[2])  # argv[1] is the launcher's --fake-state
    args = argv[3:]
    system_file = _option(args, "--system-prompt-file") or _option(args, "--append-system-prompt-file")
    system = Path(system_file).read_text(encoding="utf-8") if system_file else ""
    stdin = sys.stdin.read()
    index = _register(state, {
        "argv": args, "env": dict(os.environ), "cwd": os.getcwd(), "pid": os.getpid(),
        "pgid": os.getpgrp(), "system": system, "stdin": stdin, "started": time.time(),
    })
    if session := _option(args, "--session-id"):  # a real CLI stores the session where --resume finds it
        store = Path(os.environ.get("CLAUDE_CONFIG_DIR", ".")) / "projects" / "fake"
        store.mkdir(parents=True, exist_ok=True)
        (store / f"{session}.jsonl").write_text("{}\n", encoding="utf-8")
    turns = json.loads((state / "turns.json").read_text(encoding="utf-8"))
    turn = turns[index] if index < len(turns) else {}
    if turn.get("grandchild"):
        # Same process group, inherited stdout: what a leaked helper looks like.
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        _append(state, {"event": "grandchild", "index": index, "grandchild_pid": child.pid})
    time.sleep(float(turn.get("sleep", 0)))  # health: allow HX013 -- the scripted duration is what the test is about
    if turn.get("touch"):
        Path(turn["touch"]).touch()
    match = TAG_RE.search(system)
    code = _replay(turn, match.group(1) if match else "hermes_tool_call_missing")
    _append(state, {"event": "end", "index": index, "ended": time.time()})
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv))
