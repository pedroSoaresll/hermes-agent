#!/usr/bin/env python3
"""Classify a pull request diff into one merge risk tier for the Hermes fork.

This is a fork copy, not the barx-workspace canonical classifier. The canonical one makes every
change under .github/workflows an L4 governance change. The fork's rule is different: workflow
files and dependency locks are flagged for review, not L4 by default. Those flags come from the
``review`` section of .github/risk-tiers.yml and appear in the ``review`` key of the verdict.

The contract is the one barx-harness's merge gate runs (barx_harness/merge_gate.py, ``_classify``):

    python -I .github/risk-tier/classify.py --repo DIR --config FILE \\
        --base SHA --head SHA --labels-json JSON [--body FILE]

It prints one JSON object on stdout and exits 0. Any refusal (bad config, bad ref, a git failure,
a numstat that disagrees with the raw diff) prints ``error: ...`` on stderr and exits 2, which the
gate reads as a refusal. Standard library only. It reads labels and never writes them: the fork
has no risk-tier workflow to stamp them.

Tiers
  L4  any class in ``classes`` matched, at any size: by a path glob, or by a content rule that
      fires on an added or removed line. The built-in content rule ``private-key`` matches a line
      that is only a PEM private-key header. ``token-shape`` is a review rule, not an L4 rule.
  T2  nothing matched and more than ``size_budget`` changed lines.
  T1  nothing matched and at most ``size_budget`` changed lines.

Size is the added plus deleted lines of every changed file, minus files matching ``generated``. A
binary file has no numstat count, so it counts the lines of its text diff. Text rows must agree with
the patch, or the verdict is unclassifiable and refused (exit 2). ``size_exempt`` is true only when the PR has the ``size:exempt`` label and its body has a line
``size:exempt: <reason>``. The gate strips that label unless the code owner added it.

``merge_permitted`` says whether the tier lets an agent merge. T1: yes. T2: only when size_exempt.
L4: only when every matched class sets ``merge_permitted: true`` (none does in this config) and the
size is within budget or size_exempt.

``review`` is informational. It lists changed paths that match a ``review`` class, every symlink
and every submodule pointer. It never changes ``tier`` or ``merge_permitted``, and the gate reads
neither, so a review-flagged change under the budget still merges. That is a recorded ruling.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import re
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence

DEFAULT_BUDGET = 800
EXEMPT_LABEL = "size:exempt"
EXEMPT_LINE = re.compile(r"^\s*size:exempt:\s*(\S.*?)\s*$", re.MULTILINE)
TIER_LABELS = {"T1": "risk:T1", "T2": "risk:T2", "L4": "risk:L4"}
GIT_TIMEOUT_SECONDS = 120
SYMLINK_MODE = b"120000"
SUBMODULE_MODE = b"160000"
# Same flags on every git diff so that the numstat, raw and patch views agree on what changed.
DIFF_FLAGS = ("--text", "--no-textconv", "--no-ext-diff", "--no-renames")
CONFIG_KEYS = frozenset(
    {"version", "repo", "size_budget", "generated", "classes", "review"}
)
CLASS_KEYS = frozenset({"description", "paths", "content", "merge_permitted"})
_KEY_LINE = re.compile(r"([A-Za-z_][\w-]*):(?:\s+(.*))?")
_PEM_HEADER = re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----")
_TOKEN_SHAPE = re.compile(
    r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b|\bgh[pousr]_[A-Za-z0-9]{36,}|\bxox[abposr]-[A-Za-z0-9-]{10,}"
)


class ClassifierError(Exception):
    """A config or input the classifier will not guess about. The gate reads the exit as a refusal."""


def _line_is_private_key(text: str) -> bool:
    """True when the whole line is a PEM private-key header (key material, not code that mentions one)."""
    return _PEM_HEADER.fullmatch(text.strip()) is not None


def _line_has_token_shape(text: str) -> bool:
    """True when the line holds a token-shaped string: an AWS key id, a GitHub or a Slack token."""
    return _TOKEN_SHAPE.search(text) is not None


CONTENT_RULES: dict[str, Callable[[str], bool]] = {
    "private-key": _line_is_private_key,
    "token-shape": _line_has_token_shape,
}


def glob_regex(glob: str) -> re.Pattern[str]:
    """Compile a repo-relative glob: ``*`` and ``?`` stay in one path segment, ``**/`` spans any depth."""
    parts: list[str] = []
    i = 0
    while i < len(glob):
        if glob.startswith("**/", i):
            parts.append("(?:.*/)?")
            i += 3
        elif glob.startswith("**", i):
            parts.append(".*")
            i += 2
        elif glob[i] == "*":
            parts.append("[^/]*")
            i += 1
        elif glob[i] == "?":
            parts.append("[^/]")
            i += 1
        else:
            parts.append(re.escape(glob[i]))
            i += 1
    return re.compile("".join(parts))


@dataclasses.dataclass(frozen=True)
class ClassSpec:
    """One class from risk-tiers.yml: its path globs, its content rules and its merge permission."""

    name: str
    description: str
    paths: tuple[re.Pattern[str], ...]
    content: tuple[str, ...]
    merge_permitted: bool


@dataclasses.dataclass(frozen=True)
class Config:
    """The parsed risk-tiers.yml."""

    size_budget: int
    generated: tuple[re.Pattern[str], ...]
    classes: Mapping[str, ClassSpec]
    review: Mapping[str, ClassSpec]


@dataclasses.dataclass(frozen=True)
class FileChange:
    """One changed path of base...head."""

    path: str
    added: int
    deleted: int
    symlink: bool = False
    submodule: bool = False


# A config line is (indent, stripped text, 1-based line number).
_Line = tuple[int, str, int]


def _tokenize(text: str) -> list[_Line]:
    lines: list[_Line] = []
    for number, raw in enumerate(text.split("\n"), start=1):
        if "\t" in raw:
            raise ClassifierError(f"config line {number}: tabs are not allowed")
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        lines.append((len(line) - len(line.lstrip(" ")), stripped, number))
    return lines


def _scalar(text: str) -> object:
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1]
    if text in ("true", "false"):
        return text == "true"
    if re.fullmatch(r"-?[0-9]+", text):
        return int(text)
    return text


def _list_block(
    lines: list[_Line], start: int, indent: int
) -> tuple[list[object], int]:
    items: list[object] = []
    i = start
    while i < len(lines) and lines[i][0] == indent:
        text, number = lines[i][1], lines[i][2]
        if not text.startswith("- "):
            raise ClassifierError(f"config line {number}: expected a list item")
        items.append(_scalar(text[2:].strip()))
        i += 1
    return items, i


def _map_block(
    lines: list[_Line], start: int, indent: int
) -> tuple[dict[str, object], int]:
    mapping: dict[str, object] = {}
    i = start
    while i < len(lines) and lines[i][0] == indent:
        text, number = lines[i][1], lines[i][2]
        match = _KEY_LINE.fullmatch(text)
        if match is None:
            raise ClassifierError(f"config line {number}: not understood: {text!r}")
        key, rest = match.group(1), match.group(2)
        if key in mapping:
            raise ClassifierError(f"config line {number}: duplicate key {key!r}")
        i += 1
        if rest:
            mapping[key] = _scalar(rest)
        elif i < len(lines) and lines[i][0] > indent:
            mapping[key], i = _block(lines, i, lines[i][0])
        else:
            mapping[key] = None
    return mapping, i


def _block(lines: list[_Line], start: int, indent: int) -> tuple[object, int]:
    if lines[start][1].startswith("- "):
        return _list_block(lines, start, indent)
    return _map_block(lines, start, indent)


def _str_list(value: object, where: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item for item in value
    ):
        raise ClassifierError(f"config: {where} must be a list of non-empty strings")
    return tuple(value)


def _class_specs(value: object, where: str, *, review: bool) -> dict[str, ClassSpec]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ClassifierError(f"config: {where} must be a mapping of class names")
    specs: dict[str, ClassSpec] = {}
    for name, body in value.items():
        label = f"{where}.{name}"
        if not isinstance(body, dict):
            raise ClassifierError(f"config: {label} must be a mapping")
        unknown = sorted(set(body) - CLASS_KEYS)
        if unknown:
            raise ClassifierError(f"config: {label} has unknown keys {unknown}")
        paths = _str_list(body.get("paths"), f"{label}.paths")
        content = _str_list(body.get("content"), f"{label}.content")
        if not paths and not content:
            # A class that matches nothing would silently drop out of the tier decision.
            raise ClassifierError(f"config: {label} needs paths or content")
        for rule in content:
            if rule not in CONTENT_RULES:
                raise ClassifierError(
                    f"config: {label} names an unknown content rule {rule!r}"
                )
        merge = body.get("merge_permitted", False)
        if not isinstance(merge, bool):
            raise ClassifierError(
                f"config: {label}.merge_permitted must be true or false"
            )
        if review and merge:
            raise ClassifierError(
                f"config: {label} is review-only and cannot permit a merge"
            )
        description = body.get("description", "")
        if not isinstance(description, str):
            raise ClassifierError(f"config: {label}.description must be text")
        specs[name] = ClassSpec(
            name=name,
            description=description,
            paths=tuple(glob_regex(glob) for glob in paths),
            content=content,
            merge_permitted=merge,
        )
    return specs


def parse_config(text: str) -> Config:
    """Parse risk-tiers.yml. It accepts only the subset this file uses and refuses anything else."""
    lines = _tokenize(text)
    if not lines:
        raise ClassifierError("config is empty")
    if lines[0][0] != 0:
        raise ClassifierError(f"config line {lines[0][2]}: indented at the top level")
    top, end = _map_block(lines, 0, 0)
    if end != len(lines):
        raise ClassifierError(f"config line {lines[end][2]}: unexpected indentation")
    unknown = sorted(set(top) - CONFIG_KEYS)
    if unknown:
        raise ClassifierError(f"config: unknown keys {unknown}")
    version = top.get("version")
    if not isinstance(version, int) or isinstance(version, bool) or version != 1:
        raise ClassifierError("config: version must be 1")
    budget = top.get("size_budget", DEFAULT_BUDGET)
    if not isinstance(budget, int) or isinstance(budget, bool) or budget <= 0:
        raise ClassifierError("config: size_budget must be a positive integer")
    classes = _class_specs(top.get("classes"), "classes", review=False)
    review = _class_specs(top.get("review"), "review", review=True)
    if not classes:
        raise ClassifierError("config: classes must name at least one L4 class")
    if set(classes) & set(review):
        raise ClassifierError("config: a name is in both classes and review")
    return Config(
        size_budget=budget,
        generated=tuple(
            glob_regex(glob) for glob in _str_list(top.get("generated"), "generated")
        ),
        classes=classes,
        review=review,
    )


def _git(repo: pathlib.Path, *args: str) -> bytes:
    try:
        proc = subprocess.run(
            # diff.context=0 on every call: numstat and the -U0 patch must use the same context, or git's
            # line matching can give them different counts for one file (the canonical classifier does this).
            # quotePath=false: non-ASCII names come back unquoted, so the patch and numstat paths match.
            [
                "git",
                "-C",
                str(repo),
                "-c",
                "core.quotePath=false",
                "-c",
                "diff.context=0",
                *args,
            ],
            capture_output=True,
            check=False,
            timeout=GIT_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        raise ClassifierError(
            f"git {args[0]} timed out after {GIT_TIMEOUT_SECONDS}s"
        ) from exc
    except OSError as exc:
        raise ClassifierError(f"cannot run git: {exc}") from exc
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", "replace").strip()[:300]
        raise ClassifierError(f"git {args[0]} exited {proc.returncode}: {detail}")
    return proc.stdout


def _range(base: str, head: str) -> str:
    for name, ref in (("base", base), ("head", head)):
        if not ref or ref.startswith("-") or any(char.isspace() for char in ref):
            raise ClassifierError(f"--{name} is not a commit reference: {ref!r}")
    return f"{base}...{head}"


def parse_numstat(data: bytes) -> dict[str, tuple[int | None, int | None]]:
    """Map each path to (added, deleted) from ``git diff --numstat -z``; (None, None) for a binary row.

    git prints ``-`` for a binary file even with --text, so binary rows carry no counts here.
    """
    counts: dict[str, tuple[int | None, int | None]] = {}
    for record in data.split(b"\0"):
        if not record:
            continue
        fields = record.split(b"\t", 2)
        if len(fields) != 3:
            raise ClassifierError("unreadable numstat output")
        added, deleted, path = (
            field.decode("utf-8", "surrogateescape") for field in fields
        )
        if added == "-" and deleted == "-":
            counts[path] = (None, None)
        elif added.isdigit() and deleted.isdigit():
            counts[path] = (int(added), int(deleted))
        else:
            raise ClassifierError(f"unreadable numstat counts for {path!r}")
    return counts


def reconcile_counts(
    rows: Mapping[str, tuple[int | None, int | None]],
    patch_counts: Mapping[str, tuple[int, int]],
) -> dict[str, tuple[int, int]]:
    """Settle each file's line counts. Text rows must match the patch; binary rows take the patch's count.

    The patch is the view the content rules read, so a text file whose numstat and patch counts differ
    is unclassifiable and refused. A binary file has no numstat count, so its text diff gives its lines
    (the canonical classifier does the same).
    """
    settled: dict[str, tuple[int, int]] = {}
    for path, (added, deleted) in rows.items():
        if added is None or deleted is None:
            # A changed binary file always has a text-diff entry; a missing one is not a zero-line file.
            if path not in patch_counts:
                raise ClassifierError(f"binary file {path!r} has no text diff to count")
            settled[path] = patch_counts[path]
        elif (added, deleted) != patch_counts.get(path, (0, 0)):
            raise ClassifierError(f"numstat and patch disagree on {path!r}")
        else:
            settled[path] = (added, deleted)
    return settled


def parse_raw(data: bytes) -> dict[str, tuple[bool, bool]]:
    """Map each path to (is_symlink, is_submodule) from ``git diff --raw -z``."""
    flags: dict[str, tuple[bool, bool]] = {}
    tokens = data.split(b"\0")
    i = 0
    while i < len(tokens):
        meta = tokens[i]
        i += 1
        if not meta:
            continue
        fields = meta.split()
        if len(fields) != 5 or not fields[0].startswith(b":") or i >= len(tokens):
            raise ClassifierError("unreadable raw diff output")
        path = tokens[i].decode("utf-8", "surrogateescape")
        i += 1
        modes = {fields[0][1:], fields[1]}
        flags[path] = (SYMLINK_MODE in modes, SUBMODULE_MODE in modes)
    return flags


def scan_patch(text: str) -> tuple[dict[str, set[str]], dict[str, tuple[int, int]]]:
    """Read a -U0 patch once. Return the content-rule hits (rule -> paths where it fires on an added or
    removed line) and each path's (added, deleted) line counts.

    Header lines are read only before a hunk starts. Inside a hunk every line is content, so an added
    line that reads ``+++ b/x`` cannot change the path.
    """
    hits: dict[str, set[str]] = {}
    counts: dict[str, list[int]] = {}
    path = "?"
    in_hunk = False
    for line in text.split("\n"):
        if line.startswith("diff --git "):
            in_hunk, path = False, "?"
            continue
        if not in_hunk:
            if line.startswith("--- a/") or line.startswith("+++ b/"):
                path = line[6:]
            elif line.startswith("@@"):
                in_hunk = True
            continue
        sign = line[:1]
        if sign not in ("+", "-"):
            continue
        counts.setdefault(path, [0, 0])[0 if sign == "+" else 1] += 1
        body = line[1:]
        for rule, check in CONTENT_RULES.items():
            if check(body):
                hits.setdefault(rule, set()).add(path)
    return hits, {path_: (added, deleted) for path_, (added, deleted) in counts.items()}


def read_changes(
    repo: pathlib.Path, base: str, head: str
) -> tuple[list[FileChange], dict[str, set[str]]]:
    """The changed files of base...head and the content-rule hits on their added and removed lines."""
    rng = _range(base, head)
    rows = parse_numstat(_git(repo, "diff", "--numstat", "-z", *DIFF_FLAGS, rng))
    flags = parse_raw(
        _git(
            repo,
            "diff",
            "--raw",
            "-z",
            "--no-textconv",
            "--no-ext-diff",
            "--no-renames",
            rng,
        )
    )
    if rows.keys() != flags.keys():
        raise ClassifierError("numstat and raw diff list different paths")
    patch = _git(
        repo,
        "diff",
        "-U0",
        "--no-color",
        "--src-prefix=a/",
        "--dst-prefix=b/",
        *DIFF_FLAGS,
        rng,
    )
    hits, patch_counts = scan_patch(patch.decode("utf-8", "surrogateescape"))
    settled = reconcile_counts(rows, patch_counts)
    files = [
        FileChange(path, added, deleted, *flags[path])
        for path, (added, deleted) in sorted(settled.items())
    ]
    return files, hits


def _class_hits(
    spec: ClassSpec, files: Sequence[FileChange], content: Mapping[str, set[str]]
) -> list[str]:
    hits = [
        f"{spec.name}: path {change.path}"
        for change in files
        if any(pattern.fullmatch(change.path) for pattern in spec.paths)
    ]
    for rule in spec.content:
        hits += [
            f"{spec.name}: {rule} in {path}" for path in sorted(content.get(rule, ()))
        ]
    return list(dict.fromkeys(hits))


def classify(
    config: Config,
    files: Sequence[FileChange],
    content: Mapping[str, set[str]],
    labels: Sequence[str],
    body: str,
) -> dict[str, object]:
    """Return the verdict for one diff. Pure: no git and no I/O."""
    size = sum(
        change.added + change.deleted
        for change in files
        if not any(pattern.fullmatch(change.path) for pattern in config.generated)
    )
    reasons: list[str] = []
    matched: list[str] = []
    for spec in config.classes.values():
        hits = _class_hits(spec, files, content)
        if hits:
            matched.append(spec.name)
            reasons.extend(hits)
    review: list[str] = []
    for spec in config.review.values():
        review.extend(_class_hits(spec, files, content))
    for change in files:
        if change.symlink:
            review.append(f"symlink: path {change.path}")
        if change.submodule:
            review.append(f"submodule: path {change.path}")

    exempt_match = EXEMPT_LINE.search(body or "")
    exempt = EXEMPT_LABEL in labels and exempt_match is not None
    budget = config.size_budget
    if matched:
        tier = "L4"
        permitted = all(config.classes[name].merge_permitted for name in matched)
        if permitted and size > budget and not exempt:
            permitted = False
            reasons.append(
                f"size: {size} changed lines > {budget}; a merge-permitted class still needs "
                f"label {EXEMPT_LABEL} and a 'size:exempt: <reason>' body line"
            )
    elif size > budget:
        tier = "T2"
        permitted = exempt
        reasons.append(
            f"size: {size} changed lines > {budget}"
            + (
                ""
                if exempt
                else f" (needs label {EXEMPT_LABEL} and a 'size:exempt: <reason>' body line)"
            )
        )
    else:
        tier, permitted = "T1", True
    return {
        "tier": tier,
        "label": TIER_LABELS[tier],
        "classes": matched,
        "reasons": reasons,
        "size_lines": size,
        "size_budget": budget,
        "size_exempt": exempt,
        "size_exempt_reason": exempt_match.group(1)
        if exempt and exempt_match
        else None,
        "merge_permitted": permitted,
        "review": list(dict.fromkeys(review)),
    }


def _labels(raw: str) -> list[str]:
    value = json.loads(raw)
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ClassifierError("--labels-json must be a JSON list of strings")
    return value


def main(argv: Sequence[str] | None = None) -> int:
    """Run the classifier. Exit 0 with one JSON verdict on stdout, or exit 2 with an error on stderr."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", default=".", help="worktree of the default branch")
    parser.add_argument(
        "--config", help="risk-tiers.yml (default: REPO/.github/risk-tiers.yml)"
    )
    parser.add_argument("--base", required=True, help="default-branch commit")
    parser.add_argument("--head", required=True, help="pull request head commit")
    parser.add_argument(
        "--labels-json", default="[]", help="the PR labels as a JSON list"
    )
    parser.add_argument("--body", help="file holding the PR body")
    args = parser.parse_args(argv)
    repo = pathlib.Path(args.repo)
    try:
        config_path = (
            pathlib.Path(args.config)
            if args.config
            else repo / ".github" / "risk-tiers.yml"
        )
        config = parse_config(config_path.read_text(encoding="utf-8"))
        labels = _labels(args.labels_json)
        body = (
            pathlib.Path(args.body).read_text(encoding="utf-8", errors="replace")
            if args.body
            else ""
        )
        files, content = read_changes(repo, args.base, args.head)
        verdict = classify(config, files, content, labels, body)
    except (ClassifierError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(verdict, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
