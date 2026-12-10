#!/usr/bin/env python3
"""Classify a pull request diff into one merge risk tier for the Hermes fork.

This is a fork copy, not the barx-workspace canonical classifier. The canonical one makes every
change under .github/workflows an L4 governance change. The fork's rule is different: workflow
files and dependency locks are not L4, but a change to one holds the merge. The tier is reported as
usual and ``merge_permitted`` is false, so a human merges it. The review classes come from the
``review`` section of .github/risk-tiers.yml and appear in the ``review`` key of the verdict.

The contract is the one barx-harness's merge gate runs (barx_harness/merge_gate.py, ``_classify``):

    python -I .github/risk-tier/classify.py --repo DIR --config FILE \\
        --base SHA --head SHA --labels-json JSON [--body FILE]

It prints one JSON object on stdout and exits 0. Any refusal (bad config, bad ref, a git failure,
a numstat that disagrees with the raw diff, an empty diff) prints ``error: ...`` on stderr and exits
2, which the gate reads as a refusal. Standard library only. It reads labels and never writes them:
the fork has no risk-tier workflow to stamp them.

Tiers
  L4  any class in ``classes`` matched, at any size: by a path glob (case-insensitive), or by a
      content rule that fires on an added or removed line. The built-in content rule ``private-key``
      matches a PEM private-key header anywhere in a line.
  T2  nothing in ``classes`` matched, and more than ``size_budget`` changed lines or more than
      ``size_budget_bytes`` changed bytes, or any added line longer than LONG_LINE_BYTES.
  T1  nothing matched, both size budgets met, and no added line longer than LONG_LINE_BYTES.

Size is the added plus deleted lines and bytes of every changed file, minus files matching
``generated``. A binary file has no numstat count, so it counts the lines of its text diff. Text rows
must agree with the patch, or the verdict is unclassifiable and refused (exit 2). An empty diff (no
changed files) is refused too. ``size_exempt`` is true only when the PR has the ``size:exempt`` label
and its body has a line ``size:exempt: <reason>``. The gate strips that label unless the code owner
added it.

Holds. A review class with ``holds_merge`` (the default) sets ``merge_permitted`` to false when one
of its paths or content rules matches, at any size and whatever the label. So does an added line
longer than LONG_LINE_BYTES. The tier is still reported, and each held item is listed in
``reasons``. Round 3: any symlink, any submodule pointer (gitlink, mode 160000), and any changed
path with a symlink or submodule as a parent directory in the head tree, also holds.

Default-deny (owner ruling, 2026-12-09). ``merge_permitted`` is true only when EVERY changed path
matches ``allow_paths`` and none matches ``allow_except``, and no other hold applies. Each other
path is listed in ``reasons`` as ``default-deny: PATH`` and in the ``off_allowlist`` key. A config
with no ``allow_paths`` holds every PR.

Content rules read the joined added text of each file, the joined removed text, and the head blob of each
changed regular file (``git cat-file``), so a token completed by a later change still holds. PEM headers
and the token shapes match with whitespace removed, and PEM headers in any case. A token or header split
across lines or padded with spaces still matches. No token shape has a word boundary: a token glued to a
letter, digit or underscore (``MY_ghp_...``, ``1ghp_...``) still matches. The cost is a rare false hold on
prose that holds such a shape glued to a word. Limit: a deliberately obfuscated secret (encoded, or split by
other characters) can still evade a pattern scan. The default-deny allowlist is the real control.

Round 4: a path with a ``.`` or ``..`` component, or a leading ``/``, holds the merge as an unsafe path.
Round 5: so does a path with a backslash (a Windows separator). A path with a dot-named component (a file or
a directory whose name begins with ``.``) is never on the allowlist; see the ``allow_except`` comments in
risk-tiers.yml.

Round 6: the config parser refuses, rather than reads, a trailing ``#`` comment, an unclosed quote and text after a
closing quote. A comment kept in a glob matches nothing, so its exclusion would be dropped silently. Comments go on
their own line. Round 7: a ``#`` outside quotes is refused wherever it sits in a value, and a ``#`` in an allow_paths
or allow_except entry is refused even when quoted. The token shapes also cover Stripe test-mode and restricted keys
(sk_test_, rk_live_, rk_test_).

Round 8 (owner ruling), narrowed in round 9. Every glob, path and class value in the config (``generated``,
``allow_paths``, ``allow_except`` and the ``paths`` of each class and review entry) may hold only the characters in
GLOB_CHARACTERS after quote stripping: ASCII letters, digits and ``_ - . / * ? , @ + ~``. Round 9 removed ``[ ] { } !``,
because glob_regex escapes them as literal text, so an exclusion written with one of them matched nothing and dropped
silently. Any other character refuses the file with exit 2: a '#', a space, a tab, an NBSP, a form feed, U+2028 and
every other non-ASCII character. A CR anywhere in the file also refuses it, because Python reads a lone CR as a line
break and git and YAML readers do not. Round 9 also trims only spaces from an unquoted value, so an edge NBSP or U+2028
is refused rather than dropped. The cost: a value with another character, or a CRLF file, fails closed until it is
rewritten.

``merge_permitted`` says whether the tier lets an agent merge. T1: only when the allowlist passes and
nothing holds. T2: only when size_exempt, the allowlist passes and nothing holds. L4: only when every
matched class sets ``merge_permitted: true`` (none does in this config), the size is within budget or
size_exempt, and the allowlist passes and nothing holds. A held PR is never permitted.

``review`` is informational. It lists every changed path and content hit of a review class, and
every symlink, submodule pointer and symlink parent. The gate reads ``merge_permitted``, so a held
item blocks the merge; a review item that does not hold is listed for a human and does not.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import re
import string
import subprocess
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import NamedTuple

DEFAULT_BUDGET = 800
DEFAULT_BUDGET_BYTES = 131072
LONG_LINE_BYTES = 4096
EXEMPT_LABEL = "size:exempt"
EXEMPT_LINE = re.compile(r"^\s*size:exempt:\s*(\S.*?)\s*$", re.MULTILINE)
TIER_LABELS = {"T1": "risk:T1", "T2": "risk:T2", "L4": "risk:L4"}
GIT_TIMEOUT_SECONDS = 120
SYMLINK_MODE = b"120000"
SUBMODULE_MODE = b"160000"
REGULAR_FILE_MODES = (b"100644", b"100755")
# Same flags on every git diff so that the numstat, raw and patch views agree on what changed.
DIFF_FLAGS = ("--text", "--no-textconv", "--no-ext-diff", "--no-renames")
CONFIG_KEYS = frozenset(
    {
        "version",
        "repo",
        "size_budget",
        "size_budget_bytes",
        "generated",
        "classes",
        "review",
        "allow_paths",
        "allow_except",
    }
)
# Round 8 (owner ruling), narrowed in round 9: the only characters a glob, path or class value may hold after its quotes
# are stripped. ASCII only, so a '#', a space, a tab, a CR, an NBSP or any non-ASCII character is refused wherever it
# sits in such a value. Round 9 removed [ ] { } !: glob_regex escapes them as literal text, so an exclusion written with
# one of them matched nothing and dropped silently. A comma stays: glob_regex matches it literally, so it drops nothing.
GLOB_CHARACTERS = frozenset(string.ascii_letters + string.digits + "_-./*?,@+~")
CLASS_KEYS = frozenset({"description", "paths", "content", "merge_permitted"})
REVIEW_KEYS = CLASS_KEYS | {"holds_merge"}
# Round 9: the separator after the colon is a space, not \s, so an NBSP there is refused rather than read as a separator.
_KEY_LINE = re.compile(r"([A-Za-z_][\w-]*):(?:[ ]+(.*))?")
# Matched on squashed text (whitespace removed, see _squash), so a header split across lines or padded
# with spaces still matches. The header is matched in any case.
_PEM_HEADER = re.compile(r"-----BEGIN[A-Z0-9]*PRIVATEKEY(?:BLOCK)?-----", re.IGNORECASE)
# Token shapes with no word-boundary test: a key glued to other text is still a key ("MY_ghp_...", "1ghp_...",
# "token=sk-..." all match). Matched on squashed text, so a token split across lines or padded with spaces still
# matches. Round 5 removed the boundary from the GitHub (gh*_) and Slack (xox*-) shapes, which had one before.
# The cost is a rare false hold: prose with one of these shapes glued to a word is held for a person to read.
_SQUASHED_SHAPE = re.compile(
    r"(?:AKIA|ASIA)[0-9A-Z]{16}"
    r"|github_pat_[A-Za-z0-9_]{22,}"
    r"|gh[pousr]_[A-Za-z0-9]{36,}"
    r"|xox[abposr]-[A-Za-z0-9-]{10,}"
    r"|sk-ant-[A-Za-z0-9_-]{20,}"
    r"|sk-proj-[A-Za-z0-9_-]{20,}"
    r"|sk-[A-Za-z0-9]{48,}"
    r"|(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{24,}"
    r"|AIza[0-9A-Za-z_-]{35,}"
)
# The escapes git uses when it C-quotes a path in a patch header.
_C_ESCAPES = {
    "a": 7,
    "b": 8,
    "f": 12,
    "n": 10,
    "r": 13,
    "t": 9,
    "v": 11,
    '"': 34,
    "\\": 92,
}


class ClassifierError(Exception):
    """A config or input the classifier will not guess about. The gate reads the exit as a refusal."""


def _squash(text: str) -> str:
    """Remove every whitespace character, so a token or a PEM header split across lines still matches."""
    return re.sub(r"\s+", "", text)


def _text_has_private_key(text: str) -> bool:
    """True when a PEM private-key header appears in the joined text (key material, not prose)."""
    return _PEM_HEADER.search(_squash(text)) is not None


def _text_has_token_shape(text: str) -> bool:
    """True when the joined text holds a token-shaped string (AWS, GitHub, GitHub PAT, Slack, Anthropic, OpenAI, Stripe secret and restricted keys in live and test mode, Google)."""
    return _SQUASHED_SHAPE.search(_squash(text)) is not None


# Each rule takes the joined text of one file: its added lines, its removed lines, or its head blob.
CONTENT_RULES: dict[str, Callable[[str], bool]] = {
    "private-key": _text_has_private_key,
    "token-shape": _text_has_token_shape,
}


def _rules_hit(text: str) -> list[str]:
    """The content rules that fire on ``text``, in CONTENT_RULES order."""
    return [rule for rule, check in CONTENT_RULES.items() if check(text)]


def glob_regex(glob: str, *, ignore_case: bool = False) -> re.Pattern[str]:
    """Compile a repo-relative glob: ``*`` and ``?`` stay in one path segment, ``**/`` spans any depth.

    ``ignore_case`` matches the name in any case, as a case-insensitive filesystem would.
    """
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
    return re.compile("".join(parts), re.IGNORECASE if ignore_case else 0)


@dataclasses.dataclass(frozen=True)
class ClassSpec:
    """One class from risk-tiers.yml: its path globs, its content rules and its merge rules."""

    name: str
    description: str
    paths: tuple[re.Pattern[str], ...]
    content: tuple[str, ...]
    merge_permitted: bool
    holds_merge: bool = False


@dataclasses.dataclass(frozen=True)
class Config:
    """The parsed risk-tiers.yml."""

    size_budget: int
    size_budget_bytes: int
    generated: tuple[re.Pattern[str], ...]
    classes: Mapping[str, ClassSpec]
    review: Mapping[str, ClassSpec]
    # The default-deny allowlist. A path merges without a person only if it matches allow_paths and not allow_except.
    allow_paths: tuple[re.Pattern[str], ...] = ()
    allow_except: tuple[re.Pattern[str], ...] = ()


@dataclasses.dataclass(frozen=True)
class FileChange:
    """One changed path of base...head, with its line and byte counts.

    ``parent_symlink`` is true when a parent directory of the path is a symlink or submodule in the
    head tree, so the path would be written through that link.
    """

    path: str
    added: int
    deleted: int
    symlink: bool = False
    submodule: bool = False
    added_bytes: int = 0
    deleted_bytes: int = 0
    longest_added: int = 0
    parent_symlink: bool = False


class PatchScan(NamedTuple):
    """What one -U0 patch says about the changed paths.

    ``hits`` maps a content rule to the paths where it fires on an added or removed line.
    ``counts``, ``byte_counts`` and ``longest_added`` map a path to its (added, deleted) lines,
    its (added, deleted) bytes, and the length in bytes of its longest added line.
    """

    hits: dict[str, set[str]]
    counts: dict[str, tuple[int, int]]
    byte_counts: dict[str, tuple[int, int]]
    longest_added: dict[str, int]


# A config line is (indent, stripped text, 1-based line number).
_Line = tuple[int, str, int]


def _tokenize(text: str) -> list[_Line]:
    lines: list[_Line] = []
    for number, raw in enumerate(text.split("\n"), start=1):
        if "\r" in raw:
            # Round 8: a CR is a line break to Python's text mode and not to git or a YAML reader, so refuse it anywhere.
            raise ClassifierError(
                f"config line {number}: carriage returns are not allowed"
            )
        if "\t" in raw:
            raise ClassifierError(f"config line {number}: tabs are not allowed")
        # Round 9: only spaces are trimmed. Python's strip() also removes NBSP, U+2028 and the other Unicode spaces, so an
        # edge character of a value was dropped with exit 0. The line keeps it, and _scalar refuses the value.
        line = raw.rstrip(" ")
        stripped = line.lstrip(" ")
        if not stripped or stripped.startswith("#"):
            continue
        lines.append((len(line) - len(line.lstrip(" ")), stripped, number))
    return lines


def _scalar(text: str, number: int) -> object:
    """Read one config value: a quoted string, a boolean, an integer or a plain string.

    A quoted value must end at its closing quote, and a '#' inside the quotes is part of the value. Outside
    the quotes a '#' is refused, not read, whether it starts the value, follows whitespace or is glued to a
    character (round 7): a comment would stay in a glob and match nothing, so the exclusion it belonged to
    would be dropped without a word. Every glob list also refuses a quoted '#' (round 8, see _glob_list).
    An unquoted value may hold only printable ASCII (round 9): a character outside it is refused, never trimmed.
    """
    if text[:1] in ('"', "'"):
        close = text.find(text[0], 1)
        if close == -1:
            raise ClassifierError(f"config line {number}: unclosed quote in {text!r}")
        # Round 9: only spaces are trimmed, so an NBSP after the closing quote is text and is refused.
        tail = text[close + 1 :].strip(" ")
        if tail.startswith("#"):
            raise ClassifierError(
                f"config line {number}: a trailing '#' comment is not allowed; "
                "put comments on their own line"
            )
        if tail:
            raise ClassifierError(
                f"config line {number}: text after the closing quote is not allowed"
            )
        return text[1:close]
    bad = sorted({char for char in text if not " " <= char <= "~"})
    if bad:
        shown = ", ".join(ascii(char) for char in bad)
        raise ClassifierError(
            f"config line {number}: an unquoted value may hold only printable ASCII, and this one holds {shown}"
        )
    if "#" in text:
        raise ClassifierError(
            f"config line {number}: a '#' outside quotes is not allowed; a trailing '#' comment "
            "is refused, so put comments on their own line"
        )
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
        items.append(_scalar(text[2:].strip(" "), number))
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
            mapping[key] = _scalar(rest, number)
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


def _glob_list(value: object, where: str) -> tuple[str, ...]:
    """Read a list of globs: strings that hold only the characters in GLOB_CHARACTERS (round 8, owner ruling).

    Every glob list in the config is read here, so the allowlist covers ``generated``, ``allow_paths``,
    ``allow_except`` and the ``paths`` of each class and review entry. The refusal names each bad character.
    A '#' gets the comment hint too: a comment kept in a glob would match nothing and drop its exclusion silently.
    """
    globs = _str_list(value, where)
    for glob in globs:
        bad = sorted({char for char in glob if char not in GLOB_CHARACTERS})
        if bad:
            shown = ", ".join(ascii(char) for char in bad)
            hint = "; comments go on their own line" if "#" in bad else ""
            raise ClassifierError(
                f"config: {where} entry {glob!a} has {shown}, which is not an allowed glob character "
                f"(ASCII letters, digits and _ - . / * ? , @ + ~){hint}"
            )
    return globs


def _flag(body: Mapping[str, object], key: str, label: str, *, default: bool) -> bool:
    value = body.get(key, default)
    if not isinstance(value, bool):
        raise ClassifierError(f"config: {label}.{key} must be true or false")
    return value


def _class_specs(value: object, where: str, *, review: bool) -> dict[str, ClassSpec]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ClassifierError(f"config: {where} must be a mapping of class names")
    allowed = REVIEW_KEYS if review else CLASS_KEYS
    specs: dict[str, ClassSpec] = {}
    for name, body in value.items():
        label = f"{where}.{name}"
        if not isinstance(body, dict):
            raise ClassifierError(f"config: {label} must be a mapping")
        unknown = sorted(set(body) - allowed)
        if unknown:
            raise ClassifierError(f"config: {label} has unknown keys {unknown}")
        paths = _glob_list(body.get("paths"), f"{label}.paths")
        content = _str_list(body.get("content"), f"{label}.content")
        if not paths and not content:
            # A class that matches nothing would silently drop out of the tier decision.
            raise ClassifierError(f"config: {label} needs paths or content")
        for rule in content:
            if rule not in CONTENT_RULES:
                raise ClassifierError(
                    f"config: {label} names an unknown content rule {rule!r}"
                )
        merge = _flag(body, "merge_permitted", label, default=False)
        if review and merge:
            raise ClassifierError(
                f"config: {label} is review-only and cannot permit a merge"
            )
        # A review class holds the merge unless it says otherwise: a new review class is fail-closed.
        holds = _flag(body, "holds_merge", label, default=True) if review else False
        description = body.get("description", "")
        if not isinstance(description, str):
            raise ClassifierError(f"config: {label}.description must be text")
        specs[name] = ClassSpec(
            name=name,
            description=description,
            paths=tuple(glob_regex(glob, ignore_case=True) for glob in paths),
            content=content,
            merge_permitted=merge,
            holds_merge=holds,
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
    budget_bytes = top.get("size_budget_bytes", DEFAULT_BUDGET_BYTES)
    if (
        not isinstance(budget_bytes, int)
        or isinstance(budget_bytes, bool)
        or budget_bytes <= 0
    ):
        raise ClassifierError("config: size_budget_bytes must be a positive integer")
    classes = _class_specs(top.get("classes"), "classes", review=False)
    review = _class_specs(top.get("review"), "review", review=True)
    if not classes:
        raise ClassifierError("config: classes must name at least one L4 class")
    if set(classes) & set(review):
        raise ClassifierError("config: a name is in both classes and review")
    return Config(
        size_budget=budget,
        size_budget_bytes=budget_bytes,
        generated=tuple(
            glob_regex(glob) for glob in _glob_list(top.get("generated"), "generated")
        ),
        classes=classes,
        review=review,
        allow_paths=_globs(top, "allow_paths"),
        allow_except=_globs(top, "allow_except"),
    )


def _globs(top: Mapping[str, object], key: str) -> tuple[re.Pattern[str], ...]:
    """Compile an allow_paths or allow_except list. Matching is case-insensitive, as for the class paths.

    The entries are read by _glob_list, so a '#' (round 7), a space or any other character outside GLOB_CHARACTERS
    (round 8) refuses the file rather than sitting in a glob that matches nothing.
    """
    return tuple(
        glob_regex(glob, ignore_case=True) for glob in _glob_list(top.get(key), key)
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


def _unquote_c(quoted: str) -> str:
    """Undo git's C-style quoting of a patch path. ``quoted`` still holds its double quotes."""
    if len(quoted) < 2 or not (quoted.startswith('"') and quoted.endswith('"')):
        raise ClassifierError(f"unreadable quoted path in the patch: {quoted!r}")
    body = quoted[1:-1]
    out = bytearray()
    i = 0
    while i < len(body):
        char = body[i]
        if char != "\\":
            out += char.encode("utf-8", "surrogateescape")
            i += 1
        elif body[i + 1 : i + 2] in _C_ESCAPES:
            out.append(_C_ESCAPES[body[i + 1]])
            i += 2
        elif re.fullmatch(r"[0-7]{3}", body[i + 1 : i + 4]):
            out.append(int(body[i + 1 : i + 4], 8))
            i += 4
        else:
            raise ClassifierError(f"unreadable escape in a patch path: {quoted!r}")
    return out.decode("utf-8", "surrogateescape")


def _header_path(line: str) -> str | None:
    """The repo path of a ``--- a/...`` or ``+++ b/...`` patch header, or None for ``/dev/null``.

    git appends one tab when a name holds a space, and C-quotes a name that holds a double quote, a
    backslash or a control character. Both are undone here, so the path matches the numstat path.
    """
    marker, _, value = line.partition(" ")
    prefix = "a/" if marker == "---" else "b/"
    value = value.removesuffix("\t")
    if value.startswith('"'):
        value = _unquote_c(value)
    if not value.startswith(prefix):
        return None
    return value[len(prefix) :]


def scan_patch(text: str) -> PatchScan:
    """Read a -U0 patch once: the content-rule hits, and each path's line counts, byte counts and
    longest added line.

    Header lines are read only before a hunk starts. Inside a hunk every line is content, so an added
    line that reads ``+++ b/x`` cannot change the path.

    Content rules run once per file and side, on the added (and on the removed) lines joined in order
    with a newline between them. A token or header split across two lines therefore still matches.
    """
    hits: dict[str, set[str]] = {}
    counts: dict[str, list[int]] = {}
    # Per path: added bytes, deleted bytes, and the longest added line in bytes.
    sizes: dict[str, list[int]] = {}
    # Per path and side: the bodies of its lines, in patch order, for the joined content scan.
    texts: dict[str, tuple[list[str], list[str]]] = {}
    path = "?"
    in_hunk = False
    for line in text.split("\n"):
        if line.startswith("diff --git "):
            in_hunk, path = False, "?"
            continue
        if not in_hunk:
            if line.startswith(("--- ", "+++ ")):
                parsed = _header_path(line)
                if parsed is not None:
                    path = parsed
            elif line.startswith("@@"):
                in_hunk = True
            continue
        sign = line[:1]
        if sign not in ("+", "-"):
            continue
        side = 0 if sign == "+" else 1
        body = line[1:]
        length = len(body.encode("utf-8", "surrogateescape"))
        counts.setdefault(path, [0, 0])[side] += 1
        row = sizes.setdefault(path, [0, 0, 0])
        row[side] += length
        if sign == "+":
            row[2] = max(row[2], length)
        texts.setdefault(path, ([], []))[side].append(body)
    for changed, sides in texts.items():
        for side_bodies in sides:
            for rule in _rules_hit("\n".join(side_bodies)):
                hits.setdefault(rule, set()).add(changed)
    return PatchScan(
        hits=hits,
        counts={path_: (a, d) for path_, (a, d) in counts.items()},
        byte_counts={path_: (row[0], row[1]) for path_, row in sizes.items()},
        longest_added={path_: row[2] for path_, row in sizes.items()},
    )


def _head_modes(repo: pathlib.Path, ref: str) -> dict[str, bytes]:
    """Map each path of ``ref``'s tree to its mode, for example b"100644" or b"120000"."""
    modes: dict[str, bytes] = {}
    for record in _git(repo, "ls-tree", "-r", "-z", "--full-tree", ref).split(b"\0"):
        meta, _, path = record.partition(b"\t")
        if path:
            modes[path.decode("utf-8", "surrogateescape")] = meta.split(b" ", 1)[0]
    return modes


def _link_paths(modes: Mapping[str, bytes]) -> frozenset[str]:
    """The symlink and submodule paths of the head tree, lower-cased so the parent test ignores case."""
    return frozenset(
        path.lower()
        for path, mode in modes.items()
        if mode in (SYMLINK_MODE, SUBMODULE_MODE)
    )


def _head_hits(
    repo: pathlib.Path, head: str, paths: Iterable[str], modes: Mapping[str, bytes]
) -> dict[str, set[str]]:
    """Content-rule hits on the head blob of each changed regular file.

    A token or header completed by a later change is in the head blob but not in the added lines, so the
    blob is scanned too. It is read with ``git cat-file blob`` (no textconv, no filters). A path that is
    not a regular file in the head tree (deleted, a symlink, a submodule, or under a symlinked directory)
    has no blob to read; its added lines are scanned already.
    """
    hits: dict[str, set[str]] = {}
    for path in paths:
        if modes.get(path) not in REGULAR_FILE_MODES:
            continue
        blob = _git(repo, "cat-file", "blob", f"{head}:{path}")
        for rule in _rules_hit(blob.decode("utf-8", "surrogateescape")):
            hits.setdefault(rule, set()).add(path)
    return hits


def _under_link(path: str, links: frozenset[str]) -> bool:
    """True when a parent directory of ``path`` is one of ``links``, so the path resolves through it."""
    parts = path.lower().split("/")
    return any("/".join(parts[:depth]) in links for depth in range(1, len(parts)))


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
    scan = scan_patch(patch.decode("utf-8", "surrogateescape"))
    settled = reconcile_counts(rows, scan.counts)
    modes = _head_modes(repo, head)
    links = _link_paths(modes)
    hits = {rule: set(paths) for rule, paths in scan.hits.items()}
    for rule, paths in _head_hits(repo, head, settled, modes).items():
        hits.setdefault(rule, set()).update(paths)
    files: list[FileChange] = []
    for path, (added, deleted) in sorted(settled.items()):
        symlink, submodule = flags[path]
        added_bytes, deleted_bytes = scan.byte_counts.get(path, (0, 0))
        files.append(
            FileChange(
                path,
                added,
                deleted,
                symlink,
                submodule,
                added_bytes,
                deleted_bytes,
                scan.longest_added.get(path, 0),
                parent_symlink=_under_link(path, links),
            )
        )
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


def _unsafe_path(path: str) -> bool:
    """True for a path the repository cannot hold as written: absolute, a . or .. component, or a backslash.

    A backslash is a path separator on Windows, so a name that holds one can traverse on a Windows checkout
    even though it is a single name on Linux. Round 5 holds every such name, whatever the allowlist says.
    """
    return (
        path.startswith("/")
        or "\\" in path
        or any(part in (".", "..") for part in path.split("/"))
    )


def _allowlisted(config: Config, path: str) -> bool:
    """True when ``path`` matches the default-deny allowlist and no exclusion."""
    if any(pattern.fullmatch(path) for pattern in config.allow_except):
        return False
    return any(pattern.fullmatch(path) for pattern in config.allow_paths)


def classify(
    config: Config,
    files: Sequence[FileChange],
    content: Mapping[str, set[str]],
    labels: Sequence[str],
    body: str,
) -> dict[str, object]:
    """Return the verdict for one diff. Pure: no git and no I/O."""
    if not files:
        raise ClassifierError(
            "no changed files between base and head: nothing to classify, "
            "so merge_permitted is false"
        )
    counted = [
        change
        for change in files
        if not any(pattern.fullmatch(change.path) for pattern in config.generated)
    ]
    size = sum(change.added + change.deleted for change in counted)
    size_bytes = sum(change.added_bytes + change.deleted_bytes for change in counted)
    reasons: list[str] = []
    matched: list[str] = []
    for spec in config.classes.values():
        hits = _class_hits(spec, files, content)
        if hits:
            matched.append(spec.name)
            reasons.extend(hits)
    review: list[str] = []
    held: list[str] = []
    for spec in config.review.values():
        hits = _class_hits(spec, files, content)
        review.extend(hits)
        if spec.holds_merge:
            held.extend(hits)
    for change in files:
        if change.symlink:
            review.append(f"symlink: path {change.path}")
            held.append(f"symlink: path {change.path}")
        if change.submodule:
            review.append(f"submodule: path {change.path}")
            held.append(f"submodule: path {change.path}")
        if change.parent_symlink:
            review.append(f"symlink parent: path {change.path}")
            held.append(f"symlink parent: path {change.path}")
        if _unsafe_path(change.path):
            held.append(f"unsafe path: {change.path}")
    # Default-deny: every changed path must be on the allowlist, or the PR is held at any tier.
    off_allowlist = [
        change.path for change in files if not _allowlisted(config, change.path)
    ]
    held.extend(
        f"default-deny: {path} is not on the allowlist" for path in off_allowlist
    )
    # A long added line raises the tier to T2 and holds the merge; a review hit only holds it.
    long_lines = [
        f"long line: {change.path} has an added line of "
        f"{change.longest_added} bytes > {LONG_LINE_BYTES}"
        for change in files
        if change.longest_added > LONG_LINE_BYTES
    ]

    exempt_match = EXEMPT_LINE.search(body or "")
    exempt = EXEMPT_LABEL in labels and exempt_match is not None
    budget = config.size_budget
    budget_bytes = config.size_budget_bytes
    over: list[str] = []
    if size > budget:
        over.append(f"{size} changed lines > {budget}")
    if size_bytes > budget_bytes:
        over.append(f"{size_bytes} changed bytes > {budget_bytes}")
    over_size = bool(over)
    size_reason = "size: " + "; ".join(over)
    if matched:
        tier = "L4"
        permitted = all(config.classes[name].merge_permitted for name in matched)
        if permitted and over_size and not exempt:
            permitted = False
            reasons.append(
                f"{size_reason}; a merge-permitted class still needs "
                f"label {EXEMPT_LABEL} and a 'size:exempt: <reason>' body line"
            )
    elif over_size or long_lines:
        tier = "T2"
        permitted = exempt
        if over_size:
            reasons.append(
                size_reason
                + (
                    ""
                    if exempt
                    else f" (needs label {EXEMPT_LABEL} and a 'size:exempt: <reason>' body line)"
                )
            )
    else:
        tier, permitted = "T1", True
    held.extend(long_lines)
    if held:
        # A hold is not lifted by size:exempt or by a label: a human merges a held PR.
        permitted = False
        reasons.extend(f"merge held: {item}" for item in dict.fromkeys(held))
    return {
        "tier": tier,
        "label": TIER_LABELS[tier],
        "classes": matched,
        "reasons": reasons,
        "size_lines": size,
        "size_budget": budget,
        "size_bytes": size_bytes,
        "size_budget_bytes": budget_bytes,
        "size_exempt": exempt,
        "size_exempt_reason": exempt_match.group(1)
        if exempt and exempt_match is not None
        else None,
        "merge_permitted": permitted,
        "review": list(dict.fromkeys(review)),
        "off_allowlist": off_allowlist,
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
        # newline="" keeps a CR in the file, so _tokenize can refuse it. read_text would turn a lone CR into a line break.
        with config_path.open(encoding="utf-8", newline="") as handle:
            config = parse_config(handle.read())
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
