"""Local filesystem path scrubbing for text that leaves the host (shared channels, notices)."""

import re

LOCAL_PATH_RE = re.compile(
    r"(?<![\w:/])(?:/(?:Users|home|private|tmp|var|etc|workspace)/[^\s,;]+|" r"[A-Za-z]:\\[^\s,;]+)"
)


def scrub_local_paths(text: str) -> str:
    """Replace each local path in ``text`` with ``[local path]``."""
    return LOCAL_PATH_RE.sub("[local path]", text)
