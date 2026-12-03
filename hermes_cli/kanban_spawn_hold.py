"""The live gateway's spawn hold, for a manual dispatch pass."""

from __future__ import annotations

import sys
from typing import Optional


def gateway_spawn_hold() -> Optional[str]:
    """Why the gateway running in THIS process must start no new worker; None when it may, or when
    no gateway runs here (a standalone CLI or dashboard). Covers the in-gateway manual passes:
    ``/kanban dispatch`` and the dashboard's ``POST /dispatch``, which Desktop nudges after every
    board write. Never imports the gateway."""
    ref = getattr(sys.modules.get("gateway.run"), "_gateway_runner_ref", None)
    hold = getattr(ref() if ref else None, "_kanban_restart_pending", None)
    return hold() if callable(hold) else None
