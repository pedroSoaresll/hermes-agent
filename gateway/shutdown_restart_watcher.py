"""Detached restart watcher for the gateway stop path (moved verbatim from gateway/run_shutdown.py, OPS-80).

``GatewayShutdownMixin`` inherits these helpers, so ``GatewayShutdownMixin._restart_watcher_env()`` and
``GatewayShutdownMixin._spawn_windows_restart_watcher`` keep their names for the detached-restart launch.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

# Log-record parity with the origin module.
logger = logging.getLogger("gateway.run")


# Windows has no bash/setsid chain: a tiny detached Python watcher waits for the gateway PID to
# exit (bounded), then spawns ``hermes gateway restart``.
_WINDOWS_RESTART_WATCHER = """
import os, subprocess, sys, time
from hermes_cli._subprocess_compat import windows_detach_flags_without_breakaway
pid = int(sys.argv[1])
restart_after_s = float(sys.argv[2])
cmd = sys.argv[3:]
deadline = time.monotonic() + restart_after_s

def _alive(p):
    # On Windows, os.kill(pid, 0) is NOT a no-op — it maps to
    # GenerateConsoleCtrlEvent(0, pid) (bpo-14484). Use the
    # Win32 handle-based existence check instead.
    if os.name == 'nt':
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.OpenProcess.restype = ctypes.c_void_p
        k32.WaitForSingleObject.restype = ctypes.c_uint
        k32.GetLastError.restype = ctypes.c_uint
        h = k32.OpenProcess(0x1000 | 0x100000, False, int(p))
        if not h:
            return k32.GetLastError() != 87
        try:
            return k32.WaitForSingleObject(h, 0) == 0x102
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(int(p), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False

while time.monotonic() < deadline:
    if not _alive(pid):
        break
    time.sleep(0.2)
subprocess.Popen(
    cmd,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    creationflags=windows_detach_flags_without_breakaway(),
)
""".strip()


class GatewayRestartWatcherMixin:
    """Detached restart watcher helpers, bound onto GatewayShutdownMixin via the MRO."""

    @staticmethod
    def _restart_watcher_env() -> dict:
        """Watcher env minus ``_HERMES_GATEWAY`` (else the CLI's self-restart guard refuses; gateway stays down).

        The host multiplexer is respawned with ``host_gateway_child_env`` (default-root secrets plus
        available launch stamps, not ``os.environ.copy()``) and the profile pin: the helper's selector-less
        ``gateway restart`` otherwise follows the sticky ``active_profile`` into a named profile and the
        host stays down (#132645). A standalone named-profile gateway keeps that profile's home."""
        from gateway.config_loader import drop_bridged_env
        from hermes_constants import get_default_hermes_root, get_hermes_home
        from terminal_backends.local import gateway_child_env, host_gateway_child_env
        from terminal_backends.local_env_policy import GATEWAY_PROFILE_PIN_ENV

        home = get_hermes_home()
        try:
            on_default = home.resolve() == get_default_hermes_root().resolve()
        except Exception:
            on_default = False
        # ``resolve_multiplex_mode`` settles the default-on/unset decision before
        # restart. Carry that runtime identity instead of re-reading raw config:
        # ``None`` is the normal pre-resolution value for a named launcher.
        from agent.secret_scope import is_multiplex_active
        settled_multiplex = is_multiplex_active()
        multiplex = False
        if not on_default and not settled_multiplex:
            # Second settled source: THIS gateway's own published host record (another host's record
            # says nothing about a worker). Only when NO settled identity exists may the raw config
            # re-read stand — it reads the UNSET flag as False, wrong exactly when this IS the host (#120305).
            try:
                from gateway import host_rendezvous as hr
                record = hr.read_record(hr.ROLE_GATEWAY)
                if (record is not None and record.pid == os.getpid() and hr.record_names_live_owner(record)
                        and len(record.profiles) > 1):
                    multiplex = True
            except Exception:
                multiplex = False
        if not on_default and not settled_multiplex and not multiplex:
            try:
                from gateway.config import load_gateway_config
                multiplex = bool(load_gateway_config().multiplex_profiles)
            except Exception:
                multiplex = False
        if on_default or settled_multiplex or multiplex:
            watcher_env = {**host_gateway_child_env(), GATEWAY_PROFILE_PIN_ENV: "1"}
        else:
            watcher_env = gateway_child_env(home)
        watcher_env = drop_bridged_env(watcher_env)
        watcher_env.pop("_HERMES_GATEWAY", None)
        from gateway.restart_watcher_env import keep_running_checkout_importable
        return keep_running_checkout_importable(watcher_env)

    @staticmethod
    def _spawn_windows_restart_watcher(hermes_cmd: list, current_pid: int, restart_after_s: float) -> None:
        """Spawn the detached Windows watcher (``python -c``), retrying once without job breakaway."""
        import subprocess
        from hermes_cli._subprocess_compat import (
            windows_detach_flags_without_breakaway, windows_detach_popen_kwargs
        )
        watcher_env = GatewayRestartWatcherMixin._restart_watcher_env()
        # host_gateway_child_env does not copy the parent dotenv. The watcher
        # still has to run inside the venv this process is using, or the
        # respawn cannot import hermes.
        if not watcher_env.get("VIRTUAL_ENV"):
            inherited = os.environ.get("VIRTUAL_ENV")
            if inherited:
                watcher_env["VIRTUAL_ENV"] = inherited
        from hermes_cli._startup_fast import project_root_str
        project_root = Path(project_root_str())
        # Console python (NOT pythonw.exe) under CREATE_NO_WINDOW: the watcher owns one hidden console its
        # `hermes gateway restart` child inherits; a console-less watcher makes every descendant allocate a
        # visible conhost (#54220/#56747).
        from hermes_cli._launchers import runtime_command
        if hermes_cmd[1:] == ["-m", "hermes_cli.main"]:  # bootstrap drops PYTHONPATH: bind the respawn to this checkout too
            hermes_cmd = runtime_command(project_root, python=hermes_cmd[0])
        watcher_argv = runtime_command(project_root,
            [str(current_pid), str(restart_after_s), *hermes_cmd, "gateway", "restart"],
            code=_WINDOWS_RESTART_WATCHER)
        watcher_python = watcher_argv[0]
        popen_kwargs = dict(stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=watcher_env)
        # Break away from the parent CLI's job object or be reaped when the CLI exits; a job without
        # BREAKAWAY_OK rejects CREATE_BREAKAWAY_FROM_JOB (OSError) — retry once without the bit.
        try:
            subprocess.Popen(watcher_argv, **popen_kwargs, **windows_detach_popen_kwargs())  # detached-spawn: ok — restart watcher, must outlive the gateway it restarts
        except OSError:
            try:
                subprocess.Popen(
                    watcher_argv, **popen_kwargs, creationflags=windows_detach_flags_without_breakaway(),
                )
            except OSError as exc:
                # Both spawns failed. Log only the interpreter basename and numeric errno — never
                # argv, env, watcher source, or str(exc) (may carry a full path) — and return.
                winerror = getattr(exc, "winerror", None)
                logger.warning(
                    "Detached restart watcher was not started after the "
                    "no-breakaway retry (%s; %s=%r). The gateway will not "
                    "be respawned by this restart attempt.", os.path.basename(watcher_python),
                    "winerror" if winerror is not None else "errno",
                    winerror if winerror is not None else exc.errno,
                )
