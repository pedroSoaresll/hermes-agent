"""A system unit that pins a custom root is that root's service, for client discovery too.

A hand-written ``/etc/systemd/system/hermes-gateway.service`` runs ``gateway run`` as a service
account with ``HERMES_HOME=<root>``, a root that is not the account's default ``<home>/.hermes``.
Discovery hashed that root to ``hermes-gateway-<hash>.service`` and found nothing, so every client
that saw the gateway down while systemd restarted it (a Kanban worker redialling) spawned an
unmanaged ``gateway run --idle-exit``: it won the ownership race outside the unit's cgroup and
secrets, and the unit crash-looped on the instance lock. The unprivileged client can neither read the
unit's root-only EnvironmentFile nor start a system unit, so what it cannot verify or start there is
a wait for the supervisor (a retryable verdict), never an unmanaged spawn. The pin is the manager's
merged view (drop-ins, last assignment wins), not the text of a unit file the account may not read.
"""
import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.platforms("linux")

# Unit files systemd reads as pinning ``{root}``, however the text is laid out. ``{other}`` is a
# home the file names first and a later assignment overrides.
UNIT_LAYOUTS = {
    "installer": 'Environment="HERMES_HOME={root}"\nEnvironment="HOME={root}"',
    "one_line": "Environment=HERMES_HOME={root} HOME={root}",
    "spaces_around_equals": 'Environment = "HERMES_HOME={root}" "HOME={root}"',
    "line_continuation": "Environment=HERMES_HOME={root} \\\n    HOME={root}",
    "later_line_wins": "Environment=HERMES_HOME={other}\nEnvironment=HERMES_HOME={root} HOME={root}",
    "drop_in_only": "",
    "unreadable": "Environment=HERMES_HOME={root} HOME={root}",
}

_FAKE_SYSTEMCTL = '''
import json, sys
from pathlib import Path
here = Path(sys.argv[0]).parent
d = json.loads((here / "supervisor.json").read_text())
args = sys.argv[1:]
with (here / "calls.jsonl").open("a") as f:
    f.write(json.dumps(args) + "\\n")
if "--user" in args:
    sys.exit("Failed to connect to user scope bus via local transport")  # a service account: no user manager
if "show-environment" in args:
    if d["show_env_rc"]:
        print("Access denied", file=sys.stderr)
        sys.exit(d["show_env_rc"])
    print("PATH=/usr/bin")
elif "show" in args and "--value" in args:  # show <unit> --property=Environment --value
    if d["pin_rc"]:
        print("Failed to get properties: Access denied", file=sys.stderr)
        sys.exit(d["pin_rc"])
    print(d["props"]["Environment"])
elif "show" in args:
    print("\\n".join(k + "=" + v for k, v in d["props"].items()))
elif "start" in args:
    print("Failed to start hermes-gateway.service: Access denied", file=sys.stderr)  # polkit, unprivileged
    sys.exit(4)
else:
    sys.exit(91)
'''


@pytest.fixture
def root(tmp_path, monkeypatch):
    """``/var/lib/hermes``: the service account's HOME and pinned HERMES_HOME, with a named profile."""
    account = tmp_path / "account"
    account.mkdir()
    monkeypatch.setattr(Path, "home", lambda: account)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(account / ".config"))
    root = tmp_path / "var-lib-hermes"
    (root / "profiles" / "coder").mkdir(parents=True)
    root.joinpath("config.yaml").write_text("{}\n", encoding="utf-8")
    root.joinpath("profiles", "coder", "config.yaml").write_text("{}\n", encoding="utf-8")
    from hermes_cli import gateway as gw
    unit_dir = tmp_path / "etc-systemd-system"
    unit_dir.mkdir()
    monkeypatch.setattr(gw, "_SYSTEM_UNIT_DIR", unit_dir)
    return root


def _install_system_unit(tmp_path, pinned, layout="one_line", other=None):
    unit_dir = tmp_path / "etc-systemd-system"
    unit = unit_dir / "hermes-gateway.service"
    unit.write_text("[Unit]\nDescription=Hermes gateway\n\n[Service]\nUser=hermes\n"
                    + UNIT_LAYOUTS[layout].format(root=pinned, other=other or tmp_path / "other") + "\n"
                    + "EnvironmentFile=/etc/hermes/secrets.env\n"
                    + "ExecStart=/opt/hermes/.venv/bin/hermes gateway run\nRestart=always\n", encoding="utf-8")
    if layout == "drop_in_only":  # `systemctl edit hermes-gateway.service`
        drop_in = unit_dir / "hermes-gateway.service.d"
        drop_in.mkdir()
        drop_in.joinpath("override.conf").write_text(
            f"[Service]\nEnvironment=HERMES_HOME={pinned} HOME={pinned}\n", encoding="utf-8")
    if layout == "unreadable":  # root-owned 0600 in production: the service account cannot read it
        unit.chmod(0)
    return unit


def _supervise(tmp_path, monkeypatch, root, *, state, env_file=False, show_env_rc=0, pin_rc=0, environment=None):
    """An inert supervisor answering for the system unit as an unprivileged caller sees it."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    executable = bin_dir / "inert-supervisor"  # never named systemctl: the live-system guard refuses that
    if not executable.exists():
        executable.write_text(f"#!{sys.executable}\n{_FAKE_SYSTEMCTL}", encoding="utf-8")
        executable.chmod(0o700)
        from hermes_cli import gateway as gw
        monkeypatch.setattr(gw, "_systemctl_cmd", lambda system=False: [str(executable)] + ([] if system else ["--user"]))
    env_files = ""
    if env_file:
        secrets = tmp_path / "secrets.env"  # /etc/hermes/secrets.env: root-only, unreadable here
        if not secrets.exists():
            secrets.write_text("SLACK_BOT_TOKEN=xoxb-test\n", encoding="utf-8")
            secrets.chmod(0)
        env_files = f"{secrets} (ignore_errors=no)"
    command = "/opt/hermes/.venv/bin/hermes gateway run"
    props = dict(LoadState="loaded", ActiveState=state, SubState="auto-restart", UnitFileState="enabled",
                 User=str(os.getuid()), DynamicUser="no",
                 Environment=environment if environment is not None else f"HERMES_HOME={root} HOME={root}",
                 EnvironmentFiles=env_files, PassEnvironment="", UnsetEnvironment="", PAMName="",
                 RootDirectory="", RootImage="", ExecStartPre="", ExecCondition="",
                 ExecStart=f"{{ path={command.split()[0]} ; argv[]={command} ; ignore_errors=no ; }}",
                 DropInPaths="")
    (bin_dir / "supervisor.json").write_text(
        json.dumps({"props": props, "show_env_rc": show_env_rc, "pin_rc": pin_rc}), encoding="utf-8")
    return bin_dir / "calls.jsonl"


def _calls(calls):
    return [json.loads(line) for line in calls.read_text().splitlines()] if calls.exists() else []


def _no_unmanaged_spawn(monkeypatch):
    from hermes_cli import gateway_runtime_start

    def spawn(*_args, **_kwargs):
        pytest.fail("an unmanaged gateway was spawned for a home its system unit owns")
    monkeypatch.setattr(gateway_runtime_start, "spawn_unmanaged_gateway", spawn)


def _discover(home):
    from hermes_cli.gateway_runtime_service import discover_existing_gateway_service
    return discover_existing_gateway_service(home, deadline=time.monotonic() + 10)


@pytest.mark.parametrize("layout", [
    pytest.param(layout, marks=pytest.mark.skipif(layout == "unreadable" and os.geteuid() == 0,
                                                  reason="root reads a mode-0 unit file"))
    for layout in sorted(UNIT_LAYOUTS)])
def test_discovery_takes_the_pin_from_the_manager_whatever_the_unit_file_says(root, tmp_path, monkeypatch, layout):
    _install_system_unit(tmp_path, root, layout)
    _supervise(tmp_path, monkeypatch, root, state="activating")
    service = _discover(root)
    assert service is not None and service.backend == "systemd" and service.running and service.supervised
    assert service.start_argv[-1] == "hermes-gateway.service" and "--user" not in service.start_argv


@pytest.mark.parametrize("case", ["no_unit", "manager_pins_another_home", "overridden_first_line",
                                  "harness_beside_pinned_root"])
def test_a_home_the_manager_does_not_pin_keeps_its_own_name(root, tmp_path, monkeypatch, case):
    home, other = root, tmp_path / "other"
    other.mkdir()
    supervisor = dict(state="activating")
    if case != "no_unit":
        _install_system_unit(tmp_path, root, "later_line_wins" if case == "overridden_first_line" else "one_line")
    if case == "manager_pins_another_home":  # the file names the root; the manager serves another home
        supervisor["environment"] = f"HERMES_HOME={other} HOME={other}"
    if case == "overridden_first_line":
        home = other
    if case == "harness_beside_pinned_root":
        home = tmp_path / "harness"
        home.mkdir()
    calls = _supervise(tmp_path, monkeypatch, root, **supervisor)

    assert _discover(home) is None
    asked = _calls(calls)
    assert not [call for call in asked if "start" in call]
    if case == "no_unit":
        assert asked == [], "with no unit installed the service manager is never asked"


def _manager_cannot_tell(tmp_path, monkeypatch, root, case, **unit_state):
    """The system unit is installed, but its manager cannot say which home it pins."""
    if case == "manager_refuses":
        unit_state["pin_rc"] = 1
    if case == "c_escaped_environment":
        unit_state["environment"] = f"HERMES_HOME={root} \"GREETING=a\\x20b\""
    calls = _supervise(tmp_path, monkeypatch, root, **unit_state)
    if case == "manager_missing":
        from hermes_cli import gateway as gw
        missing = str(tmp_path / "no-such-supervisor")
        monkeypatch.setattr(gw, "_systemctl_cmd", lambda system=False: [missing] + ([] if system else ["--user"]))
    return calls


PIN_UNKNOWN = ["manager_refuses", "c_escaped_environment", "manager_missing"]


@pytest.mark.parametrize("home", ["root", "named_profile"])
@pytest.mark.parametrize("case", PIN_UNKNOWN)
def test_a_pin_the_manager_cannot_tell_is_waited_for_never_spawned(root, tmp_path, monkeypatch, case, home):
    """Cannot tell is never permission: a spawn beside the unit would crash-loop it on the instance lock."""
    from hermes_cli import gateway_runtime as runtime
    from hermes_cli.gateway_client import GatewayUnavailableError
    from hermes_cli.gateway_owner_restart import restartable
    _install_system_unit(tmp_path, root)
    calls = _manager_cannot_tell(tmp_path, monkeypatch, root, case, state="activating")
    _no_unmanaged_spawn(monkeypatch)
    requested = root / "profiles" / "coder" if home == "named_profile" else root
    monkeypatch.setenv("HERMES_HOME", str(requested))

    result = runtime.ensure_gateway_runtime(requested, timeout=2.0)

    assert (result.state, result.reason_code) == ("starting", "service_identity_unverified")
    assert restartable(GatewayUnavailableError("Gateway not ready", result.state, result.reason_code))
    assert not [call for call in _calls(calls) if "start" in call]


# What an unprivileged client gets from ensure while the system unit is not ready: a retryable
# verdict every time. ``env_file`` is the production unit (a root-only EnvironmentFile it cannot
# verify); the others are a unit it can verify.
SUPERVISED_STATES = [
    ("activating", dict(state="activating"), ("starting", "deadline")),
    ("activating_env_file", dict(state="activating", env_file=True), ("starting", "service_identity_unverified")),
    ("inactive", dict(state="inactive"), ("starting", "service_start_failed")),
    ("inactive_env_file", dict(state="inactive", env_file=True), ("starting", "service_identity_unverified")),
    ("failed", dict(state="failed", env_file=True), ("starting", "service_failed")),
    ("deactivating", dict(state="deactivating", env_file=True), ("draining", "service_draining")),
    ("show_environment_refused", dict(state="activating", show_env_rc=1), ("starting", "service_identity_unverified")),
]


@pytest.mark.parametrize("case,unit_state,verdict", SUPERVISED_STATES, ids=[c[0] for c in SUPERVISED_STATES])
def test_a_supervised_root_is_waited_for_never_spawned(root, tmp_path, monkeypatch, case, unit_state, verdict):
    from hermes_cli import gateway_runtime as runtime
    from hermes_cli.gateway_client import GatewayUnavailableError
    from hermes_cli.gateway_owner_restart import restartable
    unit = _install_system_unit(tmp_path, root)
    original = unit.read_bytes()
    calls = _supervise(tmp_path, monkeypatch, root, **unit_state)
    _no_unmanaged_spawn(monkeypatch)
    monkeypatch.setenv("HERMES_HOME", str(root))

    result = runtime.ensure_gateway_runtime(root, timeout=2.0)

    assert (result.state, result.reason_code) == verdict
    assert restartable(GatewayUnavailableError("Gateway not ready", result.state, result.reason_code))
    starts = [call for call in _calls(calls) if "start" in call]
    assert starts == ([["--no-ask-password", "start", "hermes-gateway.service"]] if case == "inactive" else [])
    assert unit.read_bytes() == original


def _leave_default_home_user_unit(root):
    """The bare user unit an earlier ``hermes gateway install`` for the account's own default home
    (``<account>/.hermes``) left in the service account's HOME."""
    user_units = Path.home() / ".config" / "systemd" / "user"
    user_units.mkdir(parents=True)
    user_units.joinpath("hermes-gateway.service").write_text(
        f'[Service]\nEnvironment="HERMES_HOME={Path.home() / ".hermes"}"\n'
        "ExecStart=/opt/hermes/.venv/bin/hermes gateway run\n", encoding="utf-8")


def test_the_account_default_homes_user_unit_never_shadows_the_system_unit(root, tmp_path, monkeypatch):
    """A Kanban worker has no user bus: asking the user scope for that unit failed the dial for good."""
    from hermes_cli import gateway_runtime as runtime
    from hermes_cli.gateway_client import GatewayUnavailableError
    from hermes_cli.gateway_owner_restart import restartable
    _install_system_unit(tmp_path, root)
    _leave_default_home_user_unit(root)
    calls = _supervise(tmp_path, monkeypatch, root, state="activating", env_file=True)
    _no_unmanaged_spawn(monkeypatch)
    monkeypatch.setenv("HERMES_HOME", str(root))

    result = runtime.ensure_gateway_runtime(root, timeout=2.0)

    assert (result.state, result.reason_code) == ("starting", "service_identity_unverified")
    assert restartable(GatewayUnavailableError("Gateway not ready", result.state, result.reason_code))
    assert not [call for call in _calls(calls) if "--user" in call]


def test_a_named_profile_under_the_root_waits_for_the_root_unit(root, tmp_path, monkeypatch):
    from hermes_cli import gateway_runtime as runtime
    _install_system_unit(tmp_path, root)
    calls = _supervise(tmp_path, monkeypatch, root, state="activating")
    _no_unmanaged_spawn(monkeypatch)
    profile = root / "profiles" / "coder"
    monkeypatch.setenv("HERMES_HOME", str(profile))

    result = runtime.ensure_gateway_runtime(profile, timeout=2.0)

    assert (result.state, result.reason_code) == ("starting", "deadline")
    asked = [call for call in _calls(calls) if call[:1] == ["show"] and "--user" not in call and "--value" not in call]
    assert [call[1] for call in asked] == ["hermes-gateway.service"]


@pytest.mark.asyncio
@pytest.mark.parametrize("default_home_user_unit", [False, True])
async def test_a_kanban_worker_keeps_redialling_through_a_unit_restart(root, tmp_path, monkeypatch,
                                                                       default_home_user_unit):
    """The worker's real dial meets each state of a systemd restart of the production unit, then the
    restarted owner: it waits throughout and submits its claim once."""
    from hermes_cli import gateway_client, kanban_worker_client
    from gateway import session_kanban
    _install_system_unit(tmp_path, root)
    if default_home_user_unit:
        _leave_default_home_user_unit(root)
    _no_unmanaged_spawn(monkeypatch)
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.delenv("HERMES_TUI_GATEWAY_URL", raising=False)
    restart = [dict(state="deactivating", env_file=True), dict(state="activating", env_file=True),
               dict(state="failed", env_file=True), dict(state="inactive", env_file=True),
               dict(state="activating", env_file=True, show_env_rc=1)]
    real_connect = gateway_client.connect_gateway
    submitted = []

    class _Client:
        events = asyncio.Queue()

        async def rpc(self, method, **params):
            submitted.append(method)
            return {"session_id": "s1", "receipt": {"status": "terminal", "admission_id": "a1"}}

    @asynccontextmanager
    async def connect():
        if restart:
            _supervise(tmp_path, monkeypatch, root, **restart.pop(0))
            async with real_connect():
                pytest.fail("attached to an owner that is not ready")
        yield _Client()

    async def _no_sleep(_seconds):
        return None
    monkeypatch.setattr(gateway_client, "connect_gateway", connect)
    monkeypatch.setattr(kanban_worker_client.asyncio, "sleep", _no_sleep)
    monkeypatch.setattr(session_kanban, "worker_result", lambda *_: {"exit_code": 0, "last_output": "done"})

    assert await kanban_worker_client.run({"task_id": "t1"}, str(tmp_path / "kanban.db")) == 0
    assert restart == [] and submitted == ["kanban.run"]


# `hermes gateway restart` as the service account: its lifecycle naming sees no unit for the root
# (``_bare_unit_pinned_home`` reads only its own user unit), so the manual fallback was its path.

def _lifecycle_without_a_unit_it_can_name(monkeypatch, root):
    from hermes_cli import gateway as gw
    from hermes_cli import gateway_lifecycle_guards, gateway_runtime_start
    from gateway import status
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr(gw, "_refuse_from_inside_gateway", lambda *a, **k: None)
    monkeypatch.setattr(gw, "_dispatch_via_service_manager_if_s6", lambda *a, **k: False)
    monkeypatch.setattr(gw, "_dispatch_all_via_service_manager_if_s6", lambda *a, **k: False)
    monkeypatch.setattr(gateway_lifecycle_guards, "refuse_while_sessions_live", lambda *a, **k: None)
    monkeypatch.setattr(gw, "_reap_unsupervised_gateway_orphans", lambda: None)
    monkeypatch.setattr(gw, "_installed_service_kind_for", lambda windows: None)
    monkeypatch.setattr(status, "get_running_pid", lambda *a, **k: None)  # the unit is between restarts
    for name in ("stop_profile_gateway", "kill_gateway_processes", "_stop_host_multiplexer",
                 "_spawn_detached_gateway", "run_gateway"):
        monkeypatch.setattr(gw, name, lambda *a, _n=name, **k: pytest.fail(f"{_n} ran beside the system unit"))
    monkeypatch.setattr(gateway_runtime_start, "spawn_unmanaged_gateway",
                        lambda *a, **k: pytest.fail("an unmanaged gateway was spawned beside the system unit"))
    return gw


@pytest.mark.parametrize("pin", ["answered", *PIN_UNKNOWN])
@pytest.mark.parametrize("detach", [True, False], ids=["update_recovery_detach", "foreground"])
def test_restart_never_replaces_the_gateway_a_system_unit_pins(root, tmp_path, monkeypatch, capsys, detach, pin):
    _install_system_unit(tmp_path, root)
    _manager_cannot_tell(tmp_path, monkeypatch, root, pin, state="activating", env_file=True)
    gw = _lifecycle_without_a_unit_it_can_name(monkeypatch, root)

    with pytest.raises(SystemExit) as exited:
        gw._cmd_restart(SimpleNamespace(system=False, all=False, force=False, interrupt=True, detach=detach))

    assert exited.value.code == 1
    assert "sudo systemctl restart hermes-gateway.service" in capsys.readouterr().out


@pytest.mark.parametrize("pin", ["answered", "manager_refuses"])
@pytest.mark.parametrize("host", ["running", "down"])
def test_restart_all_never_kills_or_replaces_the_gateway_a_system_unit_pins(root, tmp_path, monkeypatch, capsys, host, pin):
    _install_system_unit(tmp_path, root)
    _manager_cannot_tell(tmp_path, monkeypatch, root, pin,
                         state="active" if host == "running" else "activating", env_file=True)
    gw = _lifecycle_without_a_unit_it_can_name(monkeypatch, root)
    owner = SimpleNamespace(pid=4242, profiles=["default", "coder"], home=root, describe=lambda: "host")
    monkeypatch.setattr(gw, "_host_multiplexer_for_all_verb", lambda: owner if host == "running" else None)
    monkeypatch.setattr(gw, "_host_multiplexer_is_ours", lambda o: True)

    with pytest.raises(SystemExit) as exited:
        gw._cmd_restart(SimpleNamespace(system=False, all=True, force=False, interrupt=True, detach=True))

    assert exited.value.code == 1
    assert "sudo systemctl restart hermes-gateway.service" in capsys.readouterr().out
