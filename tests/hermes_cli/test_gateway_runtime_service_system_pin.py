"""A system unit that pins a custom root is that root's service, for client discovery too.

A hand-written ``/etc/systemd/system/hermes-gateway.service`` runs ``gateway run`` as a service
account with ``HERMES_HOME=<root>``, a root that is not the account's default ``<home>/.hermes``.
Discovery hashed that root to ``hermes-gateway-<hash>.service`` and found nothing, so every client
that saw the gateway down while systemd restarted it (a Kanban worker redialling) spawned an
unmanaged ``gateway run --idle-exit``: it won the ownership race outside the unit's cgroup and
secrets, and the unit crash-looped on the instance lock. The unprivileged client can neither read the
unit's root-only EnvironmentFile nor start a system unit, so what it cannot verify or start there is
a wait for the supervisor (a retryable verdict), never an unmanaged spawn.
"""
import asyncio
from contextlib import asynccontextmanager
import hashlib
import json
import os
from pathlib import Path
import sys

import pytest

pytestmark = pytest.mark.platforms("linux")

# Hand-written units spell the pin every way systemd accepts; the installer quotes one per line.
ENVIRONMENT_FORMS = {
    "installer": 'Environment="HERMES_HOME={root}"\nEnvironment="HOME={root}"',
    "separate": "Environment=HERMES_HOME={root}\nEnvironment=HOME={root}",
    "one_line": "Environment=HERMES_HOME={root} HOME={root}",
    "home_first": "Environment=HOME={root} HERMES_HOME={root}",
    "quoted_each": 'Environment="HERMES_HOME={root}" "HOME={root}"',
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


def _install_system_unit(tmp_path, pinned, form="one_line"):
    unit = tmp_path / "etc-systemd-system" / "hermes-gateway.service"
    unit.write_text("[Unit]\nDescription=Hermes gateway\n\n[Service]\nUser=hermes\n"
                    + ENVIRONMENT_FORMS[form].format(root=pinned) + "\n"
                    + "EnvironmentFile=/etc/hermes/secrets.env\n"
                    + "ExecStart=/opt/hermes/.venv/bin/hermes gateway run\nRestart=always\n", encoding="utf-8")
    return unit


def _supervise(tmp_path, monkeypatch, root, *, state, env_file=False, show_env_rc=0):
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
                 User=str(os.getuid()), DynamicUser="no", Environment=f"HERMES_HOME={root} HOME={root}",
                 EnvironmentFiles=env_files, PassEnvironment="", UnsetEnvironment="", PAMName="",
                 RootDirectory="", RootImage="", ExecStartPre="", ExecCondition="",
                 ExecStart=f"{{ path={command.split()[0]} ; argv[]={command} ; ignore_errors=no ; }}",
                 DropInPaths="")
    (bin_dir / "supervisor.json").write_text(json.dumps({"props": props, "show_env_rc": show_env_rc}),
                                             encoding="utf-8")
    return bin_dir / "calls.jsonl"


def _calls(calls):
    return [json.loads(line) for line in calls.read_text().splitlines()] if calls.exists() else []


def _no_unmanaged_spawn(monkeypatch):
    from hermes_cli import gateway_runtime_start

    def spawn(*_args, **_kwargs):
        pytest.fail("an unmanaged gateway was spawned for a home its system unit owns")
    monkeypatch.setattr(gateway_runtime_start, "spawn_unmanaged_gateway", spawn)


def _hash(home):
    return hashlib.sha256(str(home.resolve()).encode()).hexdigest()[:8]


@pytest.mark.parametrize("form", sorted(ENVIRONMENT_FORMS))
def test_a_system_unit_pinning_the_root_names_it_the_bare_unit(root, tmp_path, form):
    from hermes_cli.gateway_runtime_service import service_suffix
    _install_system_unit(tmp_path, root, form)
    assert service_suffix(root) == ""
    # The root's pin never aliases a named profile under it onto the bare unit.
    assert service_suffix(root / "profiles" / "coder") == "coder"


@pytest.mark.parametrize("case", ["no_unit", "unit_pins_another_home", "harness_beside_pinned_root"])
def test_a_home_no_system_unit_pins_keeps_its_hashed_name(root, tmp_path, case):
    from hermes_cli.gateway_runtime_service import service_suffix
    home = root
    if case == "unit_pins_another_home":
        _install_system_unit(tmp_path, tmp_path / "elsewhere")
    if case == "harness_beside_pinned_root":
        _install_system_unit(tmp_path, root)
        home = tmp_path / "harness"
        home.mkdir()
    assert service_suffix(home) == _hash(home)


def test_discovery_finds_the_system_unit_that_pins_the_root(root, tmp_path, monkeypatch):
    import time
    from hermes_cli.gateway_runtime_service import discover_existing_gateway_service
    _install_system_unit(tmp_path, root)
    _supervise(tmp_path, monkeypatch, root, state="activating")
    service = discover_existing_gateway_service(root, deadline=time.monotonic() + 10)
    assert service is not None and service.backend == "systemd" and service.running
    assert service.start_argv[-1] == "hermes-gateway.service" and "--user" not in service.start_argv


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


def test_a_named_profile_under_the_root_waits_for_the_root_unit(root, tmp_path, monkeypatch):
    from hermes_cli import gateway_runtime as runtime
    _install_system_unit(tmp_path, root)
    calls = _supervise(tmp_path, monkeypatch, root, state="activating")
    _no_unmanaged_spawn(monkeypatch)
    profile = root / "profiles" / "coder"
    monkeypatch.setenv("HERMES_HOME", str(profile))

    result = runtime.ensure_gateway_runtime(profile, timeout=2.0)

    assert (result.state, result.reason_code) == ("starting", "deadline")
    asked = [call for call in _calls(calls) if call[:1] == ["show"] and "--user" not in call]
    assert [call[1] for call in asked] == ["hermes-gateway.service"]


@pytest.mark.asyncio
async def test_a_kanban_worker_keeps_redialling_through_a_unit_restart(root, tmp_path, monkeypatch):
    """The worker's real dial meets each state of a systemd restart of the production unit, then the
    restarted owner: it waits throughout and submits its claim once."""
    from hermes_cli import gateway_client, kanban_worker_client
    from gateway import session_kanban
    _install_system_unit(tmp_path, root)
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
