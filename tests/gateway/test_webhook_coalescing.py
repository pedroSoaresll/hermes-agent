"""Per-route webhook event coalescing (#92066): rapid distinct events on one entity debounce into
a single agent run on the latest event's state; unrelated or unkeyed events are never merged."""

import asyncio
import logging
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gateway.config import PlatformConfig
from gateway.platforms import webhook_ingress
from gateway.platforms.webhook import WebhookAdapter, _INSECURE_NO_AUTH, _signed_content_id
from tests.waiting import async_wait_until


def _make_adapter(routes=None):
    extra = {"host": "127.0.0.1", "port": 0, "routes": routes or {}, "rate_limit": 100}
    return WebhookAdapter(PlatformConfig(enabled=True, extra=extra))


def _capture_admissions(adapter, monkeypatch):
    """Stand in for the durable producer: the adapter admits every dispatched event through
    ``admit_producer`` (immediate and coalesced paths alike), never a spawned ``handle_message``.
    Returns the list of admitted events; the finalize task is a no-op."""
    admitted = []

    async def _admit(_adapter, event):
        admitted.append(event)
        return SimpleNamespace(admission_id=f"adm-{len(admitted)}", ref=SimpleNamespace(profile_id="default"))

    async def _finalize(event, authority, receipt):
        return None

    monkeypatch.setattr(webhook_ingress, "admit_producer", _admit)
    monkeypatch.setattr(adapter, "_finalize_delivery", _finalize)
    adapter._message_handler = SimpleNamespace(__self__=SimpleNamespace())
    monkeypatch.setattr("gateway.session_authorities.authority_for_profile_id", lambda runner, pid: object())
    return admitted


def _coalesce_route(**coalesce):
    return {"secret": _INSECURE_NO_AUTH, "prompt": "PR {pull_request.number}: {action}",
            "coalesce": coalesce or {"key": "pull_request.number"}}


def _mock_request(body: bytes, route_name: str = "pr", delivery_id: str = ""):
    req = MagicMock()
    req.headers = {"X-GitHub-Delivery": delivery_id} if delivery_id else {}
    req.content_length = len(body)
    req.match_info = {"route_name": route_name}
    req.method = "POST"

    async def _read():
        return body

    req.read = _read
    return req


def _payload(pr_number=None, action: str = "synchronize") -> bytes:
    body: dict = {"action": action}
    if pr_number is not None:
        body["pull_request"] = {"number": pr_number}
    return json.dumps(body).encode()


@pytest.mark.asyncio
@pytest.mark.parametrize("route, match", [
    ({**_coalesce_route(), "coalesce": {"window_seconds": 5}}, "coalesce block"),
    ({**_coalesce_route(), "coalesce": "pull_request.number"}, "coalesce block"),
    (_coalesce_route(key="pull_request.number", window_seconds=0), "window_seconds"),
    (_coalesce_route(key="pull_request.number", max_wait_seconds=True), "max_wait_seconds"),
    ({**_coalesce_route(), "deliver_only": True, "deliver": "telegram"}, "deliver_only"),
    ({**_coalesce_route(), "cron_job": "sweeper"}, "cron_job"),
])
async def test_invalid_coalesce_config_rejected_at_connect(route, match, tmp_path, monkeypatch):
    with pytest.raises(ValueError, match=match):
        await _make_adapter(routes={"pr": route}).connect()
    # The same block on a hot-reloaded dynamic route is skipped (warned), never admitted — it would
    # otherwise raise inside the request handler.
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "webhook_subscriptions.json").write_text(json.dumps({"dyn": route}), encoding="utf-8")
    adapter = _make_adapter()
    adapter._reload_dynamic_routes()
    assert "dyn" not in adapter._routes


@pytest.mark.asyncio
async def test_rapid_same_entity_events_dispatch_once_with_latest(monkeypatch):
    """Three events on PR 7 → one run carrying the last event's prompt/delivery id and a superseded
    note; a different PR in the same burst is its own group; a provider retry (same delivery id)
    is dropped by idempotency before coalescing and is not counted."""
    adapter = _make_adapter(routes={"pr": _coalesce_route(key="pull_request.number", window_seconds=0.05)})
    admitted = _capture_admissions(adapter, monkeypatch)

    statuses = []
    for i, action in enumerate(["opened", "synchronize", "synchronize"]):
        resp = await adapter._handle_webhook(_mock_request(_payload(7, action), delivery_id=f"d{i}"))
        statuses.append((resp.status, json.loads(resp.text)["status"]))
    retry = await adapter._handle_webhook(_mock_request(_payload(7), delivery_id="d2"))
    other = await adapter._handle_webhook(_mock_request(_payload(8), delivery_id="other"))
    assert statuses == [(202, "coalesced")] * 3
    assert json.loads(retry.text)["status"] == "duplicate"
    assert json.loads(other.text)["status"] == "coalesced"
    assert admitted == []

    await asyncio.sleep(0.15)

    events = {e.message_id: e for e in admitted}
    assert set(events) == {"d2", "other"}
    assert "PR 7: synchronize" in events["d2"].text and "3 webhook events" in events["d2"].text
    assert "coalesced" not in events["other"].text
    assert adapter._coalescer.pending == {}


@pytest.mark.asyncio
async def test_max_wait_caps_starvation_and_unresolved_key_dispatches_immediately(monkeypatch):
    adapter = _make_adapter(routes={"pr": _coalesce_route(key="pull_request.number", window_seconds=10,
                                                          max_wait_seconds=0.1)})
    admitted = _capture_admissions(adapter, monkeypatch)

    # An event without the key field must not be folded into a shared "{pull_request.number}" group.
    resp = await adapter._handle_webhook(_mock_request(_payload(None, "created"), delivery_id="nokey"))
    assert json.loads(resp.text)["status"] == "accepted"
    assert len(admitted) == 1

    # A stream faster than the 10s window still dispatches once max_wait (0.1s) elapses.
    for i in range(3):
        await adapter._handle_webhook(_mock_request(_payload(5), delivery_id=f"s{i}"))
        await asyncio.sleep(0.02)
    await asyncio.sleep(0.15)
    assert len(admitted) == 2
    assert "3 webhook events" in admitted[-1].text


@pytest.mark.asyncio
async def test_disconnect_flushes_pending_groups(monkeypatch):
    adapter = _make_adapter(routes={"pr": _coalesce_route(key="pull_request.number", window_seconds=60)})
    admitted = _capture_admissions(adapter, monkeypatch)
    await adapter._handle_webhook(_mock_request(_payload(4), delivery_id="pend"))
    assert admitted == []

    await adapter.disconnect()

    assert len(admitted) == 1
    assert admitted[0].message_id == "pend"
    assert adapter._coalescer.pending == {}


# --- Restart survival: a 202'd coalesced delivery the shutdown flush could not admit -----------------

_ROUTE_SECRET = "route-hmac-secret-never-on-disk"


def _signed_request(body: bytes, delivery_id: str):
    import hashlib
    import hmac
    req = _mock_request(body, delivery_id=delivery_id)
    req.headers["X-Hub-Signature-256"] = "sha256=" + hmac.new(
        _ROUTE_SECRET.encode(), body, hashlib.sha256).hexdigest()
    return req


def _secret_route(window_seconds):
    return {"pr": {"secret": _ROUTE_SECRET, "prompt": "PR {pull_request.number}: {action}",
                   "coalesce": {"key": "pull_request.number", "window_seconds": window_seconds}}}


async def _restart(routes, monkeypatch, *, admits=True, runner=None):
    """A fresh adapter on the same HERMES_HOME (a gateway restart); ``admits`` False is a gateway whose
    session authority is gone, as during the shutdown drain (the handler is withdrawn)."""
    adapter = _make_adapter(routes=routes)
    if runner is not None:
        adapter.gateway_runner = runner
    admitted = _capture_admissions(adapter, monkeypatch) if admits else None
    if not admits:
        monkeypatch.setattr(webhook_ingress, "admit_producer", _REAL_ADMIT)
        adapter._message_handler = None
    assert await adapter.connect()
    return adapter, admitted


_REAL_ADMIT = webhook_ingress.admit_producer


@pytest.mark.asyncio
async def test_coalesced_delivery_refused_at_shutdown_is_admitted_after_restart(tmp_path, monkeypatch):
    """Live 2026-12-03: a coalesced Alertmanager POST was answered 202, the gateway restarted, the
    disconnect flush ran after the drain withdrew the handler, admission raised
    ``AuthorityRefusal('not_found')`` and the payload was dropped. It must be admitted exactly once
    after the restart, with the prompt it would have carried, and never again after that."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    first, _ = await _restart(_secret_route(60), monkeypatch, admits=False)
    for i, action in enumerate(["opened", "synchronize"]):
        resp = await first._handle_webhook(_signed_request(_payload(9, action), delivery_id=f"am-{i}"))
        assert json.loads(resp.text)["status"] == "coalesced"
    await first.disconnect()  # the authority is gone: today this logs and drops the batch

    second, admitted = await _restart(_secret_route(0.05), monkeypatch)
    # A provider retry of a restored delivery is a duplicate, not a second run.
    retry = await second._handle_webhook(_signed_request(_payload(9, "synchronize"), delivery_id="am-1"))
    assert json.loads(retry.text)["status"] == "duplicate"
    await async_wait_until(lambda: admitted and not second._background_tasks, timeout=5)
    # GitHub-signed deliveries are identified by the digest of the signed body, not the delivery header.
    assert [e.message_id for e in admitted] == [_signed_content_id(_payload(9, "synchronize"))]
    assert "PR 9: synchronize" in admitted[0].text and "2 webhook events" in admitted[0].text
    await second.disconnect()

    third, admitted_again = await _restart(_secret_route(0.05), monkeypatch)
    assert third._coalescer.pending == {}  # nothing left to replay
    await third.disconnect()
    assert admitted_again == []


@pytest.mark.asyncio
async def test_restored_delivery_that_never_admits_is_dropped_after_bounded_restarts(tmp_path, monkeypatch):
    """A poisoned entry is not replayed forever, the route secret never reaches disk, and an unreadable
    file in the store does not block the restart."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    first, _ = await _restart(_secret_route(60), monkeypatch, admits=False)
    await first._handle_webhook(_signed_request(_payload(3), delivery_id="poison"))
    await first.disconnect()
    store = tmp_path / "webhook_coalesce_pending"
    stored = list(store.glob("*.json")) if store.is_dir() else []
    assert stored, "the refused delivery must be persisted"
    assert all(_ROUTE_SECRET not in p.read_text(errors="replace") for p in stored)
    (store / "garbage.json").write_text("{not json", encoding="utf-8")

    for _ in range(6):  # every restart's authority is gone again before the window closes
        adapter, _ = await _restart(_secret_route(60), monkeypatch, admits=False)
        await adapter.disconnect()

    last, admitted = await _restart(_secret_route(0.05), monkeypatch)
    assert last._coalescer.pending == {}
    await last.disconnect()
    assert admitted == []
    assert not list(store.iterdir())


@pytest.mark.asyncio
async def test_window_that_closes_during_the_drain_survives_restart(tmp_path, monkeypatch):
    """Sibling path: the quiet window expires while the shutdown drain waits on active agents. The
    timer's admission is refused (admission is withdrawn), so the delivery must persist for the next
    boot rather than release its ids and vanish."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    draining, _ = await _restart(_secret_route(0.05), monkeypatch, admits=False)
    await draining._handle_webhook(_signed_request(_payload(11), delivery_id="mid-drain"))
    await async_wait_until(lambda: not draining._coalescer.pending and not draining._background_tasks, timeout=5)
    await draining.disconnect()

    after, admitted = await _restart(_secret_route(0.05), monkeypatch)
    await async_wait_until(lambda: admitted and not after._background_tasks, timeout=5)
    await after.disconnect()
    assert [e.message_id for e in admitted] == [_signed_content_id(_payload(11))]


@pytest.mark.asyncio
async def test_replay_of_an_already_committed_delivery_is_a_duplicate_on_the_real_ledger(monkeypatch):
    """Killed between the commit and the file delete: the next boot replays the persisted delivery,
    and the durable ledger answers it as the same delivery — one admission row, file gone."""
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    from gateway.platforms.webhook_coalesce_store import CoalesceStore
    from tests.gateway.fixtures.webhook_route_authority import mount_authority

    async def boot(discard):
        adapter = _make_adapter(routes=_secret_route(0.05))
        monkeypatch.setattr(CoalesceStore, "discard", discard)
        app = web.Application()
        mount_authority(app, adapter)
        app.router.add_post("/webhooks/{route_name}", adapter._handle_webhook)
        return adapter, app

    real_discard = CoalesceStore.discard
    first, app = await boot(lambda *a, **k: None)  # the process dies before the delete
    async with TestClient(TestServer(app)):
        resp = await first._handle_webhook(_signed_request(_payload(21), delivery_id="committed"))
        assert json.loads(resp.text)["status"] == "coalesced"
        await async_wait_until(lambda: not first._coalescer.pending and _rows(first) == 1, timeout=10)

    second, app = await boot(real_discard)
    async with TestClient(TestServer(app)):
        outcomes, admit = [], second._admit_agent_run

        async def observed(*args, **kwargs):
            outcomes.append(await admit(*args, **kwargs))
            return outcomes[-1]

        monkeypatch.setattr(second, "_admit_agent_run", observed)
        second._restore_coalesced()
        assert second._coalescer.pending
        store = CoalesceStore(second._coalesce_home)
        await async_wait_until(lambda: not list(store._dir.glob("*.json")), timeout=10)
        assert outcomes == ["duplicate"] and _rows(second) == 1


def _rows(adapter):
    from gateway.session_authorities import active_authority
    from tests.fixtures.storage_holder import raw_holder
    authority = active_authority(adapter._message_handler.__self__)
    return raw_holder(authority.persistence)._read_one("SELECT count(*) AS n FROM session_admissions")["n"]


# --- Replay re-applies the gates a live POST passes: a stored record is never trusted on its own ---------

_MARKER = "payload-marker-never-logged"
_DROP = object()


def _gated_route(**changes):
    route = {"secret": _ROUTE_SECRET, "prompt": "PR {pull_request.number}: {action}",
             "coalesce": {"key": "pull_request.number", "window_seconds": 60}, **changes}
    return {key: value for key, value in route.items() if value is not _DROP}


def _multiplex_runner(*, parked=()):
    return SimpleNamespace(config=SimpleNamespace(multiplex_profiles=True), session_authorities=None,
                           session_runtime_descriptor={"parked_profiles": {name: "test" for name in parked}})


async def _park_and_reboot(tmp_path, monkeypatch, caplog, saved, booted, *, profile=None, runner=None,
                           before_reboot=None):
    """Persist one coalesced delivery accepted under route ``saved`` (the shutdown drain refuses it),
    then boot with route ``booted`` (None: the route is gone). Returns what the boot restored, the
    files left in the store, what was admitted, and the boot's log."""
    import time
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    first, _ = await _restart({"pr": saved}, monkeypatch, admits=False, runner=runner)
    if profile is None:
        resp = await first._handle_webhook(_signed_request(_payload(5, _MARKER), delivery_id="gated"))
        assert json.loads(resp.text)["status"] == "coalesced"
    else:  # accepted under a /p/<profile>/ prefix
        assert first._coalescer.enqueue(
            route_name="pr", coalesce=saved["coalesce"], payload=json.loads(_payload(5, _MARKER)),
            event_type="unknown", prompt=f"PR 5: {_MARKER}", delivery_id="gated", now=time.time(),
            route_config=saved, profile=profile)
    await first.disconnect()
    store = tmp_path / "webhook_coalesce_pending"
    assert len(list(store.glob("*.json"))) == 1
    if before_reboot is not None:
        before_reboot(store)
    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        second, admitted = await _restart({"pr": booted} if booted is not None else {}, monkeypatch, runner=runner)
        restored, left = dict(second._coalescer.pending), list(store.glob("*.json"))
        await second.disconnect()
    return restored, left, admitted, caplog.text


def _strip_fingerprint(store):
    for path in store.glob("*.json"):
        record = json.loads(path.read_text())
        record.pop("route_fingerprint", None)
        path.write_text(json.dumps(record))


def _serve(monkeypatch, *names):
    from pathlib import Path
    monkeypatch.setattr("hermes_cli.profiles.profiles_to_serve",
                        lambda multiplex, **_: [(name, Path("/nonexistent") / name) for name in names])


def _booted_as(**changes):
    """Accepted under the default route, booted with ``changes`` applied (None: the route is gone)."""
    return lambda _tmp_path, _monkeypatch: (_gated_route(), changes.get("route", _gated_route(**changes)), {})


def _prefixed_profile(*, parked):
    """Accepted under /p/ops/ while ``ops`` was served; on reboot ``ops`` is parked or not served."""
    def build(_tmp_path, monkeypatch):
        route, still_listed = _gated_route(profile="ops"), ("ops",) if parked else ()
        _serve(monkeypatch, "ops")
        return route, route, {"profile": "ops", "runner": _multiplex_runner(parked=still_listed),
                              "before_reboot": lambda _store: _serve(monkeypatch, *still_listed)}
    return build


def _in_file_filter_narrowed(tmp_path, _monkeypatch):
    """Same config, but the ``in_file`` allow-list no longer holds the stored event's value."""
    allow_list = tmp_path / "allowed_actions.txt"
    allow_list.write_text(_MARKER + "\n", encoding="utf-8")
    route = _gated_route(filters=[{"field": "action", "in_file": str(allow_list)}])
    return route, route, {"before_reboot": lambda _store: allow_list.write_text("opened\n", encoding="utf-8")}


_RESTORE_GATES = {
    "route_removed": (_booted_as(route=None), "route_not_configured"),
    "route_disabled": (_booted_as(enabled=False), "route_disabled"),
    "coalesce_removed": (_booted_as(coalesce=_DROP), "route_not_coalesced"),
    "profile_binding_changed": (_booted_as(profile="ops"), "profile_not_bound"),
    "profile_not_served": (_prefixed_profile(parked=False), "profile_not_served"),
    "profile_parked": (_prefixed_profile(parked=True), "profile_refused"),
    "event_no_longer_allowed": (_booted_as(events=["push"]), "event_not_allowed"),
    "in_file_filter_now_rejects": (_in_file_filter_narrowed, "filtered"),
    "prompt_template_changed": (_booted_as(prompt="Run the deploy for PR {pull_request.number}"),
                                "route_config_changed"),
    "secret_rotated": (_booted_as(secret="a-rotated-route-secret"), "route_config_changed"),
    "deliver_target_changed": (_booted_as(deliver="telegram", deliver_extra={"chat_id": "123"}),
                               "route_config_changed"),
    "toolsets_changed": (_booted_as(toolsets=["web"]), "route_config_changed"),
    # Changes the live gates still let through: only the fingerprint refuses them.
    "events_widened": (_booted_as(events=["unknown", "push"]), "route_config_changed"),
    "filters_widened": (_booted_as(filters=[{"field": "pull_request.number", "exists": True}]),
                        "route_config_changed"),
    "record_without_fingerprint": (lambda _t, _m: (_gated_route(), _gated_route(),
                                                   {"before_reboot": _strip_fingerprint}), "route_config_changed"),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", sorted(_RESTORE_GATES))
async def test_restore_discards_a_record_the_current_route_would_refuse(case, tmp_path, monkeypatch, caplog):
    """Replay re-checks the route of THIS boot exactly as ``_resolve_route``/``_handle_webhook`` check a
    live POST, plus an HMAC (keyed by the route secret) of the route config the delivery was accepted
    under. A refused record is deleted, never admitted, and its reason is logged without the payload."""
    build, reason = _RESTORE_GATES[case]
    saved, booted, kwargs = build(tmp_path, monkeypatch)

    restored, left, admitted, log = await _park_and_reboot(tmp_path, monkeypatch, caplog, saved, booted, **kwargs)

    assert restored == {} and left == [] and admitted == []
    assert reason in log
    assert _MARKER not in log


@pytest.mark.asyncio
async def test_restore_keeps_a_record_whose_route_is_unchanged(tmp_path, monkeypatch, caplog):
    """Control for the gates above: same route, same filter file, same profile → replayed once."""
    allow_list = tmp_path / "allowed_actions.txt"
    allow_list.write_text(_MARKER + "\n", encoding="utf-8")
    route = _gated_route(filters=[{"field": "action", "in_file": str(allow_list)}], events=["unknown"])
    restored, _left, admitted, _log = await _park_and_reboot(tmp_path, monkeypatch, caplog, route, route)
    assert len(restored) == 1 and [e.message_id for e in admitted] == [_signed_content_id(_payload(5, _MARKER))]
