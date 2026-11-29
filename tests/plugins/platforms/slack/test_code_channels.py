"""Tests: Slack code-channel lifecycle (plugins/platforms/slack/code_channels.py).

Pinned behavior:
  * the flag is off unless explicitly true (default-off rollout);
  * one channel per task: re-pickup returns the stored channel and makes no second create call;
  * the map survives a restart (a new service instance reads the same file);
  * a failed create leaves no map entry, so a retry can create once;
  * archive records the summary and tolerates already_archived;
  * an undocumented session status is refused before any Slack call;
  * the context bar caps at five items.
"""

import asyncio
import json
from types import SimpleNamespace

import pytest

from plugins.platforms.slack.code_channels import (
    CodeChannelError,
    CodeChannelService,
    TaskChannelMap,
    channel_name_from_request,
    code_channels_enabled,
    session_id_for,
)


class FakeClient:
    """Records every agents.* call; raises SlackApiError-shaped errors when told to."""

    def __init__(self, *, create_error=None, archive_error=None):
        self.calls = []
        self.create_error = create_error
        self.archive_error = archive_error
        self._n = 0

    def _response(self, data):
        return SimpleNamespace(data=data)

    async def agents_conversations_create(self, **kwargs):
        self.calls.append(("agents_conversations_create", kwargs))
        if self.create_error:
            raise _ApiError(self.create_error)
        self._n += 1
        return self._response({"ok": True, "channel_id": f"C{self._n:04d}"})

    async def agents_conversations_archive(self, **kwargs):
        self.calls.append(("agents_conversations_archive", kwargs))
        if self.archive_error:
            raise _ApiError(self.archive_error)
        return self._response({"ok": True})

    async def agents_conversations_setProperties(self, **kwargs):
        self.calls.append(("agents_conversations_setProperties", kwargs))
        return self._response({"ok": True})

    async def agents_conversations_setView(self, **kwargs):
        self.calls.append(("agents_conversations_setView", kwargs))
        return self._response({"ok": True, "view_id": "V1"})

    async def agents_sessions_setStatus(self, **kwargs):
        self.calls.append(("agents_sessions_setStatus", kwargs))
        return self._response({"ok": True})


class _ApiError(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.response = SimpleNamespace(data={"ok": False, "error": code})


def _run(coro):
    return asyncio.run(coro)


def _service(tmp_path, client=None):
    client = client or FakeClient()
    store = TaskChannelMap(tmp_path / "code-channels.json")
    return CodeChannelService(client, store), client, store


def _open(service, **overrides):
    args = dict(
        request_text="Fix flaky login test",
        origin_channel_id="C-ORIGIN",
        origin_message_ts="1717171717.123456",
        origin_thread_ts="1717171717.123456",
    )
    args.update(overrides)
    return _run(service.open_or_resume(**args))


# -- flag -------------------------------------------------------------------


def test_flag_is_off_by_default():
    assert code_channels_enabled(None) is False
    assert code_channels_enabled({}) is False
    assert code_channels_enabled({"code_channels": {}}) is False


@pytest.mark.parametrize("value", [True, "true", "1", "yes", "on"])
def test_flag_turns_on_only_for_explicit_truthy_values(value):
    assert code_channels_enabled({"code_channels": {"enabled": value}}) is True


@pytest.mark.parametrize("value", ["false", "0", "no", "", None, 1, "maybe"])
def test_flag_stays_off_for_anything_else(value):
    assert code_channels_enabled({"code_channels": {"enabled": value}}) is False


# -- naming and identity ----------------------------------------------------


def test_channel_name_follows_the_request():
    assert channel_name_from_request("Fix flaky login test!") == "fix-flaky-login-test"


def test_channel_name_is_slack_valid_and_bounded():
    name = channel_name_from_request("X" * 300)
    assert len(name) <= 80
    assert name == name.lower()
    assert channel_name_from_request("!!!") == "agent-task"


def test_session_id_is_stable_for_the_same_origin_thread():
    assert session_id_for("C1", "1.2") == session_id_for("C1", "1.2")
    assert session_id_for("C1", "1.2") != session_id_for("C1", "1.3")


# -- lifecycle --------------------------------------------------------------


def test_create_passes_origin_and_session_key(tmp_path):
    service, client, _ = _service(tmp_path)
    record = _open(service)
    method, kwargs = client.calls[0]
    assert method == "agents_conversations_create"
    assert kwargs["origin_channel_id"] == "C-ORIGIN"
    assert kwargs["origin_message_ts"] == "1717171717.123456"
    assert kwargs["session_id"] == record.session_id
    assert kwargs["name"] == "fix-flaky-login-test"
    assert "is_private" not in kwargs  # omitted: Slack matches the origin's privacy
    assert record.channel_id == "C0001"


def test_re_pickup_returns_the_same_channel_without_a_second_create(tmp_path):
    service, client, _ = _service(tmp_path)
    first = _open(service)
    second = _open(service)
    assert second.channel_id == first.channel_id
    creates = [c for c in client.calls if c[0] == "agents_conversations_create"]
    assert len(creates) == 1


def test_a_new_service_instance_reads_the_persisted_map(tmp_path):
    service, _, _ = _service(tmp_path)
    first = _open(service)
    # Simulated restart: a fresh service and client over the same file.
    service2 = CodeChannelService(
        FakeClient(), TaskChannelMap(tmp_path / "code-channels.json")
    )
    again = _open(service2)
    assert again.channel_id == first.channel_id
    assert service2._client.calls == []


def test_failed_create_leaves_no_entry_so_a_retry_creates_once(tmp_path):
    client = FakeClient(create_error="missing_scope")
    service, _, store = _service(tmp_path, client)
    with pytest.raises(CodeChannelError) as err:
        _open(service)
    assert err.value.code == "missing_scope"
    assert _run(store.get(session_id_for("C-ORIGIN", "1717171717.123456"))) is None


def test_archive_records_summary_and_marks_the_map(tmp_path):
    service, client, store = _service(tmp_path)
    record = _open(service)
    _run(service.archive(record, summary_message_ts="1717182000.456789"))
    archive_calls = [c for c in client.calls if c[0] == "agents_conversations_archive"]
    assert archive_calls[0][1] == {
        "channel_id": record.channel_id,
        "summary_message_ts": "1717182000.456789",
    }
    stored = _run(store.get(record.session_id))
    assert stored is not None and stored.archived is True


def test_archive_tolerates_already_archived(tmp_path):
    client = FakeClient(archive_error="already_archived")
    service, _, store = _service(tmp_path, client)
    record = _open(service)
    _run(service.archive(record, summary_message_ts="1.2"))  # no raise
    stored = _run(store.get(record.session_id))
    assert stored is not None and stored.archived is True


def test_archive_other_errors_propagate(tmp_path):
    client = FakeClient(archive_error="not_agent_channel")
    service, _, _ = _service(tmp_path, client)
    record = _open(service)
    with pytest.raises(CodeChannelError) as err:
        _run(service.archive(record, summary_message_ts="1.2"))
    assert err.value.code == "not_agent_channel"


def test_archived_task_gets_a_new_channel_on_the_next_pickup(tmp_path):
    service, client, _ = _service(tmp_path)
    record = _open(service)
    _run(service.archive(record, summary_message_ts="1.2"))
    reopened = _open(service)
    assert reopened.channel_id != record.channel_id
    assert len([c for c in client.calls if c[0] == "agents_conversations_create"]) == 2


# -- guards -----------------------------------------------------------------


def test_undocumented_status_is_refused_before_any_slack_call(tmp_path):
    service, client, _ = _service(tmp_path)
    record = _open(service)
    before = len(client.calls)
    with pytest.raises(ValueError):
        _run(service.set_status(record, "is thinking..."))
    with pytest.raises(ValueError):
        _run(service.set_status(record, ""))
    assert len(client.calls) == before


@pytest.mark.parametrize("status", ["processing", "active", "suspended", "closed"])
def test_documented_statuses_are_sent(tmp_path, status):
    service, client, _ = _service(tmp_path)
    record = _open(service)
    _run(service.set_status(record, status))
    assert client.calls[-1] == (
        "agents_sessions_setStatus",
        {"channel_id": record.channel_id, "status": status},
    )


def test_context_bar_is_capped_at_five_items(tmp_path):
    service, client, _ = _service(tmp_path)
    record = _open(service)
    six = [{"key": f"k{i}", "label": "x"} for i in range(6)]
    with pytest.raises(ValueError):
        _run(service.set_context_bar(record, six))
    _run(service.set_context_bar(record, six[:5]))
    assert client.calls[-1][1]["code_channel"]["context_bar_items"] == six[:5]


def test_diff_view_uses_branch_names_as_its_label(tmp_path):
    service, client, _ = _service(tmp_path)
    record = _open(service)
    _run(
        service.publish_view(
            record,
            view_key="diff",
            name="ignored-for-diff",
            view_type="diff",
            content="--- a\n+++ b\n",
            base_branch="main",
            head_branch="agent/fix-login",
        )
    )
    kwargs = client.calls[-1][1]
    assert kwargs["type"] == "diff"
    assert kwargs["base_branch"] == "main"
    assert kwargs["head_branch"] == "agent/fix-login"


def test_unknown_view_type_is_refused(tmp_path):
    service, _, _ = _service(tmp_path)
    record = _open(service)
    with pytest.raises(ValueError):
        _run(service.publish_view(record, view_key="k", name="n", view_type="pdf"))


def test_map_file_is_valid_json_after_writes(tmp_path):
    service, _, _ = _service(tmp_path)
    _open(service)
    data = json.loads((tmp_path / "code-channels.json").read_text())
    assert len(data) == 1


# -- fail-closed map (review blockers) --------------------------------------

from plugins.platforms.slack.code_channels import CodeChannelMapError


def test_corrupt_map_fails_closed_and_opens_no_channel(tmp_path):
    # A map that exists but cannot be parsed must stop the create. Treating it as empty would let
    # the next write erase every mapping and open a second channel for an existing task.
    (tmp_path / "code-channels.json").write_text("{not json", encoding="utf-8")
    service, client, _ = _service(tmp_path)
    with pytest.raises(CodeChannelMapError):
        _open(service)
    assert [c for c in client.calls if c[0] == "agents_conversations_create"] == []


def test_corrupt_map_is_not_overwritten(tmp_path):
    # The corrupt file is left as it was: nothing was written over it.
    path = tmp_path / "code-channels.json"
    path.write_text("{not json", encoding="utf-8")
    service, _, _ = _service(tmp_path)
    with pytest.raises(CodeChannelMapError):
        _open(service)
    assert path.read_text(encoding="utf-8") == "{not json"


def test_create_then_failed_persist_names_the_channel(tmp_path, monkeypatch):
    # Slack created the channel but the map write failed: the error must carry the channel id so
    # it can be reconciled, instead of the channel being silently orphaned.
    service, client, store = _service(tmp_path)

    async def failing_put(record):
        raise OSError("disk full")

    monkeypatch.setattr(store, "put", failing_put)
    with pytest.raises(CodeChannelMapError) as err:
        _open(service)
    assert "C0001" in str(err.value)
    assert "reconcile" in str(err.value)
    assert len([c for c in client.calls if c[0] == "agents_conversations_create"]) == 1


class _SlowCreateClient(FakeClient):
    """Create suspends, so a second pickup can enter while the first is inside Slack (review B.2)."""

    async def agents_conversations_create(self, **kwargs):
        await asyncio.sleep(0.05)
        return await super().agents_conversations_create(**kwargs)


def test_concurrent_pickups_of_one_thread_create_exactly_one_channel(tmp_path):
    # Two simultaneous pickups for the same origin thread must yield one channel. Before the
    # per-session lock, both passed the "no record yet" check and both called create.
    service, client, _ = _service(tmp_path, client=_SlowCreateClient())

    async def both():
        return await asyncio.gather(
            service.open_or_resume(
                request_text="Fix flaky login test",
                origin_channel_id="C-ORIGIN",
                origin_message_ts="1717171717.123456",
                origin_thread_ts="1717171717.123456",
            ),
            service.open_or_resume(
                request_text="Fix flaky login test",
                origin_channel_id="C-ORIGIN",
                origin_message_ts="1717171717.123456",
                origin_thread_ts="1717171717.123456",
            ),
        )

    first, second = asyncio.run(both())
    creates = [c for c in client.calls if c[0] == "agents_conversations_create"]
    assert len(creates) == 1, f"two concurrent pickups made {len(creates)} creates"
    assert first.channel_id == second.channel_id


@pytest.mark.parametrize(
    "payload", ["[]", "null", '{"ses_x": "oops"}', '"just a string"']
)
def test_wrong_shape_map_raises_the_map_error_and_creates_nothing(tmp_path, payload):
    # Review: a parseable but wrong-shaped map (a list, null, a non-object entry) escaped as
    # AttributeError or TypeError. It must raise CodeChannelMapError before any Slack create.
    (tmp_path / "code-channels.json").write_text(payload, encoding="utf-8")
    service, client, _ = _service(tmp_path)
    with pytest.raises(CodeChannelMapError):
        _open(service)
    assert [c for c in client.calls if c[0] == "agents_conversations_create"] == []


def test_entry_with_wrong_fields_raises_the_map_error_and_creates_nothing(tmp_path):
    # Review: a dict entry with missing fields escaped as TypeError from CodeChannelRecord(**raw).
    # The key must be the session the pickup computes, or the entry is never read.
    from plugins.platforms.slack.code_channels import session_id_for

    sid = session_id_for("C-ORIGIN", "1717171717.123456")
    (tmp_path / "code-channels.json").write_text(
        json.dumps({sid: {"channel_id": "C9"}}), encoding="utf-8"
    )
    service, client, _ = _service(tmp_path)
    with pytest.raises(CodeChannelMapError, match="malformed"):
        _open(service)
    assert [c for c in client.calls if c[0] == "agents_conversations_create"] == []
