"""The kanban submitter names what actually ended it: ``GatewayClientError`` subclasses
``ValueError``, so it used to be printed as 'Kanban owner refused' although the owner had admitted
the claim and only its answer (or its worker) was lost."""
import pytest

from hermes_cli import kanban_worker_client as client
from hermes_cli.gateway_client import GatewayClientError


def _submit_raising(monkeypatch, exc):
    def fail(params, board_db):
        raise exc
    monkeypatch.setattr(client, "run", fail)
    monkeypatch.setattr(client, "_register_worker", lambda params, board_db: True)
    for key in ("HERMES_KANBAN_BOARD", "HERMES_KANBAN_TASK", "HERMES_KANBAN_RUN_ID",
                "HERMES_KANBAN_CLAIM_LOCK", "HERMES_KANBAN_DB"):
        monkeypatch.setenv(key, "1")
    return client._submit()


def test_an_unknown_execution_is_not_reported_as_a_refusal(monkeypatch, capsys):
    rc = _submit_raising(monkeypatch, GatewayClientError("Kanban execution unknown; retained by owner"))
    err = capsys.readouterr().err
    assert rc == 1
    assert "refused" not in err
    assert "GatewayClientError" in err and "Kanban execution unknown; retained by owner" in err


def test_an_os_error_names_its_class(monkeypatch, capsys):
    _submit_raising(monkeypatch, ConnectionRefusedError("no gateway"))
    err = capsys.readouterr().err
    assert "Kanban owner refused" not in err and "ConnectionRefusedError" in err
