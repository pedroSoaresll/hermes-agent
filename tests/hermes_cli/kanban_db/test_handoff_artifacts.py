"""Handoff artifacts outside the task workspace: the worker's own Hermes scratch dir
(``<HERMES_HOME>/cache/scratch``, the dir its system prompt names) is preserved like a
workspace file; any other declared path is named back as not preserved."""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc


@pytest.fixture
def profile_home(tmp_path, monkeypatch):
    """A worker profile home that is NOT the kanban root, as on a multi-profile host."""
    root = tmp_path / ".hermes"
    home = root / "profiles" / "architect"
    (home / "cache" / "scratch").mkdir(parents=True)
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(root))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _claimed(conn, title: str) -> tuple[str, int]:
    tid = kb.create_task(conn, title=title)
    kb.claim_task(conn, tid)
    return tid, kb.get_task(conn, tid).current_run_id


def _handoff(conn, kind: str, tid: str, run_id: int, artifacts: list[str]) -> str:
    """Run the handoff and return the event kind it records."""
    metadata = {"artifacts": artifacts}
    if kind == "review":
        assert kb.request_review(conn, tid, summary="ready", metadata=metadata, expected_run_id=run_id)
        return "review_requested"
    assert kb.complete_task(conn, tid, summary="done", metadata=metadata, expected_run_id=run_id)
    return "completed"


@pytest.mark.parametrize("kind", ["review", "complete"])
def test_profile_scratch_artifact_becomes_attachment(profile_home, kind):
    """The live defect: a file under the worker's own cache/scratch was kept as a bare
    string, nothing was copied, and the reviewer had no durable attachment."""
    source = profile_home / "cache" / "scratch" / "sebrae" / "risk-register-draft-v1.md"
    source.parent.mkdir()
    source.write_text("# risks\n")
    with kbc.connect() as conn:
        tid, run_id = _claimed(conn, "risk register")
        event = _handoff(conn, kind, tid, run_id, [str(source)])
        attachments = kb.list_attachments(conn, tid)
        payload = [e for e in kb.list_events(conn, tid) if e.kind == event][-1].payload
        run = kb.latest_run(conn, tid)
    assert [a.filename for a in attachments] == ["risk-register-draft-v1.md"]
    copy = Path(attachments[0].stored_path)
    assert copy.parent == kb.task_attachments_dir(tid).resolve()
    assert copy.read_text() == "# risks\n"
    assert source.read_text() == "# risks\n", "the source must never be removed"
    assert payload["artifacts"] == [str(copy)]
    assert "unpreserved_artifacts" not in run.metadata


def test_unpreserved_artifacts_are_named_not_refused(profile_home, tmp_path):
    """Repo paths and URLs still hand off, but the run and event say no attachment backs
    them; a scratch symlink escaping to the profile .env is never copied."""
    (profile_home / ".env").write_text("SECRET=1\n")
    escape = profile_home / "cache" / "scratch" / "notes.md"
    escape.symlink_to(profile_home / ".env")
    repo_file = tmp_path / "repo" / "README.md"
    repo_file.parent.mkdir()
    repo_file.write_text("hi\n")
    declared = [str(repo_file), "https://example.com/report.pdf", str(escape)]
    with kbc.connect() as conn:
        tid, run_id = _claimed(conn, "mixed")
        event = _handoff(conn, "review", tid, run_id, declared)
        attachments = kb.list_attachments(conn, tid)
        payload = [e for e in kb.list_events(conn, tid) if e.kind == event][-1].payload
        run = kb.latest_run(conn, tid)
    assert attachments == []
    assert run.metadata["artifacts"] == declared
    assert run.metadata["unpreserved_artifacts"] == declared
    assert payload["unpreserved_artifacts"] == declared


def test_scratch_root_linked_onto_the_profile_home_is_not_a_source(profile_home):
    """A planted ``cache/scratch -> <profile home>`` link would make every secret in the
    home "inside scratch"; such a root is refused, not trusted."""
    scratch = profile_home / "cache" / "scratch"
    scratch.rmdir()
    scratch.symlink_to(profile_home)
    (profile_home / "auth.json").write_text("{}")
    declared = [str(scratch / "auth.json")]
    with kbc.connect() as conn:
        tid, run_id = _claimed(conn, "planted")
        _handoff(conn, "complete", tid, run_id, declared)
        assert kb.list_attachments(conn, tid) == []
        assert kb.latest_run(conn, tid).metadata["unpreserved_artifacts"] == declared


def test_missing_profile_scratch_artifact_keeps_the_task_in_flight(profile_home):
    """Same contract as a workspace file: a declared scratch file that is gone refuses
    the handoff instead of recording a dangling path."""
    missing = profile_home / "cache" / "scratch" / "gone.md"
    with kbc.connect() as conn:
        tid, run_id = _claimed(conn, "missing")
        with pytest.raises(kb.ArtifactPreservationError):
            kb.request_review(conn, tid, summary="ready", metadata={"artifacts": [str(missing)]},
                              expected_run_id=run_id)
        assert kb.get_task(conn, tid).status == "running"
