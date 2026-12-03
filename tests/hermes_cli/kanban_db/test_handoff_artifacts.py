"""Handoff artifacts outside the task workspace: the worker's own Hermes scratch dir
(``<HERMES_HOME>/cache/scratch``, the dir its system prompt names) is preserved like a
workspace file; any other declared path is named back as not preserved."""

from __future__ import annotations

import os
import shutil
import signal
import tempfile
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_constants import reset_hermes_home_override, set_hermes_home_override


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


@pytest.mark.parametrize("target", ["own_home", "other_profile", "ssh_dir"])
def test_scratch_root_linked_onto_secret_storage_is_not_a_source(profile_home, tmp_path, target):
    """A ``cache/scratch`` link onto the profile home, another profile's home or a home
    dotfile dir would make its secrets "inside scratch"; such a root is refused."""
    secret_dir = {
        "own_home": profile_home,
        "other_profile": profile_home.parent / "coder",
        "ssh_dir": tmp_path / ".ssh",
    }[target]
    secret_dir.mkdir(exist_ok=True)
    scratch = profile_home / "cache" / "scratch"
    scratch.rmdir()
    scratch.symlink_to(secret_dir)
    (secret_dir / "auth.json").write_text("{}")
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


def test_scratch_follows_the_bound_profile_not_the_process_home(profile_home, monkeypatch):
    """A multi-profile gateway binds the worker's home as a context-local override while
    ``HERMES_HOME`` names the launch home; the worker's scratch is the bound one."""
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    monkeypatch.setenv("HERMES_HOME", str(profile_home.parent.parent))
    source = profile_home / "cache" / "scratch" / "plan.md"
    source.write_text("plan\n")
    token = set_hermes_home_override(profile_home)
    try:
        with kbc.connect() as conn:
            tid, run_id = _claimed(conn, "bound")
            _handoff(conn, "review", tid, run_id, [str(source)])
            assert [a.filename for a in kb.list_attachments(conn, tid)] == ["plan.md"]
    finally:
        reset_hermes_home_override(token)


@pytest.mark.parametrize("kind", ["review", "complete"])
def test_relative_artifact_resolves_against_the_scratch_workspace(profile_home, kind):
    """Workers run with cwd=workspace and name deliverables relatively; the file must be
    copied before completion cleanup deletes the workspace, whatever the caller's cwd."""
    from hermes_cli import kanban_db_workspace as kbw

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="relative")
        workspace = kbw.resolve_workspace(kb.get_task(conn, tid))
        kbw.set_workspace_path(conn, tid, workspace)
        kb.claim_task(conn, tid)
        (workspace / "report.md").write_text("deliverable\n")
        _handoff(conn, kind, tid, kb.get_task(conn, tid).current_run_id, ["report.md"])
        attachments = kb.list_attachments(conn, tid)
        run = kb.latest_run(conn, tid)
    assert [a.filename for a in attachments] == ["report.md"]
    assert Path(attachments[0].stored_path).read_text() == "deliverable\n"
    assert "unpreserved_artifacts" not in run.metadata


@pytest.mark.parametrize("kind", ["review", "complete"])
def test_caller_supplied_internal_keys_are_ignored(profile_home, kind):
    """``_staged_artifacts`` from the model registered any file (the profile .env) as an
    attachment that delete_attachment would later unlink; ``unpreserved_artifacts`` is
    the handoff's own verdict. Neither is accepted from the caller."""
    secret = profile_home / ".env"
    secret.write_text("SECRET=1\n")
    metadata = {"_staged_artifacts": [str(secret)], "unpreserved_artifacts": ["forged"]}
    with kbc.connect() as conn:
        tid, run_id = _claimed(conn, "injected")
        if kind == "review":
            assert kb.request_review(conn, tid, summary="r", metadata=metadata, expected_run_id=run_id)
        else:
            assert kb.complete_task(conn, tid, summary="d", metadata=metadata, expected_run_id=run_id)
        attachments = kb.list_attachments(conn, tid)
        run = kb.latest_run(conn, tid)
    assert attachments == []
    assert "_staged_artifacts" not in (run.metadata or {})
    assert "unpreserved_artifacts" not in (run.metadata or {})
    assert secret.read_text() == "SECRET=1\n"


def test_redeclared_attachment_is_neither_copied_again_nor_unpreserved(profile_home):
    """A reviewer completing with the staged attachment path already has it attached."""
    source = profile_home / "cache" / "scratch" / "r.md"
    source.write_text("x\n")
    with kbc.connect() as conn:
        tid, run_id = _claimed(conn, "redeclared")
        _handoff(conn, "review", tid, run_id, [str(source)])
        staged = kb.latest_run(conn, tid).metadata["artifacts"]
        assert kb.complete_task(conn, tid, summary="ok", metadata={"artifacts": staged})
        attachments = kb.list_attachments(conn, tid)
        run = kb.latest_run(conn, tid)
    assert [a.stored_path for a in attachments] == staged
    assert run.metadata["artifacts"] == staged
    assert "unpreserved_artifacts" not in run.metadata


@pytest.mark.parametrize("owner", ["ops", "sibling"])
def test_scratch_linked_onto_a_bound_home_outside_every_root_is_not_a_source(profile_home, tmp_path, owner):
    """A multiplexed turn binds a profile home that may sit outside the user home and the
    Hermes root; its own secret dirs are protected too."""
    home = tmp_path / "mnt" / "profiles" / "ops"
    (home / "cache").mkdir(parents=True)
    vault = home.parent / owner / "vault"
    vault.mkdir(parents=True)
    (vault / "key").write_text("SECRET\n")
    (home / "cache" / "scratch").symlink_to(vault)
    user_home = tmp_path / "user"
    user_home.mkdir()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Path, "home", lambda: user_home)
        token = set_hermes_home_override(str(home))
        try:
            with kbc.connect() as conn:
                tid, run_id = _claimed(conn, "bound home")
                _handoff(conn, "review", tid, run_id, [str(home / "cache" / "scratch" / "key")])
                attachments = kb.list_attachments(conn, tid)
        finally:
            reset_hermes_home_override(token)
    assert attachments == []


@pytest.mark.parametrize("target", ["other_disk", "proc_self", "real_home_ssh_under_pinned_home", "case_variant"])
def test_relocated_scratch_root_is_never_a_source(profile_home, tmp_path, monkeypatch, target):
    """Only the profile's own real ``cache/scratch`` is a source. No list of protected
    places covers every link target (procfs, a pinned HOME, case-folding filesystems)."""
    if target == "proc_self":
        link_to, name = Path("/proc/self"), "environ"
        if not link_to.is_dir():
            pytest.skip("no procfs")
    else:
        link_to, name = tmp_path.parent / f"{tmp_path.name}-{target}", "id_ed25519"
        link_to.mkdir()
        (link_to / name).write_text("SECRET\n")
        if target == "real_home_ssh_under_pinned_home":
            monkeypatch.setattr(Path, "home", lambda: profile_home / "home")
        if target == "case_variant":
            link_to = profile_home.parent / "ARCHITECT" / "cache" / "scratch" / ".." / ".."
            if not link_to.exists():
                pytest.skip("case-sensitive filesystem")
            name = "id_ed25519"
            (profile_home / name).write_text("SECRET\n")
    scratch = profile_home / "cache" / "scratch"
    scratch.rmdir()
    scratch.symlink_to(link_to)
    declared = [str(scratch / name)]
    with kbc.connect() as conn:
        tid, run_id = _claimed(conn, "relocated")
        _handoff(conn, "review", tid, run_id, declared)
        assert kb.list_attachments(conn, tid) == []
        assert kb.latest_run(conn, tid).metadata["unpreserved_artifacts"] == declared


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX only")
@pytest.mark.parametrize("swap", ["parent_to_link", "file_to_link", "file_to_fifo", "hardlink"])
def test_source_replaced_after_the_check_is_never_copied(profile_home, tmp_path, monkeypatch, swap):
    """A sandbox that can write the source dir races the copy: whatever it puts there
    after containment was checked must be refused, and must not block the board."""
    from hermes_cli import kanban_db_workspace as kbw

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "report.md").write_text("SECRET\n")
    folder = profile_home / "cache" / "scratch" / "out"
    folder.mkdir()
    source = folder / "report.md"
    source.write_text("deliverable\n")

    def replace() -> None:
        if swap == "parent_to_link":
            folder.rename(folder.with_name("moved"))
            folder.symlink_to(outside)
            return
        source.unlink()
        if swap == "file_to_link":
            source.symlink_to(outside / "report.md")
        elif swap == "file_to_fifo":
            os.mkfifo(source)
        else:
            os.link(outside / "report.md", source)

    original = kbw._unique_attachment_path

    def after_check(*args):
        replace()
        return original(*args)

    def blocked(*_):
        raise TimeoutError("the copy blocked while holding the board write lock")

    monkeypatch.setattr(kbw, "_unique_attachment_path", after_check)
    previous = signal.signal(signal.SIGALRM, blocked)
    signal.alarm(5)
    try:
        with kbc.connect() as conn:
            tid, run_id = _claimed(conn, "race")
            with pytest.raises(kb.ArtifactPreservationError) as refused:
                _handoff(conn, "review", tid, run_id, [str(source)])
            assert not isinstance(refused.value.__cause__, TimeoutError)
            assert kb.list_attachments(conn, tid) == []
            assert kb.get_task(conn, tid).status == "running"
        assert not list(kb.task_attachments_dir(tid).glob("*"))
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


@pytest.mark.skipif(not hasattr(os, "O_PATH"), reason="needs O_PATH")
def test_artifact_under_a_search_only_directory_is_still_readable():
    """Walking down to a file must need no more than opening it did: search permission
    on the directories, not read permission (tools hide listings with 0111/0711)."""
    from hermes_cli import kanban_db_workspace as kbw

    root = Path(tempfile.mkdtemp(dir="/tmp"))
    locked = root / "locked"
    locked.mkdir()
    (locked / "report.md").write_text("deliverable\n")
    root.chmod(0o755)
    locked.chmod(0o111)
    try:
        child = os.fork()
        if child == 0:
            try:
                if os.geteuid() == 0:  # root ignores the missing read bit
                    os.setuid(65534)
                os.close(kbw._open_beneath(locked / "report.md", root))
            except BaseException:
                os._exit(1)
            os._exit(0)
        assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0
    finally:
        locked.chmod(0o755)
        shutil.rmtree(root)
