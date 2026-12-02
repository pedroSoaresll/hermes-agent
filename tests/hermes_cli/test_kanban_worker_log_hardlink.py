"""A hard link planted where a worker log lives never has its file read, copied, written or chmodded."""

from __future__ import annotations

import os
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_worker_log as kwl

pytestmark = pytest.mark.platforms("posix")

SECRET = b"target secret that must stay where it is\n" * 4
TASK = SimpleNamespace(id="t_hard", current_run_id=7)


@pytest.fixture
def log_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    path = kb.worker_log_path(TASK.id)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@pytest.fixture
def target(tmp_path: Path) -> Path:
    path = tmp_path / "target"
    path.write_bytes(SECRET)
    path.chmod(0o644)
    return path


def _untouched(target: Path) -> None:
    assert (target.read_bytes(), stat.S_IMODE(target.stat().st_mode)) == (SECRET, 0o644)


def _no_copy_in(directory: Path, target: Path) -> None:
    """No file other than the planted links themselves holds the target's bytes."""
    copies = [p.name for p in directory.iterdir()
              if not os.path.samefile(p, target) and b"target secret" in p.read_bytes()]
    assert copies == []


def _rotate_at(monkeypatch, max_bytes: int, backups: int = 1) -> None:
    monkeypatch.setattr(kwl, "worker_log_rotation_config", lambda: (max_bytes, backups))


@pytest.mark.parametrize("max_bytes", [16, 1 << 20], ids=["over-rotation-size", "under-rotation-size"])
@pytest.mark.parametrize("run_id", [7, None], ids=["run", "no-run"])
def test_a_hard_link_at_the_log_is_refused(log_path, target, monkeypatch, max_bytes, run_id):
    _rotate_at(monkeypatch, max_bytes)
    os.link(target, log_path)

    with pytest.raises(OSError):
        kbd._open_worker_log(SimpleNamespace(id=TASK.id, current_run_id=run_id), None)

    _untouched(target)
    _no_copy_in(log_path.parent, target)
    assert os.path.samefile(log_path, target)


@pytest.mark.parametrize("max_bytes", [16, 1 << 20], ids=["over-rotation-size", "under-rotation-size"])
@pytest.mark.parametrize("run_id", [7, None], ids=["run", "no-run"])
@pytest.mark.parametrize("suffix, backups", [(".prev", 1), (".1", 1), (".1", 2), (".2", 2)])
@pytest.mark.parametrize("has_log", [True, False], ids=["beside-a-log", "alone"])
def test_a_hard_link_left_at_a_side_name_is_never_used(
    log_path, target, monkeypatch, max_bytes, run_id, suffix, backups, has_log,
):
    _rotate_at(monkeypatch, max_bytes, backups)
    if has_log:
        log_path.write_bytes(b"earlier run, longer than the rotation size\n")
    os.link(target, log_path.with_name(log_path.name + suffix))

    with kbd._open_worker_log(SimpleNamespace(id=TASK.id, current_run_id=run_id), None) as f:
        f.write(b"this run\n")

    _untouched(target)
    _no_copy_in(log_path.parent, target)
    assert not os.path.samefile(log_path, target)


def test_a_hard_link_swapped_in_at_prev_after_the_move_is_never_used(log_path, target, monkeypatch):
    log_path.write_bytes(b"earlier run\n")
    real_replace = os.replace

    def replace_then_swap(src, dst):
        real_replace(src, dst)
        os.unlink(dst)
        os.link(target, dst)

    monkeypatch.setattr(kwl.os, "replace", replace_then_swap)

    with kbd._open_worker_log(TASK, None) as f:
        f.write(b"this run\n")

    _untouched(target)
    _no_copy_in(log_path.parent, target)


def test_a_hard_link_swapped_in_at_the_backup_after_rotation_is_not_chmodded(log_path, target, monkeypatch):
    _rotate_at(monkeypatch, 16)
    log_path.write_bytes(b"earlier run, longer than the rotation size\n")
    real_rename = Path.rename

    def rename_then_swap(self, dst):
        moved = real_rename(self, dst)
        os.unlink(dst)
        os.link(target, dst)
        return moved

    monkeypatch.setattr(Path, "rename", rename_then_swap)

    with kwl.open_worker_log(log_path) as f:
        f.write(b"this run\n")

    _untouched(target)
    _no_copy_in(log_path.parent, target)


def test_without_fchmod_a_hard_link_swapped_in_after_the_open_is_not_chmodded(log_path, target, monkeypatch):
    log_path.write_bytes(b"earlier run\n")
    log_path.chmod(0o664)
    monkeypatch.delattr(os, "fchmod")
    real_open = os.open

    def open_then_swap(path, *args, **kwargs):
        fd = real_open(path, *args, **kwargs)
        os.unlink(path)
        os.link(target, path)
        return fd

    monkeypatch.setattr(kwl.os, "open", open_then_swap)
    with kwl.open_worker_log(log_path):
        pass

    _untouched(target)


def test_without_fchmod_an_own_log_is_still_tightened(log_path, monkeypatch):
    log_path.write_bytes(b"earlier run\n")
    log_path.chmod(0o664)
    monkeypatch.delattr(os, "fchmod")

    with kwl.open_worker_log(log_path):
        pass

    assert stat.S_IMODE(log_path.stat().st_mode) == 0o660


@pytest.mark.parametrize("tail_bytes", [None, 20])
def test_reading_a_hard_linked_log_returns_nothing(log_path, target, tail_bytes):
    os.link(target, log_path)
    assert kb.read_worker_log(TASK.id, tail_bytes=tail_bytes) is None
    _untouched(target)
