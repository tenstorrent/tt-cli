# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""Tests for secure run logging and log file permissions."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tenstorrent.config.paths import Paths
from tenstorrent.redaction import Redactor
from tenstorrent.tools.runlog import (
    DIR_MODE,
    FILE_MODE,
    RunLog,
    harden_logs_dir,
    open_run_log,
    open_secure_file,
)


def test_open_secure_file_sets_0700_dir_and_0600_file(tmp_path: Path):
    target = tmp_path / "logs_subdir" / "test.log"
    with open_secure_file(target, "w") as handle:
        handle.write("hello secure world\n")

    dir_stat = target.parent.stat()
    file_stat = target.stat()

    assert (dir_stat.st_mode & 0o777) == DIR_MODE, f"Expected dir mode 0700, got {oct(dir_stat.st_mode)}"
    assert (file_stat.st_mode & 0o777) == FILE_MODE, f"Expected file mode 0600, got {oct(file_stat.st_mode)}"
    assert target.read_text() == "hello secure world\n"


def test_open_secure_file_tightens_preexisting_loose_permissions(tmp_path: Path):
    loose_dir = tmp_path / "loose_dir"
    loose_dir.mkdir(mode=0o755)
    os.chmod(loose_dir, 0o755)

    loose_file = loose_dir / "loose.log"
    loose_file.write_text("old text")
    os.chmod(loose_file, 0o644)

    # Verify they were actually loose
    assert (loose_dir.stat().st_mode & 0o777) == 0o755
    assert (loose_file.stat().st_mode & 0o777) == 0o644

    with open_secure_file(loose_file, "w") as handle:
        handle.write("overwritten securely")

    assert (loose_dir.stat().st_mode & 0o777) == DIR_MODE
    assert (loose_file.stat().st_mode & 0o777) == FILE_MODE
    assert loose_file.read_text() == "overwritten securely"


def test_runlog_context_manager(tmp_path: Path):
    log_path = tmp_path / "test.log"
    with open_secure_file(log_path, "w") as handle:
        run_log = RunLog(path=log_path, _handle=handle)
        with run_log as log:
            log.write("inside context manager\n")
        # Handle should now be closed
        assert run_log._handle is None


def test_runlog_with_redactor(tmp_path: Path):
    log_path = tmp_path / "redacted.log"
    with open_secure_file(log_path, "w") as handle:
        redactor = Redactor()
        run_log = RunLog(path=log_path, _handle=handle, _redactor=redactor)
        run_log.write("Setting HF_TOKEN=hf_abcdef1234567890abcdef12 in environment\n")
        run_log.close()

    content = log_path.read_text()
    assert "hf_abcdef" not in content
    assert "<redacted>" in content


def test_open_run_log_creates_secure_permissions(tmp_path: Path):
    log_dir = tmp_path / "run_logs"
    log = open_run_log(log_dir, "my_tool", ["echo", "test"])
    assert log is not None
    try:
        log.write("some output\n")
    finally:
        log.close()

    assert (log_dir.stat().st_mode & 0o777) == DIR_MODE
    assert (log.path.stat().st_mode & 0o777) == FILE_MODE


def test_open_run_log_redacts_argv_secrets(tmp_path: Path):
    log_dir = tmp_path / "secret_logs"
    secret = "hf_secretToken1234567890abcdef12"
    log = open_run_log(
        log_dir,
        "serve",
        ["tt", "serve", "--token", secret, f"HF_AUTH={secret}"],
    )
    assert log is not None
    log.close()

    content = log.path.read_text()
    assert secret not in content
    assert "$ tt serve --token '<redacted>' 'HF_AUTH=<redacted>'" in content




def test_two_runs_in_the_same_second_each_keep_their_own_log(tmp_path: Path):
    """The name has one-second resolution, and runs do start together: a script that
    folds several inputs, or one terminal per chip. The second must not truncate the
    first."""
    log_dir = tmp_path / "logs"
    first = open_run_log(log_dir, "tt-bio", ["tt-bio", "predict", "one.yaml"])
    second = open_run_log(log_dir, "tt-bio", ["tt-bio", "predict", "two.yaml"])
    assert first is not None and second is not None

    first.write("the first run\n")
    second.write("the second run\n")
    first.close()
    second.close()

    assert first.path != second.path
    assert "the first run" in first.path.read_text()
    assert "the second run" in second.path.read_text()


def test_a_run_log_is_still_opened_when_every_name_of_the_second_is_taken(
    tmp_path: Path, monkeypatch
):
    """Past the names set aside for one second, a log is still opened rather than
    the run losing its output."""
    monkeypatch.setattr("tenstorrent.tools.runlog._SAME_SECOND", 2)
    log_dir = tmp_path / "logs"

    held = [open_run_log(log_dir, "tt-bio", ["tt-bio", "predict"]) for _ in range(3)]

    assert all(log is not None for log in held)
    assert len({log.path for log in held}) == 3
    assert str(os.getpid()) in held[-1].path.name
    for log in held:
        log.close()


@pytest.mark.parametrize("mode", ["w", "a", "w+", "x"])
def test_open_secure_file_refuses_symlink_and_preserves_target(tmp_path: Path, mode: str):
    outside = tmp_path / "outside.txt"
    outside.write_text("keep me")
    os.chmod(outside, 0o644)

    log_dir = tmp_path / "logs"
    log_dir.mkdir(mode=DIR_MODE)
    link = log_dir / "serve.log"
    link.symlink_to(outside)

    with pytest.raises(OSError):
        open_secure_file(link, mode)

    assert outside.read_text() == "keep me"
    assert (outside.stat().st_mode & 0o777) == 0o644


def test_open_secure_file_does_not_chmod_symlinked_parent(tmp_path: Path):
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir(mode=0o755)
    os.chmod(real_dir, 0o755)

    parent_link = tmp_path / "logs_link"
    parent_link.symlink_to(real_dir)

    with open_secure_file(parent_link / "run.log", "w") as handle:
        handle.write("ok\n")

    assert (real_dir.stat().st_mode & 0o777) == 0o755


def test_open_run_log_skips_symlink_and_preserves_target(tmp_path: Path, monkeypatch):
    outside = tmp_path / "outside.txt"
    outside.write_text("untouched")
    os.chmod(outside, 0o644)

    log_dir = tmp_path / "logs"
    log_dir.mkdir(mode=DIR_MODE)
    monkeypatch.setattr("tenstorrent.tools.runlog.time.strftime", lambda fmt: "20261225-120000")
    (log_dir / "20261225-120000-serve.log").symlink_to(outside)

    log = open_run_log(log_dir, "serve", ["tt", "serve"])
    assert log is not None
    try:
        assert log.path.name == "20261225-120000-serve-2.log"
    finally:
        log.close()
    assert outside.read_text() == "untouched"
    assert (outside.stat().st_mode & 0o777) == 0o644


def test_harden_logs_dir_tightens_existing_dir_and_logs(tmp_path: Path):
    outside = tmp_path / "outside.txt"
    outside.write_text("outside")
    os.chmod(outside, 0o644)

    log_dir = tmp_path / "logs"
    log_dir.mkdir(mode=0o755)
    os.chmod(log_dir, 0o755)

    old_log = log_dir / "old.log"
    old_log.write_text("old")
    os.chmod(old_log, 0o644)

    notes = log_dir / "notes.txt"
    notes.write_text("notes")
    os.chmod(notes, 0o644)

    subdir = log_dir / "nested.log"
    subdir.mkdir(mode=0o755)
    os.chmod(subdir, 0o755)

    (log_dir / "link.log").symlink_to(outside)

    harden_logs_dir(log_dir)

    assert (log_dir.stat().st_mode & 0o777) == DIR_MODE
    assert (old_log.stat().st_mode & 0o777) == FILE_MODE
    assert (outside.stat().st_mode & 0o777) == 0o644
    assert (notes.stat().st_mode & 0o777) == 0o644
    assert (subdir.stat().st_mode & 0o777) == 0o755

    missing = tmp_path / "does_not_exist"
    harden_logs_dir(missing)
    assert not missing.exists()


def test_harden_logs_dir_tightens_logs_even_when_dir_already_0700(tmp_path: Path):
    log_dir = tmp_path / "logs"
    log_dir.mkdir(mode=DIR_MODE)
    os.chmod(log_dir, DIR_MODE)

    old_log = log_dir / "legacy.log"
    old_log.write_text("legacy")
    os.chmod(old_log, 0o644)

    harden_logs_dir(log_dir)

    assert (log_dir.stat().st_mode & 0o777) == DIR_MODE
    assert (old_log.stat().st_mode & 0o777) == FILE_MODE


def test_paths_logs_dir_hardens_without_writing_new_log(tmp_path: Path):
    paths = Paths(
        config_dir=tmp_path / "cfg",
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
    )
    assert not paths.logs_dir.exists()

    raw_logs = tmp_path / "data" / "logs"
    raw_logs.mkdir(parents=True, mode=0o755)
    os.chmod(raw_logs, 0o755)
    old_log = raw_logs / "serve-old.log"
    old_log.write_text("old")
    os.chmod(old_log, 0o644)

    resolved = paths.logs_dir
    assert resolved == raw_logs
    assert (raw_logs.stat().st_mode & 0o777) == DIR_MODE
    assert (old_log.stat().st_mode & 0o777) == FILE_MODE
