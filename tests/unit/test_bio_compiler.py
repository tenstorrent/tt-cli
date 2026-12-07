# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""backends/bio/compiler.py: tt's own copy of the compiler tt-bio's kernels need.

Real archives, real unpacking and real links in a temp directory. The only thing
replaced is the download, which the `bio_env` fixture makes fail loudly unless a
test supplies one.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from tenstorrent.backends.bio import compiler
from tenstorrent.config.paths import Paths, get_paths
from tenstorrent.errors import ExitCode, TTError

# Real links and a redirected system root: none of it describes a real machine.
pytestmark = pytest.mark.fakes_only

# `ttnn/tt_metal/sfpi-version` exactly as the ttnn 0.68.0 wheel ships it.
REAL_SFPI_VERSION_FILE = """\
# sfpi release 7.35.3

sfpi_repo='https://github.com/tenstorrent/sfpi'
sfpi_version='7.35.3'
sfpi_base=''
sfpi_build='426'
sfpi_hashtype='sha256'
sfpi_aarch64_debian_txz_hash='7e3a6f4e82af152be40e7bdb5d5666bb54b75dd72f09a9fcdeaf6c1eca4268a4'
sfpi_aarch64_debian_deb_hash='392c25dd699486159d2014ffcc2c01eece01a52f175b326137aa09b279984bce'
sfpi_x86_64_debian_txz_hash='dad757a24a6b0f961019cc30c989005c2e1cdc3e3182f21699baf847c510e868'
sfpi_x86_64_debian_deb_hash='b5af330291055c2476ae1287f940755a713d2a29f9b2856ce9bcfa43fc35ebac'
sfpi_x86_64_fedora_txz_hash='f59d280d0f2583014426d0bf90ae98bf2957025218c81ee2c4b314aa15c67e43'
sfpi_x86_64_fedora_rpm_hash='3f88efa6f68d886cc6fbaba289137e12de6414d46268cf9afd905041ea3a42fd'
"""


class Row:
    def __init__(self, label: str) -> None:
        self.labels = [label]

    def set(self, label: str) -> None:
        self.labels.append(label)


class RecordingUi:
    """The three things the compiler module asks of the UI, kept for assertions."""

    def __init__(self) -> None:
        self.notes: list[str] = []
        self.rows: list[Row] = []
        self.milestones: list[str] = []

    def note(self, text: str, **_kw) -> None:
        self.notes.append(text)

    def milestone(self, text: str, **_kw) -> None:
        self.milestones.append(text)

    @contextlib.contextmanager
    def activity(self, label: str):
        row = Row(label)
        self.rows.append(row)
        yield row


@pytest.fixture
def ui() -> RecordingUi:
    return RecordingUi()


@pytest.fixture
def paths():
    return get_paths()


@pytest.fixture
def seeded(monkeypatch):
    """seed(env) — supply the release archive from disk, the offline route."""

    def seed(env) -> None:
        monkeypatch.setenv(compiler.ARCHIVE_ENV, str(env.archive))

    return seed


def _system(sfpi_tree, version: str) -> Path:
    return sfpi_tree(Path(os.environ[compiler.SYSTEM_ROOT_ENV]), version)


# -- reading what the wheel says ---------------------------------------------------------
def test_the_wheels_own_file_is_read_as_shipped(tmp_path):
    (tmp_path / "tt_metal").mkdir()
    (tmp_path / "tt_metal" / "sfpi-version").write_text(REAL_SFPI_VERSION_FILE)
    need = compiler.required(tmp_path)
    assert need.version == "7.35.3"
    assert need.hashtype == "sha256"
    assert need.url("x86_64", "debian") == (
        "https://github.com/tenstorrent/sfpi/releases/download/7.35.3/"
        "sfpi_7.35.3_x86_64_debian.txz"
    )
    assert need.digest("x86_64", "debian").startswith("dad757a2")
    assert need.digest("aarch64", "debian").startswith("7e3a6f4e")
    assert need.digest("x86_64", "fedora").startswith("f59d280d")
    assert need.digest("riscv64", "debian") is None


def test_a_wheel_that_names_no_compiler_is_not_guessed_at(tmp_path):
    assert compiler.required(tmp_path) is None
    (tmp_path / "tt_metal").mkdir()
    (tmp_path / "tt_metal" / "sfpi-version").write_text("sfpi_repo='https://example.invalid'\n")
    assert compiler.required(tmp_path) is None


def test_ttnn_is_found_through_the_link_uv_puts_in_tts_bin_directory(bio_env):
    env = bio_env()
    assert env.binary.is_symlink()
    assert compiler.ttnn_root(env.binary) == env.ttnn.resolve()


def test_a_version_that_is_not_a_release_tag_is_not_used_as_a_path(tmp_path):
    """It becomes a directory name and part of a URL."""
    (tmp_path / "tt_metal").mkdir()
    for bad in ("../../x", "7.35.3/..", "", " ", "-rf", "7..3"):
        (tmp_path / "tt_metal" / "sfpi-version").write_text(f"sfpi_version='{bad}'\n")
        assert compiler.required(tmp_path) is None, bad
    for good in ("7.35.3", "7.40.0-rc1", "8.0"):
        (tmp_path / "tt_metal" / "sfpi-version").write_text(f"sfpi_version='{good}'\n")
        assert compiler.required(tmp_path).version == good


def test_an_empty_field_does_not_swallow_the_next_line(tmp_path):
    (tmp_path / "tt_metal").mkdir()
    (tmp_path / "tt_metal" / "sfpi-version").write_text("sfpi_base=\nsfpi_version='7.35.3'\n")
    assert compiler.required(tmp_path).version == "7.35.3"


def test_a_bare_script_is_not_an_environment_tt_can_read(fake_bin, paths):
    assert compiler.ttnn_root(fake_bin / "tt-bio") is None
    state = compiler.inspect(paths, fake_bin / "tt-bio")
    assert state.source == "unknown" and not state.known
    assert "no ttnn package" in state.why
    assert "site-packages/ttnn" in state.fix, "and where tt looked"


def test_which_build_suits_the_host_is_read_from_its_package_manager(monkeypatch):
    arch = os.uname().machine
    has: set[str] = set()
    monkeypatch.setattr(compiler.shutil, "which", lambda name: name if name in has else None)
    monkeypatch.delenv(compiler.DISTRO_ENV, raising=False)
    assert compiler.host_platform() is None
    has.add("dnf")
    assert compiler.host_platform() == (arch, "fedora")
    has.add("apt-get")
    assert compiler.host_platform() == (arch, "debian")
    # And said outright where tt cannot tell (or would tell wrong).
    monkeypatch.setenv(compiler.DISTRO_ENV, "Fedora")
    assert compiler.host_platform() == (arch, "fedora")
    monkeypatch.setenv(compiler.DISTRO_ENV, "plan9")
    assert compiler.host_platform() == (arch, "debian")


# -- what a device open would compile with -----------------------------------------------
def test_with_nothing_linked_ttnn_falls_back_to_the_system_package(bio_env, paths, sfpi_tree):
    env = bio_env()
    system = _system(sfpi_tree, "7.71.0")
    state = compiler.inspect(paths, env.binary)
    assert (state.source, state.required, state.version) == ("system", "7.35.3", "7.71.0")
    assert state.path == system
    assert not state.ok and not state.safe


def test_no_compiler_anywhere_is_missing(bio_env, paths):
    state = compiler.inspect(paths, bio_env().binary)
    assert (state.source, state.required, state.version) == ("missing", "7.35.3", None)
    assert not state.ok


def test_a_system_package_that_matches_is_right_but_not_safe(bio_env, paths, sfpi_tree):
    """It works today and stops working at the next `tt update`."""
    env = bio_env()
    _system(sfpi_tree, "7.35.3")
    state = compiler.inspect(paths, env.binary)
    assert state.source == "system" and state.ok and not state.safe


def test_a_link_to_nothing_is_read_as_the_fallback_it_causes(bio_env, paths, sfpi_tree):
    env = bio_env()
    _system(sfpi_tree, "7.71.0")
    env.link.symlink_to(env.venv / "gone")
    assert compiler.inspect(paths, env.binary).source == "system"


def test_a_directory_inside_the_package_is_bundled(bio_env, paths, sfpi_tree):
    env = bio_env()
    sfpi_tree(env.link, "7.35.3")
    state = compiler.inspect(paths, env.binary)
    assert state.source == "bundled" and state.ok and state.safe


def test_a_link_someone_else_made_is_reported_as_theirs(bio_env, paths, sfpi_tree, tmp_path):
    env = bio_env()
    theirs = sfpi_tree(tmp_path / "my-sfpi", "7.35.3")
    env.link.symlink_to(theirs)
    state = compiler.inspect(paths, env.binary)
    assert state.source == "linked" and state.safe and state.path == theirs


def test_a_directory_with_no_compiler_in_it_counts_as_absent(bio_env, paths, sfpi_tree):
    """ttnn tests for the compiler binary and falls back when it is not there
    (seen on a QuietBox 2 with an empty `runtime/sfpi`)."""
    env = bio_env()
    env.link.mkdir(parents=True)
    assert compiler.inspect(paths, env.binary).source == "missing"
    system = _system(sfpi_tree, "7.71.0")
    state = compiler.inspect(paths, env.binary)
    assert (state.source, state.version, state.path) == ("system", "7.71.0", system)


def test_a_compiler_that_does_not_state_its_version_is_unverified_not_wrong(
    bio_env, paths, sfpi_tree, tmp_path
):
    """A source build has no release README. tt cannot call it wrong."""
    env = bio_env()
    theirs = sfpi_tree(tmp_path / "built-from-source", "7.35.3")
    (theirs / "README.md").unlink()
    env.link.symlink_to(theirs)
    state = compiler.inspect(paths, env.binary)
    assert state.source == "linked" and state.version is None
    assert state.unverified and not state.ok


def test_a_runtime_root_of_the_users_own_means_this_environment_is_not_what_runs(
    bio_env, paths, monkeypatch, tmp_path
):
    env = bio_env()
    monkeypatch.setenv(compiler.RUNTIME_ROOT_ENV, str(tmp_path / "my-tt-metal"))
    state = compiler.inspect(paths, env.binary)
    assert not state.known and state.required == "7.35.3"
    assert compiler.RUNTIME_ROOT_ENV in state.why


def test_an_environment_tt_may_not_read_is_unknown_not_a_crash(bio_env, paths, monkeypatch):
    env = bio_env()

    def refuse(path):
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(compiler, "has_compiler", refuse)
    state = compiler.inspect(paths, env.binary)
    assert not state.known and "Permission denied" in state.why


# -- putting it in place -----------------------------------------------------------------
def test_the_first_run_fetches_checks_unpacks_and_links(bio_env, paths, ui, monkeypatch):
    env = bio_env()
    asked: list[str] = []

    def download(url, dest, on_progress, **_kw):
        asked.append(url)
        shutil.copyfile(env.archive, dest)
        on_progress(env.archive.stat().st_size, env.archive.stat().st_size)

    monkeypatch.setattr(compiler, "_download", download)
    state = compiler.ensure(paths, env.binary, ui=ui)

    assert asked == [
        "https://github.com/tenstorrent/sfpi/releases/download/7.35.3/"
        "sfpi_7.35.3_x86_64_debian.txz"
    ]
    home = paths.data_dir / "compilers" / "sfpi-7.35.3"
    assert state == compiler.State("private", "7.35.3", "7.35.3", (home / "sfpi").resolve())
    assert state.safe
    assert env.link.is_symlink() and env.link.resolve() == (home / "sfpi").resolve()
    assert os.access(env.link / "compiler" / "bin" / "riscv-tt-elf-g++", os.X_OK)
    assert (home / ".verified").read_text().split()[0] == env.digest
    assert (home / ".users").read_text().split() == [str(env.link)]
    assert compiler.intact(home)
    # Nothing half-made is left beside it.
    assert sorted(p.name for p in home.parent.iterdir()) == [".lock", "sfpi-7.35.3"]
    size = f"{env.archive.stat().st_size / 1e6:.0f} MB"
    assert ui.rows[0].labels == [
        "Fetching the compiler tt-bio needs (SFPI 7.35.3)",
        f"Fetching the compiler tt-bio needs (SFPI 7.35.3), {size} of {size}",
        "Unpacking the compiler tt-bio needs (SFPI 7.35.3)",
    ]
    assert ui.milestones == [
        f"Compiler for tt-bio's kernels in place (SFPI 7.35.3, {size} download)"
    ]


def test_a_second_run_touches_nothing(bio_env, paths, ui, seeded, monkeypatch):
    env = bio_env()
    seeded(env)
    compiler.ensure(paths, env.binary, ui=ui)
    monkeypatch.delenv(compiler.ARCHIVE_ENV)
    monkeypatch.setattr(compiler, "_locked", lambda *a, **kw: pytest.fail("took the lock again"))
    before = os.lstat(env.link)

    state = compiler.ensure(paths, env.binary, ui=ui)

    after = os.lstat(env.link)
    assert state.safe
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns), "re-linked"
    assert len(ui.rows) == 1 and len(ui.milestones) == 1, "the fast path shows nothing"


def test_a_reinstalled_tt_bio_gets_the_link_back_without_a_download(
    bio_env, paths, ui, seeded, monkeypatch
):
    """uv replaces the tool's environment on reinstall; tt's copy is outside it."""
    env = bio_env()
    seeded(env)
    compiler.ensure(paths, env.binary, ui=ui)
    monkeypatch.delenv(compiler.ARCHIVE_ENV)
    shutil.rmtree(env.ttnn / "runtime")

    state = compiler.ensure(paths, env.binary, ui=ui, offline=True)

    assert state.source == "private" and state.safe
    assert len(ui.rows) == 1 and len(ui.milestones) == 1, "no second fetch"


def test_an_archive_that_fails_its_hash_is_never_unpacked(bio_env, paths, ui, monkeypatch):
    env = bio_env()

    def download(url, dest, on_progress, **_kw):
        Path(dest).write_bytes(env.archive.read_bytes() + b"tampered")

    monkeypatch.setattr(compiler, "_download", download)
    monkeypatch.setattr(compiler, "_unpack", lambda *a: pytest.fail("unpacked a bad archive"))

    with pytest.raises(TTError) as caught:
        compiler.ensure(paths, env.binary, ui=ui)

    assert caught.value.reason == "bio.compiler.checksum_mismatch"
    assert caught.value.exit_code == ExitCode.TOOL_FAILED
    assert env.digest in caught.value.why
    assert not env.link.exists() and not env.link.is_symlink()
    assert sorted(p.name for p in (paths.data_dir / "compilers").iterdir()) == [".lock"]


def test_offline_with_no_copy_stops_with_the_way_out(bio_env, paths, ui):
    env = bio_env()
    with pytest.raises(TTError) as caught:
        compiler.ensure(paths, env.binary, ui=ui, offline=True)
    assert caught.value.exit_code == ExitCode.OFFLINE
    assert caught.value.reason == "bio.compiler.offline_uncached"
    assert "SFPI 7.35.3" in caught.value.what
    assert "tt bio install-deps" in caught.value.next_step
    assert "sfpi_7.35.3_x86_64_debian.txz" in caught.value.next_step


def test_a_seeded_archive_works_offline_and_is_still_hash_checked(
    bio_env, paths, ui, seeded, sfpi_archive, monkeypatch
):
    env = bio_env()
    other, _digest = sfpi_archive("7.35.3", members=[("sfpi/extra", b"x")])
    monkeypatch.setenv(compiler.ARCHIVE_ENV, str(other))
    with pytest.raises(TTError) as caught:
        compiler.ensure(paths, env.binary, ui=ui, offline=True)
    assert caught.value.reason == "bio.compiler.checksum_mismatch"
    assert other.exists(), "the user's file is theirs; tt only reads it"

    seeded(env)
    assert compiler.ensure(paths, env.binary, ui=ui, offline=True).safe
    assert env.archive.exists()


@pytest.mark.parametrize("named", ["a file that is not there", "a directory", "no such user"])
def test_a_seeded_archive_tt_cannot_read_is_about_that_file_not_tts_directory(
    bio_env, paths, ui, monkeypatch, tmp_path, named
):
    env = bio_env()
    value = {
        "a file that is not there": str(tmp_path / "nope.txz"),
        "a directory": str(tmp_path),
        "no such user": "~no-such-user-on-this-box/sfpi.txz",
    }[named]
    monkeypatch.setenv(compiler.ARCHIVE_ENV, value)
    with pytest.raises(TTError) as caught:
        compiler.ensure(paths, env.binary, ui=ui)
    assert caught.value.reason == "bio.compiler.bad_archive_path"
    assert caught.value.exit_code == ExitCode.CONFIG
    assert compiler.ARCHIVE_ENV in caught.value.what
    assert "free space" not in caught.value.next_step
    assert sorted(p.name for p in (paths.data_dir / "compilers").iterdir()) == [".lock"]


def test_a_failed_download_is_reported_and_leaves_nothing_behind(bio_env, paths, ui, monkeypatch):
    env = bio_env()

    def download(url, dest, on_progress, **_kw):
        Path(dest).write_bytes(b"partial")
        raise TTError("tt could not download", exit_code=ExitCode.OFFLINE)

    monkeypatch.setattr(compiler, "_download", download)
    with pytest.raises(TTError) as caught:
        compiler.ensure(paths, env.binary, ui=ui)
    assert caught.value.exit_code == ExitCode.OFFLINE
    assert sorted(p.name for p in (paths.data_dir / "compilers").iterdir()) == [".lock"]
    assert not ui.milestones, "nothing is claimed for a fetch that failed"


def test_the_link_tt_bios_installer_leaves_is_moved_off_the_system_package(
    bio_env, paths, ui, seeded, sfpi_tree
):
    """`tt-bio install-deps` downgrades the system package and links to it. Even
    while that still matches, it is the copy `tt update` is about to change."""
    env = bio_env()
    seeded(env)
    system = _system(sfpi_tree, "7.35.3")
    env.link.symlink_to(system)

    state = compiler.ensure(paths, env.binary, ui=ui)

    assert state.source == "private"
    assert (system / "README.md").exists(), "the system package is not tt bio's to touch"


def test_a_stale_link_someone_made_is_repointed(bio_env, paths, ui, seeded, sfpi_tree, tmp_path):
    env = bio_env()
    seeded(env)
    theirs = sfpi_tree(tmp_path / "my-sfpi", "7.71.0")
    env.link.symlink_to(theirs)
    assert compiler.ensure(paths, env.binary, ui=ui).source == "private"
    assert (theirs / "README.md").exists()


def test_a_bundled_directory_of_the_wrong_version_is_named_not_deleted(
    bio_env, paths, ui, seeded, sfpi_tree
):
    env = bio_env()
    seeded(env)
    sfpi_tree(env.link, "7.71.0")
    with pytest.raises(TTError) as caught:
        compiler.ensure(paths, env.binary, ui=ui)
    assert caught.value.reason == "bio.compiler.bundled_mismatch"
    assert "SFPI 7.35.3" in caught.value.what and "SFPI 7.71.0" in caught.value.what
    assert str(env.link) in caught.value.what
    assert "Remove that directory" in caught.value.next_step
    assert (env.link / "README.md").exists()
    # Nothing is fetched for a run that could not use it.
    assert not (paths.data_dir / "compilers").exists()


def test_a_bundled_directory_of_the_right_version_is_left_alone(bio_env, paths, ui, sfpi_tree):
    env = bio_env()
    sfpi_tree(env.link, "7.35.3")
    assert compiler.ensure(paths, env.binary, ui=ui).source == "bundled"
    assert not ui.rows and not ui.milestones


def test_an_unpack_that_never_finished_is_done_again(bio_env, paths, ui, seeded):
    env = bio_env()
    seeded(env)
    wreck = paths.data_dir / "compilers" / "sfpi-7.35.3" / "sfpi" / "compiler" / "bin"
    wreck.mkdir(parents=True)
    (wreck / "riscv-tt-elf-g++").write_text("half a compiler")

    state = compiler.ensure(paths, env.binary, ui=ui)

    assert state.safe
    assert "half a compiler" not in (env.link / "compiler" / "bin" / "riscv-tt-elf-g++").read_text()


def test_a_link_to_an_unfinished_copy_is_not_trusted(bio_env, paths, ui, seeded):
    """A link can outlive what it points at: the copy is whole only with its marker."""
    env = bio_env()
    seeded(env)
    compiler.ensure(paths, env.binary, ui=ui)
    (paths.data_dir / "compilers" / "sfpi-7.35.3" / ".verified").unlink()
    state = compiler.inspect(paths, env.binary)
    assert state.source == "private" and state.version is None and not state.ok
    assert compiler.ensure(paths, env.binary, ui=ui).safe


def test_when_the_pin_moves_the_new_release_replaces_the_old(
    bio_env, paths, ui, sfpi_archive, monkeypatch
):
    env = bio_env()
    monkeypatch.setenv(compiler.ARCHIVE_ENV, str(env.archive))
    compiler.ensure(paths, env.binary, ui=ui)

    newer, digest = sfpi_archive("7.40.0")
    env.needs("7.40.0", digest)
    stale = compiler.inspect(paths, env.binary)
    assert (stale.source, stale.required, stale.version) == ("private", "7.40.0", "7.35.3")
    monkeypatch.setenv(compiler.ARCHIVE_ENV, str(newer))

    state = compiler.ensure(paths, env.binary, ui=ui)

    assert (state.source, state.version) == ("private", "7.40.0")
    kept = sorted(p.name for p in (paths.data_dir / "compilers").glob("sfpi-*"))
    assert kept == ["sfpi-7.40.0"], "the old release is ~450 MB nobody needs"


def test_a_second_environment_does_not_evict_the_first_ones_compiler(
    bio_env, paths, ui, sfpi_archive, monkeypatch
):
    """Someone pointing tt at their own tt-bio (another ttnn, another compiler)
    must not delete the copy the managed tt-bio runs on."""
    managed = bio_env()
    monkeypatch.setenv(compiler.ARCHIVE_ENV, str(managed.archive))
    compiler.ensure(paths, managed.binary, ui=ui)

    theirs = bio_env(version="7.40.0", managed=False)
    monkeypatch.setenv(compiler.ARCHIVE_ENV, str(theirs.archive))
    assert compiler.ensure(paths, theirs.binary, ui=ui, explicit=True).version == "7.40.0"

    kept = sorted(p.name for p in (paths.data_dir / "compilers").glob("sfpi-*"))
    assert kept == ["sfpi-7.35.3", "sfpi-7.40.0"]
    assert compiler.inspect(paths, managed.binary).safe


def test_the_managed_tt_bio_does_not_evict_a_second_environments_compiler(
    bio_env, paths, ui, monkeypatch
):
    """The other order: the copy someone else's tt-bio compiles with is still in
    use when the managed one is set up, so it stays."""
    theirs = bio_env(version="7.40.0", managed=False)
    monkeypatch.setenv(compiler.ARCHIVE_ENV, str(theirs.archive))
    compiler.ensure(paths, theirs.binary, ui=ui, explicit=True)

    ours = bio_env()
    monkeypatch.setenv(compiler.ARCHIVE_ENV, str(ours.archive))
    assert compiler.ensure(paths, ours.binary, ui=ui).version == "7.35.3"

    kept = sorted(p.name for p in (paths.data_dir / "compilers").glob("sfpi-*"))
    assert kept == ["sfpi-7.35.3", "sfpi-7.40.0"]
    assert compiler.inspect(paths, theirs.binary).safe
    # Once their environment is gone, so is the reason to keep its compiler.
    shutil.rmtree(theirs.venv)
    (paths.data_dir / "compilers" / "sfpi-7.35.3" / ".verified").unlink()
    compiler.ensure(paths, ours.binary, ui=ui)
    kept = sorted(p.name for p in (paths.data_dir / "compilers").glob("sfpi-*"))
    assert kept == ["sfpi-7.35.3"]


def test_the_wheel_chooses_the_hash_and_a_weak_one_is_not_a_check(
    bio_env, paths, ui, seeded
):
    env = bio_env()
    seeded(env)
    env.needs("7.35.3", hashlib.md5(env.archive.read_bytes()).hexdigest(), hashtype="md5")
    with pytest.raises(TTError) as caught:
        compiler.ensure(paths, env.binary, ui=ui)
    assert caught.value.reason == "bio.compiler.no_build"

    env.needs("7.35.3", hashlib.sha512(env.archive.read_bytes()).hexdigest(), hashtype="sha512")
    assert compiler.ensure(paths, env.binary, ui=ui).safe


def test_a_host_with_no_build_is_told_so(bio_env, paths, ui, monkeypatch):
    env = bio_env()
    monkeypatch.setattr(compiler, "host_platform", lambda: ("riscv64", "debian"))
    with pytest.raises(TTError) as caught:
        compiler.ensure(paths, env.binary, ui=ui)
    assert caught.value.exit_code == ExitCode.UNSUPPORTED
    assert "riscv64" in caught.value.what

    monkeypatch.setattr(compiler, "host_platform", lambda: None)
    with pytest.raises(TTError) as caught:
        compiler.ensure(paths, env.binary, ui=ui)
    assert caught.value.exit_code == ExitCode.UNSUPPORTED
    assert compiler.DISTRO_ENV in caught.value.next_step, "there is a way to say which"


def test_an_archive_that_reaches_outside_itself_is_refused(
    bio_env, paths, ui, sfpi_archive, monkeypatch, tmp_path
):
    env = bio_env()
    evil, digest = sfpi_archive("7.35.3", members=[("../escaped", b"out")])
    env.needs("7.35.3", digest)
    monkeypatch.setenv(compiler.ARCHIVE_ENV, str(evil))

    with pytest.raises(TTError) as caught:
        compiler.ensure(paths, env.binary, ui=ui)

    assert caught.value.reason == "bio.compiler.bad_archive"
    assert "free space" not in caught.value.next_step, "the disk is not what is wrong"
    assert not list(paths.data_dir.rglob("escaped"))
    assert not env.link.exists() and not env.link.is_symlink()
    assert sorted(p.name for p in (paths.data_dir / "compilers").iterdir()) == [".lock"]


def test_an_archive_without_a_compiler_in_it_is_refused(
    bio_env, paths, ui, monkeypatch, tmp_path
):
    env = bio_env()
    (tmp_path / "empty" / "sfpi").mkdir(parents=True)
    hollow = tmp_path / "hollow.txz"
    with tarfile.open(hollow, "w:xz") as tar:
        tar.add(tmp_path / "empty" / "sfpi", arcname="sfpi")
    env.needs("7.35.3", hashlib.sha256(hollow.read_bytes()).hexdigest())
    monkeypatch.setenv(compiler.ARCHIVE_ENV, str(hollow))

    with pytest.raises(TTError) as caught:
        compiler.ensure(paths, env.binary, ui=ui)
    assert caught.value.reason == "bio.compiler.unexpected_layout"
    assert not (paths.data_dir / "compilers" / "sfpi-7.35.3").exists()


def test_an_environment_tt_cannot_write_to_is_reported(bio_env, paths, ui, seeded, monkeypatch):
    env = bio_env()
    seeded(env)

    def refuse(self, target, target_is_directory=False):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "symlink_to", refuse)
    with pytest.raises(TTError) as caught:
        compiler.ensure(paths, env.binary, ui=ui)
    assert caught.value.reason == "bio.compiler.link_failed"
    assert "Permission denied" in caught.value.why
    # The command to run as someone who may write there, whole and in order.
    copy = (paths.data_dir / "compilers" / "sfpi-7.35.3" / "sfpi").resolve()
    assert caught.value.next_step.endswith(f"ln -sfn {copy} {env.link}")
    assert not ui.milestones, "not in place until it is linked"


def test_an_unreadable_environment_is_left_alone(fake_bin, paths, ui):
    assert not compiler.ensure(paths, fake_bin / "tt-bio", ui=ui, explicit=True).known
    assert not (paths.data_dir / "compilers").exists()


# -- a compiler that works is never a reason to stop -------------------------------------
@pytest.mark.parametrize("obstacle", ["offline", "no route", "cannot link", "no build"])
def test_a_system_compiler_that_matches_is_used_when_tt_cannot_make_its_own(
    bio_env, paths, ui, sfpi_tree, monkeypatch, obstacle
):
    """Someone who ran `tt-bio install-deps` has the right release system-wide. tt
    wants its own copy so `tt update` cannot break the next fold, and failing to
    make one must not break this fold."""
    env = bio_env()
    _system(sfpi_tree, "7.35.3")
    offline = obstacle == "offline"
    if obstacle == "no route":

        def unreachable(url, dest, on_progress, **_kw):
            raise TTError("tt could not download", why="connection refused")

        monkeypatch.setattr(compiler, "_download", unreachable)
    elif obstacle == "cannot link":
        monkeypatch.setenv(compiler.ARCHIVE_ENV, str(env.archive))

        def refuse(self, target, target_is_directory=False):
            raise PermissionError(13, "Permission denied")

        monkeypatch.setattr(Path, "symlink_to", refuse)
    elif obstacle == "no build":
        monkeypatch.setattr(compiler, "host_platform", lambda: None)

    state = compiler.ensure(paths, env.binary, ui=ui, offline=offline)

    assert state.source == "system" and state.ok
    assert len(ui.notes) == 1
    assert ui.notes[0].startswith("Using the system SFPI 7.35.3 for this run")
    assert "`tt update` can change the system one" in ui.notes[0]
    assert "tt bio install-deps" in ui.notes[0]
    assert ".." not in ui.notes[0] and ")." not in ui.notes[0], "the reason reads as a sentence"
    assert not ui.milestones, "nothing is called in place that a run would not use"


def test_asked_for_by_name_a_failure_to_make_tts_copy_is_the_answer(
    bio_env, paths, ui, sfpi_tree
):
    """`tt bio install-deps` is the request for tt's own copy: falling back to the
    system one there would report a job done that was not."""
    env = bio_env()
    _system(sfpi_tree, "7.35.3")
    with pytest.raises(TTError) as caught:
        compiler.ensure(paths, env.binary, ui=ui, offline=True, explicit=True)
    assert caught.value.reason == "bio.compiler.offline_uncached"


def test_a_wrong_system_compiler_still_stops_the_run_when_tt_cannot_fix_it(
    bio_env, paths, ui, sfpi_tree
):
    env = bio_env()
    _system(sfpi_tree, "7.71.0")
    with pytest.raises(TTError) as caught:
        compiler.ensure(paths, env.binary, ui=ui, offline=True)
    assert caught.value.exit_code == ExitCode.OFFLINE
    assert not ui.notes


# -- a tt-bio tt did not install ---------------------------------------------------------
def test_someone_elses_environment_is_checked_but_not_changed(
    bio_env, paths, ui, seeded, sfpi_tree
):
    env = bio_env(managed=False)
    seeded(env)
    _system(sfpi_tree, "7.71.0")

    with pytest.raises(TTError) as caught:
        compiler.ensure(paths, env.binary, ui=ui)

    assert caught.value.reason == "bio.compiler.unmanaged_mismatch"
    assert "SFPI 7.35.3" in caught.value.what and "SFPI 7.71.0" in caught.value.what
    assert "tt bio install-deps" in caught.value.next_step
    assert not env.link.is_symlink() and not env.link.exists(), "nothing was linked into it"
    assert not (paths.data_dir / "compilers").exists(), "and nothing was fetched for it"


def test_someone_elses_environment_that_works_runs_as_it_is(
    bio_env, paths, ui, sfpi_tree, tmp_path
):
    env = bio_env(managed=False)
    _system(sfpi_tree, "7.35.3")
    assert compiler.ensure(paths, env.binary, ui=ui).source == "system"
    # A link they made, to a compiler that does not state its version: theirs to judge.
    theirs = sfpi_tree(tmp_path / "built-from-source", "7.35.3")
    (theirs / "README.md").unlink()
    env.link.symlink_to(theirs)
    state = compiler.ensure(paths, env.binary, ui=ui)
    assert state.source == "linked" and env.link.resolve() == theirs
    assert not ui.rows and not ui.notes


def test_install_deps_is_what_links_into_someone_elses_environment(
    bio_env, paths, ui, seeded, sfpi_tree, tmp_path
):
    env = bio_env(managed=False)
    seeded(env)
    theirs = sfpi_tree(tmp_path / "my-sfpi", "7.71.0")
    env.link.symlink_to(theirs)

    state = compiler.ensure(paths, env.binary, ui=ui, explicit=True)

    assert state.source == "private" and state.safe
    assert (theirs / "README.md").exists(), "what the old link pointed at is untouched"


def test_a_hand_made_link_in_tts_own_install_is_left_until_asked(
    bio_env, paths, ui, seeded, sfpi_tree, tmp_path
):
    env = bio_env()
    seeded(env)
    theirs = sfpi_tree(tmp_path / "built-from-source", "7.35.3")
    (theirs / "README.md").unlink()
    env.link.symlink_to(theirs)
    assert compiler.ensure(paths, env.binary, ui=ui).source == "linked"
    assert compiler.ensure(paths, env.binary, ui=ui, explicit=True).source == "private"


# -- repair --------------------------------------------------------------------------------
def test_what_a_dead_fetch_left_behind_is_swept_by_the_next_one(bio_env, paths, ui, seeded):
    """Staging and partial downloads of a run that was killed: half a gigabyte that
    nothing else would ever delete."""
    env = bio_env()
    seeded(env)
    home = paths.data_dir / "compilers"
    (home / ".sfpi-7.35.3.4242" / "sfpi").mkdir(parents=True)
    (home / ".sfpi-7.35.3.staging").mkdir()
    (home / ".sfpi-7.35.3.old").mkdir()
    (home / ".sfpi_7.35.3_x86_64_debian.txz.4242.part").write_bytes(b"x" * 1024)
    stale = env.ttnn / "runtime" / ".sfpi.new"
    stale.symlink_to(home / "nowhere")

    assert compiler.ensure(paths, env.binary, ui=ui).safe

    assert sorted(p.name for p in home.iterdir()) == [".lock", "sfpi-7.35.3"]
    assert sorted(p.name for p in (env.ttnn / "runtime").iterdir()) == ["hw", "sfpi"]


def test_install_deps_looks_the_copy_over_and_fetches_it_again_if_part_is_gone(
    bio_env, paths, ui, seeded
):
    """Marker and compiler binary present, the rest damaged: every run's quick check
    passes, every fold fails. The command that says "in place" has to look."""
    env = bio_env()
    seeded(env)
    compiler.ensure(paths, env.binary, ui=ui)
    home = paths.data_dir / "compilers" / "sfpi-7.35.3"
    (home / "sfpi" / "include" / "sfpi.h").unlink()
    assert compiler.inspect(paths, env.binary).safe, "the quick check cannot see it"
    assert not compiler.intact(home)

    assert compiler.ensure(paths, env.binary, ui=ui).safe
    assert len(ui.milestones) == 1, "a run does not pay for the walk"

    state = compiler.ensure(paths, env.binary, ui=ui, explicit=True)

    assert state.safe and compiler.intact(home)
    assert (home / "sfpi" / "include" / "sfpi.h").exists()
    assert len(ui.milestones) == 2
    assert (home / ".users").read_text().split() == [str(env.link)], "who uses it carries over"


def test_install_deps_on_a_whole_copy_changes_nothing_unless_forced(
    bio_env, paths, ui, seeded
):
    env = bio_env()
    seeded(env)
    compiler.ensure(paths, env.binary, ui=ui)
    assert compiler.ensure(paths, env.binary, ui=ui, explicit=True).safe
    assert len(ui.milestones) == 1
    assert compiler.ensure(paths, env.binary, ui=ui, explicit=True, force=True).safe
    assert len(ui.milestones) == 2


def test_an_empty_directory_where_the_link_goes_is_replaced(bio_env, paths, ui, seeded):
    env = bio_env()
    seeded(env)
    env.link.mkdir(parents=True)
    assert compiler.ensure(paths, env.binary, ui=ui).safe
    assert env.link.is_symlink()


def test_a_directory_of_someones_files_where_the_link_goes_is_not_deleted(
    bio_env, paths, ui, seeded
):
    env = bio_env()
    seeded(env)
    env.link.mkdir(parents=True)
    (env.link / "notes.txt").write_text("mine")
    with pytest.raises(TTError) as caught:
        compiler.ensure(paths, env.binary, ui=ui)
    assert caught.value.reason == "bio.compiler.link_failed"
    # `ln -sfn` would put the link inside that directory, so it is not what is offered.
    assert "ln -sfn" not in caught.value.next_step
    assert "Move it aside" in caught.value.next_step and str(env.link) in caught.value.next_step
    assert "tt tool" not in caught.value.next_step, "a command that does not exist"
    assert (env.link / "notes.txt").read_text() == "mine"
    assert not ui.milestones


def test_the_link_is_absolute_even_from_a_relative_data_directory(
    bio_env, ui, seeded, monkeypatch
):
    """TT_DATA_DIR=./state: a relative link target would be read from inside ttnn's
    runtime directory and point nowhere."""
    env = bio_env()
    seeded(env)
    absolute = get_paths()
    monkeypatch.chdir(absolute.data_dir.parent)
    relative = Paths(
        config_dir=Path(absolute.config_dir.name),
        data_dir=Path(absolute.data_dir.name),
        cache_dir=Path(absolute.cache_dir.name),
    )
    state = compiler.ensure(relative, env.binary, ui=ui)
    assert state.safe
    assert os.path.isabs(os.readlink(env.link))


def test_a_compiler_directory_tt_cannot_use_is_an_error_with_a_next_step(
    bio_env, paths, ui, seeded
):
    env = bio_env()
    seeded(env)
    (paths.data_dir / "compilers").write_text("a file where the directory goes")
    with pytest.raises(TTError) as caught:
        compiler.ensure(paths, env.binary, ui=ui)
    assert caught.value.reason == "bio.compiler.store_unusable"
    assert "tt bio install-deps" in caught.value.next_step


def test_a_seeded_archive_that_fails_its_hash_is_not_fetched_again_from_itself(
    bio_env, paths, ui, sfpi_archive, monkeypatch
):
    env = bio_env()
    other, _digest = sfpi_archive("7.35.3", members=[("sfpi/extra", b"x")])
    monkeypatch.setenv(compiler.ARCHIVE_ENV, str(other))
    with pytest.raises(TTError) as caught:
        compiler.ensure(paths, env.binary, ui=ui)
    assert compiler.ARCHIVE_ENV in caught.value.next_step
    assert "Replace that file" in caught.value.next_step
    assert ui.rows[0].labels[0].startswith("Unpacking"), "nothing is fetched from a local file"


# -- replacing a copy that a fold may be compiling from ------------------------------------
def test_while_a_copy_is_replaced_the_old_one_stays_whole_until_the_new_one_is(
    bio_env, paths, ui, seeded, monkeypatch
):
    """`tt bio install-deps --force` in one terminal, a fold in another."""
    env = bio_env()
    seeded(env)
    compiler.ensure(paths, env.binary, ui=ui)
    home = paths.data_dir / "compilers" / "sfpi-7.35.3"
    unpack = compiler._unpack
    whole_meanwhile: list[bool] = []

    def watched(archive, into):
        unpack(archive, into)
        whole_meanwhile.append(compiler.intact(home))

    monkeypatch.setattr(compiler, "_unpack", watched)
    renames: list[tuple[str, str]] = []
    rename = os.rename

    def recording(source, target):
        renames.append((Path(source).name, Path(target).name))
        rename(source, target)

    monkeypatch.setattr(compiler.os, "rename", recording)

    assert compiler.ensure(paths, env.binary, ui=ui, explicit=True, force=True).safe

    assert whole_meanwhile == [True], "the old copy was touched before the new one was ready"
    assert renames == [
        ("sfpi-7.35.3", ".sfpi-7.35.3.old"),
        (".sfpi-7.35.3.staging", "sfpi-7.35.3"),
    ], "swapped by rename, not deleted where it stood"
    assert compiler.intact(home)
    assert sorted(p.name for p in home.parent.iterdir()) == [".lock", "sfpi-7.35.3"]


def test_a_replacement_stopped_between_its_two_renames_puts_the_old_copy_back(
    bio_env, paths, ui, seeded, monkeypatch
):
    env = bio_env()
    seeded(env)
    compiler.ensure(paths, env.binary, ui=ui)
    home = paths.data_dir / "compilers" / "sfpi-7.35.3"
    rename = os.rename

    def interrupted(source, target):
        if Path(source).name.endswith(".staging"):
            raise KeyboardInterrupt  # Ctrl-C with the final name empty
        rename(source, target)

    monkeypatch.setattr(compiler.os, "rename", interrupted)
    with pytest.raises(KeyboardInterrupt):
        compiler.ensure(paths, env.binary, ui=ui, explicit=True, force=True)

    assert compiler.intact(home), "the old copy is back where the link points"
    assert compiler.inspect(paths, env.binary).safe


@pytest.mark.parametrize("left", ["staging", "old"])
def test_a_replacement_killed_between_its_two_renames_is_finished_by_the_next_run(
    bio_env, paths, ui, seeded, monkeypatch, left
):
    """Killed outright, nothing gets to tidy up: the final name is empty and a whole
    copy sits beside it under one of the two names a swap uses."""
    env = bio_env()
    seeded(env)
    compiler.ensure(paths, env.binary, ui=ui)
    monkeypatch.delenv(compiler.ARCHIVE_ENV)  # nothing to fetch from: recover or fail
    home = paths.data_dir / "compilers"
    os.rename(home / "sfpi-7.35.3", home / f".sfpi-7.35.3.{left}")
    assert compiler.inspect(paths, env.binary).source == "missing"

    state = compiler.ensure(paths, env.binary, ui=ui)

    assert state.safe and compiler.intact(home / "sfpi-7.35.3")
    assert len(ui.rows) == 1, "no second fetch"
    assert sorted(p.name for p in home.iterdir()) == [".lock", "sfpi-7.35.3"]


def test_a_copy_whose_delete_was_cut_short_no_longer_reads_as_whole(
    bio_env, paths, ui, seeded, monkeypatch
):
    """Deleted where it stood, the marker and the compiler binary outlive the headers
    for most of the delete, and every run would trust what is left."""
    env = bio_env()
    seeded(env)
    compiler.ensure(paths, env.binary, ui=ui)
    home = paths.data_dir / "compilers"

    def killed(path, ignore_errors=False):
        raise KeyboardInterrupt

    monkeypatch.setattr(compiler.shutil, "rmtree", killed)
    with pytest.raises(KeyboardInterrupt):
        compiler._retire(home, home / "sfpi-7.35.3")

    left = home / ".sfpi-7.35.3.old"
    assert compiler.has_compiler(left / "sfpi"), "the delete got nowhere"
    assert not compiler._whole(left), "and what it left is not taken for a copy"
    assert not (home / "sfpi-7.35.3").exists()


def test_a_marker_with_nothing_in_it_is_not_a_whole_copy(bio_env, paths, ui, seeded):
    """Nothing is synced before the rename, and the last file written is the first
    a power cut leaves empty."""
    env = bio_env()
    seeded(env)
    compiler.ensure(paths, env.binary, ui=ui)
    home = paths.data_dir / "compilers" / "sfpi-7.35.3"
    (home / ".verified").write_text("")
    assert compiler.inspect(paths, env.binary).version is None

    assert compiler.ensure(paths, env.binary, ui=ui).safe

    assert compiler.intact(home) and len(ui.milestones) == 2


def test_offline_a_refetch_is_not_described_as_a_copy_that_is_missing(
    bio_env, paths, ui, seeded, monkeypatch
):
    env = bio_env()
    seeded(env)
    compiler.ensure(paths, env.binary, ui=ui)
    monkeypatch.delenv(compiler.ARCHIVE_ENV)
    with pytest.raises(TTError) as caught:
        compiler.ensure(paths, env.binary, ui=ui, offline=True, explicit=True, force=True)
    assert caught.value.reason == "bio.compiler.offline_uncached"
    assert "again" in caught.value.what and "not on this machine" not in caught.value.what
    assert compiler.intact(paths.data_dir / "compilers" / "sfpi-7.35.3"), "the copy is untouched"


def test_install_deps_looks_a_copy_over_before_linking_an_environment_to_it(
    bio_env, paths, ui, seeded
):
    """The copy lost part of itself and this environment is not linked to it (tt-bio
    was reinstalled). Linking it and saying "in place" would be one more broken fold."""
    env = bio_env()
    seeded(env)
    compiler.ensure(paths, env.binary, ui=ui)
    home = paths.data_dir / "compilers" / "sfpi-7.35.3"
    (home / "sfpi" / "include" / "sfpi.h").unlink()
    env.link.unlink()

    state = compiler.ensure(paths, env.binary, ui=ui, explicit=True)

    assert state.safe and compiler.intact(home), "in one call, not two"
    assert len(ui.milestones) == 2


def test_install_deps_sweeps_what_a_killed_refetch_left_beside_a_whole_copy(
    bio_env, paths, ui, seeded
):
    env = bio_env()
    seeded(env)
    compiler.ensure(paths, env.binary, ui=ui)
    home = paths.data_dir / "compilers"
    (home / ".sfpi-7.35.3.staging" / "sfpi").mkdir(parents=True)
    (home / ".sfpi_7.35.3_x86_64_debian.txz.part").write_bytes(b"x" * 1024)
    (home / "notes.txt").write_text("not tt's")
    (home / ".mine").write_text("not tt's either")

    assert compiler.ensure(paths, env.binary, ui=ui).safe
    assert (home / ".sfpi-7.35.3.staging").exists(), "a run does not stop to tidy"

    assert compiler.ensure(paths, env.binary, ui=ui, explicit=True).safe

    left = sorted(p.name for p in home.iterdir())
    assert left == [".lock", ".mine", "notes.txt", "sfpi-7.35.3"]
    assert len(ui.milestones) == 1, "and nothing was fetched to do it"


def test_byte_code_caches_do_not_make_a_copy_look_damaged(bio_env, paths, ui, seeded):
    """The release ships gdb's pretty-printers as .py files; running that gdb once
    leaves `__pycache__` directories behind."""
    env = bio_env()
    seeded(env)
    compiler.ensure(paths, env.binary, ui=ui)
    home = paths.data_dir / "compilers" / "sfpi-7.35.3"
    cache = home / "sfpi" / "compiler" / "__pycache__"
    cache.mkdir()
    (cache / "printers.cpython-312.pyc").write_bytes(b"x" * 64)
    assert compiler.intact(home)


def test_a_python_without_lzma_is_named_as_the_reason(bio_env, paths, ui, seeded, monkeypatch):
    env = bio_env()
    seeded(env)

    def no_lzma(*args, **kw):
        raise tarfile.CompressionError("lzma module is not available")

    monkeypatch.setattr(compiler.tarfile, "open", no_lzma)
    with pytest.raises(TTError) as caught:
        compiler.ensure(paths, env.binary, ui=ui)
    assert caught.value.reason == "bio.compiler.bad_archive"
    assert "lzma" in caught.value.next_step and "free space" not in caught.value.next_step


def test_a_build_tt_is_told_to_fetch_that_sfpi_is_not_released_as_is_said(
    bio_env, paths, ui, seeded, monkeypatch
):
    env = bio_env()
    seeded(env)
    monkeypatch.setenv(compiler.DISTRO_ENV, "ubuntu")
    with pytest.raises(TTError) as caught:
        compiler.ensure(paths, env.binary, ui=ui)
    assert caught.value.exit_code == ExitCode.CONFIG
    assert "`ubuntu`" in caught.value.what and "`debian`" in caught.value.what


def test_with_no_live_row_the_fetch_is_announced_once(bio_env, paths, ui, seeded):
    """Piped into a log there is no live row, and a minute of silence looks hung."""
    env = bio_env()
    seeded(env)
    ui.live = False
    compiler.ensure(paths, env.binary, ui=ui)
    assert ui.notes == ["Unpacking the compiler tt-bio needs (SFPI 7.35.3)."]


# -- who uses a copy ---------------------------------------------------------------------
def test_a_link_made_by_hand_is_recorded_on_the_way_past_so_its_copy_is_kept(
    bio_env, paths, ui, sfpi_archive, monkeypatch
):
    """`ln -sfn` is tt's own advice for an environment it may not write to. A link
    made that way is invisible to the prune until something writes it down."""
    ours = bio_env()
    monkeypatch.setenv(compiler.ARCHIVE_ENV, str(ours.archive))
    compiler.ensure(paths, ours.binary, ui=ui)
    home = paths.data_dir / "compilers" / "sfpi-7.35.3"

    theirs = bio_env(managed=False)
    theirs.link.symlink_to(home / "sfpi")
    assert compiler.ensure(paths, theirs.binary, ui=ui).source == "private"
    assert (home / ".users").read_text().split() == [str(ours.link), str(theirs.link)]

    # tt's own tt-bio moves to another release. The old one is still someone's compiler.
    newer, digest = sfpi_archive("7.40.0")
    ours.needs("7.40.0", digest)
    monkeypatch.setenv(compiler.ARCHIVE_ENV, str(newer))
    compiler.ensure(paths, ours.binary, ui=ui)

    kept = sorted(p.name for p in (paths.data_dir / "compilers").glob("sfpi-*"))
    assert kept == ["sfpi-7.35.3", "sfpi-7.40.0"]
    assert compiler.inspect(paths, theirs.binary).safe


def test_the_record_of_who_uses_a_copy_is_replaced_whole_or_not_at_all(
    bio_env, paths, ui, seeded, monkeypatch
):
    env = bio_env()
    seeded(env)
    compiler.ensure(paths, env.binary, ui=ui)
    home = paths.data_dir / "compilers" / "sfpi-7.35.3"

    def full(source, target):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(compiler.os, "replace", full)
    compiler._write_users(home, [])

    assert (home / ".users").read_text().split() == [str(env.link)], "the old record stands"
    assert not (home / ".users.new").exists()


def test_a_record_that_is_not_text_stops_nothing(bio_env, paths, ui, seeded):
    env = bio_env()
    seeded(env)
    compiler.ensure(paths, env.binary, ui=ui)
    home = paths.data_dir / "compilers" / "sfpi-7.35.3"
    (home / ".users").write_bytes(b"\xff\xfe not utf-8\n")

    assert compiler.ensure(paths, env.binary, ui=ui).safe
    assert (home / ".users").read_text().split() == [str(env.link)], "and it is written afresh"
    (home / ".users").write_bytes(b"\xff\xfe not utf-8\n")
    assert compiler.ensure(paths, env.binary, ui=ui, explicit=True, force=True).safe


def test_only_what_is_named_like_a_copy_of_tts_is_pruned(
    bio_env, paths, ui, sfpi_archive, monkeypatch
):
    env = bio_env()
    monkeypatch.setenv(compiler.ARCHIVE_ENV, str(env.archive))
    home = paths.data_dir / "compilers"
    (home / "sfpi-notes").mkdir(parents=True)
    (home / "sfpi-notes" / "why.txt").write_text("someone parked this here")
    compiler.ensure(paths, env.binary, ui=ui)
    newer, digest = sfpi_archive("7.40.0")
    env.needs("7.40.0", digest)
    monkeypatch.setenv(compiler.ARCHIVE_ENV, str(newer))

    compiler.ensure(paths, env.binary, ui=ui)

    assert sorted(p.name for p in home.glob("sfpi-*")) == ["sfpi-7.40.0", "sfpi-notes"]


# -- a run that works is not held up for tt's own copy --------------------------------------
def test_a_fetch_nobody_asked_for_is_quick_and_is_not_tried_again_for_a_while(
    bio_env, paths, ui, sfpi_tree, monkeypatch
):
    """The system compiler matches and github.com is unreachable. The first fold
    finds that out, quickly; the ones after it do not find it out again."""
    env = bio_env()
    _system(sfpi_tree, "7.35.3")
    tried: list[bool] = []

    def unreachable(url, dest, on_progress, *, quick=False):
        tried.append(quick)
        raise TTError(
            "tt could not download the compiler tt-bio needs.",
            why=f"{url}: timed out",
            exit_code=ExitCode.OFFLINE,
            reason="bio.compiler.download_failed",
        )

    monkeypatch.setattr(compiler, "_download", unreachable)

    assert compiler.ensure(paths, env.binary, ui=ui).source == "system"
    assert tried == [True], "with the short timeout"
    assert len(ui.notes) == 1

    assert compiler.ensure(paths, env.binary, ui=ui).source == "system"
    assert tried == [True] and len(ui.notes) == 1, "neither tried nor said a second time"

    # Hours later it is worth another try.
    stamp = paths.data_dir / "compilers" / ".unasked-fetch-failed"
    long_ago = time.time() - 7 * 3600
    os.utime(stamp, (long_ago, long_ago))
    compiler.ensure(paths, env.binary, ui=ui)
    assert tried == [True, True] and len(ui.notes) == 2

    # Asked for by name, tt tries at once, with the patience owed to someone who asked.
    with pytest.raises(TTError):
        compiler.ensure(paths, env.binary, ui=ui, explicit=True)
    assert tried == [True, True, False]

    # And once it has worked there is nothing left to remember.
    monkeypatch.setenv(compiler.ARCHIVE_ENV, str(env.archive))
    assert compiler.ensure(paths, env.binary, ui=ui, explicit=True).safe
    assert not stamp.exists()


def test_offline_is_not_remembered_as_a_failed_try(bio_env, paths, ui, sfpi_tree, seeded):
    """Nothing was waited for, so there is nothing to spare the next run."""
    env = bio_env()
    _system(sfpi_tree, "7.35.3")
    assert compiler.ensure(paths, env.binary, ui=ui, offline=True).source == "system"
    seeded(env)
    assert compiler.ensure(paths, env.binary, ui=ui).source == "private"


@pytest.mark.parametrize(
    "error",
    [
        PermissionError(13, "Permission denied", "/somewhere"),
        ValueError("bad"),
        RuntimeError("loop"),
    ],
    ids=["os", "value", "runtime"],
)
def test_whatever_stops_tts_copy_the_system_compiler_that_works_is_used(
    bio_env, paths, ui, sfpi_tree, monkeypatch, error
):
    env = bio_env()
    _system(sfpi_tree, "7.35.3")

    def broken(*args, **kw):
        raise error

    monkeypatch.setattr(compiler, "_fetch", broken)
    state = compiler.ensure(paths, env.binary, ui=ui)
    assert state.source == "system" and state.ok
    assert ui.notes[0].startswith("Using the system SFPI 7.35.3 for this run")


def test_the_same_failure_stops_a_run_the_system_compiler_cannot_carry(
    bio_env, paths, ui, sfpi_tree, monkeypatch
):
    env = bio_env()
    _system(sfpi_tree, "7.71.0")

    def broken(*args, **kw):
        raise PermissionError(13, "Permission denied", "/somewhere")

    monkeypatch.setattr(compiler, "_fetch", broken)
    with pytest.raises(TTError) as caught:
        compiler.ensure(paths, env.binary, ui=ui)
    assert caught.value.reason == "bio.compiler.store_unusable"
    assert caught.value.why.count("/somewhere") == 1, "the path once"
    assert not ui.notes


def test_a_system_compiler_that_does_not_state_its_version_is_not_called_wrong(
    bio_env, paths, ui, sfpi_tree
):
    """A source build has no release README. In someone's own tt-bio the run goes
    ahead, with a line saying what tt could not check."""
    env = bio_env(managed=False)
    system = _system(sfpi_tree, "7.35.3")
    (system / "README.md").unlink()

    state = compiler.ensure(paths, env.binary, ui=ui)

    assert state.source == "system" and state.unverified and not state.ok
    assert len(ui.notes) == 1 and "does not state its version" in ui.notes[0]
    assert not (paths.data_dir / "compilers").exists(), "nothing is fetched for it unasked"


def test_tts_own_tt_bio_falls_back_to_a_system_compiler_with_no_stated_version(
    bio_env, paths, ui, sfpi_tree
):
    env = bio_env()
    system = _system(sfpi_tree, "7.35.3")
    (system / "README.md").unlink()
    # Reached through a link tt-bio's installer left, it is the same compiler.
    env.link.symlink_to(system)

    state = compiler.ensure(paths, env.binary, ui=ui, offline=True)

    assert state.source == "system" and state.unverified
    assert ui.notes[0].startswith(
        "Using the system compiler (it does not state its version) for this run"
    )


def test_ahead_of_a_run_a_failure_is_reported_not_fallen_back_from(
    bio_env, paths, ui, sfpi_tree
):
    """`tt update` and `preflight --download` are not in front of a run, so "using
    the system compiler for this run" would be about nothing."""
    env = bio_env()
    _system(sfpi_tree, "7.35.3")
    with pytest.raises(TTError) as caught:
        compiler.ensure(paths, env.binary, ui=ui, offline=True, ahead=True)
    assert caught.value.reason == "bio.compiler.offline_uncached"
    assert not ui.notes

    line = compiler.in_a_line(caught.value, compiler.inspect(paths, env.binary))
    assert "--offline forbids downloading it. " in line and ".." not in line
    assert line.endswith(
        "Until then folds use the system compiler, which `tt update` can change."
    )
    assert "Until then" not in compiler.in_a_line(caught.value)


def test_ahead_of_a_run_tt_changes_only_what_a_run_would(
    bio_env, paths, ui, seeded, sfpi_tree, tmp_path
):
    """Unlike `install-deps`, which is the user asking for tt's copy."""
    env = bio_env()
    seeded(env)
    theirs = sfpi_tree(tmp_path / "built-from-source", "7.35.3")
    (theirs / "README.md").unlink()
    env.link.symlink_to(theirs)
    assert compiler.ensure(paths, env.binary, ui=ui, ahead=True).source == "linked"
    assert env.link.resolve() == theirs


def test_the_check_can_be_switched_off_by_someone_trying_another_compiler(
    bio_env, paths, ui, sfpi_tree, monkeypatch
):
    env = bio_env(managed=False)
    _system(sfpi_tree, "7.71.0")
    monkeypatch.setenv(compiler.CHECK_ENV, "off")

    state = compiler.ensure(paths, env.binary, ui=ui)

    assert not state.known and state.required == "7.35.3"
    assert compiler.CHECK_ENV in state.why and compiler.CHECK_ENV in state.fix
    assert state.to_dict()["why"] == state.why
    assert not ui.notes and not ui.rows
    assert not (paths.data_dir / "compilers").exists()


# -- the lock, with a second process really holding it -----------------------------------
_HOLD_LOCK = (
    "import fcntl, sys, time\n"
    "handle = open(sys.argv[1], 'a+')\n"
    "fcntl.flock(handle.fileno(), fcntl.LOCK_EX)\n"
    "print('held', flush=True)\n"
    "time.sleep(float(sys.argv[2]))\n"
)

# Another tt run setting the compiler up for the tt-bio at argv[1]: it says when it
# has the lock and is unpacking, then waits for a line on stdin before it goes on.
_FETCH_SLOWLY = (
    "import contextlib, sys\n"
    "from tenstorrent.backends.bio import compiler\n"
    "from tenstorrent.config.paths import get_paths\n"
    "unpack = compiler._unpack\n"
    "def slow(archive, into):\n"
    "    print('unpacking', flush=True)\n"
    "    sys.stdin.readline()\n"
    "    unpack(archive, into)\n"
    "class Row:\n"
    "    def set(self, label): pass\n"
    "class Ui:\n"
    "    def note(self, *a, **kw): pass\n"
    "    def milestone(self, *a, **kw): pass\n"
    "    def activity(self, label): return contextlib.nullcontext(Row())\n"
    "compiler._unpack = slow\n"
    "compiler.host_platform = lambda: ('x86_64', 'debian')\n"
    "state = compiler.ensure(get_paths(), sys.argv[1], ui=Ui())\n"
    "print('done' if state.safe else 'failed', flush=True)\n"
)


def test_a_second_run_waits_for_the_first_ones_fetch_and_then_uses_it(bio_env, paths, ui):
    """Two first runs started together (one per card, say). The second has no
    archive and no network here, so the only compiler it can end up with is the
    one the first run fetched."""
    env = bio_env()
    first = subprocess.Popen(
        [sys.executable, "-c", _FETCH_SLOWLY, str(env.binary)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, compiler.ARCHIVE_ENV: str(env.archive)},
    )
    try:
        assert first.stdout.readline().strip() == "unpacking", "the first run has the lock"
        # Let it finish once this process is blocked on the lock, which is when the
        # note is printed.
        note = ui.note

        def note_and_release(text, **kw):
            note(text, **kw)
            first.stdin.write("go\n")
            first.stdin.flush()

        ui.note = note_and_release
        state = compiler.ensure(paths, env.binary, ui=ui)
        assert first.stdout.readline().strip() == "done"
    finally:
        first.stdin.close()
        first.wait(timeout=30)
        first.stdout.close()
    assert ui.notes == ["Another tt run is setting up the compiler; waiting for it to finish."]
    assert state.source == "private" and state.safe
    assert not ui.rows and not ui.milestones, "it fetched nothing itself"
    assert compiler.intact(paths.data_dir / "compilers" / "sfpi-7.35.3")


def test_a_run_that_works_does_not_queue_behind_another_ones_fetch(
    bio_env, paths, ui, sfpi_tree
):
    """The system compiler is the right release, so this fold can start now. Four
    runs started together must not wait on each other for a copy none of them needs
    in order to run."""
    env = bio_env()
    _system(sfpi_tree, "7.35.3")
    home = paths.data_dir / "compilers"
    home.mkdir(parents=True)
    holder = subprocess.Popen(
        [sys.executable, "-c", _HOLD_LOCK, str(home / ".lock"), "60"],
        stdout=subprocess.PIPE,
        text=True,
    )
    waiting = RecordingUi()
    try:
        assert holder.stdout.readline().strip() == "held"
        started = time.monotonic()
        state = compiler.ensure(paths, env.binary, ui=ui)
        waited = time.monotonic() - started
        # Asked for by name there is nothing to get on with, so that one does wait.
        # It is let through here by ending the holder once it says it is waiting.
        waiting.note = lambda text, **kw: (waiting.notes.append(text), holder.kill())
        with pytest.raises(TTError) as caught:
            compiler.ensure(paths, env.binary, ui=waiting, offline=True, explicit=True)
    finally:
        holder.kill()
        holder.wait(timeout=10)
        holder.stdout.close()
    assert state.source == "system" and state.ok
    assert waited < 20, "it waited for a lock held for a minute"
    assert not ui.notes and not ui.rows, "and had nothing to say about it"
    assert waiting.notes == ["Another tt run is setting up the compiler; waiting for it to finish."]
    assert caught.value.reason == "bio.compiler.offline_uncached", "its own answer, after the wait"


# -- the download itself, against a real (loopback) server ---------------------------------
@pytest.fixture
def release_server():
    """serve(status, body) -> url of a loopback server answering every GET that way.

    `location` adds the header a redirect carries, `claimed` a Content-Length that
    is not the body's, and `delay` seconds of silence before the answer.
    """
    servers: list[ThreadingHTTPServer] = []

    def serve(
        status: int,
        body: bytes = b"",
        *,
        location: str | None = None,
        claimed: int | None = None,
        delay: float = 0.0,
    ) -> str:
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                time.sleep(delay)
                self.send_response(status)
                if location:
                    self.send_header("Location", location)
                self.send_header("Content-Length", str(len(body) if claimed is None else claimed))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        servers.append(server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{server.server_address[1]}/sfpi.txz"

    yield serve
    for server in servers:
        server.shutdown()
        server.server_close()


def test_a_download_lands_whole_and_reports_its_progress(release_server, tmp_path):
    body = os.urandom(3 * 1024 * 1024 + 17)
    seen: list[tuple[int, int | None]] = []
    url = release_server(200, body)
    compiler._download(url, tmp_path / "out", lambda done, total: seen.append((done, total)))
    assert (tmp_path / "out").read_bytes() == body
    assert seen[-1] == (len(body), len(body))
    assert [done for done, _total in seen] == sorted(done for done, _total in seen)


def test_a_download_follows_the_redirect_every_github_release_answers_with(
    release_server, tmp_path
):
    """github.com answers a release download with a 302 to its object store. A
    download that did not follow it would save the redirect's empty body."""
    body = os.urandom(64 * 1024)
    there = release_server(200, body)
    here = release_server(302, location=there)
    compiler._download(here, tmp_path / "out", lambda done, total: None)
    assert (tmp_path / "out").read_bytes() == body


def test_a_download_that_stops_short_is_a_failed_download(release_server, tmp_path):
    url = release_server(200, b"x" * 1000, claimed=5000)
    with pytest.raises(TTError) as caught:
        compiler._download(url, tmp_path / "out", lambda done, total: None)
    assert caught.value.reason == "bio.compiler.download_failed"
    assert caught.value.exit_code == ExitCode.OFFLINE
    assert url in caught.value.next_step, "the file to fetch by other means is named"


def test_a_fetch_nobody_asked_for_does_not_wait_long_for_a_silent_server(
    release_server, tmp_path, monkeypatch
):
    monkeypatch.setattr(compiler, "_QUICK_TIMEOUT", (0.2, 0.2))
    url = release_server(200, b"late", delay=3.0)
    started = time.monotonic()
    with pytest.raises(TTError) as caught:
        compiler._download(url, tmp_path / "out", lambda done, total: None, quick=True)
    assert time.monotonic() - started < 2.5, "it sat out the server's silence"
    assert caught.value.reason == "bio.compiler.download_failed"


def test_a_release_the_server_refuses_is_not_called_a_network_problem(release_server, tmp_path):
    with pytest.raises(TTError) as caught:
        compiler._download(release_server(404), tmp_path / "out", lambda d, t: None)
    assert caught.value.reason == "bio.compiler.download_refused"
    assert caught.value.exit_code == ExitCode.TOOL_FAILED
    assert "answered 404" in caught.value.why
    assert "Check the network" not in caught.value.next_step
    assert "tt report issue" in caught.value.next_step


@pytest.mark.parametrize("status", [503, 429])
def test_a_server_having_a_bad_moment_is_worth_another_try_not_a_report(
    release_server, tmp_path, status
):
    with pytest.raises(TTError) as caught:
        compiler._download(release_server(status), tmp_path / "out", lambda d, t: None)
    assert caught.value.reason == "bio.compiler.download_refused"
    assert "again in a while" in caught.value.next_step
    assert "report" not in caught.value.next_step


def test_a_server_that_is_not_there_is_a_network_problem(tmp_path):
    import socket

    with socket.socket() as probe:  # a port nothing listens on
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with pytest.raises(TTError) as caught:
        compiler._download(f"http://127.0.0.1:{port}/sfpi.txz", tmp_path / "out", lambda d, t: None)
    assert caught.value.reason == "bio.compiler.download_failed"
    assert caught.value.exit_code == ExitCode.OFFLINE
    assert compiler.ARCHIVE_ENV in caught.value.next_step


def test_an_address_that_is_not_one_is_reported_not_raised(tmp_path):
    with pytest.raises(TTError) as caught:
        compiler._download("http://[not-an-address/sfpi.txz", tmp_path / "out", lambda d, t: None)
    assert caught.value.exit_code == ExitCode.OFFLINE


# -- the by-hand archive check (interpreters older than tarfile's own filters) ------------
def _archive_with(tmp_path: Path, *members: tarfile.TarInfo) -> Path:
    path = tmp_path / f"archive-{len(list(tmp_path.glob('archive-*')))}.txz"
    with tarfile.open(path, "w:xz") as tar:
        for member in members:
            tar.addfile(member, io.BytesIO(b"x" * member.size) if member.isfile() else None)
    return path


def _member(name: str, kind: bytes = tarfile.REGTYPE, linkname: str = "") -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.type = kind
    info.linkname = linkname
    info.size = 1 if kind == tarfile.REGTYPE else 0
    return info


@pytest.mark.parametrize(
    "member",
    [
        _member("sfpi/link", tarfile.SYMTYPE, "/etc/passwd"),
        _member("sfpi/up", tarfile.SYMTYPE, "../../outside"),
        _member("sfpi/device", tarfile.CHRTYPE),
        _member("sfpi/fifo", tarfile.FIFOTYPE),
        _member("../outside"),
        _member("/absolute"),
        _member("sfpi/hard", tarfile.LNKTYPE, "../../outside"),
    ],
    ids=lambda member: member.name,
)
def test_the_by_hand_check_refuses_what_a_compiler_release_never_contains(tmp_path, member):
    archive = _archive_with(tmp_path, _member("sfpi/ok"), member)
    with tarfile.open(archive, "r:xz") as tar, pytest.raises(tarfile.TarError):
        compiler._check_members(tar, tmp_path / "into")


def test_the_by_hand_check_refuses_anything_unpacked_through_a_link(tmp_path):
    """A link that stays inside is fine by itself. A file whose path runs through
    it lands wherever the link leads once both are unpacked."""
    archive = _archive_with(
        tmp_path, _member("sfpi/here", tarfile.SYMTYPE, "."), _member("sfpi/here/x")
    )
    with tarfile.open(archive, "r:xz") as tar:
        with pytest.raises(tarfile.TarError, match="through the link"):
            compiler._check_members(tar, tmp_path / "into")


@pytest.mark.filterwarnings("ignore::DeprecationWarning")  # the unfiltered extract, on purpose
def test_the_by_hand_path_unpacks_the_real_shape_links_included(tmp_path, monkeypatch):
    """The real release has 18 hard links. A link inside the tree is accepted, as
    tarfile's own filter accepts it, and set-id bits do not survive."""
    directory = tarfile.TarInfo("sfpi")
    directory.type = tarfile.DIRTYPE
    directory.mode = 0o755
    gcc = _member("sfpi/gcc")
    gxx = _member("sfpi/g++", tarfile.LNKTYPE, "sfpi/gcc")
    gcc.mode = gxx.mode = 0o6755  # two names of one file carry one mode
    archive = _archive_with(
        tmp_path, directory, gcc, gxx, _member("sfpi/cc", tarfile.SYMTYPE, "gcc")
    )
    # Asked through the module, not by deleting tarfile's attribute: newer Pythons
    # use that attribute inside `extractall` whether or not a filter is passed.
    monkeypatch.setattr(compiler, "_has_data_filter", lambda: False)

    compiler._unpack(archive, tmp_path / "out")

    out = tmp_path / "out" / "sfpi"
    assert os.stat(out / "g++").st_nlink == 2
    assert os.readlink(out / "cc") == "gcc"
    assert os.stat(out / "gcc").st_mode & 0o7777 == 0o755


def test_tarfiles_own_filter_takes_the_same_shape(tmp_path):
    """The path every supported Python takes today, with a hard link in the archive."""
    if not compiler._has_data_filter():
        pytest.skip("this Python's tarfile has no extraction filters")
    archive = _archive_with(
        tmp_path,
        _member("sfpi/gcc"),
        _member("sfpi/g++", tarfile.LNKTYPE, "sfpi/gcc"),
        _member("sfpi/cc", tarfile.SYMTYPE, "gcc"),
    )
    compiler._unpack(archive, tmp_path / "out")
    assert os.stat(tmp_path / "out" / "sfpi" / "g++").st_nlink == 2
    assert os.readlink(tmp_path / "out" / "sfpi" / "cc") == "gcc"
