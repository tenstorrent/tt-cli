# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

import hashlib
import json
import os
from pathlib import Path

import pytest

from tenstorrent.config.paths import get_paths
from tenstorrent.errors import ExitCode, TTError
from tenstorrent.tools import installers
from tenstorrent.tools.installers import ScriptInstaller, UvToolInstaller, _pinned
from tenstorrent.tools.manifest import ToolSpec
from tenstorrent.tools.runner import Runner


@pytest.fixture
def paths(isolated_dirs):
    return get_paths()


@pytest.fixture
def fake_uv(fake_bin, tmp_path, monkeypatch):
    log = tmp_path / "uv-argv.jsonl"
    monkeypatch.setenv("TT_UV_BIN", str(fake_bin / "uv"))
    monkeypatch.setenv("FAKE_UV_LOG", str(log))
    return log


SMI_SPEC = ToolSpec(
    name="tt-smi", kind="uv-tool", golden_version="5.3.0", package="tt-smi", python="3.10"
)


def test_uv_tool_installer_invokes_uv_exactly(paths, fake_uv):
    installer = UvToolInstaller(paths, Runner(sudo_command=""))
    result = installer.install(SMI_SPEC)
    argv = json.loads(fake_uv.read_text().splitlines()[0])
    assert argv == ["tool", "install", "tt-smi==5.3.0", "--force", "--python", "3.10"]
    assert result.path == paths.tool_bin_dir / "tt-smi"
    assert result.path.exists()
    assert result.version == "5.3.0"


GIT_SPEC = ToolSpec(
    name="tt-model",
    kind="uv-tool",
    golden_version="019abcb143d369450436c2778b9b40267d1e6903",
    package="tt-model",
    repo="https://github.com/tenstorrent/tt-model-manager",
    python="3.10",
)


def test_uv_tool_installer_installs_a_git_source(paths, fake_uv):
    """A uv-tool with a `repo` installs from a PEP 508 direct reference at the ref,
    for tools not yet on PyPI. The recorded version stays the ref, so bumping the
    pin still reinstalls through registry.ensure()."""
    installer = UvToolInstaller(paths, Runner(sudo_command=""))
    result = installer.install(GIT_SPEC)
    argv = json.loads(fake_uv.read_text().splitlines()[0])
    assert argv == [
        "tool",
        "install",
        "tt-model @ git+https://github.com/tenstorrent/tt-model-manager"
        "@019abcb143d369450436c2778b9b40267d1e6903",
        "--force",
        "--python",
        "3.10",
    ]
    assert result.path == paths.tool_bin_dir / "tt-model"
    assert result.path.exists()
    assert result.version == "019abcb143d369450436c2778b9b40267d1e6903"


def test_uv_tool_installer_offline_flag(paths, fake_uv):
    installer = UvToolInstaller(paths, Runner(sudo_command=""))
    installer.install(SMI_SPEC, offline=True)
    argv = json.loads(fake_uv.read_text().splitlines()[0])
    assert "--offline" in argv


def test_uv_tool_installer_failure_is_tool_failed(paths, fake_uv, monkeypatch):
    monkeypatch.setenv("FAKE_UV_FAIL", "1")
    installer = UvToolInstaller(paths, Runner(sudo_command=""))
    with pytest.raises(TTError) as exc:
        installer.install(SMI_SPEC)
    assert exc.value.exit_code == ExitCode.TOOL_FAILED


def test_uv_tool_installer_installs_from_the_tools_own_uv_cache(paths, fake_uv):
    """#177 review: from uv's shared cache, a tool's venv is hardlinks into it, and
    removing the tool freed almost nothing. Each tool gets a cache of tt's own."""
    installer = UvToolInstaller(paths, Runner(sudo_command=""))
    installer.install(SMI_SPEC)
    cache = paths.tool_uv_cache("tt-smi")
    assert cache.parent.parent == paths.data_dir  # beside tools_dir: one filesystem
    package = paths.tools_dir / "tt-smi" / "lib" / "package.bin"
    assert package.samefile(cache / "archive-v0" / "tt-smi" / "package.bin")


def test_uv_tool_installer_offline_failure_is_a_short_offline_error(paths, fake_uv, monkeypatch):
    """#177: offline with nothing cached, uv's own box ("Remote Git fetches are not
    allowed…") was the whole message, exit 5. It is tt's usual offline error now."""
    monkeypatch.setenv("FAKE_UV_FAIL", "offline")
    installer = UvToolInstaller(paths, Runner(sudo_command=""))
    with pytest.raises(TTError) as exc:
        installer.install(GIT_SPEC, offline=True)
    err = exc.value
    assert err.exit_code == ExitCode.OFFLINE
    assert err.what == "tt-model is not installed here, and --offline forbids downloading it."
    assert "without --offline" in err.next_step
    assert err.reason == "tool.offline_not_cached"
    assert err.details["tool"] == "tt-model"
    assert "Remote Git fetches" not in f"{err.what} {err.why} {err.next_step}"


def _script_spec(blob: bytes, sha_ok: bool = True) -> ToolSpec:
    digest = hashlib.sha256(blob).hexdigest() if sha_ok else "0" * 64
    return ToolSpec(
        name="tt-installer",
        kind="script",
        golden_version="3.2.0",
        url="https://example.invalid/install.sh",
        sha256=digest,
    )


def test_script_installer_downloads_verifies_and_marks_executable(paths):
    blob = b"#!/bin/sh\necho install\n"
    installer = ScriptInstaller(paths, fetch_fn=lambda url: blob)
    result = installer.install(_script_spec(blob))
    assert result.path.read_bytes() == blob
    assert result.path.stat().st_mode & 0o100  # owner-executable


def test_script_installer_checksum_mismatch_refuses(paths):
    blob = b"#!/bin/sh\nevil\n"
    installer = ScriptInstaller(paths, fetch_fn=lambda url: blob)
    with pytest.raises(TTError) as exc:
        installer.install(_script_spec(blob, sha_ok=False))
    assert exc.value.exit_code == ExitCode.TOOL_FAILED
    assert "Checksum mismatch" in exc.value.what
    assert not installer.script_path(_script_spec(blob, sha_ok=False)).exists()


def test_script_installer_offline_without_cache(paths):
    installer = ScriptInstaller(paths, fetch_fn=lambda url: b"x")
    with pytest.raises(TTError) as exc:
        installer.install(_script_spec(b"x"), offline=True)
    assert exc.value.exit_code == ExitCode.OFFLINE
    assert "Pre-seed" in exc.value.next_step


def test_script_installer_uses_cached_copy(paths):
    calls = []

    def fetch(url):
        calls.append(url)
        return b"#!/bin/sh\n"

    installer = ScriptInstaller(paths, fetch_fn=fetch)
    spec = ToolSpec(
        name="tt-installer", kind="script", golden_version="3.2.0",
        url="https://example.invalid/install.sh",
    )
    installer.install(spec)
    installer.install(spec)  # second call: cache hit
    installer.install(spec, offline=True)  # offline works once cached
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("spec", "said"),
    [
        (ToolSpec("tt-studio", "uv-tool", "2.13.1", package="tt-studio"), "tt-studio 2.13.1"),
        (ToolSpec("tt-smi", "uv-tool", "3.0.30"), "tt-smi 3.0.30"),
        # An extra is not another distribution.
        (ToolSpec("tt-bio", "uv-tool", "0.49.0", package="tt-bio[tenstorrent]"), "tt-bio 0.49.0"),
        # The pin is jupyter-core's: there is no JupyterLab 5.9.1.
        (
            ToolSpec("jupyterlab", "uv-tool", "5.9.1", package="jupyter-core"),
            "jupyterlab (jupyter-core 5.9.1)",
        ),
    ],
)
def test_the_install_row_names_the_distribution_the_pin_is_for(spec, said):
    assert _pinned(spec) == said


# -- an install over an installed version -----------------------------------------------
ROBOTICS_SPEC = ToolSpec(
    name="tt-robotics",
    kind="uv-tool",
    golden_version="dfcacc2b25b5626e3d309183a75cc395f768364e",
    package="tt-robotics[robot]",
    bin="tt-robotics",
    repo="https://github.com/jashansinghTT/tacit",
    python="3.12",
)

STREAMS = Path(__file__).resolve().parents[1] / "fixtures" / "streams"


def _installed(paths, name="tt-robotics"):
    """A uv tool laid out as uv leaves it (venv, receipt, a link in the bin dir), with
    a marker that only the version installed before the test has."""
    venv = paths.tools_dir / name
    entry = venv / "bin" / name
    entry.parent.mkdir(parents=True)
    entry.write_text(f"#!/bin/sh\necho old {name}\n")
    entry.chmod(0o755)
    (venv / "uv-receipt.toml").write_text("[tool]\n")
    (venv / "old-version").write_text("ed50ee3\n")
    paths.tool_bin_dir.mkdir(parents=True, exist_ok=True)
    (paths.tool_bin_dir / name).symlink_to(entry)
    return venv


def _leftovers(paths):
    return sorted(p.name for p in paths.tools_dir.iterdir() if p.name.endswith(".previous"))


@pytest.mark.parametrize("offline", [False, True])
def test_a_failed_build_keeps_the_installed_version(paths, fake_uv, monkeypatch, offline):
    """e2e-new-2: TT-Robotics' pin moved to a commit without web/dist. uv's --force
    deleted the installed venv and its executable before the build failed, so the
    working install was gone and tt's record still named it. It stays now."""
    venv = _installed(paths)
    monkeypatch.setenv("FAKE_UV_FAIL", "build")
    with pytest.raises(TTError) as exc:
        UvToolInstaller(paths, Runner(sudo_command="")).install(ROBOTICS_SPEC, offline=offline)
    # A build that fails is that build's error, offline too: nothing was missing.
    assert exc.value.exit_code == ExitCode.TOOL_FAILED
    assert exc.value.reason != "tool.offline_not_cached"
    assert "web/dist is missing" in exc.value.why
    argv = json.loads(fake_uv.read_text().splitlines()[0])
    assert "--force" in argv  # the fake deletes what is there, as uv does
    assert (venv / "old-version").read_text() == "ed50ee3\n"
    link = paths.tool_bin_dir / "tt-robotics"
    assert link.resolve() == (venv / "bin" / "tt-robotics").resolve()
    assert link.read_text() == "#!/bin/sh\necho old tt-robotics\n"
    assert _leftovers(paths) == []


def test_a_failed_first_install_leaves_nothing_behind(paths, fake_uv, monkeypatch):
    monkeypatch.setenv("FAKE_UV_FAIL", "build")
    with pytest.raises(TTError):
        UvToolInstaller(paths, Runner(sudo_command="")).install(ROBOTICS_SPEC)
    assert list(paths.tools_dir.iterdir()) == []
    assert not os.path.lexists(paths.tool_bin_dir / "tt-robotics")


def test_an_upgrade_that_installs_drops_the_version_set_aside(paths, fake_uv):
    venv = _installed(paths)
    result = UvToolInstaller(paths, Runner(sudo_command="")).install(ROBOTICS_SPEC)
    assert result.path == paths.tool_bin_dir / "tt-robotics"
    assert result.path.read_text() == "#!/bin/sh\necho fake tt-robotics\n"
    assert not (venv / "old-version").exists()
    assert (venv / "uv-receipt.toml").is_file()
    assert _leftovers(paths) == []


def test_an_interrupted_upgrade_puts_the_installed_version_back(paths, monkeypatch):
    """Ctrl-C during the minutes TT-Robotics takes to install: the venv uv had begun
    goes, the one that worked comes back, its executable with it."""
    venv = _installed(paths)
    link = paths.tool_bin_dir / "tt-robotics"

    def interrupted(runner, ui, argv, **kwargs):
        assert not (venv / "old-version").exists()  # set aside while uv works
        (venv / "bin").mkdir(parents=True)  # what uv had written so far
        link.unlink()
        raise KeyboardInterrupt

    monkeypatch.setattr("tenstorrent.tools.installers.run_streamed", interrupted)
    with pytest.raises(KeyboardInterrupt):
        UvToolInstaller(paths, Runner(sudo_command=""), uv_bin="uv").install(ROBOTICS_SPEC)
    assert (venv / "old-version").read_text() == "ed50ee3\n"
    assert link.read_text() == "#!/bin/sh\necho old tt-robotics\n"
    assert _leftovers(paths) == []


@pytest.mark.parametrize(
    ("left", "kept"),
    [
        ("nothing", True),  # killed before uv made the new venv
        ("partial", True),  # killed while uv was writing it: no receipt yet
        ("complete", False),  # killed after uv finished, before the old one went
    ],
)
def test_what_a_killed_install_left_is_settled_by_the_next(paths, fake_uv, monkeypatch, left, kept):
    venv = _installed(paths)
    aside = installers.SetAside.kept_path(venv)
    venv.rename(aside)
    if left != "nothing":
        (venv / "bin").mkdir(parents=True)
        (venv / "new-version").write_text("dfcacc2\n")
    if left == "complete":
        (venv / "uv-receipt.toml").write_text("[tool]\n")
    installers.SetAside.recover(venv)
    assert not aside.exists()
    assert (venv / "old-version").exists() is kept
    assert (venv / "new-version").exists() is not kept

    # And an install that fails afterwards still keeps what was there.
    monkeypatch.setenv("FAKE_UV_FAIL", "build")
    with pytest.raises(TTError):
        UvToolInstaller(paths, Runner(sudo_command="")).install(ROBOTICS_SPEC)
    assert (venv / "old-version").exists() is kept
    assert _leftovers(paths) == []


@pytest.mark.parametrize(
    ("capture", "needed"),
    [
        ("uv_tool_install_offline_git.txt", True),
        ("uv_tool_install_offline_registry.txt", True),
        ("uv_tool_install_offline_url.txt", True),
        ("uv_tool_install_build_failed.txt", False),
    ],
)
def test_only_uvs_own_words_for_a_missing_download_make_an_offline_error(capture, needed):
    output = (STREAMS / capture).read_text()
    tail = "\n".join([line for line in output.splitlines() if line.strip()][-8:])  # TTError.why
    assert installers.uv_needed_network(output) is needed
    assert installers.uv_needed_network(tail) is needed


@pytest.mark.parametrize(
    ("package", "directory"),
    [("tt-robotics[robot]", "tt-robotics"), ("tt-smi", "tt-smi"), ("Tt_Model.x", "tt-model-x")],
)
def test_the_venv_directory_uv_gives_a_package(package, directory):
    assert installers.uv_tool_dir_name(package) == directory


def test_an_offline_miss_is_read_from_uvs_whole_output(paths, tmp_path, monkeypatch):
    """The error's why is uv's last 8 lines; hints after uv's cause (one per package
    that pulled the missing one in) can push the cause out of them. The run's log has
    all of it."""
    log = tmp_path / "uv.log"
    cause = (STREAMS / "uv_tool_install_offline_url.txt").read_text()
    hints = "".join(f"hint: `dep{i}` was included because `tt-robotics` depends on it\n" for i in range(9))
    log.write_text(cause + hints)

    def failed(runner, ui, argv, **kwargs):
        raise TTError(
            "uv (installing tt-robotics) exited with status 1.",
            why=hints.strip(),
            exit_code=ExitCode.TOOL_FAILED,
            details={"tool": "uv (installing tt-robotics)", "log_path": str(log)},
        )

    monkeypatch.setattr("tenstorrent.tools.installers.run_streamed", failed)
    installer = UvToolInstaller(paths, Runner(sudo_command=""), uv_bin="uv")
    with pytest.raises(TTError) as exc:
        installer.install(ROBOTICS_SPEC, offline=True)
    assert exc.value.reason == "tool.offline_not_cached"
    assert exc.value.details["log_path"] == str(log)
