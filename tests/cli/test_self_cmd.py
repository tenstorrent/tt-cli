# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

import json

import pytest

from tenstorrent.cli import app
from tenstorrent.config.paths import get_paths
from tenstorrent.errors import ExitCode
from tenstorrent.tools.state import ToolState
from tenstorrent.ui.format import fmt_bytes


def test_self_tools_json(runner):
    result = runner.invoke(app, ["self", "tools", "--json"])
    assert result.exit_code == 0
    data = json.loads(result.output)
    names = {t["name"] for t in data["tools"]}
    assert {"tt-smi", "tt-flash", "tt-installer", "tt-inference-server"} <= names
    smi = next(t for t in data["tools"] if t["name"] == "tt-smi")
    assert smi["source"] == "missing"
    assert smi["golden_version"]


def test_self_tools_human_table(runner):
    result = runner.invoke(app, ["self", "tools"])
    assert result.exit_code == 0
    assert "tt-smi" in result.output


def test_self_is_listed_in_help(runner):
    result = runner.invoke(app, ["--help"])
    assert "self" in result.output
    assert "update" in runner.invoke(app, ["self", "--help"]).output


# -- tt self remove-tool --------------------------------------------------------------------


@pytest.fixture
def installed_robotics(runner, uv_bin, model_manager_bin, monkeypatch):
    """TT-Robotics installed by tt (the fake uv lays it out as uv does)."""
    def handed_over(*args):
        raise SystemExit(0)  # `tt robotics` ends in exec; never replace pytest

    monkeypatch.setattr("tenstorrent.tools.runner.os.execvpe", handed_over)
    assert runner.invoke(app, ["robotics", "--version"]).exit_code == 0
    paths = get_paths()
    assert (paths.tools_dir / "tt-robotics").is_dir()
    return paths


def _uv_calls(log):
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


# What the fake uv's package takes: one file in the tool's uv cache, hardlinked into its venv.
FAKE_PACKAGE_BYTES = 256 * 1024


@pytest.mark.fakes_only
def test_remove_tool_frees_what_tt_installed(runner, installed_robotics, uv_bin):
    """Nate #16: `tt update` knew TT-Robotics, but nothing removed it. And the space
    has to come back: uv hardlinks a venv's files from its cache, so tt installs a
    tool from a cache of its own and removes that too (#177 review: deleting the
    venv alone freed 2 MiB of a reported 1.9 GB)."""
    paths = installed_robotics
    cache = paths.tool_uv_cache("tt-robotics")
    package = paths.tools_dir / "tt-robotics" / "lib" / "package.bin"
    assert package.stat().st_nlink == 2  # the venv's copy is the cache's file
    result = runner.invoke(app, ["self", "remove-tool", "tt-robotics", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["removed"] is True and data["tool"] == "tt-robotics"
    assert data["cache"] == str(cache)
    assert data["freed_bytes"] >= FAKE_PACKAGE_BYTES and data["kept_bytes"] == 0
    assert _uv_calls(uv_bin)[-1] == ["tool", "uninstall", "tt-robotics"]
    assert not (paths.tools_dir / "tt-robotics").exists()
    assert not (paths.tool_bin_dir / "tt-robotics").exists()
    assert not cache.exists()
    assert ToolState(paths).get("tt-robotics") is None

    # Gone: `tt update` lists it as optional again, and a second removal is a no-op.
    result = runner.invoke(app, ["self", "remove-tool", "tt-robotics"])
    assert result.exit_code == 0, result.output
    assert "nothing to remove" in result.output


@pytest.mark.fakes_only
def test_remove_tool_also_removes_what_a_killed_install_set_aside(
    runner, installed_robotics, uv_bin
):
    """An install sets the installed venv aside until the new one is in; a tt killed
    in between leaves it there, and removing the tool takes it too."""
    paths = installed_robotics
    aside = paths.tools_dir / ".tt-robotics.previous"
    (aside / "bin").mkdir(parents=True)
    result = runner.invoke(app, ["self", "remove-tool", "tt-robotics"])
    assert result.exit_code == 0, result.output
    assert not aside.exists()
    assert not (paths.tools_dir / "tt-robotics").exists()


@pytest.mark.fakes_only
def test_remove_tool_says_what_stays_in_uvs_own_cache(
    runner, installed_robotics, uv_bin, tmp_path
):
    """A tool an older tt installed from uv's own cache: deleting it frees only what
    nothing else links, and the rest is said to stay, with how to reclaim it, rather
    than counted as freed."""
    paths = installed_robotics
    uv_own_cache = tmp_path / "home-cache-uv"
    paths.tool_uv_cache("tt-robotics").rename(uv_own_cache)  # as an older tt left it
    result = runner.invoke(app, ["self", "remove-tool", "tt-robotics", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["removed"] is True and data["cache"] is None
    assert data["kept_bytes"] >= FAKE_PACKAGE_BYTES > data["freed_bytes"]
    assert (uv_own_cache / "archive-v0" / "tt-robotics" / "package.bin").exists()

    runner.invoke(app, ["robotics", "--version"])  # installed again
    paths.tool_uv_cache("tt-robotics").rename(tmp_path / "home-cache-uv-2")
    result = runner.invoke(app, ["self", "remove-tool", "tt-robotics"])
    assert result.exit_code == 0, result.output
    text = " ".join(result.output.split())
    assert text.startswith("Removed tt-robotics ")
    assert "stays on disk: uv's own cache holds the same files" in text
    assert "`uv cache clean` empties it" in text


@pytest.mark.fakes_only
def test_remove_tool_dry_run_removes_nothing(runner, installed_robotics, uv_bin):
    result = runner.invoke(app, ["self", "remove-tool", "tt-robotics", "--dry-run", "--json"])
    assert result.exit_code == 0, result.output
    freed = json.loads(result.output)["freed_bytes"]
    assert freed >= FAKE_PACKAGE_BYTES
    result = runner.invoke(app, ["self", "remove-tool", "tt-robotics", "--dry-run"])
    assert result.exit_code == 0, result.output
    text = " ".join(result.output.split())
    assert text.startswith("Would remove tt-robotics ")
    assert text.endswith(f", freeing {fmt_bytes(freed)}.")
    assert not [c for c in _uv_calls(uv_bin) if c[:2] == ["tool", "uninstall"]]
    assert (installed_robotics.tools_dir / "tt-robotics").is_dir()
    assert installed_robotics.tool_uv_cache("tt-robotics").is_dir()


@pytest.mark.fakes_only
def test_remove_tool_removes_the_cache_an_unfinished_install_left(runner, uv_bin):
    """A first install stopped halfway leaves its downloads in the tool's uv cache,
    with nothing installed: removing the tool frees that too."""
    cache = get_paths().tool_uv_cache("tt-robotics")
    (cache / "archive-v0").mkdir(parents=True)
    (cache / "archive-v0" / "part.bin").write_bytes(b"\0" * FAKE_PACKAGE_BYTES)
    result = runner.invoke(app, ["self", "remove-tool", "tt-robotics", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["installed"] is False and data["removed"] is True
    assert data["freed_bytes"] >= FAKE_PACKAGE_BYTES
    assert not cache.exists()
    assert not [c for c in _uv_calls(uv_bin) if c[:2] == ["tool", "uninstall"]]


@pytest.mark.fakes_only
def test_remove_tool_leaves_a_running_tool_in_place(
    runner, installed_robotics, uv_bin, running_from_venv
):
    proc = running_from_venv(installed_robotics.tools_dir / "tt-robotics")
    result = runner.invoke(app, ["self", "remove-tool", "tt-robotics"])
    assert result.exit_code == ExitCode.ERROR, result.output
    assert f"tt-robotics is in use (pid {proc.pid}" in result.output
    assert (installed_robotics.tools_dir / "tt-robotics").is_dir()
    assert not [c for c in _uv_calls(uv_bin) if c[:2] == ["tool", "uninstall"]]


def test_remove_tool_of_a_tool_never_installed_is_a_no_op(runner):
    result = runner.invoke(app, ["self", "remove-tool", "tt-robotics"])
    assert result.exit_code == 0, result.output
    assert "nothing to remove" in result.output


@pytest.mark.parametrize(
    ("name", "code"),
    [("not-a-tool", ExitCode.CONFIG), ("tt-inference-server", ExitCode.UNSUPPORTED)],
)
def test_remove_tool_refuses_what_it_cannot_remove(runner, name, code):
    result = runner.invoke(app, ["self", "remove-tool", name])
    assert result.exit_code == code, result.output
