# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""TT Studio's server as a step of `tt update` (backends/studio_server.py): an installed
Studio is kept at the pinned release, never installed fresh and never moved backwards."""

import dataclasses
import hashlib
import io
import tarfile
from pathlib import Path

import pytest

from tenstorrent.backends import studio_server
from tenstorrent.backends.installer import InstallerBackend
from tenstorrent.config.paths import get_paths
from tenstorrent.config.store import ConfigStore
from tenstorrent.errors import TTError
from tenstorrent.output import OutputManager
from tenstorrent.tools.registry import ToolRegistry


class RecordingRunner:
    def __init__(self):
        self.streamed = []

    def stream(self, argv, *, tool=None, cwd=None):
        self.streamed.append((list(argv), tool, cwd))
        return 0


def bundle(files: dict[str, str], top: str = "tt-studio2-2.0.0-alpha.60") -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(f"{top}/{name}" if top else name)
            info.size = len(data)
            info.mode = 0o755
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def env_file(tmp_path: Path, version: str | None) -> Path:
    path = tmp_path / f"studio-{version}.env"
    if version is not None:
        path.write_text(f"STUDIO2_PUBLIC_HOST=10.0.0.5\nSTUDIO2_VERSION={version}\nSTUDIO2_ENROLL_PORT=8443\n")
    return path


# -- what is installed, and what tt update does about it -------------------------------


def test_installed_version_reads_studio_env(tmp_path):
    assert studio_server.installed_version(env_file(tmp_path, "2.0.0-alpha.59")) == "2.0.0-alpha.59"
    assert studio_server.installed_version(env_file(tmp_path, None)) is None  # no file
    (tmp_path / "other.env").write_text("STUDIO2_PUBLIC_HOST=x\n")
    assert studio_server.installed_version(tmp_path / "other.env") is None


@pytest.mark.parametrize(
    ("installed", "pinned", "action"),
    [
        (None, "2.0.0-alpha.60", "not installed"),  # never installs Studio fresh
        ("2.0.0-alpha.59", "2.0.0-alpha.60", "upgrade"),
        ("2.0.0-alpha.60", "2.0.0-alpha.60", "up-to-date"),
        ("2.0.0-alpha.61", "2.0.0-alpha.60", "up-to-date"),  # never moves backwards
        ("2.0.0-alpha.9", "2.0.0-alpha.10", "upgrade"),  # numeric, not string, order
        ("dev", "2.0.0-alpha.60", "external"),  # installed from a source checkout
    ],
)
def test_plan_action(installed, pinned, action):
    assert studio_server.plan_action(installed, pinned) == action


# -- the release bundle -----------------------------------------------------------------


def test_download_checks_the_pinned_checksum():
    data = bundle({"deploy/install.sh": "#!/bin/sh\n"})
    good = studio_server.StudioPin("2.0.0-alpha.60", "https://x/{version}.tar.gz", hashlib.sha256(data).hexdigest())
    assert studio_server.download_bundle(good, lambda url: data) == data
    bad = studio_server.StudioPin("2.0.0-alpha.60", "https://x/{version}.tar.gz", "0" * 64)
    with pytest.raises(TTError) as err:
        studio_server.download_bundle(bad, lambda url: data)
    assert err.value.reason == "studio.checksum_mismatch"


def test_extract_finds_the_installer(tmp_path):
    root = studio_server.extract_bundle(bundle({"deploy/install.sh": "#!/bin/sh\n", "RELEASE": "x"}), tmp_path / "x")
    assert (root / "deploy" / "install.sh").is_file()
    assert studio_server.update_argv(root) == ["sudo", "bash", str(root / "deploy/install.sh"), "--update"]


def test_extract_refuses_paths_outside_the_folder(tmp_path):
    with pytest.raises(tarfile.FilterError):
        studio_server.extract_bundle(bundle({"../../escape.sh": "x"}, top=""), tmp_path / "x")
    assert not (tmp_path / "escape.sh").exists()


def test_extract_without_an_installer_is_an_error(tmp_path):
    with pytest.raises(TTError) as err:
        studio_server.extract_bundle(bundle({"README.md": "x"}), tmp_path / "x")
    assert err.value.reason == "studio.bundle_invalid"


# -- in tt update ---------------------------------------------------------------------


@pytest.fixture
def backend(isolated_dirs, monkeypatch):
    paths = get_paths()
    runner = RecordingRunner()
    registry = ToolRegistry(paths, ConfigStore(paths), runner=RecordingRunner())
    return InstallerBackend(registry, runner, paths, OutputManager(quiet=True))


def test_the_supplement_pins_a_studio_release(backend):
    pin = backend.studio_pin()
    assert pin is not None
    assert pin.url == (
        f"https://github.com/tenstorrent/studio2/releases/download/v{pin.version}/tt-studio2-{pin.version}.tar.gz"
    )
    assert pin.sha256 and len(pin.sha256) == 64


def test_plan_has_a_studio_row_and_tools_skip_it(backend, tmp_path, monkeypatch):
    monkeypatch.setattr(studio_server, "STUDIO_ENV", env_file(tmp_path, "2.0.0-alpha.1"))
    plan = backend.plan()
    [row] = [i for i in plan.items if i.kind == "studio"]
    assert (row.name, row.current, row.action) == ("tt-studio", "2.0.0-alpha.1", "upgrade")
    # Its own phase, not a tool: apply_tools passes over the row.
    only = dataclasses.replace(plan, items=[row])
    assert backend.apply_tools(only).updated == [] and backend.runner.streamed == []


def test_apply_studio_reruns_the_bundles_installer_with_update(backend, tmp_path, monkeypatch):
    monkeypatch.setattr(studio_server, "STUDIO_ENV", env_file(tmp_path, "2.0.0-alpha.1"))
    data = bundle({"deploy/install.sh": "#!/bin/sh\n"})
    pin = backend.studio_pin()
    monkeypatch.setattr(backend, "studio_pin", lambda: studio_server.StudioPin(
        pin.version, pin.url_template, hashlib.sha256(data).hexdigest()))
    assert backend.apply_studio(fetch=lambda url: data) is True
    [(argv, tool, _cwd)] = backend.runner.streamed
    assert argv[:2] == ["sudo", "bash"] and argv[2].endswith("/deploy/install.sh") and argv[3] == "--update"
    assert tool == "tt-studio"


@pytest.mark.parametrize("installed", [None, "dev", "9.9.9"])
def test_apply_studio_leaves_other_boxes_alone(backend, tmp_path, monkeypatch, installed):
    monkeypatch.setattr(studio_server, "STUDIO_ENV", env_file(tmp_path, installed))
    assert backend.apply_studio(fetch=lambda url: pytest.fail("nothing should be downloaded")) is False
    assert backend.runner.streamed == []
