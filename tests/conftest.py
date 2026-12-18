# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""Shared fixtures: isolated TT_* dirs, tool wiring, and a CliRunner.

Two run modes, selected on the pytest command line:

* **fake (default)** — every tool is a stand-in under ``tests/fakes/``, wired in by
  absolute path through the ``TT_TOOL_BIN_*`` / ``TT_UV_BIN`` seams. No test touches
  the real ~/.config, ~/.local/share, PATH tools, or the network.
* **hardware (``--hardware``)** — assumes the real Tenstorrent stack is installed on
  this machine. Tool fixtures point ``tt`` at the *real* binaries (tt-smi &c.) instead
  of the fakes. Config/data/cache/HF are still redirected to a temp dir so a test run
  never clobbers the user's real state — the real hardware is reached only through the
  tools themselves. See ``pytest_collection_modifyitems`` for how the markers gate which
  tests run in each mode.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tarfile
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from tenstorrent.backends.bio import compiler as bio_compiler
from tenstorrent.backends.bio import session as bio_session
from tenstorrent.backends.serving import boot as serving_boot
from tenstorrent.backends.serving.bare_metal import SERVE_PID_FILE
from tenstorrent.telemetry.env import CI_ENV_VARS
from tenstorrent.tools import registry as registry_module

FAKES_DIR = Path(__file__).parent / "fakes"
FAKE_BIN = FAKES_DIR / "bin"

# Where tt-installer drops the real per-tool entry points on a managed machine.
INSTALLER_VENV_BIN = Path.home() / ".tenstorrent-venv" / "bin"


# -- command-line options / markers --------------------------------------------------
def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--hardware",
        action="store_true",
        default=False,
        help="Run against the real Tenstorrent stack installed on this machine "
        "instead of the fakes in tests/fakes/.",
    )
    parser.addoption(
        "--run-destructive",
        action="store_true",
        default=False,
        help="With --hardware, also run tests that mutate the machine "
        "(e.g. a real `tt device reset`). No effect in the default fake mode.",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    hardware = config.getoption("--hardware")
    run_destructive = config.getoption("--run-destructive")
    skip_hardware = pytest.mark.skip(reason="hardware-only test; pass --hardware to run")
    skip_fake = pytest.mark.skip(
        reason="asserts fake-tool internals; not meaningful under --hardware"
    )
    skip_destructive = pytest.mark.skip(
        reason="mutates real hardware; pass --run-destructive to run"
    )
    for item in items:
        if not hardware and "hardware" in item.keywords:
            item.add_marker(skip_hardware)
        if hardware and "fakes_only" in item.keywords:
            item.add_marker(skip_fake)
        # "destructive" is only dangerous when tools are real: gate it on --hardware.
        if hardware and "destructive" in item.keywords and not run_destructive:
            item.add_marker(skip_destructive)


# -- mode + real-tool discovery -------------------------------------------------------
@pytest.fixture
def hardware_mode(request: pytest.FixtureRequest) -> bool:
    return bool(request.config.getoption("--hardware"))


def _resolve_real_tool(binary: str) -> Path | None:
    """Where is the real ``binary`` on this machine? PATH first, then the
    tt-installer venv. None if it isn't installed."""
    found = shutil.which(binary)
    if found:
        return Path(found)
    candidate = INSTALLER_VENV_BIN / binary
    return candidate if candidate.exists() else None


@pytest.fixture(scope="session")
def real_tools() -> dict[str, Path | None]:
    """Real binary paths for the tools tests may drive on hardware, resolved once."""
    return {
        name: _resolve_real_tool(name)
        for name in ("tt-smi", "tt-flash", "uv", "tt-bio")
    }


def _require_real(real_tools: dict[str, Path | None], name: str) -> Path:
    path = real_tools.get(name)
    if path is None:
        pytest.skip(f"real {name} not found on this machine (needed for --hardware)")
    return path


# -- mode-aware tool wiring -----------------------------------------------------------
# Each fixture returns the argv log path in fake mode (tests assert against it) and
# None in hardware mode, where the real tool is driven and there is nothing to record.
@pytest.fixture
def smi_bin(isolated_dirs, hardware_mode, real_tools, monkeypatch, tmp_path) -> Path | None:
    if hardware_mode:
        monkeypatch.setenv("TT_TOOL_BIN_TT_SMI", str(_require_real(real_tools, "tt-smi")))
        return None
    log = tmp_path / "smi-argv.jsonl"
    monkeypatch.setenv("TT_TOOL_BIN_TT_SMI", str(FAKE_BIN / "tt-smi"))
    monkeypatch.setenv("FAKE_SMI_LOG", str(log))
    return log


@pytest.fixture
def uv_bin(isolated_dirs, hardware_mode, real_tools, monkeypatch, tmp_path) -> Path | None:
    if hardware_mode:
        monkeypatch.setenv("TT_UV_BIN", str(_require_real(real_tools, "uv")))
        return None
    log = tmp_path / "uv-argv.jsonl"
    monkeypatch.setenv("TT_UV_BIN", str(FAKE_BIN / "uv"))
    monkeypatch.setenv("FAKE_UV_LOG", str(log))
    return log


@pytest.fixture
def installer_bin(isolated_dirs, hardware_mode, monkeypatch, tmp_path) -> Path | None:
    if hardware_mode:
        # There is no persistent real install.sh to point at; tests that need the
        # real installer are destructive and gated separately.
        pytest.skip("real tt-installer is fetched on demand; no binary to wire")
    log = tmp_path / "installer-argv.log"
    monkeypatch.setenv("TT_TOOL_BIN_TT_INSTALLER", str(FAKES_DIR / "install.sh"))
    monkeypatch.setenv("FAKE_INSTALLER_LOG", str(log))
    return log


@pytest.fixture
def inference_bin(isolated_dirs, hardware_mode, monkeypatch, tmp_path) -> Path | None:
    if hardware_mode:
        # The real tt-inference-server is a managed git checkout; serving is exercised
        # by the hardware smoke suite, not by the fake-argv tests that use this seam.
        pytest.skip("real tt-inference-server is a managed checkout; no fake to wire")
    log = tmp_path / "inference-argv.jsonl"
    # A copy, because serve writes the checkout's .env.
    checkout = tmp_path / "inference-repo"
    shutil.copytree(FAKES_DIR / "inference-repo", checkout)
    monkeypatch.setenv("TT_TOOL_BIN_TT_INFERENCE_SERVER", str(checkout / "run.py"))
    monkeypatch.setenv("FAKE_INFERENCE_LOG", str(log))
    # The fake binds nothing, and whatever the developer is serving on 20000
    # must not move the port a test asserts on.
    monkeypatch.setattr(serving_boot, "port_is_free", lambda port: True)
    return log


@pytest.fixture
def studio_bin(isolated_dirs, hardware_mode, monkeypatch, tmp_path) -> Path | None:
    if hardware_mode:
        pytest.skip("real tt-studio is a managed install; no fake to wire")
    log = tmp_path / "studio-argv.jsonl"
    monkeypatch.setenv("TT_TOOL_BIN_TT_STUDIO", str(FAKE_BIN / "tt-studio"))
    monkeypatch.setenv("FAKE_STUDIO_LOG", str(log))
    return log


@pytest.fixture
def bio_bin(isolated_dirs, hardware_mode, real_tools, monkeypatch, tmp_path) -> Path | None:
    if hardware_mode:
        monkeypatch.setenv("TT_TOOL_BIN_TT_BIO", str(_require_real(real_tools, "tt-bio")))
        # The real tt-bio has a real environment, and `tt bio` links its compiler
        # into it. Under test that link would point into this test's temp data
        # directory and dangle once the test ends, so leave the real one as it is.
        monkeypatch.setattr(
            bio_compiler, "ensure", lambda *a, **kw: bio_compiler.State("unknown")
        )
        return None
    log = tmp_path / "tt-bio-argv.jsonl"
    monkeypatch.setenv("TT_TOOL_BIN_TT_BIO", str(FAKE_BIN / "tt-bio"))
    monkeypatch.setenv("FAKE_TT_BIO_LOG", str(log))
    return log


@pytest.fixture
def model_manager_bin(isolated_dirs, hardware_mode, real_tools, monkeypatch, tmp_path) -> Path | None:
    if hardware_mode:
        monkeypatch.setenv("TT_TOOL_BIN_TT_MODEL", str(_require_real(real_tools, "tt-model")))
        return None
    log = tmp_path / "tt-model-argv.jsonl"
    monkeypatch.setenv("TT_TOOL_BIN_TT_MODEL", str(FAKE_BIN / "tt-model"))
    monkeypatch.setenv("FAKE_TT_MODEL_LOG", str(log))
    return log


# -- isolation + basics ---------------------------------------------------------------
@pytest.fixture(autouse=True)
def isolated_dirs(request, tmp_path, monkeypatch):
    """Point every tt filesystem location at a per-test temp dir.

    This runs in both modes: even on hardware we never write to the user's real
    config/data/cache or HF cache. Real *tools* are reached through the tool
    fixtures above (which set TT_TOOL_BIN_*), not through these dirs.
    """
    for var, sub in (
        ("TT_CONFIG_DIR", "config"),
        ("TT_DATA_DIR", "data"),
        ("TT_CACHE_DIR", "cache"),
        ("HF_HOME", "hf"),  # keep hf_home_dir() off the real ~/.cache/huggingface
        # tt-model keeps its install index at $XDG_CACHE_HOME/tt-model, so without
        # this a test would read (and report on) the developer's own pulled bundles.
        ("XDG_CACHE_HOME", "xdg-cache"),
        # `tt launch` writes third-party client configs under $XDG_CONFIG_HOME, so
        # without this a test would edit the developer's own opencode.json.
        ("XDG_CONFIG_HOME", "xdg-config"),
        # Jupyter keeps a file per running server under $XDG_DATA_HOME/jupyter, and
        # `tt launch list` reads that directory, so without this a listing would
        # report the developer's own notebooks (under --hardware, where HOME is real).
        ("XDG_DATA_HOME", "xdg-data"),
    ):
        monkeypatch.setenv(var, str(tmp_path / sub))
    # Never inherit manifest/golden/catalog overrides from the outer shell, nor the
    # developer's own Hugging Face token (the serve tests assert on what is seeded).
    for var in (
        "TT_MANIFEST_PATH",
        "TT_GOLDEN_PATH",
        "TT_COMMUNITY_CATALOG_PATH",
        "HF_TOKEN",
        "HF_TOKEN_PATH",
        "TT_BIO_LEASE_HOST",
        # Any of these three moves Jupyter's runtime directory out of the redirected
        # XDG_DATA_HOME above, back onto the developer's own machine.
        "JUPYTER_RUNTIME_DIR",
        "JUPYTER_DATA_DIR",
        "JUPYTER_PLATFORM_DIRS",
        # A shell opened inside `tt bio start` carries a grant, and the bio tests
        # assert on whether tt set one.
        "TT_BIO_LEASE_CARDS",
        "TT_BIO_SFPI_ARCHIVE",
        "TT_BIO_SFPI_DISTRO",
        # tt-metal's "use this tree instead": a developer who has it set would turn
        # every compiler check in the suite into "not checked".
        "TT_METAL_RUNTIME_ROOT",
    ):
        monkeypatch.delenv(var, raising=False)
    # tt-bio's chip leases are read from a shared directory (/tmp by default), so a
    # tt-bio run on the developer's box would otherwise show up as a held chip.
    monkeypatch.setenv("TT_BIO_LEASE_DIR", str(tmp_path / "tt-bio-leases"))
    # The registry's last-resort probe of tt-installer's venv (~/.tenstorrent-venv) is
    # redirected in BOTH modes. Under --hardware HOME stays real (below), so without
    # this a runner provisioned by the installer would make every "nothing installed"
    # test find its real tt-smi. Real tools reach tests through TT_TOOL_BIN_* only.
    installer_venv_bin = tmp_path / "installer-venv" / "bin"
    monkeypatch.setattr(
        registry_module, "installer_venv_bin", lambda name: installer_venv_bin / name
    )
    # Golden versions come from tt-sw-manifest's golden.json, which `tt update`
    # fetches at the pinned tag — a network call the fake suite must never make.
    # Point TT_GOLDEN_PATH at a verbatim captured copy (v3.0.0) so versions are
    # known everywhere; tests exercising the fetch/cache/unknown paths delete it.
    # Under --hardware the override stays unset so the real fetch is exercised.
    if not request.config.getoption("--hardware"):
        # tt serve places models on the chips under /dev/tenstorrent; the fake
        # suite must not see the developer's own board.
        monkeypatch.setenv("TT_DEVICE_ROOT", str(tmp_path / "dev-tenstorrent"))
        # `tt bio` reports the system SFPI compiler; the fake suite must not describe
        # (or depend on) whichever one this machine has under /opt/tenstorrent.
        monkeypatch.setenv("TT_SFPI_ROOT", str(tmp_path / "opt-tenstorrent-sfpi"))
        monkeypatch.setenv("TT_GOLDEN_PATH", str(FAKES_DIR / "data" / "golden.json"))
        # Redirect HOME too: tt reports on paths install.sh hardcodes under
        # ~/.local/lib, so without this the suite would describe the developer's own
        # machine. Only in fake mode — under --hardware the real tools need the real
        # HOME to find their own state.
        home = tmp_path / "home"
        (home / ".local" / "lib").mkdir(parents=True)
        monkeypatch.setenv("HOME", str(home))
    # A no-op editor so `tt config` never blocks a test run.
    monkeypatch.setenv("EDITOR", "true")
    monkeypatch.setenv("VISUAL", "true")
    # Never inherit fake-tool pointers, scenario knobs, or telemetry config from the
    # outer shell; the tool fixtures set exactly the ones each test needs.
    for var in list(os.environ):
        if var.startswith(("TT_TOOL_BIN_", "FAKE_", "TT_TELEMETRY_", "TT_UPDATE_CHECK_")):
            monkeypatch.delenv(var, raising=False)
    # The background version check is a real request to PyPI (and a real detached
    # process). Off for the suite; the self-update tests re-enable it against a local
    # file and a patched spawn.
    monkeypatch.setenv("TT_NO_UPDATE_CHECK", "1")
    # Telemetry is off by default under test: the suite must never touch the network.
    # Tests that exercise telemetry delete this and inject an in-memory transport.
    monkeypatch.setenv("TT_TELEMETRY_DISABLED", "1")
    # DO_NOT_TRACK opts telemetry out, and CI markers force synchronous delivery and
    # set tt.ci on the span. Both are read from the ambient environment, so leaving them
    # in place would make the telemetry tests pass locally and behave differently in
    # GitHub Actions (which sets CI=true). Strip them: the suite tests the code, not the
    # machine it runs on. Tests that care set them back explicitly.
    for var in ("DO_NOT_TRACK", *CI_ENV_VARS):
        monkeypatch.delenv(var, raising=False)
    # Exempt loopback from any ambient proxy. Telemetry delivery goes through httpx,
    # which honours HTTP_PROXY/ALL_PROXY with no implicit localhost bypass — so on a box behind a proxy, every test that
    # asserts against a local collector fails with the collector simply never being
    # reached. That is not hypothetical: it is what broke
    # test_detached_drainer_delivers_through_a_real_process on the QuietBox while the
    # same test passed on a machine with no proxy configured.
    #
    # NO_PROXY rather than unsetting the proxy vars: honouring a proxy is correct
    # production behaviour (a lab box may only reach PostHog through one), and a test
    # marked `network` may genuinely need it for real outbound traffic. This narrows the
    # exemption to the addresses our fake collectors bind to.
    for var in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(var, "127.0.0.1,localhost,::1")
    # Point TT_UV_BIN at nothing by default. find_uv_bin() otherwise falls through to
    # the uv wheel that ships with the package, so a test that drives an install path
    # without requesting the `uv_bin` fixture silently runs a REAL `uv tool install`
    # against PyPI — it passes wherever the network and wheels cooperate and fails
    # somewhere else (a py3.14 container had no matching tt-umd wheel). A missing
    # binary makes that mistake a fast TOOL_MISSING instead. `uv_bin` overrides this
    # in both modes (fake uv, or the real one under --hardware).
    monkeypatch.setenv("TT_UV_BIN", str(tmp_path / "no-uv-bin-fixture-requested"))
    # The same for tt-installer, which is worse to reach by accident: `tt update`
    # downloads the real install.sh and runs it, and it installs system packages and
    # updates firmware. A test that drove `tt update --yes` without the
    # `installer_bin` fixture did exactly that, flashing a developer machine's chips
    # whenever its firmware was older than the installer's. A missing binary makes the
    # mistake a fast TOOL_MISSING instead. `installer_bin` overrides this in fake mode;
    # under --hardware the real installer is fetched on demand and those tests are
    # gated separately.
    if not request.config.getoption("--hardware"):
        monkeypatch.setenv(
            "TT_TOOL_BIN_TT_INSTALLER", str(tmp_path / "no-installer-fixture-requested")
        )
    return tmp_path


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def curated_catalog(tmp_path, monkeypatch):
    """Write a community_catalog.json of bundles (repo ids, or dicts of its
    fields) and point tt at it. A bare repo id gets a board, as every built entry
    has one; without it, listing would fetch the bundle's manifest from the Hub."""

    def write(*bundles: str | dict) -> Path:
        rows = [{"repo": b, "hardware": ["p150"]} if isinstance(b, str) else b for b in bundles]
        path = tmp_path / "community_catalog.json"
        path.write_text(json.dumps({"schema_version": 1, "bundles": rows}))
        monkeypatch.setenv("TT_COMMUNITY_CATALOG_PATH", str(path))
        return path

    return write


@pytest.fixture
def fakes_dir():
    return FAKES_DIR


@pytest.fixture
def fake_bin():
    return FAKE_BIN


@pytest.fixture(autouse=True)
def no_verified_copies(monkeypatch):
    """The Tenstorrent-copies half of the community listing is a Hub query. The
    suite never makes it: tests that want copies stub it themselves."""
    monkeypatch.setattr(
        "tenstorrent.modelhub.bundles.search_verified_copies", lambda **kw: []
    )


@pytest.fixture
def thin_bundle(isolated_dirs, tmp_path):
    """A v6 thin bundle tt-model has installed. `serve(port)` starts a stand-in
    server and records its PID the way `tt-model serve` does."""
    repo_id = "acme/thin"
    install = tmp_path / "bundles" / "acme__thin"
    install.mkdir(parents=True)
    (install / "tt_kernel_manifest.json").write_text(
        json.dumps({
            "schema_version": "6",
            "deps": {"python": "3.12"},
            "weights": {"repo_id": "acme/Thin-Weights"},
        })
    )
    index = tmp_path / "xdg-cache" / "tt-model" / "installed.json"
    index.parent.mkdir(parents=True, exist_ok=True)
    index.write_text(json.dumps(
        {repo_id: {"repo_id": repo_id, "self_contained": True, "install_dir": str(install)}}
    ))
    procs: list[subprocess.Popen] = []

    def serve(port: int = 20005) -> subprocess.Popen:
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)", str(install), "--port", str(port)],
            env={**os.environ, "TT_VISIBLE_DEVICES": "0,1"},
        )
        procs.append(proc)
        (install / SERVE_PID_FILE).write_text(str(proc.pid))
        return proc

    yield SimpleNamespace(repo_id=repo_id, install=install, serve=serve)
    for proc in procs:
        proc.kill()
        proc.wait()


@pytest.fixture(autouse=True)
def no_hub_manifests(monkeypatch):
    """The suite never fetches a bundle's manifest from the Hub: tests that need
    one stub it themselves."""
    monkeypatch.setattr("tenstorrent.modelhub.bundles.hub_manifest", lambda repo_id: None)


@pytest.fixture(autouse=True)
def bundle_docker_is_fake(hardware_mode, monkeypatch):
    """Bundle serves find docker through ModelManagerBackend._docker; in fake mode
    that is the fake, so no test depends on this machine's real containers."""
    if hardware_mode:
        return
    monkeypatch.setattr(
        "tenstorrent.backends.serving.model_manager.ModelManagerBackend._docker",
        lambda self: str(FAKE_BIN / "docker"),
    )


@pytest.fixture
def bio_chips(monkeypatch, tmp_path):
    """present(n) — show `tt bio` n chips under a redirected /dev/tenstorrent."""

    def present(count: int) -> None:
        root = tmp_path / "dev-tenstorrent"
        root.mkdir(parents=True, exist_ok=True)
        for index in range(count):
            (root / str(index)).write_text("")
        monkeypatch.setenv("TT_DEVICE_ROOT", str(root))

    return present


@pytest.fixture
def bio_container_on():
    """record(chip) — a docker inspect record for a container holding one chip,
    in the shape backends/serving/chips.py reads."""

    def record(chip: int) -> dict:
        return {
            "Id": f"{chip:012d}",
            "Name": f"/tt-model-demo-{chip}",
            "State": {"Running": True, "Status": "running"},
            "Config": {"Image": "tt-model/demo:1", "Labels": {}},
            "HostConfig": {
                "IpcMode": "host",
                "Devices": [{"PathOnHost": f"/dev/tenstorrent/{chip}"}],
            },
            "Mounts": [],
        }

    return record


# The exact shape of `ttnn/tt_metal/sfpi-version` in the ttnn 0.68.0 wheel.
_SFPI_VERSION_FILE = """\
# sfpi release {version}

sfpi_repo='https://github.com/tenstorrent/sfpi'
sfpi_version='{version}'
sfpi_base=''
sfpi_build='426'
sfpi_hashtype='{hashtype}'
sfpi_aarch64_debian_txz_hash='{other}'
sfpi_aarch64_debian_deb_hash='{other}'
sfpi_x86_64_debian_txz_hash='{digest}'
sfpi_x86_64_debian_deb_hash='{other}'
sfpi_x86_64_fedora_txz_hash='{other}'
sfpi_x86_64_fedora_rpm_hash='{other}'
"""


@pytest.fixture
def sfpi_tree():
    """make(path, version) — a directory laid out like an SFPI install: the README
    that states the version, and the one binary ttnn cannot do without. One name
    is a hard link, because the real release has 18 of them (a compiler installs
    `c++` and `g++` as one file) and an unpacker has to cope with that."""

    def make(path: Path, version: str) -> Path:
        (path / "compiler" / "bin").mkdir(parents=True)
        (path / "include").mkdir()
        (path / "README.md").write_text(
            "SFPI: Tenstorrent SFPU programming interface\n"
            "============================================\n\n"
            f"Version: {version}\n"
        )
        gxx = path / "compiler" / "bin" / "riscv-tt-elf-g++"
        gxx.write_text(f"#!/bin/sh\necho 'riscv-tt-elf-g++ (tenstorrent/sfpi:{version})'\n")
        gxx.chmod(0o755)
        os.link(gxx, path / "compiler" / "bin" / "riscv-tt-elf-c++")
        (path / "include" / "sfpi.h").write_text("// sfpi\n")
        return path

    return make


@pytest.fixture
def sfpi_archive(sfpi_tree, tmp_path):
    """make(version, members=None) -> (path, sha256) — a release archive shaped like
    the real `sfpi_<version>_x86_64_debian.txz`: one top-level `sfpi/` directory.
    `members` adds raw (name, bytes) entries, for archives that should be refused."""

    def make(version: str, members: list[tuple[str, bytes]] | None = None) -> tuple[Path, str]:
        stage = tmp_path / f"sfpi-release-{version}-{len(list(tmp_path.glob('*.txz')))}"
        sfpi_tree(stage / "sfpi", version)
        archive = tmp_path / f"{stage.name}.txz"
        with tarfile.open(archive, "w:xz") as tar:
            tar.add(stage / "sfpi", arcname="sfpi")
            for name, data in members or []:
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        return archive, hashlib.sha256(archive.read_bytes()).hexdigest()

    return make


@dataclass
class BioEnv:
    """A tt-bio in a Python environment, as `uv tool install` lays one out."""

    venv: Path
    binary: Path  # what tt resolves tt-bio to
    ttnn: Path  # .../site-packages/ttnn
    link: Path  # ttnn/runtime/sfpi, where ttnn looks for its compiler first
    archive: Path  # the release archive its `sfpi-version` names
    digest: str
    version: str

    def needs(self, version: str, digest: str, hashtype: str = "sha256") -> None:
        """Rewrite what the ttnn wheel says it was built with (a pin that moved)."""
        (self.ttnn / "tt_metal" / "sfpi-version").write_text(
            _SFPI_VERSION_FILE.format(
                version=version, digest=digest, hashtype=hashtype, other="0" * 64
            )
        )
        self.version, self.digest = version, digest


@pytest.fixture
def bio_env(bio_bin, fake_bin, sfpi_archive, hardware_mode, monkeypatch, tmp_path):
    """build(version="7.35.3", managed=True) -> BioEnv, and point tt at it.

    The plain `bio_bin` fake is a bare script, which tt reads as "not an environment
    I can see into" and leaves alone. This one has the layout tt looks for: the
    entry point in a venv's bin/, linked into tt's own bin directory when `managed`,
    and a ttnn package whose `sfpi-version` names a compiler and the hash of its
    release archive (a tiny one built here, so nothing is downloaded).

    The download itself is patched to fail loudly: a test wanting that path patches
    `compiler._download` again, or seeds the archive with TT_BIO_SFPI_ARCHIVE.
    """

    if hardware_mode:
        pytest.skip("builds a stand-in tt-bio environment; not meaningful under --hardware")

    def no_network(url, dest, on_progress, **_kw):
        raise AssertionError(f"the fake suite must not download {url}")

    monkeypatch.setattr(bio_compiler, "_download", no_network)
    monkeypatch.setattr(bio_compiler, "host_platform", lambda: ("x86_64", "debian"))

    def build(version: str = "7.35.3", managed: bool = True) -> BioEnv:
        data = Path(os.environ["TT_DATA_DIR"])
        venv = data / "tools" / "tt-bio" if managed else tmp_path / "someones-venv"
        (venv / "bin").mkdir(parents=True)
        entry = venv / "bin" / "tt-bio"
        entry.write_text((fake_bin / "tt-bio").read_text())
        entry.chmod(0o755)
        binary = entry
        if managed:
            (data / "bin").mkdir(parents=True, exist_ok=True)
            binary = data / "bin" / "tt-bio"
            binary.symlink_to(entry)
        ttnn = venv / "lib" / "python3.12" / "site-packages" / "ttnn"
        (ttnn / "tt_metal").mkdir(parents=True)
        # The real wheel has a `runtime/` already, holding `hw/`; the link goes beside it.
        (ttnn / "runtime" / "hw").mkdir(parents=True)
        (ttnn / "runtime" / "hw" / "blackhole.yaml").write_text("arch: blackhole\n")
        archive, digest = sfpi_archive(version)
        env = BioEnv(venv, binary, ttnn, ttnn / "runtime" / "sfpi", archive, digest, version)
        env.needs(version, digest)
        monkeypatch.setenv("TT_TOOL_BIN_TT_BIO", str(binary))
        return env

    return build


@pytest.fixture
def bio_docker(monkeypatch):
    """Point `tt bio`'s runtime lookup at the fake docker; returns a seeder.

    The runtime is found with shutil.which inside the command module, so the patch
    goes there rather than on PATH — same approach as `fake_docker`, and it leaves
    the interpreter the fake's own shebang needs reachable.
    """
    monkeypatch.setattr(
        "tenstorrent.commands.bio.shutil.which",
        lambda name: str(FAKE_BIN / "docker") if name == "docker" else None,
    )

    def seed(*records: dict) -> None:
        monkeypatch.setenv("FAKE_DOCKER_CONTAINERS", json.dumps(list(records)))

    seed()
    return seed


@pytest.fixture
def bio_no_runtime(monkeypatch):
    """A host with neither docker nor podman."""
    monkeypatch.setattr("tenstorrent.commands.bio.shutil.which", lambda name: None)


@pytest.fixture
def bio_handoff(monkeypatch):
    """Capture what `tt bio` hands to tt-bio, instead of running it.

    A forwarded command runs tt-bio as a child (`backends/bio/session.py`); this
    records the command line and the environment that child would have had, and
    reports the run as having gone well. Set `["outcome"]` to a `session.Outcome`
    first to have it end another way.

    The notebook, and a run with TT_BIO_EXEC set, still end in os.execvpe. A test
    that reaches one of those without this replaces the *pytest* process and the
    run ends mid-suite with no report, so request it from any test that can get
    that far.
    """
    recorded: dict = {}

    def fake_exec(file, argv, env):
        recorded["argv"] = argv
        recorded["env"] = env
        recorded["exec"] = True
        raise SystemExit(0)

    def fake_run(argv, *, env=None, **options):
        recorded["argv"] = [str(arg) for arg in argv]
        recorded["env"] = {**os.environ, **(env or {})}
        recorded["options"] = options
        return recorded.get("outcome") or bio_session.Outcome(returncode=0)

    monkeypatch.setattr("tenstorrent.tools.runner.os.execvpe", fake_exec)
    monkeypatch.setattr(bio_session, "run", fake_run)
    return recorded


@pytest.fixture
def fake_docker(monkeypatch, tmp_path):
    """Point the serving backends' runtime lookup at tests/fakes/bin/docker.

    Returns (set_containers, stop_log): set_containers(entries) publishes a list of
    inspect records through FAKE_DOCKER_CONTAINERS; stop_log collects the ids that
    `docker stop` was asked for. Docker is found with shutil.which inside the
    backend module rather than through the registry, hence the attribute patch."""
    stop_log = tmp_path / "docker-stop.log"
    monkeypatch.setattr(
        "tenstorrent.backends.serving.inference_server.shutil.which",
        lambda name: str(FAKE_BIN / "docker") if name == "docker" else None,
    )
    monkeypatch.setenv("FAKE_DOCKER_STOP_LOG", str(stop_log))

    def set_containers(entries):
        monkeypatch.setenv("FAKE_DOCKER_CONTAINERS", json.dumps(entries))

    return set_containers, stop_log


_LEASE_HOLDER = (
    "import fcntl, os, sys\n"
    "fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT, 0o664)\n"
    "fcntl.flock(fd, fcntl.LOCK_EX)\n"
    "print('held', flush=True)\n"
    "sys.stdin.read()\n"
)


@pytest.fixture
def tt_bio_lease():
    """Hold tt-bio's per-card lease the way tt-bio does: a real exclusive flock on
    `$TT_BIO_LEASE_DIR/<host>-card<N>.json`, from another process.

    Returns hold(card, host=None) -> Popen; the lock lasts until the process ends
    (kill it to simulate a crashed run, or leave it to the fixture's teardown).
    """
    procs: list[subprocess.Popen] = []

    def hold(card: int, host: str | None = None) -> subprocess.Popen:
        directory = Path(os.environ["TT_BIO_LEASE_DIR"])
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{host or socket.gethostname()}-card{card}.json"
        proc = subprocess.Popen(
            [sys.executable, "-c", _LEASE_HOLDER, str(path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        procs.append(proc)
        assert proc.stdout.readline().strip() == "held"
        return proc

    yield hold
    for proc in procs:
        proc.stdin.close()
        proc.wait(timeout=10)
        proc.stdout.close()


@pytest.fixture
def served():
    """A real loopback server answering GET /v1/models, like a served model does.

    Returns a callable: served(*ids) -> base_url. Real HTTP rather than a patched
    urlopen, so the discovery path that runs on hardware is the one under test.
    served.reject() starts one that answers 404 text/html to everything — what
    TT-Studio's own backend does on port 8000.
    """
    servers: list[ThreadingHTTPServer] = []

    def _start(handler_cls) -> str:
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        servers.append(server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{server.server_port}/v1"

    def start(*ids: str) -> str:
        payload = json.dumps(
            {
                "object": "list",
                "data": [
                    {"id": i, "object": "model", "max_model_len": 131072} for i in ids
                ],
            }
        ).encode()

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802 - BaseHTTPRequestHandler's name
                body = payload if self.path.endswith("/models") else b"{}"
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        return _start(Handler)

    def reject() -> str:
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                body = b"<html><body>Not Found</body></html>"
                self.send_response(404)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        return _start(Handler)

    start.reject = reject
    yield start
    for server in servers:
        server.shutdown()


@pytest.fixture
def served_catalog_only(monkeypatch):
    """The model catalogue with its tt-bio entries dropped.

    `tt model list` carries ten tt-bio models (`backends/bio/catalogue.py`) that
    no support list produces and `tt serve` cannot start. A test pinning what the
    *served* catalogue holds is not about them, and naming all ten in every such
    assertion would make each one break the next time that table gains a row.

    Tests that are about the tt-bio entries do not take this fixture.
    """
    monkeypatch.setattr("tenstorrent.backends.bio.catalogue.MODELS", ())


@pytest.fixture
def answering():
    """A real loopback server answering every GET with a fixed status and JSON
    body, e.g. a co-host group's status endpoint or a bare /health.

    Returns a callable: answering(body, status=200) -> port. `body` may be a
    callable, asked on every request, for an answer that changes over time.
    """
    servers: list[ThreadingHTTPServer] = []

    def start(body, status: int = 200) -> int:
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                payload = json.dumps(body() if callable(body) else body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        servers.append(server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server.server_port

    yield start
    for server in servers:
        server.shutdown()
