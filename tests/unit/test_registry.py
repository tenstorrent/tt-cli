# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

from pathlib import Path

import pytest

from tenstorrent.config.paths import get_paths
from tenstorrent.config.store import ConfigStore
from tenstorrent.errors import ExitCode, TTError
from tenstorrent.tools.installers import InstallResult
from tenstorrent.tools.manifest import ToolSpec
from tenstorrent.tools import registry as registry_module
from tenstorrent.tools.registry import ToolRegistry, env_var_for
from tenstorrent.tools.runner import Runner
from tenstorrent.tools.state import ToolState


class FakeInstaller:
    def __init__(self, paths):
        self.paths = paths
        self.calls = []

    def install(self, spec, *, offline=False):
        self.calls.append((spec.name, offline))
        path = self.paths.tool_bin_dir / spec.bin_name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\n")
        return InstallResult(spec.name, spec.golden_version, path)


@pytest.fixture(autouse=True)
def fixture_golden(monkeypatch, fakes_dir):
    """Pure unit tests: pin TT_GOLDEN_PATH to the fixture ourselves so golden
    versions are known even under --hardware, where conftest deliberately leaves
    it unset (ensure()/status() assertions depend on a known tt-smi pin)."""
    monkeypatch.setenv("TT_GOLDEN_PATH", str(fakes_dir / "data" / "golden.json"))


@pytest.fixture
def registry(isolated_dirs):
    paths = get_paths()
    fake = FakeInstaller(paths)
    reg = ToolRegistry(
        paths,
        ConfigStore(paths),
        runner=Runner(sudo_command=""),
        installers={"uv-tool": fake, "script": fake, "git-venv": fake},
    )
    reg._fake_installer = fake
    return reg


def test_env_var_naming():
    assert env_var_for("tt-smi") == "TT_TOOL_BIN_TT_SMI"


def test_resolve_env_wins(registry, monkeypatch, tmp_path):
    fake_smi = tmp_path / "custom-smi"
    fake_smi.write_text("")
    monkeypatch.setenv("TT_TOOL_BIN_TT_SMI", str(fake_smi))
    assert registry.resolve("tt-smi") == fake_smi


def test_resolve_config_override_second(registry, tmp_path):
    override = tmp_path / "override-smi"
    override.write_text("")
    registry.config.set("tools.override.tt-smi", str(override))
    assert registry.resolve("tt-smi") == override


def test_resolve_installed_state_third(registry):
    installed = registry.paths.tool_bin_dir / "tt-smi"
    installed.parent.mkdir(parents=True, exist_ok=True)
    installed.write_text("")
    ToolState(registry.paths).record("tt-smi", version="5.3.0", path=installed)
    assert registry.resolve("tt-smi") == installed


def _installer_venv_tool(name: str) -> Path:
    """Drop a fake entry point where the registry probes for tt-installer's managed
    venv. isolated_dirs redirects that probe into the per-test temp dir in both modes,
    so this never touches (or sees) the real ~/.tenstorrent-venv."""
    path = registry_module.installer_venv_bin(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n")
    return path


def test_resolve_falls_back_to_the_installer_venv_for_tt_smi(registry):
    """A box set up by tt-installer has ~/.tenstorrent-venv/bin/tt-smi before `tt update`
    ever ran; `tt model list` used to warn "device detection skipped (Required tool
    'tt-smi' is not installed.)" on exactly that machine."""
    venv_smi = _installer_venv_tool("tt-smi")
    assert registry.resolve("tt-smi") == venv_smi
    assert {r.name: r for r in registry.status()}["tt-smi"].source == "installer"


def test_installed_state_beats_the_installer_venv(registry):
    _installer_venv_tool("tt-smi")
    installed = registry.paths.tool_bin_dir / "tt-smi"
    installed.parent.mkdir(parents=True, exist_ok=True)
    installed.write_text("")
    ToolState(registry.paths).record("tt-smi", version="5.3.0", path=installed)
    assert registry.resolve("tt-smi") == installed


def test_installer_venv_is_not_probed_for_tools_the_installer_does_not_own(registry):
    # A stray binary in that venv must never stand in for a pinned tool.
    _installer_venv_tool("tt-model")
    with pytest.raises(TTError) as exc:
        registry.resolve("tt-model")
    assert exc.value.exit_code == ExitCode.TOOL_MISSING


def test_ensure_still_installs_the_pin_when_only_the_installer_venv_has_the_tool(registry):
    _installer_venv_tool("tt-smi")
    path = registry.ensure("tt-smi")
    assert registry._fake_installer.calls == [("tt-smi", False)]
    assert path == registry.paths.tool_bin_dir / "tt-smi"


def test_resolve_stale_state_entry_is_missing(registry):
    ToolState(registry.paths).record(
        "tt-smi", version="5.3.0", path=Path("/nonexistent/tt-smi")
    )
    with pytest.raises(TTError) as exc:
        registry.resolve("tt-smi")
    assert exc.value.exit_code == ExitCode.TOOL_MISSING


def test_resolve_missing_tool_points_at_tt_update(registry):
    with pytest.raises(TTError) as exc:
        registry.resolve("tt-smi")
    err = exc.value
    assert err.exit_code == ExitCode.TOOL_MISSING
    assert "tt update" in err.next_step


def test_resolve_unknown_tool_is_config_error(registry):
    with pytest.raises(TTError) as exc:
        registry.resolve("not-a-tool")
    assert exc.value.exit_code == ExitCode.CONFIG


def test_ensure_installs_and_records(registry):
    path = registry.ensure("tt-smi")
    assert path.exists()
    assert registry._fake_installer.calls == [("tt-smi", False)]
    assert registry.state.get("tt-smi").version == registry.spec("tt-smi").golden_version
    # second ensure resolves without reinstalling
    registry.ensure("tt-smi")
    assert len(registry._fake_installer.calls) == 1


def test_ensure_reinstalls_when_installed_version_is_stale(registry):
    # a golden-pin bump must take effect for on-demand tools (script/git-venv):
    # state says an old version is installed → ensure() reinstalls at the pin.
    stale = registry.paths.tool_bin_dir / "run.py"
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_text("")
    ToolState(registry.paths).record("tt-inference-server", version="v0.0.1", path=stale)
    registry.ensure("tt-inference-server")
    assert registry._fake_installer.calls == [("tt-inference-server", False)]
    golden = registry.spec("tt-inference-server").golden_version
    assert registry.state.get("tt-inference-server").version == golden


def _stale_tool_with_a_slow_install(registry, monkeypatch):
    """tt-inference-server recorded at an old pin, and an install slow enough for a
    second caller to find it stale too."""
    import time

    stale = registry.paths.tool_bin_dir / "run.py"
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_text("")
    ToolState(registry.paths).record("tt-inference-server", version="v0.0.1", path=stale)
    fake = registry._fake_installer
    real_install = fake.install

    def slow_install(spec, *, offline=False):
        time.sleep(0.3)
        return real_install(spec, offline=offline)

    monkeypatch.setattr(fake, "install", slow_install)
    return fake


def _run_at_once(*calls):
    import threading

    threads = [threading.Thread(target=call) for call in calls]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


def test_concurrent_ensures_of_a_stale_tool_install_it_once(registry, monkeypatch):
    """Two tt processes that find a tool stale at once (a pin bump, then two sessions)
    must not both reinstall it: `uv tool install --force` into the same venv deletes
    what the other is writing, and the tool the first one already handed over to."""
    fake = _stale_tool_with_a_slow_install(registry, monkeypatch)
    paths: list = []

    def ensure():
        paths.append(registry.ensure("tt-inference-server"))

    _run_at_once(ensure, ensure)
    assert fake.calls == [("tt-inference-server", False)]  # installed once, not twice
    fresh = registry.state.get("tt-inference-server")
    assert fresh.version == registry.spec("tt-inference-server").golden_version
    assert paths == [fresh.path, fresh.path]  # the one that waited got the new install


def test_tt_update_and_a_command_installing_a_stale_tool_at_once_install_it_once(
    registry, monkeypatch
):
    """`tt update` calls install() directly, not ensure(). It takes the same lock, and
    whichever waited reuses the fresh install instead of forcing it again from under
    the command that is already running it."""
    fake = _stale_tool_with_a_slow_install(registry, monkeypatch)
    spec = registry.spec("tt-inference-server")
    _run_at_once(
        lambda: registry.ensure("tt-inference-server"),
        lambda: registry.install(spec),
    )
    assert fake.calls == [("tt-inference-server", False)]
    assert registry.state.get("tt-inference-server").version == spec.golden_version


def test_a_tt_waiting_on_another_install_says_so(registry):
    """An install can take minutes; blocking on the lock without a word looks hung."""
    import threading
    import time

    class Notes:
        def __init__(self):
            self.lines: list[str] = []

        def note(self, text, **_):
            self.lines.append(text)

    registry._ui = notes = Notes()
    stale = registry.paths.tool_bin_dir / "run.py"
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_text("")
    ToolState(registry.paths).record("tt-inference-server", version="v0.0.1", path=stale)
    with registry._install_lock("tt-inference-server"):  # another tt is installing it
        waiter = threading.Thread(target=registry.ensure, args=("tt-inference-server",))
        waiter.start()
        deadline = time.monotonic() + 5
        while not notes.lines and time.monotonic() < deadline:
            time.sleep(0.01)
        assert notes.lines == [
            "Waiting for another tt command to finish installing tt-inference-server…"
        ]
        assert registry._fake_installer.calls == []  # waiting, not installing
    waiter.join(timeout=5)
    assert registry._fake_installer.calls == [("tt-inference-server", False)]


def test_tool_state_keeps_both_entries_when_two_tt_record_at_once(registry, monkeypatch):
    """Each record() reads the file, adds its tool and writes it all back; two at once
    without a lock each wrote back what they read and dropped the other's tool."""
    import time

    state = ToolState(registry.paths)
    real_load = ToolState._load

    def slow_load(self):
        tools = real_load(self)
        time.sleep(0.2)  # both read before either writes, unless they are serialised
        return tools

    monkeypatch.setattr(ToolState, "_load", slow_load)
    path = registry.paths.tool_bin_dir / "x"
    _run_at_once(
        lambda: state.record("tacit", version="1", path=path),
        lambda: state.record("tt-model", version="2", path=path),
    )
    monkeypatch.setattr(ToolState, "_load", real_load)
    assert set(state.all()) == {"tacit", "tt-model"}
    assert not list(registry.paths.state_file.parent.glob("*.tmp"))  # no temp file left


def test_behind_pin_is_what_makes_ensure_reinstall(registry):
    """One comparison, asked two ways: a command that answers from the installed tool
    without running it (help) has to be able to say that a run would replace it."""
    assert registry.behind_pin("tt-inference-server") is None  # not installed at all

    stale = registry.paths.tool_bin_dir / "run.py"
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_text("")
    ToolState(registry.paths).record("tt-inference-server", version="v0.0.1", path=stale)
    golden = registry.spec("tt-inference-server").golden_version

    assert registry.behind_pin("tt-inference-server") == ("v0.0.1", golden)
    assert registry._fake_installer.calls == []  # asking installs nothing

    registry.ensure("tt-inference-server")
    assert registry._fake_installer.calls == [("tt-inference-server", False)]
    assert registry.behind_pin("tt-inference-server") is None


def test_a_tool_of_the_users_own_is_never_behind_the_pin(registry, monkeypatch, tmp_path):
    stale = registry.paths.tool_bin_dir / "run.py"
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_text("")
    ToolState(registry.paths).record("tt-inference-server", version="v0.0.1", path=stale)
    custom = tmp_path / "my-run.py"
    custom.write_text("")
    monkeypatch.setenv("TT_TOOL_BIN_TT_INFERENCE_SERVER", str(custom))

    assert registry.behind_pin("tt-inference-server") is None


def test_ensure_leaves_env_and_override_resolutions_alone(registry, monkeypatch, tmp_path):
    custom = tmp_path / "my-run.py"
    custom.write_text("")
    monkeypatch.setenv("TT_TOOL_BIN_TT_INFERENCE_SERVER", str(custom))
    assert registry.ensure("tt-inference-server") == custom
    assert registry._fake_installer.calls == []


def test_status_reports_source(registry, monkeypatch, tmp_path):
    rows = {r.name: r for r in registry.status()}
    assert rows["tt-smi"].source == "missing"
    assert rows["tt-smi"].golden_version == registry.spec("tt-smi").golden_version
    fake = tmp_path / "smi"
    fake.write_text("")
    monkeypatch.setenv("TT_TOOL_BIN_TT_SMI", str(fake))
    rows = {r.name: r for r in registry.status()}
    assert rows["tt-smi"].source == "env"


def test_the_fake_suite_never_resolves_the_real_installer(registry, request):
    """`tt update` runs tt-installer, which installs system packages and updates
    firmware. In the fake suite it resolves to a binary that does not exist unless a
    test asks for the fake one, so a test that forgets `installer_bin` fails fast
    (TOOL_MISSING) instead of downloading and running the real install.sh."""
    if request.config.getoption("--hardware"):
        pytest.skip("under --hardware the real installer is fetched on demand")
    path = registry.resolve("tt-installer")
    assert not path.exists()
    assert registry._fake_installer.calls == []  # nothing was installed to find it


def test_installer_bin_still_gets_the_fake_installer(registry, installer_bin):
    path = registry.resolve("tt-installer")
    assert path.name == "install.sh" and path.exists()


# -- a tool in use --------------------------------------------------------------------------
def test_processes_under_reads_each_process_executable_path(tmp_path):
    venv = tmp_path / "tools" / "tt-robotics"
    proc = tmp_path / "proc"
    for pid, argv in {
        "4242": [f"{venv}/bin/python", "/data/bin/tt-robotics", "ui", "--port", "8710"],
        "4243": [f"{venv}/bin/python", "-c", "from multiprocessing.spawn import spawn_main"],
        # A Python of its own running a script from the venv (the simulator's player).
        "4244": ["/home/u/.tt-robotics/venv/bin/python", "-I", f"{venv}/lib/player.py", "{}"],
        "4245": ["vim", f"{venv}/lib/site.py"],  # a file in the venv is not a process of it
        "4247": ["/usr/bin/python3", "/opt/other/tool", "status"],
    }.items():
        (proc / pid).mkdir(parents=True)
        (proc / pid / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")
    (proc / "self").mkdir()
    (proc / "4246").mkdir()  # gone, or not ours to read
    found = registry_module.processes_under(venv, proc=proc)
    assert found == [
        registry_module.ToolProcess(4242, "tt-robotics ui --port 8710"),
        registry_module.ToolProcess(4243, "python -c from multiprocessing.spawn import spawn_main"),
        registry_module.ToolProcess(4244, "player.py {}"),
    ]
    assert registry_module.describe_processes(found) == "pid 4242: tt-robotics ui --port 8710, and 2 more"


def test_processes_using_finds_a_process_running_from_the_tools_venv(
    registry, stale_uv_tool, running_from_venv
):
    venv = stale_uv_tool("tt-model")
    assert registry.processes_using("tt-model") == []
    proc = running_from_venv(venv)
    assert [p.pid for p in registry.processes_using("tt-model")] == [proc.pid]
    assert registry.processes_using("tt-smi") == []  # not installed


def test_ensure_keeps_a_stale_tool_that_is_running_when_asked(
    registry, stale_uv_tool, running_from_venv
):
    """Nate #14: after a pin change, `tt robotics` reinstalled TT-Robotics with
    `uv tool install --force` under the web app or a training run using it."""
    venv = stale_uv_tool("tt-model")
    proc = running_from_venv(venv)
    link = registry.paths.tool_bin_dir / "tt-model"
    assert registry.ensure("tt-model", keep_in_use=True) == link
    assert registry._fake_installer.calls == []  # not replaced under the running one
    assert registry.state.get("tt-model").version == "0" * 40

    proc.kill()
    proc.wait()
    registry.ensure("tt-model", keep_in_use=True)  # nothing runs it any more: the pin installs
    assert registry._fake_installer.calls == [("tt-model", False)]


def test_ensure_reinstalls_a_running_stale_tool_unless_asked_to_keep_it(
    registry, stale_uv_tool, running_from_venv
):
    running_from_venv(stale_uv_tool("tt-model"))
    registry.ensure("tt-model")
    assert registry._fake_installer.calls == [("tt-model", False)]


# -- what removing a tool frees -------------------------------------------------------------
def test_disk_footprint_counts_a_file_as_freed_only_when_every_link_goes(tmp_path):
    """#177 review: uv hardlinks a venv's files from its cache, so summing the venv's
    file sizes reported 1.9 GB freed where deleting it gave back about 2 MiB."""
    venv, cache, elsewhere = tmp_path / "venv", tmp_path / "cache", tmp_path / "uv-own"
    for tree in (venv, cache, elsewhere):
        tree.mkdir()
    (cache / "torch.so").write_bytes(b"\0" * 64 * 1024)
    (venv / "torch.so").hardlink_to(cache / "torch.so")  # from the tool's own cache
    (elsewhere / "numpy.so").write_bytes(b"\0" * 32 * 1024)
    (venv / "numpy.so").hardlink_to(elsewhere / "numpy.so")  # from a cache that stays
    (venv / "own.py").write_bytes(b"\0" * 8 * 1024)

    def blocks(path):
        return path.stat().st_blocks * 512

    dirs = blocks(venv) + blocks(cache)
    freed, kept = registry_module.disk_footprint([venv, cache])
    assert (freed, kept) == (blocks(cache / "torch.so") + blocks(venv / "own.py") + dirs,
                             blocks(elsewhere / "numpy.so"))
    # The venv alone: the cache still holds torch.so.
    freed, kept = registry_module.disk_footprint([venv])
    assert (freed, kept) == (blocks(venv / "own.py") + blocks(venv),
                             blocks(cache / "torch.so") + blocks(elsewhere / "numpy.so"))
    assert registry_module.disk_footprint([tmp_path / "missing"]) == (0, 0)


# -- offline, a tool uv cannot fetch --------------------------------------------------------
@pytest.mark.fakes_only
def test_an_offline_upgrade_uv_cannot_fetch_says_the_installed_version_stays(
    isolated_dirs, uv_bin, stale_uv_tool, monkeypatch
):
    """#177 review: every offline uv failure read "<tool> is not installed here", also
    for an upgrade, where an older version is installed and still works."""
    paths = get_paths()
    registry = ToolRegistry(paths, ConfigStore(paths), runner=Runner(sudo_command=""))
    stale_uv_tool("tt-model")  # recorded at 0000000…, the pin has moved on
    monkeypatch.setenv("FAKE_UV_FAIL", "offline")
    with pytest.raises(TTError) as exc:
        registry.ensure("tt-model", offline=True)
    pin = registry.spec("tt-model").golden_version[:7]
    assert exc.value.what == (
        f"tt-model {pin} is not in the local cache, and --offline forbids downloading it; "
        "the installed 0000000 is unchanged."
    )
    assert exc.value.exit_code == ExitCode.OFFLINE
    assert exc.value.reason == "tool.offline_update_not_cached"
    assert "without --offline" in exc.value.next_step
    assert registry.state.get("tt-model").version == "0" * 40
    assert (paths.tool_bin_dir / "tt-model").exists()

    # Not installed at all: a first install, said as one.
    with pytest.raises(TTError) as exc:
        registry.ensure("tt-robotics", offline=True)
    assert exc.value.what == "tt-robotics is not installed here, and --offline forbids downloading it."
    assert exc.value.reason == "tool.offline_not_cached"


# -- an upgrade whose build fails ----------------------------------------------------------
@pytest.mark.fakes_only
@pytest.mark.parametrize("offline", [False, True])
def test_a_failed_upgrade_leaves_the_installed_version_and_says_so(
    isolated_dirs, uv_bin, stale_uv_tool, monkeypatch, offline
):
    """e2e-new-2: TT-Robotics' pin moved to a commit that does not build (no web/dist).
    The failed build deleted the working install while installed.toml still named it,
    and offline the error read "tt-robotics is not installed here, and --offline
    forbids downloading it": wrong on both counts. The installed version stays, the
    record stays true, and the error says what happened."""
    paths = get_paths()
    registry = ToolRegistry(paths, ConfigStore(paths), runner=Runner(sudo_command=""))
    stale_uv_tool("tt-robotics")  # recorded at 0000000…, the pin has moved on
    monkeypatch.setenv("FAKE_UV_FAIL", "build")
    with pytest.raises(TTError) as exc:
        registry.ensure("tt-robotics", offline=offline)
    pin = registry.spec("tt-robotics").golden_version[:7]
    err = exc.value
    assert err.what == f"tt-robotics {pin} did not install; the installed 0000000 is unchanged."
    assert err.exit_code == ExitCode.TOOL_FAILED
    assert err.reason == "tool.update_failed"
    assert "web/dist is missing" in err.why
    assert err.next_step == err.__cause__.next_step  # where uv's full output is
    assert err.details["tool"] == "tt-robotics"
    assert err.details["installed"] == "0" * 40
    assert registry.state.get("tt-robotics").version == "0" * 40
    link = paths.tool_bin_dir / "tt-robotics"
    assert link.read_text() == "#!/bin/sh\necho fake tt-robotics\n"
    # The installed one still resolves, so the next call can run it.
    assert registry.resolve("tt-robotics") == link
