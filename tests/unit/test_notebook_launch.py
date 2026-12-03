# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""The host-mode notebook machinery that `tt launch jupyter` and `tt bio` share.

These are the parts that have to be right before a chip is anywhere near it: what
the URL says, what the person is told when their browser is on another machine,
and what tt can see of a server it did not start.
"""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from tenstorrent.errors import ExitCode, TTError
from tenstorrent.launchers import LAUNCHERS, notebook
from tenstorrent.launchers.apps.jupyter import BIO_TOOL, TOOL, Jupyter
from tenstorrent.launchers.base import LaunchEnv
from tenstorrent.output import OutputManager
from tenstorrent.tools.runner import CaptureResult


@pytest.fixture(autouse=True)
def empty_runtime_dir(monkeypatch, tmp_path):
    """Never read the runtime directory of the machine the suite runs on: a notebook
    the developer happens to have open is not part of any test."""
    monkeypatch.setenv("JUPYTER_RUNTIME_DIR", str(tmp_path / "runtime"))


class FakeRunner:
    """A `jupyter` that answers `server list --json` with whatever it was given."""

    def __init__(self, listing: str = "", returncode: int = 0):
        self.listing = listing
        self.returncode = returncode
        self.calls: list[list[str]] = []

    def capture(self, argv, **kwargs):
        self.calls.append(list(argv))
        return CaptureResult(returncode=self.returncode, stdout=self.listing, stderr="")

    def stream(self, argv, **kwargs):
        self.calls.append(list(argv))
        return 0


def server_line(port: int, root: str = "/home/user/tt-notebooks", token: str = "abc") -> str:
    return (
        f'{{"base_url": "/", "hostname": "localhost", "password": false, '
        f'"pid": {1000 + port}, "port": {port}, "root_dir": "{root}", '
        f'"secure": false, "sock": "", "token": "{token}", '
        f'"url": "http://localhost:{port}/"}}'
    )


def env_for(runner, executable: str = "/opt/jupyter") -> LaunchEnv:
    return LaunchEnv(executable=executable, runner=runner, output=OutputManager())


# -- the URL ----------------------------------------------------------------------
def test_the_url_opens_the_lab_when_no_file_was_asked_for():
    assert notebook.url_for(8888) == "http://localhost:8888/lab"


def test_the_url_opens_the_file_tt_wants_read():
    """JupyterLab lands on the Launcher otherwise, and someone sent there has to
    guess which of the files in the directory they came for."""
    url = notebook.url_for(8888, "tok", "start.ipynb")
    assert url == "http://localhost:8888/lab/tree/start.ipynb?token=tok"


def test_the_url_carries_the_token_so_it_can_be_printed_before_the_server_is_up():
    assert notebook.url_for(9999, "s3cret").endswith("/lab?token=s3cret")


def test_a_server_reports_its_own_url():
    one = notebook.Server(port=8890, root_dir="/w", token="t")
    assert one.url("a.ipynb") == "http://localhost:8890/lab/tree/a.ipynb?token=t"


def test_a_fresh_token_is_long_and_never_the_same_one_twice():
    first, second = notebook.new_token(), notebook.new_token()
    assert first != second
    assert len(first) >= 32


# -- the command ------------------------------------------------------------------
def test_the_command_says_where_the_notebooks_are_and_which_port(tmp_path):
    argv = notebook.lab_argv("/opt/jupyter", port=9100, directory=tmp_path, browser=False)
    assert argv[:2] == ["/opt/jupyter", "lab"]
    assert f"--notebook-dir={tmp_path}" in argv
    assert "--port=9100" in argv


def test_no_browser_is_asked_for_only_when_tt_wants_none(tmp_path):
    headless = notebook.lab_argv("jupyter", port=1, directory=tmp_path, browser=False)
    windowed = notebook.lab_argv("jupyter", port=1, directory=tmp_path, browser=True)
    assert "--no-browser" in headless
    assert "--no-browser" not in windowed


def test_a_named_notebook_is_where_any_browser_lands(tmp_path):
    """Including one the person opens themselves from the URL tt printed."""
    argv = notebook.lab_argv(
        "jupyter", port=1, directory=tmp_path, notebook="start.ipynb", browser=False
    )
    assert "--ServerApp.default_url=/lab/tree/start.ipynb" in argv


# -- reaching it from somewhere else ----------------------------------------------
def test_with_a_display_the_url_is_the_whole_story():
    assert notebook.directions("http://localhost:8888/lab", 8888, display=True) == [
        "Notebook: http://localhost:8888/lab"
    ]


def test_without_a_display_the_ssh_line_is_printed_with_the_port_filled_in():
    lines = notebook.directions("http://localhost:8890/lab", 8890, display=False, target="me@box")
    assert "Notebook: http://localhost:8890/lab" in lines
    assert "  ssh -N -L 8890:localhost:8890 me@box" in lines


def test_the_ssh_line_uses_the_address_the_person_came_in_on():
    """This machine's own idea of its name often does not resolve from outside."""
    environ = {"SSH_CONNECTION": "10.0.0.5 51234 192.0.2.9 22", "USER": "someone"}
    assert notebook.ssh_target(environ) == "someone@192.0.2.9"


def test_without_ssh_the_target_falls_back_to_this_machines_name(monkeypatch):
    monkeypatch.setattr("tenstorrent.launchers.notebook.socket.gethostname", lambda: "quietbox")
    assert notebook.ssh_target({"USER": "someone"}) == "someone@quietbox"
    assert notebook.ssh_target({}) == "quietbox"


def test_a_display_is_the_same_test_the_rest_of_tt_uses(monkeypatch):
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    assert notebook.has_display() is False
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    assert notebook.has_display() is True


# -- what a cell can run ----------------------------------------------------------
def test_tts_tools_go_on_the_path_so_a_cell_can_call_them_by_name():
    """A notebook tt wrote fails on its own first cell otherwise: nothing else puts
    tt's tool directory on the PATH of the shell that started tt."""
    env = notebook.with_tools_on_path({"PATH": "/usr/bin:/bin"}, "/opt/tt/bin")
    assert env["PATH"] == "/opt/tt/bin:/usr/bin:/bin"


def test_tts_tools_go_first_so_the_pinned_copy_wins():
    env = notebook.with_tools_on_path({"PATH": "/elsewhere/bin"}, "/opt/tt/bin")
    assert env["PATH"].split(os.pathsep)[0] == "/opt/tt/bin"


def test_a_path_that_already_leads_with_it_is_left_alone():
    """Otherwise `tt bio notebook` inside a notebook would grow the PATH each time."""
    before = {"PATH": "/opt/tt/bin:/usr/bin"}
    assert notebook.with_tools_on_path(before, "/opt/tt/bin")["PATH"] == "/opt/tt/bin:/usr/bin"


def test_the_rest_of_the_environment_is_carried_through():
    env = notebook.with_tools_on_path({"PATH": "/usr/bin", "HOME": "/home/user"}, "/opt/tt/bin")
    assert env["HOME"] == "/home/user"


def test_an_environment_with_no_path_still_gets_one():
    env = notebook.with_tools_on_path({}, "/opt/tt/bin")
    assert env["PATH"].startswith("/opt/tt/bin")


# -- what tt can see ---------------------------------------------------------------
def test_every_server_on_the_machine_is_seen_not_only_tts_own():
    runner = FakeRunner("\n".join([server_line(8888), server_line(8890, "/srv/notebooks")]))
    servers = notebook.running("/opt/jupyter", runner)
    assert [s.port for s in servers] == [8888, 8890]
    assert servers[1].root_dir == "/srv/notebooks"
    assert servers[0].token == "abc"
    assert runner.calls == [["/opt/jupyter", "server", "list", "--json"]]


def test_a_warning_printed_above_the_listing_is_not_a_server():
    runner = FakeRunner("Warning: something\n" + server_line(8888))
    assert [s.port for s in notebook.running("/opt/jupyter", runner)] == [8888]


def test_a_line_that_is_not_the_shape_tt_expects_is_skipped():
    runner = FakeRunner('{"port": "not a number"}\n' + server_line(8888))
    assert [s.port for s in notebook.running("/opt/jupyter", runner)] == [8888]


def test_a_jupyter_that_fails_falls_back_to_the_runtime_directory():
    """A subprocess that would not run is not evidence the machine is idle, and the
    directory it reads is one tt can read for itself."""
    assert notebook.running("/opt/jupyter", FakeRunner(returncode=1)) == []


def test_a_jupyter_that_fails_still_finds_a_server_tt_can_see(monkeypatch, tmp_path):
    write_runtime(monkeypatch, tmp_path, 8899)
    found = notebook.running("/opt/jupyter", FakeRunner(returncode=1))
    assert [one.port for one in found] == [8899]


def test_no_jupyter_at_all_reports_no_servers():
    assert notebook.running(None, FakeRunner()) == []


def test_stopping_asks_jupyter_to_shut_the_port_down():
    """Jupyter's own command, so kernels stop and files are saved."""
    runner = FakeRunner()
    notebook.stop("/opt/jupyter", runner, 8890)
    assert runner.calls == [["/opt/jupyter", "server", "stop", "8890"]]


# -- the adapter -------------------------------------------------------------------
def test_jupyter_is_one_of_the_clients_tt_knows():
    assert LAUNCHERS["jupyter"].id == "jupyter"


def test_it_is_the_one_client_that_needs_no_served_model():
    needless = [name for name, one in LAUNCHERS.items() if not getattr(one, "needs_model", True)]
    assert needless == ["jupyter"]


def test_a_running_server_makes_the_service_running():
    assert Jupyter().service_state("/opt/jupyter", FakeRunner(server_line(8888))) == "running"


def test_no_running_server_makes_the_service_stopped():
    assert Jupyter().service_state("/opt/jupyter", FakeRunner()) == "stopped"


def test_with_no_jupyter_and_nothing_running_the_state_is_stopped():
    assert Jupyter().service_state(None, FakeRunner()) == "stopped"


def test_stop_shuts_down_the_one_server_that_is_running():
    runner = FakeRunner(server_line(8888))
    Jupyter().stop(env_for(runner))
    assert ["/opt/jupyter", "server", "stop", "8888"] in runner.calls


def test_stop_with_nothing_running_does_nothing():
    runner = FakeRunner()
    Jupyter().stop(env_for(runner))
    assert [c for c in runner.calls if "stop" in c] == []


def test_two_servers_are_named_rather_than_guessed_between():
    """They are someone's open notebooks: tt says which is which and stops neither."""
    runner = FakeRunner("\n".join([server_line(8888, "/home/user/a"), server_line(8890, "/b")]))
    with pytest.raises(TTError) as err:
        Jupyter().stop(env_for(runner))
    assert err.value.exit_code == ExitCode.USAGE
    assert "8888   /home/user/a" in err.value.next_step
    assert "8890   /b" in err.value.next_step
    # Spelled with the path tt resolved, once and on a line of its own: tt's tool
    # directory is not on anyone's PATH, so a bare `jupyter` would not run, and a
    # long command repeated per server would be the thing that wraps.
    assert "/opt/jupyter server stop <port>" in err.value.next_step
    assert "/home/user/a" in err.value.next_step  # which is which
    assert err.value.details["ports"] == [8888, 8890]
    assert [c for c in runner.calls if "stop" in c] == []


def test_nothing_is_written_to_anyones_config_so_there_is_nothing_to_undo():
    assert Jupyter().disconnect_plan("/opt/jupyter", FakeRunner()) is None


def test_the_shared_connect_path_does_not_drive_this_one():
    """`tt launch jupyter` is its own command; these exist to satisfy the protocol."""
    adapter = Jupyter()
    with pytest.raises(NotImplementedError):
        adapter.plan(None, None, executable=None, runner=None)
    with pytest.raises(NotImplementedError):
        adapter.apply(None, None, None)
    with pytest.raises(NotImplementedError):
        adapter.handoff(None, None, None)


class FakeRegistry:
    """tt's tool registry, down to the two tools `locate` asks it about."""

    def __init__(self, installed: str | None, bio: str | None = None):
        self.installed = installed
        self.bio = bio
        self.installs = 0

    def resolve(self, name: str) -> Path:
        assert name in (TOOL, BIO_TOOL), name
        found = self.installed if name == TOOL else self.bio
        if found is None:
            raise TTError(f"Required tool {name!r} is not installed.")
        return Path(found)

    def ensure(self, name: str, **kwargs) -> Path:
        self.installs += 1
        return Path("/installed/jupyter")


def context_with(registry: FakeRegistry, tools_dir: Path | str = "/tools") -> SimpleNamespace:
    return SimpleNamespace(registry=registry, paths=SimpleNamespace(tools_dir=Path(tools_dir)))


def test_tt_finds_the_jupyter_it_installed_before_any_other(monkeypatch):
    monkeypatch.setattr(
        "tenstorrent.launchers.apps.jupyter.shutil.which", lambda name: "/usr/bin/jupyter"
    )
    found = Jupyter().locate(context_with(FakeRegistry("/opt/tt/bin/jupyter")))
    assert found == "/opt/tt/bin/jupyter"


def test_without_tts_own_it_finds_the_one_in_tt_bios_environment(tmp_path, monkeypatch):
    """The case `tt launch stop jupyter` exists for on a box that only folds: the
    one notebook running came from `tt bio`, and tt has no `jupyterlab` of its own
    -- supplement.toml keeps that off a machine that never ran `tt launch jupyter`."""
    monkeypatch.setattr(
        "tenstorrent.launchers.apps.jupyter.shutil.which", lambda name: "/usr/bin/jupyter"
    )
    venv = tmp_path / "tools" / "tt-bio" / "bin"
    venv.mkdir(parents=True)
    (venv / "tt-bio").touch()
    (venv / "jupyter").touch()

    found = Jupyter().locate(
        context_with(FakeRegistry(None, bio=str(venv / "tt-bio")), tools_dir=tmp_path / "tools")
    )

    assert found == str(venv / "jupyter")


def test_a_tt_bio_with_no_notebook_beside_it_is_not_mistaken_for_one(tmp_path, monkeypatch):
    """An older tt-bio, installed before jupyterlab was in its `deps`."""
    monkeypatch.setattr(
        "tenstorrent.launchers.apps.jupyter.shutil.which", lambda name: "/usr/bin/jupyter"
    )
    venv = tmp_path / "tools" / "tt-bio" / "bin"
    venv.mkdir(parents=True)
    (venv / "tt-bio").touch()

    found = Jupyter().locate(
        context_with(FakeRegistry(None, bio=str(venv / "tt-bio")), tools_dir=tmp_path / "tools")
    )

    assert found == "/usr/bin/jupyter"


def test_without_tts_own_or_tt_bios_it_falls_back_to_one_the_person_installed(monkeypatch):
    monkeypatch.setattr(
        "tenstorrent.launchers.apps.jupyter.shutil.which", lambda name: "/usr/bin/jupyter"
    )
    assert Jupyter().locate(context_with(FakeRegistry(None))) == "/usr/bin/jupyter"


def test_with_no_jupyter_anywhere_nothing_is_found(monkeypatch):
    monkeypatch.setattr("tenstorrent.launchers.apps.jupyter.shutil.which", lambda name: None)
    assert Jupyter().locate(context_with(FakeRegistry(None))) is None


def test_locating_never_installs_anything(monkeypatch):
    """`tt launch list` and `tt launch stop` ask this: neither should set 190 MB
    downloading because someone listed their clients."""
    monkeypatch.setattr("tenstorrent.launchers.apps.jupyter.shutil.which", lambda name: None)
    registry = FakeRegistry(None)
    Jupyter().locate(context_with(registry))
    assert registry.installs == 0


# -- seeing a notebook tt has no Jupyter for ---------------------------------------
def _gone(pid, signal):
    """`os.kill` for a pid nothing holds. Patched in rather than guessing an unused
    number: every pid in the legal range is one the machine may allocate while the
    suite runs, and a test that depends on which are free is a test that flakes."""
    raise ProcessLookupError(pid)


def write_runtime(monkeypatch, tmp_path, *ports: int, pid: int | None = None) -> Path:
    """A runtime directory with a `jpserver-*.json` per port, as Jupyter writes it."""
    where = tmp_path / "runtime"
    where.mkdir(exist_ok=True)
    monkeypatch.setenv("JUPYTER_RUNTIME_DIR", str(where))
    for port in ports:
        (where / f"jpserver-{port}.json").write_text(
            json.dumps(
                {
                    "port": port,
                    "pid": os.getpid() if pid is None else pid,
                    "root_dir": f"/home/user/nb{port}",
                    "token": "t",
                    "url": f"http://localhost:{port}/",
                }
            )
        )
    return where


def test_a_notebook_is_seen_even_with_no_jupyter_for_tt_to_ask(monkeypatch, tmp_path):
    """`tt bio` opens one with tt-bio's own Jupyter. Reporting "nothing running"
    because tt has not installed a Jupyter of its own would be a lie."""
    write_runtime(monkeypatch, tmp_path, 8888)
    assert [s.port for s in notebook.running(None, FakeRunner())] == [8888]


def test_a_server_whose_process_is_gone_is_not_running(monkeypatch, tmp_path):
    """Jupyter leaves the file behind when it is killed rather than stopped."""
    write_runtime(monkeypatch, tmp_path, 8888, pid=424242)
    monkeypatch.setattr(notebook.os, "kill", _gone)
    assert notebook.running(None, FakeRunner()) == []


def test_a_runtime_file_that_is_not_json_is_skipped(monkeypatch, tmp_path):
    where = write_runtime(monkeypatch, tmp_path, 8888)
    (where / "jpserver-9999.json").write_text("half a fi")
    assert [s.port for s in notebook.running(None, FakeRunner())] == [8888]


def test_no_runtime_directory_at_all_is_no_servers(monkeypatch, tmp_path):
    monkeypatch.setenv("JUPYTER_RUNTIME_DIR", str(tmp_path / "never-made"))
    assert notebook.running(None, FakeRunner()) == []


def test_jupyters_own_default_runtime_directory_is_the_one_tt_reads(monkeypatch, tmp_path):
    """Every Jupyter on the machine shares it, which is why tt can see bio's."""
    monkeypatch.delenv("JUPYTER_RUNTIME_DIR", raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "share"))
    assert notebook.runtime_dir() == tmp_path / "share" / "jupyter" / "runtime"


def test_a_notebook_tt_cannot_stop_is_said_to_be_running(monkeypatch, tmp_path):
    write_runtime(monkeypatch, tmp_path, 8888)
    assert Jupyter().service_state(None, FakeRunner()) == "running"


def test_stopping_one_tt_has_no_jupyter_for_says_what_to_do_instead(monkeypatch, tmp_path):
    """Rather than reporting it stopped, or crashing on a None executable."""
    write_runtime(monkeypatch, tmp_path, 8888)
    runner = FakeRunner()
    with pytest.raises(TTError) as err:
        Jupyter().stop(LaunchEnv(executable=None, runner=runner, output=OutputManager()))
    assert err.value.exit_code == ExitCode.TOOL_MISSING
    assert "8888" in err.value.what
    assert "Ctrl-C" in err.value.next_step
    assert runner.calls == []


# -- tt itself on the notebook's PATH ----------------------------------------------
def test_both_directories_go_on_first_in_the_order_given():
    env = notebook.with_tools_on_path({"PATH": "/usr/bin"}, "/opt/tt/bin", "/opt/tt")
    assert env["PATH"].split(os.pathsep)[:2] == ["/opt/tt/bin", "/opt/tt"]


def test_a_directory_already_further_along_is_moved_to_the_front_not_repeated():
    """Otherwise the notebook would find whichever came first, which is the one tt
    did not install -- and the PATH would grow a duplicate every time."""
    env = notebook.with_tools_on_path({"PATH": "/usr/bin:/opt/tt"}, "/opt/tt/bin", "/opt/tt")
    assert env["PATH"] == "/opt/tt/bin:/opt/tt:/usr/bin"


def test_tt_dir_is_the_running_interpreters_script_directory(monkeypatch):
    """`argv[0]` is whatever the caller typed: a bare name, or a relative path that
    means nothing once the notebook has changed directory."""
    monkeypatch.setattr(notebook.sys, "executable", "/opt/venv/bin/python")
    assert notebook.tt_dir() == Path("/opt/venv/bin")
