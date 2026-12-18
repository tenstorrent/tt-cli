# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""`tt launch jupyter`: the one client here that needs no served model.

What these pin down is the first-run experience on a box with nothing on it —
tt fetches JupyterLab, opens it, and tells someone whose browser is on another
machine how to reach it — and the two commands that work on it afterwards,
`tt launch list` and `tt launch stop jupyter`.
"""

import json
from pathlib import Path

import pytest

from tenstorrent.cli import app
from tenstorrent.commands import launch as launch_cmd
from tenstorrent.errors import ExitCode, TTError
from tenstorrent.launchers import notebook
from tenstorrent.launchers.base import RunningModel

# The real one: `nothing_served` below stands in for it in every test.
_DISCOVER_LOCAL = launch_cmd._discover_local


@pytest.fixture
def jupyter_bin(monkeypatch, tmp_path):
    """A `jupyter` tt resolves without installing anything, through the tool seam."""
    exe = tmp_path / "jupyter"
    exe.write_text("#!/bin/sh\nexit 0\n")
    exe.chmod(0o755)
    monkeypatch.setenv("TT_TOOL_BIN_JUPYTERLAB", str(exe))
    return exe


@pytest.fixture(autouse=True)
def nothing_served(monkeypatch):
    """No model is being served. That is the ordinary case for a notebook, and
    every other client here would refuse to start."""

    def none(appctx, **_):
        raise TTError("No OpenAI-compatible server answered.", exit_code=ExitCode.NO_DEVICES)

    monkeypatch.setattr("tenstorrent.commands.launch._discover_local", none)


@pytest.fixture
def serving(monkeypatch):
    """Put a model behind `_discover_local`, as if `tt serve` were already up."""

    def set_models(*ids: str):
        models = [
            RunningModel(served_id=one, base_url="http://127.0.0.1:8000/v1") for one in ids
        ]
        monkeypatch.setattr("tenstorrent.commands.launch._discover_local", lambda appctx, **_: models)
        return models

    return set_models


@pytest.fixture
def handed_over(monkeypatch):
    """Capture the hand-off: the argv AND the environment the server is started in."""
    calls: list[tuple[list[str], dict]] = []

    def fake_execvpe(file, argv, env):
        calls.append((list(argv), dict(env)))
        raise SystemExit(0)

    monkeypatch.setattr("tenstorrent.tools.runner.os.execvpe", fake_execvpe)
    return calls


@pytest.fixture(autouse=True)
def empty_runtime_dir(monkeypatch, tmp_path):
    """Never read the runtime directory of the machine the suite runs on: a notebook
    the developer happens to have open is not part of any test."""
    monkeypatch.setenv("JUPYTER_RUNTIME_DIR", str(tmp_path / "runtime"))


@pytest.fixture(autouse=True)
def no_display(monkeypatch):
    """A QuietBox in a rack. Tests for the windowed case set one."""
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)


def listed(output: str) -> str:
    """One line, so a rich column that wrapped can still be matched on."""
    return " ".join(output.split())


# -- opening one -------------------------------------------------------------------
@pytest.mark.fakes_only
def test_it_opens_a_notebook_with_nothing_served(runner, jupyter_bin, handed_over, tmp_path):
    """The whole point of it: every other client under `tt launch` stops here."""
    where = tmp_path / "work"
    result = runner.invoke(app, ["launch", "jupyter", "--dir", str(where)])
    assert result.exit_code == 0, result.output
    argv, _ = handed_over[0]
    assert argv[:2] == [str(jupyter_bin), "lab"]
    assert f"--notebook-dir={where}" in argv
    assert where.is_dir()  # made on the way, not left to Jupyter to fail on


@pytest.mark.fakes_only
def test_the_notebook_can_call_tts_tools_by_name(runner, jupyter_bin, handed_over, tmp_path):
    """`!tt-bio predict ...` in a cell, without the person fixing their PATH first."""
    result = runner.invoke(app, ["launch", "jupyter", "--dir", str(tmp_path / "w")])
    assert result.exit_code == 0, result.output
    _, env = handed_over[0]
    first = env["PATH"].split(":")[0]
    assert Path(first).name == "bin"
    assert "tt" in first  # tt's own tool directory, ahead of anything else


@pytest.mark.fakes_only
def test_the_server_is_told_the_token_that_is_in_the_printed_url(
    runner, jupyter_bin, handed_over, tmp_path
):
    """Made here rather than fished out of the server's log, so the URL can be
    printed before the server is up."""
    result = runner.invoke(app, ["launch", "jupyter", "--dir", str(tmp_path / "w")])
    assert result.exit_code == 0, result.output
    _, env = handed_over[0]
    assert f"?token={env['JUPYTER_TOKEN']}" in listed(result.output)


@pytest.mark.fakes_only
def test_a_line_too_long_for_the_terminal_is_printed_whole(
    runner, jupyter_bin, handed_over, tmp_path
):
    """Rich crops a long line rather than folding it, and a URL missing its last ten
    characters is a token that does not work. Everything here is for copying."""
    where = tmp_path / ("deep" + "/deeper" * 12)
    result = runner.invoke(app, ["launch", "jupyter", "--dir", str(where)])
    assert result.exit_code == 0, result.output
    assert str(where) in listed(result.output)


@pytest.mark.fakes_only
def test_the_port_asked_for_is_the_port_used_and_the_port_printed(
    runner, jupyter_bin, handed_over, tmp_path
):
    result = runner.invoke(
        app, ["launch", "jupyter", "--dir", str(tmp_path / "w"), "--port", "9123"]
    )
    assert result.exit_code == 0, result.output
    argv, _ = handed_over[0]
    assert "--port=9123" in argv
    assert "http://localhost:9123/lab" in listed(result.output)


@pytest.mark.fakes_only
def test_with_no_display_it_says_how_to_reach_it_from_your_own_machine(
    runner, jupyter_bin, handed_over, tmp_path, monkeypatch
):
    """`http://localhost:8888` is useless on the machine the person is sitting at."""
    monkeypatch.setenv("SSH_CONNECTION", "10.0.0.5 51234 192.0.2.9 22")
    monkeypatch.setenv("USER", "someone")
    result = runner.invoke(
        app, ["launch", "jupyter", "--dir", str(tmp_path / "w"), "--port", "8899"]
    )
    assert result.exit_code == 0, result.output
    assert "ssh -N -L 8899:localhost:8899 someone@192.0.2.9" in listed(result.output)


@pytest.mark.fakes_only
def test_with_a_display_there_is_no_ssh_advice_and_a_browser_opens(
    runner, jupyter_bin, handed_over, tmp_path, monkeypatch
):
    monkeypatch.setenv("DISPLAY", ":0")
    result = runner.invoke(app, ["launch", "jupyter", "--dir", str(tmp_path / "w")])
    assert result.exit_code == 0, result.output
    assert "ssh -N -L" not in result.output
    argv, _ = handed_over[0]
    assert "--no-browser" not in argv


@pytest.mark.fakes_only
def test_no_browser_is_honoured_even_with_a_display(
    runner, jupyter_bin, handed_over, tmp_path, monkeypatch
):
    monkeypatch.setenv("DISPLAY", ":0")
    result = runner.invoke(
        app, ["launch", "jupyter", "--dir", str(tmp_path / "w"), "--no-browser"]
    )
    assert result.exit_code == 0, result.output
    argv, _ = handed_over[0]
    assert "--no-browser" in argv


@pytest.mark.fakes_only
def test_the_default_place_is_a_notebooks_directory_of_its_own(
    runner, jupyter_bin, handed_over
):
    result = runner.invoke(app, ["launch", "jupyter"])
    assert result.exit_code == 0, result.output
    argv, _ = handed_over[0]
    assert f"--notebook-dir={Path.home() / 'tt-notebooks'}" in argv


# -- a model, when there is one ----------------------------------------------------
@pytest.mark.fakes_only
def test_a_served_model_is_handed_to_the_notebook(
    runner, jupyter_bin, handed_over, serving, tmp_path
):
    """Costs nothing and saves looking it up."""
    serving("Qwen/Qwen3-32B")
    result = runner.invoke(app, ["launch", "jupyter", "--dir", str(tmp_path / "w")])
    assert result.exit_code == 0, result.output
    _, env = handed_over[0]
    assert env["TT_MODEL_URL"] == "http://127.0.0.1:8000/v1"
    assert env["OPENAI_BASE_URL"] == "http://127.0.0.1:8000/v1"
    assert env["TT_MODEL_ID"] == "Qwen/Qwen3-32B"
    assert "Qwen/Qwen3-32B" in listed(result.output)


@pytest.mark.fakes_only
def test_with_nothing_served_the_notebook_is_told_about_no_model(
    runner, jupyter_bin, handed_over, tmp_path
):
    result = runner.invoke(app, ["launch", "jupyter", "--dir", str(tmp_path / "w")])
    assert result.exit_code == 0, result.output
    _, env = handed_over[0]
    assert "TT_MODEL_URL" not in env


@pytest.mark.fakes_only
def test_asking_for_a_model_that_is_not_served_is_an_error(runner, jupyter_bin, tmp_path):
    """Naming one was a request, not a convenience: failing silently would open a
    notebook that cannot reach what it was opened for."""
    result = runner.invoke(
        app, ["launch", "jupyter", "--dir", str(tmp_path / "w"), "--model", "Qwen/Qwen3-32B"]
    )
    assert result.exit_code != 0
    assert "server" in result.output.lower()


@pytest.mark.fakes_only
def test_which_of_several_served_models_can_be_chosen(
    runner, jupyter_bin, handed_over, serving, tmp_path
):
    serving("Qwen/Qwen3-32B", "meta-llama/Llama-3.1-8B")
    result = runner.invoke(
        app,
        ["launch", "jupyter", "--dir", str(tmp_path / "w"), "--model", "Llama-3.1-8B"],
    )
    assert result.exit_code == 0, result.output
    _, env = handed_over[0]
    assert env["TT_MODEL_ID"] == "meta-llama/Llama-3.1-8B"


# -- looking before leaping --------------------------------------------------------
@pytest.mark.fakes_only
def test_a_dry_run_starts_nothing_and_writes_nothing(runner, jupyter_bin, handed_over, tmp_path):
    where = tmp_path / "work"
    result = runner.invoke(
        app, ["launch", "jupyter", "--dir", str(where), "--dry-run"]
    )
    assert result.exit_code == 0, result.output
    assert handed_over == []
    assert not where.exists()
    assert "Would run:" in listed(result.output)


@pytest.mark.fakes_only
def test_a_dry_run_works_before_jupyter_is_installed(runner, handed_over, tmp_path, monkeypatch):
    """It must not fetch 190 MB to tell you what it would do."""
    monkeypatch.delenv("TT_TOOL_BIN_JUPYTERLAB", raising=False)
    monkeypatch.setattr("tenstorrent.launchers.apps.jupyter.shutil.which", lambda name: None)
    result = runner.invoke(
        app, ["launch", "jupyter", "--dir", str(tmp_path / "w"), "--dry-run"]
    )
    assert result.exit_code == 0, result.output
    assert handed_over == []


@pytest.mark.fakes_only
def test_json_says_where_it_would_go_and_that_it_started_nothing(
    runner, jupyter_bin, tmp_path
):
    where = tmp_path / "work"
    result = runner.invoke(
        app, ["launch", "jupyter", "--dir", str(where), "--port", "8901", "--json"]
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["directory"] == str(where)
    assert data["port"] == 8901
    assert data["model"] is None
    assert data["command"][1] == "lab"
    # No server was started, so `started` says so and the URL carries no token: a
    # working one minted for a server that will not exist is a secret for nothing.
    assert data["started"] is False
    assert data["url"] == "http://localhost:8901/lab"


@pytest.mark.fakes_only
def test_json_does_not_create_the_notebook_directory(runner, jupyter_bin, tmp_path):
    """It reports what a run would do. A run is what makes the directory."""
    where = tmp_path / "work"
    assert runner.invoke(app, ["launch", "jupyter", "--dir", str(where), "--json"]).exit_code == 0
    assert not where.exists()


@pytest.mark.fakes_only
def test_json_installs_nothing(runner, monkeypatch, tmp_path):
    """Same reason as `--dry-run`: answering a question is not worth 190 MB."""
    monkeypatch.delenv("TT_TOOL_BIN_JUPYTERLAB", raising=False)
    monkeypatch.setattr("tenstorrent.launchers.apps.jupyter.shutil.which", lambda name: None)
    result = runner.invoke(app, ["launch", "jupyter", "--dir", str(tmp_path / "w"), "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["started"] is False


@pytest.mark.fakes_only
def test_json_mode_never_hands_the_terminal_over(runner, jupyter_bin, handed_over, tmp_path):
    """Emitting clean JSON and handing the terminal to a server are exclusive."""
    result = runner.invoke(
        app, ["launch", "jupyter", "--dir", str(tmp_path / "w"), "--json"]
    )
    assert result.exit_code == 0, result.output
    assert handed_over == []


# -- in the catalogue, and afterwards ----------------------------------------------
@pytest.mark.fakes_only
def test_the_group_help_offers_it_beside_the_other_clients(runner):
    result = runner.invoke(app, ["launch", "--help"])
    assert result.exit_code == 0
    assert "jupyter" in result.output


@pytest.mark.fakes_only
def test_list_says_tt_installs_it_rather_than_telling_you_to(runner, monkeypatch):
    """"needs jupyter" would be a chore to hand someone for a thing tt fetches."""
    monkeypatch.delenv("TT_TOOL_BIN_JUPYTERLAB", raising=False)
    monkeypatch.setattr("tenstorrent.launchers.apps.jupyter.shutil.which", lambda name: None)
    result = runner.invoke(app, ["launch", "list"])
    assert result.exit_code == 0, result.output
    # Rich wraps the status column, so match a fragment: the phrase is "installs on use".
    assert "installs on" in listed(result.output)
    assert "needs jupyter" not in listed(result.output)


@pytest.mark.fakes_only
def test_list_says_a_notebook_needs_no_model(runner, jupyter_bin):
    result = runner.invoke(app, ["launch", "list", "--json"])
    assert result.exit_code == 0, result.output
    rows = {row["tool"]: row for row in json.loads(result.stdout)}
    assert rows["jupyter"]["needs_model"] is False
    assert rows["jupyter"]["kind"] == "notebook"
    assert rows["jupyter"]["installs"] is True
    assert all(row["needs_model"] for name, row in rows.items() if name != "jupyter")


@pytest.mark.fakes_only
def test_list_shows_a_notebook_that_is_running(runner, monkeypatch, tmp_path):
    _jupyter_reporting(monkeypatch, tmp_path, ports=[8888])
    result = runner.invoke(app, ["launch", "list", "--json"])
    assert result.exit_code == 0, result.output
    rows = {row["tool"]: row for row in json.loads(result.stdout)}
    assert rows["jupyter"]["state"] == "running"


@pytest.mark.fakes_only
def test_listing_containers_still_reads_the_way_it_did(runner, jupyter_bin):
    """`container_state` is what the hardware smoke test reads; it stays container-only."""
    result = runner.invoke(app, ["launch", "list", "--json"])
    assert result.exit_code == 0, result.output
    rows = {row["tool"]: row for row in json.loads(result.stdout)}
    assert rows["jupyter"]["container_state"] is None
    assert "container_state" in rows["openwebui"]


def _jupyter_reporting(monkeypatch, tmp_path, ports: list[int]) -> Path:
    """A `jupyter` that reports `ports` as running and logs what it was asked."""
    log = tmp_path / "jupyter.jsonl"
    exe = tmp_path / "jupyter"
    listing = "\n".join(
        json.dumps({"port": p, "pid": 1000 + p, "root_dir": f"/home/user/nb{p}", "token": "t"})
        for p in ports
    )
    exe.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "open(os.environ['FAKE_JUPYTER_LOG'], 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "if sys.argv[1:3] == ['server', 'list']:\n"
        f"    print({listing!r})\n"
        "sys.exit(0)\n"
    )
    exe.chmod(0o755)
    monkeypatch.setenv("TT_TOOL_BIN_JUPYTERLAB", str(exe))
    monkeypatch.setenv("FAKE_JUPYTER_LOG", str(log))
    return log


@pytest.mark.fakes_only
def test_stop_shuts_the_notebook_server_down(runner, monkeypatch, tmp_path):
    log = _jupyter_reporting(monkeypatch, tmp_path, ports=[8888])
    result = runner.invoke(app, ["launch", "stop", "jupyter"])
    assert result.exit_code == 0, result.output
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert ["server", "stop", "8888"] in calls


@pytest.mark.fakes_only
def test_stop_with_no_notebook_running_says_so(runner, monkeypatch, tmp_path):
    log = _jupyter_reporting(monkeypatch, tmp_path, ports=[])
    result = runner.invoke(app, ["launch", "stop", "jupyter"])
    assert result.exit_code == 0, result.output
    assert "not running" in result.output
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert not [c for c in calls if c[:2] == ["server", "stop"]]


@pytest.mark.fakes_only
def test_stop_will_not_guess_between_two_peoples_notebooks(runner, monkeypatch, tmp_path):
    log = _jupyter_reporting(monkeypatch, tmp_path, ports=[8888, 8890])
    result = runner.invoke(app, ["launch", "stop", "jupyter"])
    assert result.exit_code == ExitCode.USAGE
    flat = " ".join(result.output.replace("\u2502", " ").split())
    assert "8888 /home/user/nb8888" in flat and "8890 /home/user/nb8890" in flat
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert not [c for c in calls if c[:2] == ["server", "stop"]]


@pytest.mark.fakes_only
def test_the_commands_it_offers_name_a_jupyter_the_user_can_actually_run(
    runner, monkeypatch, tmp_path
):
    """tt's tool directory is not on anyone's PATH -- that is what DEVSTACK-659 is
    about -- so `jupyter server stop 8888` on its own would be `command not found`
    for the one user this advice is written for."""
    _jupyter_reporting(monkeypatch, tmp_path, ports=[8888, 8890])
    result = runner.invoke(app, ["launch", "stop", "jupyter"])
    flat = " ".join(result.output.replace("\u2502", " ").split())
    assert f"{tmp_path / 'jupyter'} server stop <port>" in flat


# -- the port it actually uses -----------------------------------------------------
@pytest.fixture
def taken_port():
    """A port something else is really listening on, for the length of one test."""
    import socket

    with socket.socket() as held:
        held.bind(("127.0.0.1", 0))
        held.listen(1)
        yield held.getsockname()[1]


@pytest.mark.fakes_only
def test_a_busy_default_port_moves_up_and_the_url_follows(
    runner, jupyter_bin, handed_over, taken_port, monkeypatch, tmp_path
):
    """`jupyter lab --port=N` walks up to fifty ports by itself when N is taken, and
    says so in a banner nobody reads. tt prints the URL and the `ssh -L` line before
    the server starts, so it has to pick the port itself or print one that is wrong."""
    monkeypatch.setattr(notebook, "DEFAULT_PORT", taken_port)
    result = runner.invoke(app, ["launch", "jupyter", "--dir", str(tmp_path / "w")])
    assert result.exit_code == 0, result.output
    argv, _ = handed_over[0]
    # Not the exact next port: on a busy machine the one above may be taken too.
    # What matters is that it moved, and that everything printed moved with it.
    used = int(next(a for a in argv if a.startswith("--port=")).split("=")[1])
    assert used > taken_port
    assert f"localhost:{used}" in listed(result.output)
    assert f"is in use; using {used} instead" in listed(result.output)


@pytest.mark.fakes_only
def test_the_ssh_line_names_the_port_it_moved_to(
    runner, jupyter_bin, handed_over, taken_port, monkeypatch, tmp_path
):
    """The line is there to be pasted into a terminal on another machine. Built from
    a port the server is not on, the tunnel it opens connects to nothing."""
    monkeypatch.setattr(notebook, "DEFAULT_PORT", taken_port)
    result = runner.invoke(app, ["launch", "jupyter", "--dir", str(tmp_path / "w")])
    argv, _ = handed_over[0]
    moved = int(next(a for a in argv if a.startswith("--port=")).split("=")[1])
    assert moved != taken_port
    assert f"ssh -N -L {moved}:localhost:{moved}" in listed(result.output)


@pytest.mark.fakes_only
def test_a_port_the_user_named_is_theirs_busy_or_not(
    runner, jupyter_bin, handed_over, taken_port, tmp_path
):
    """The rule `tt serve` already uses for a web port: tt moves off a default, never
    off a port someone asked for by name."""
    result = runner.invoke(
        app, ["launch", "jupyter", "--dir", str(tmp_path / "w"), "--port", str(taken_port)]
    )
    assert result.exit_code == ExitCode.UNSUPPORTED
    assert f"Port {taken_port} is already in use" in listed(result.output)
    assert handed_over == []


@pytest.mark.fakes_only
def test_a_busy_port_says_whose_notebook_has_it(
    runner, jupyter_bin, handed_over, taken_port, monkeypatch, tmp_path
):
    """tt can see the notebook servers on this machine, so when one of them is what
    is in the way it says which -- a root directory the person will recognise."""
    monkeypatch.setattr(notebook, "DEFAULT_PORT", taken_port)
    monkeypatch.setattr(
        notebook,
        "running",
        lambda executable, runner: [notebook.Server(taken_port, "/home/user/someone-elses")],
    )
    result = runner.invoke(app, ["launch", "jupyter", "--dir", str(tmp_path / "w")])
    assert result.exit_code == 0, result.output
    assert "by a notebook rooted at /home/user/someone-elses" in listed(result.output)


@pytest.mark.fakes_only
def test_json_and_dry_run_name_the_port_a_run_would_move_to(
    runner, jupyter_bin, taken_port, monkeypatch, tmp_path
):
    """Neither starts a server, but both say what a run would do, and a run moves
    off a busy default. A plan that names the busy port names one nothing serves on."""
    monkeypatch.setattr(notebook, "DEFAULT_PORT", taken_port)
    result = runner.invoke(app, ["launch", "jupyter", "--dir", str(tmp_path / "w"), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["port"] > taken_port
    assert f"--port={payload['port']}" in payload["command"]

    result = runner.invoke(app, ["launch", "jupyter", "--dir", str(tmp_path / "w"), "--dry-run"])
    assert result.exit_code == 0, result.output
    said = listed(result.output)
    assert f"--port={taken_port}" not in said
    assert f"Port {taken_port} is in use; using" in said


@pytest.mark.fakes_only
def test_a_dry_run_reports_a_port_named_by_hand_as_asked(
    runner, jupyter_bin, taken_port, tmp_path
):
    """Nothing binds it here; the run is where a busy one is refused."""
    result = runner.invoke(
        app,
        ["launch", "jupyter", "--dir", str(tmp_path / "w"), "--port", str(taken_port), "--json"],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["port"] == taken_port


# -- a tool's own server is not a reason to stop a notebook ---------------------------
@pytest.mark.parametrize(("extra", "refuses"), [([], False), (["--model", "boltz2"], True)])
def test_only_a_request_for_a_model_is_refused_over_a_tool_server(
    runner, jupyter_bin, handed_over, monkeypatch, tmp_path, extra, refuses
):
    """With a tt-bio controller the only thing served, `_discover_local` refuses by
    printing an error. Without `--model` the notebook opens anyway, so it must not
    have been asked to: the error and then a notebook, or two JSON documents."""
    asked = []

    def nothing(appctx, *, refuse=True):
        asked.append(refuse)
        raise TTError("No OpenAI-compatible server answered.", exit_code=ExitCode.NO_DEVICES)

    monkeypatch.setattr("tenstorrent.commands.launch._discover_local", nothing)
    result = runner.invoke(app, ["launch", "jupyter", "--dir", str(tmp_path / "w"), *extra])
    assert asked == [refuses]
    assert (result.exit_code == 0) is not refuses


def test_discovery_can_be_asked_not_to_refuse(monkeypatch):
    def unreachable(url):
        raise TTError("No OpenAI-compatible server answered.", exit_code=ExitCode.NO_DEVICES)

    def refused(*args, **kwargs):
        raise AssertionError("refused, and printed, for a caller that goes on anyway")

    monkeypatch.setattr(launch_cmd, "_local_candidate_ports", lambda appctx: [])
    monkeypatch.setattr(launch_cmd, "discover", unreachable)
    monkeypatch.setattr(launch_cmd.toolmodels, "refuse_non_openai", refused)
    with pytest.raises(TTError) as caught:
        _DISCOVER_LOCAL(None, refuse=False)
    assert caught.value.exit_code == ExitCode.NO_DEVICES


@pytest.mark.fakes_only
def test_no_browser_still_says_how_to_reach_it_from_your_own_machine(
    runner, jupyter_bin, handed_over, monkeypatch, tmp_path
):
    """Asking for no browser on a box that has a display means opening it elsewhere,
    which is the one case the `ssh -L` line is for."""
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setenv("SSH_CONNECTION", "10.0.0.5 51000 10.0.0.9 22")
    result = runner.invoke(
        app, ["launch", "jupyter", "--dir", str(tmp_path / "w"), "--no-browser"]
    )
    assert result.exit_code == 0, result.output
    assert "ssh -N -L" in listed(result.output)
