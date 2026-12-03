# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""`tt bio start` — the seeded notebook, and handing the terminal to jupyter."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pytest

from tenstorrent.backends.bio import compiler
from tenstorrent.cli import app
from tenstorrent.commands import bio_example
from tenstorrent.launchers import notebook as host_notebook
from tenstorrent.commands.bio import GRANT_ENV, _jupyter_beside, bio_app
from tenstorrent.commands.bio_notebook import (
    STARTER_NAME,
    starter_notebook,
    write_starter,
)
from tenstorrent.errors import ExitCode


@pytest.fixture(autouse=True)
def _handoff(bio_handoff):
    """autouse so no test in this file can reach a real os.execvpe."""
    return bio_handoff


@pytest.fixture
def jupyter_beside_tt_bio(bio_bin, fake_bin, monkeypatch, tmp_path):
    """tt-bio resolves to a venv that also has `jupyter`, as `--with` produces."""
    venv_bin = tmp_path / "tool-venv" / "bin"
    venv_bin.mkdir(parents=True)
    tt_bio = venv_bin / "tt-bio"
    tt_bio.write_text((fake_bin / "tt-bio").read_text())
    tt_bio.chmod(0o755)
    jupyter = venv_bin / "jupyter"
    jupyter.write_text("#!/bin/sh\nexit 0\n")
    jupyter.chmod(0o755)
    monkeypatch.setenv("TT_TOOL_BIN_TT_BIO", str(tt_bio))
    return venv_bin


# -- the seeded notebook ---------------------------------------------------------------
def test_the_starter_notebook_is_valid_nbformat():
    doc = starter_notebook([0, 1])
    assert doc["nbformat"] == 4
    assert doc["metadata"]["kernelspec"]["name"] == "python3"
    for cell in doc["cells"]:
        assert cell["cell_type"] in ("markdown", "code")
        assert isinstance(cell["source"], list)
        # nbformat 4.5+ requires a unique cell id and warns that its absence becomes
        # a hard error; without this the seeded file rots into an invalid notebook.
        assert cell["id"]
        if cell["cell_type"] == "code":
            # nbformat requires these on a code cell; a notebook missing them opens
            # as "not trusted" or fails to load outright.
            assert "outputs" in cell and "execution_count" in cell
    ids = [c["id"] for c in doc["cells"]]
    assert len(set(ids)) == len(ids), "cell ids must be unique"


def test_the_granted_chips_are_named_in_the_notebook():
    text = json.dumps(starter_notebook([2, 3]))
    assert "Chip(s) 2, 3" in text


def test_the_notebook_does_not_claim_the_chips_stay_reserved():
    """The fold cell goes through `tt bio predict`, which works the chips out again
    when it runs. So the opening line says they were free when the notebook opened,
    and that each cell checks again -- not that they are held for this tab. A served
    model started an hour later would make the stronger claim false while the reader
    is looking straight at it.
    """
    text = _text(chips=(2, 3))
    assert "were free when this notebook opened" in text
    assert "reserved for it" not in text
    assert "checks again when you run it" in text


def test_without_a_grant_the_notebook_says_so_instead_of_lying():
    text = json.dumps(starter_notebook(None))
    assert "No chip grant" in text
    assert "hip(s)" not in text.split("No chip grant")[0][-200:]


def test_the_code_cells_are_syntactically_valid_python():
    """A seeded notebook whose cells do not compile is worse than no notebook."""
    for cell in starter_notebook([0])["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "<cell>", "exec")


def test_write_starter_never_clobbers_an_edited_notebook(tmp_path):
    path = tmp_path / STARTER_NAME
    assert write_starter(path, [0]) is True
    path.write_text('{"cells": ["my own work"]}')
    assert write_starter(path, [0]) is False
    assert "my own work" in path.read_text()


# -- what the notebook tells the reader to type ----------------------------------------
def _text(chips=(0,)) -> str:
    return "".join(
        "".join(cell["source"]) for cell in starter_notebook(list(chips))["cells"]
    )


def test_nothing_in_it_tells_the_reader_to_run_tt_bio():
    """Someone who came in through `tt bio` has no `tt-bio` on their PATH outside
    this notebook, so every command it gives them is a `tt bio` one (DEVSTACK-668).

    The name may still appear as a name -- "the tt-bio tt installed" is prose, and
    true. What must not appear is `tt-bio` spelled as something to run: in backticks,
    after a `!`, or as the first word of a command the notebook itself builds.
    """
    text = _text()
    for spelling in ("`tt-bio", "!tt-bio", '"tt-bio"', "'tt-bio'", "$ tt-bio"):
        assert spelling not in text, spelling
    # A fenced block has no backticks around the command inside it, so the list
    # above cannot see the one shape this notebook actually puts commands in.
    for block in re.findall(r"```\n(.*?)```", text, re.DOTALL):
        for line in block.splitlines():
            assert not line.strip().startswith("tt-bio"), line


def test_the_closing_section_shows_the_multi_chip_screen():
    """DEVSTACK-664: the strongest thing this box does with tt-bio was invisible from
    the CLI. One line, and it runs as written -- `tt bio example` writes the inputs.

    Built here from the example itself rather than quoted, so that renaming the
    example or moving where `tt bio example` writes breaks this test instead of
    quietly breaking the line. A line that does not run as written is the whole
    complaint the ticket is about, and a test that only proves a string has not
    changed does not notice when it stops running.
    """
    [ligands] = bio_example.chosen(["ligands"])
    assert all(path.startswith(f"{ligands.name}/") for path in ligands.files)
    expected = (
        f"tt bio example {ligands.name} && "
        f"tt bio affinity {bio_example.DEFAULT_DIR}/{ligands.name}/"
    )
    closing = _text().split("## Where to go next")[1]
    assert expected in closing, expected
    # A directory, not a file: pointing at one is what makes it a screen across the
    # cards, which is the thing the section is there to show.
    assert f"{ligands.name}/" in expected and not expected.endswith(".yaml")


def test_every_command_the_closing_section_names_is_one_tt_has(runner):
    """"Runs as written" is the definition of done, and a name that is not a `tt bio`
    command does not run as written.

    Measured against what `tt bio --help` lists, not against what is registered: a
    command the reader is sent to and cannot find in the help is one they will think
    they mistyped.
    """
    closing = _text().split("## Where to go next")[1]
    named = set(re.findall(r"tt bio ([a-z0-9-]+)", closing))
    registered = {command.name for command in bio_app.registered_commands}
    listed = set(re.findall(r"^│ (\S+)", runner.invoke(app, ["bio", "--help"]).output, re.M))
    assert named <= registered | {"--help"}, named - registered
    assert named - {"--help"} <= listed, (named - {"--help"}) - listed


# -- the command -----------------------------------------------------------------------
def test_there_is_no_notebook_alias(runner):
    """`notebook` was the name on the branch, never in a release.

    Carrying an alias for it would put a second name for the first command a new
    user runs into `tt bio --help` forever, to spare nobody: no shipped tt ever
    answered to it, so no script and no blog post can be calling it.
    """
    result = runner.invoke(app, ["bio", "notebook", "--dir", "nope"])
    assert result.exit_code == ExitCode.USAGE
    # The word still belongs in the prose; what must not be there is a second row
    # for it beside `start` in the command table.
    rows = re.findall(r"^│ (\S+)", runner.invoke(app, ["bio", "--help"]).output, re.MULTILINE)
    assert "start" in rows and "notebook" not in rows


def test_it_seeds_then_hands_over_to_jupyter(
    runner, bio_handoff, bio_docker, bio_chips, jupyter_beside_tt_bio, tmp_path
):
    bio_chips(4)
    workdir = tmp_path / "nb"
    result = runner.invoke(app, ["bio", "start", "--dir", str(workdir)])
    assert result.exit_code == 0
    assert (workdir / STARTER_NAME).exists()
    argv = bio_handoff["argv"]
    assert argv[0].endswith("jupyter")
    assert argv[1] == "lab"
    assert f"--notebook-dir={workdir}" in argv


def test_the_notebook_server_inherits_the_chip_grant(
    runner, bio_handoff, bio_docker, bio_chips, bio_container_on, jupyter_beside_tt_bio, tmp_path
):
    """The grant has to reach jupyter's environment, or every fold run from a cell
    would be unconstrained — the exact collision `tt bio` exists to prevent."""
    bio_chips(4)
    bio_docker(bio_container_on(0), bio_container_on(1))
    result = runner.invoke(app, ["bio", "start", "--dir", str(tmp_path / "nb")])
    assert result.exit_code == 0
    assert bio_handoff["env"][GRANT_ENV] == "2,3"


def test_the_compiler_is_in_place_before_the_notebook_opens(
    runner, bio_handoff, bio_docker, bio_chips, bio_env, monkeypatch, tmp_path
):
    """The fold cell opens a card, and a notebook cell is the worst place to meet a
    compiler error: tt settles it before the server starts."""
    env = bio_env()
    jupyter = env.venv / "bin" / "jupyter"
    jupyter.write_text("#!/bin/sh\nexit 0\n")
    jupyter.chmod(0o755)
    monkeypatch.setenv(compiler.ARCHIVE_ENV, str(env.archive))
    bio_chips(4)

    result = runner.invoke(app, ["bio", "start", "--dir", str(tmp_path / "nb")])

    assert result.exit_code == 0
    assert env.link.is_symlink()
    assert (env.link / "compiler" / "bin" / "riscv-tt-elf-g++").exists()
    assert bio_handoff["argv"][0] == str(jupyter)


def test_a_notebook_opens_with_the_compiler_still_to_fix_and_says_so(
    runner, bio_handoff, bio_docker, bio_chips, bio_env, tmp_path
):
    """Like a box with no chip free: the notebook is worth opening anyway, to read
    it or look at an earlier result, and the fold cell is what has to wait."""
    env = bio_env()
    jupyter = env.venv / "bin" / "jupyter"
    jupyter.write_text("#!/bin/sh\nexit 0\n")
    jupyter.chmod(0o755)
    bio_chips(4)

    result = runner.invoke(app, ["--offline", "bio", "start", "--dir", str(tmp_path / "nb")])

    assert result.exit_code == 0
    assert bio_handoff["argv"][0] == str(jupyter)
    text = " ".join(result.output.split())
    assert "SFPI 7.35.3" in text and "tt bio install-deps" in text
    assert "--offline forbids downloading it." in text, "the reason, not only the remedy"
    assert "a fold from the notebook will not get past the compiler" in text


def test_notebook_json_reports_and_exits_even_with_the_compiler_still_to_fix(
    runner, bio_handoff, bio_docker, bio_chips, bio_env, tmp_path
):
    import json

    env = bio_env()
    jupyter = env.venv / "bin" / "jupyter"
    jupyter.write_text("#!/bin/sh\nexit 0\n")
    jupyter.chmod(0o755)
    bio_chips(4)

    result = runner.invoke(
        app, ["--offline", "bio", "start", "--json", "--dir", str(tmp_path / "nb")]
    )

    assert result.exit_code == 0
    assert json.loads(result.stdout)["chips"] == [0, 1, 2, 3]
    assert "argv" not in bio_handoff


def test_a_busy_box_still_opens_the_notebook_with_a_warning(
    runner, bio_handoff, bio_docker, bio_chips, bio_container_on, jupyter_beside_tt_bio, tmp_path
):
    """A notebook is a workspace, not one job: it opens so you can read it and edit a
    sequence, and a chip may free up while it is open. `predict` still refuses."""
    bio_chips(2)
    bio_docker(bio_container_on(0), bio_container_on(1))
    result = runner.invoke(app, ["bio", "start", "--dir", str(tmp_path / "nb")])
    assert result.exit_code == 0
    assert (tmp_path / "nb" / STARTER_NAME).exists()
    assert "Every chip is in use" in result.output
    # No grant at all: tt-bio reads an empty one as "take the whole box".
    assert GRANT_ENV not in bio_handoff["env"]


def test_predict_still_refuses_on_a_busy_box(
    runner, bio_bin, bio_docker, bio_chips, bio_container_on
):
    bio_chips(2)
    bio_docker(bio_container_on(0), bio_container_on(1))
    result = runner.invoke(app, ["bio", "predict", "x.yaml"])
    assert result.exit_code == ExitCode.TOOL_FAILED


def test_a_missing_jupyter_triggers_one_reinstall(
    runner, bio_bin, bio_docker, bio_chips, monkeypatch, tmp_path
):
    """tt-bio from before the notebook extras were pinned: the version is unchanged,
    so ensure() will not re-resolve it. The command must install() rather than send
    the user off to a command that would not fix it either."""
    bio_chips(4)
    calls: list = []

    def fake_install(self, spec, *, offline=False):
        calls.append(spec.name)
        raise SystemExit(99)  # stop here; we only care that it was reached

    monkeypatch.setattr("tenstorrent.tools.registry.ToolRegistry.install", fake_install)
    runner.invoke(app, ["bio", "start", "--dir", str(tmp_path / "nb")])
    assert calls == ["tt-bio"]


def test_a_reinstall_that_still_lacks_jupyter_is_a_clear_error(
    runner, bio_bin, bio_docker, bio_chips, monkeypatch, tmp_path
):
    """If uv reports success and jupyter still is not there, say so plainly rather
    than exec'ing a path that does not exist."""
    bio_chips(4)
    from tenstorrent.tools.installers import InstallResult

    monkeypatch.setattr(
        "tenstorrent.tools.registry.ToolRegistry.install",
        lambda self, spec, *, offline=False: InstallResult(
            spec.name, spec.golden_version, tmp_path / "nowhere" / "tt-bio"
        ),
    )
    result = runner.invoke(app, ["bio", "start", "--dir", str(tmp_path / "nb")])
    assert result.exit_code == ExitCode.TOOL_MISSING
    assert "tt report issue" in result.output


def test_json_reports_what_it_would_open(
    runner, bio_docker, bio_chips, bio_container_on, jupyter_beside_tt_bio, tmp_path
):
    bio_chips(4)
    bio_docker(bio_container_on(3))
    workdir = tmp_path / "nb"
    result = runner.invoke(app, ["bio", "start", "--dir", str(workdir), "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["chips"] == [0, 1, 2]
    assert payload["created"] is True
    assert payload["notebook"].endswith(STARTER_NAME)


def test_no_browser_is_forwarded(
    runner, bio_handoff, bio_docker, bio_chips, jupyter_beside_tt_bio, tmp_path
):
    bio_chips(4)
    result = runner.invoke(
        app, ["bio", "start", "--dir", str(tmp_path / "nb"), "--no-browser"]
    )
    assert result.exit_code == 0
    assert "--no-browser" in bio_handoff["argv"]


# -- getting to it: PATH, the URL, and a browser on another machine --------------------
@pytest.fixture
def headless(monkeypatch):
    """A QuietBox in a rack, reached over SSH. The common case."""
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setenv("SSH_CONNECTION", "10.0.0.5 51234 192.0.2.9 22")
    monkeypatch.setenv("USER", "someone")


def said(result) -> str:
    """One line, so a phrase the terminal wrapped can still be matched."""
    return " ".join(result.output.split())


def test_a_cell_can_call_tts_tools_by_name(
    runner, bio_handoff, bio_docker, bio_chips, jupyter_beside_tt_bio, tmp_path
):
    """tt's tool directory goes on the notebook's PATH, because nothing else puts it
    on the PATH of the shell that started tt."""
    bio_chips(4)
    result = runner.invoke(app, ["bio", "start", "--dir", str(tmp_path / "nb")])
    assert result.exit_code == 0
    first = bio_handoff["env"]["PATH"].split(":")[0]
    assert first.endswith("/bin")
    assert "tenstorrent" in first or "data" in first  # tt's own tool directory


def test_a_cell_can_call_tt_itself(
    runner, bio_handoff, bio_docker, bio_chips, jupyter_beside_tt_bio, tmp_path
):
    """Every code cell in the starter notebook shells out to `tt bio ...`, so the
    directory holding `tt` has to be on the notebook's PATH too.

    It is not there by inheritance: `tt` is on this process's PATH only because of
    how this process happened to be started, and a `tt` launched by its full path
    (a cron line, a systemd unit, another tool) passes on a PATH with no `tt` in it.
    Without this every cell is `FileNotFoundError: 'tt'`, which is DEVSTACK-659 one
    binary over.
    """
    bio_chips(4)
    result = runner.invoke(app, ["bio", "start", "--dir", str(tmp_path / "nb")])
    assert result.exit_code == 0
    directories = bio_handoff["env"]["PATH"].split(":")
    assert str(host_notebook.tt_dir()) in directories
    # And ahead of whatever else is on the PATH, so a different `tt` further along
    # cannot answer for this one.
    assert directories.index(str(host_notebook.tt_dir())) <= 1


def test_the_chip_grant_survives_the_path_change(
    runner, bio_handoff, bio_docker, bio_chips, bio_container_on, jupyter_beside_tt_bio, tmp_path
):
    """Both go into the same environment, and neither may drop the other."""
    bio_chips(4)
    bio_docker(bio_container_on(0))
    result = runner.invoke(app, ["bio", "start", "--dir", str(tmp_path / "nb")])
    assert result.exit_code == 0
    assert bio_handoff["env"][GRANT_ENV] == "1,2,3"
    assert bio_handoff["env"]["PATH"].split(":")[0].endswith("/bin")


def test_the_url_opens_the_starter_notebook_not_the_launcher(
    runner, bio_handoff, bio_docker, bio_chips, jupyter_beside_tt_bio, headless, tmp_path
):
    """With --no-browser the printed URL used to land on the JupyterLab Launcher,
    leaving the person to find start-here.ipynb themselves."""
    bio_chips(4)
    result = runner.invoke(app, ["bio", "start", "--dir", str(tmp_path / "nb")])
    assert result.exit_code == 0
    assert f"/lab/tree/{STARTER_NAME}?token=" in said(result)


def test_the_printed_token_is_the_one_the_server_is_given(
    runner, bio_handoff, bio_docker, bio_chips, jupyter_beside_tt_bio, headless, tmp_path
):
    """Printed before the server is up, so it cannot be read back out of its log."""
    bio_chips(4)
    result = runner.invoke(app, ["bio", "start", "--dir", str(tmp_path / "nb")])
    assert result.exit_code == 0
    token = bio_handoff["env"]["JUPYTER_TOKEN"]
    assert len(token) >= 32
    assert f"?token={token}" in said(result)


def test_over_ssh_it_says_how_to_reach_the_notebook_from_your_own_machine(
    runner, bio_handoff, bio_docker, bio_chips, jupyter_beside_tt_bio, headless, tmp_path
):
    """A `localhost` URL does not work from a laptop, and nothing used to say so."""
    bio_chips(4)
    result = runner.invoke(
        app, ["bio", "start", "--dir", str(tmp_path / "nb"), "--port", "8899"]
    )
    assert result.exit_code == 0
    assert "ssh -N -L 8899:localhost:8899 someone@192.0.2.9" in said(result)


def test_with_no_display_the_browser_is_not_attempted(
    runner, bio_handoff, bio_docker, bio_chips, jupyter_beside_tt_bio, headless, tmp_path
):
    bio_chips(4)
    result = runner.invoke(app, ["bio", "start", "--dir", str(tmp_path / "nb")])
    assert result.exit_code == 0
    assert "--no-browser" in bio_handoff["argv"]


def test_with_a_display_the_browser_opens_on_the_starter_notebook(
    runner, bio_handoff, bio_docker, bio_chips, jupyter_beside_tt_bio, monkeypatch, tmp_path
):
    """Unchanged from before: where someone can see a browser, they get one."""
    bio_chips(4)
    monkeypatch.setenv("DISPLAY", ":0")
    result = runner.invoke(app, ["bio", "start", "--dir", str(tmp_path / "nb")])
    assert result.exit_code == 0
    assert "--no-browser" not in bio_handoff["argv"]
    assert f"--ServerApp.default_url=/lab/tree/{STARTER_NAME}" in bio_handoff["argv"]
    assert "ssh -N -L" not in result.output


def test_json_carries_the_url_so_a_script_need_not_build_it(
    runner, bio_docker, bio_chips, jupyter_beside_tt_bio, tmp_path
):
    bio_chips(4)
    result = runner.invoke(
        app, ["bio", "start", "--dir", str(tmp_path / "nb"), "--port", "8901", "--json"]
    )
    assert result.exit_code == 0
    payload = json.loads(result.output)
    # No token in it: `--json` says in its own help that it does not open the server,
    # and a working token for a server that will not exist is a secret for nothing.
    assert payload["url"] == f"http://localhost:8901/lab/tree/{STARTER_NAME}"
    assert payload["started"] is False
    assert "token" not in result.output


def test_no_browser_still_says_how_to_reach_it_from_your_own_machine(
    runner, bio_docker, bio_chips, jupyter_beside_tt_bio, monkeypatch, tmp_path
):
    """`--no-browser` on a box that has a display is someone saying they will open it
    from somewhere else. That is exactly when the `ssh -L` line is the useful one."""
    bio_chips(4)
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setenv("SSH_CONNECTION", "10.0.0.5 51000 10.0.0.9 22")
    result = runner.invoke(
        app, ["bio", "start", "--dir", str(tmp_path / "nb"), "--no-browser"]
    )
    assert result.exit_code == 0
    assert "ssh -N -L" in result.output


# -- which jupyter the notebook is served from ------------------------------------------
# tt-bio's own, always, when tt installed it: that venv is the one that can import
# tt_bio and py3Dmol, which is the whole reason `tt bio start` is not `tt launch
# jupyter`. Found by running the journey on a box where both had been used.
def _tool_dirs(tmp_path):
    """Just enough context for `_jupyter_beside`: tt's two tool directories."""
    paths = SimpleNamespace(
        tools_dir=tmp_path / "data" / "tools",
        tool_bin_dir=tmp_path / "data" / "bin",
    )
    return SimpleNamespace(paths=paths)


def _tt_installed(tmp_path):
    """What `uv tool install --with` leaves behind, and what `ensure` hands back: the
    venv, and one symlink out of it into the directory tt links every tool into."""
    venv_bin = tmp_path / "data" / "tools" / "tt-bio" / "bin"
    venv_bin.mkdir(parents=True)
    for name in ("tt-bio", "jupyter"):
        (venv_bin / name).write_text("#!/bin/sh\nexit 0\n")
        (venv_bin / name).chmod(0o755)
    farm = tmp_path / "data" / "bin"
    farm.mkdir(parents=True)
    (farm / "tt-bio").symlink_to(venv_bin / "tt-bio")
    return farm / "tt-bio"


def test_the_notebook_is_served_from_tt_bios_own_environment(tmp_path):
    found = _jupyter_beside(_tool_dirs(tmp_path), _tt_installed(tmp_path))
    assert found == tmp_path / "data" / "tools" / "tt-bio" / "bin" / "jupyter"


def test_tt_launch_jupyters_jupyter_is_not_mistaken_for_tt_bios(tmp_path):
    """`tt launch jupyter` installs a second Jupyter and links it into the same one
    directory tt-bio is linked into, so "beside the tt-bio binary" is beside that one
    too. It is a different venv, with neither tt_bio nor py3Dmol in it: a notebook
    served from it fails on the fold and on the structure, which are the two cells
    the notebook exists for."""
    binary = _tt_installed(tmp_path)
    other = tmp_path / "data" / "tools" / "jupyter-core" / "bin"
    other.mkdir(parents=True)
    (other / "jupyter").write_text("#!/bin/sh\nexit 0\n")
    (other / "jupyter").chmod(0o755)
    (binary.parent / "jupyter").symlink_to(other / "jupyter")

    found = _jupyter_beside(_tool_dirs(tmp_path), binary)
    assert found == tmp_path / "data" / "tools" / "tt-bio" / "bin" / "jupyter"
    assert found.resolve() != (other / "jupyter").resolve()


def test_a_tt_bio_the_user_owns_keeps_the_jupyter_beside_it(tmp_path):
    """TT_TOOL_BIN_TT_BIO or a config override: there is no managed venv to read, and
    the environment is theirs."""
    theirs = tmp_path / "mine" / "bin"
    theirs.mkdir(parents=True)
    for name in ("tt-bio", "jupyter"):
        (theirs / name).write_text("#!/bin/sh\nexit 0\n")
    assert _jupyter_beside(_tool_dirs(tmp_path), theirs / "tt-bio") == theirs / "jupyter"


def test_no_jupyter_anywhere_is_reported_as_missing(tmp_path):
    """Which is what sends `tt bio start` into its one-time reinstall."""
    theirs = tmp_path / "mine" / "bin"
    theirs.mkdir(parents=True)
    (theirs / "tt-bio").write_text("#!/bin/sh\nexit 0\n")
    assert _jupyter_beside(_tool_dirs(tmp_path), theirs / "tt-bio") is None


def test_a_managed_tt_bio_without_the_notebook_extras_is_missing_too(tmp_path):
    """tt-bio installed before `deps` pinned jupyterlab. The answer is None even with
    another tool's `jupyter` sitting in the link directory -- being wrong here is what
    sends someone into a notebook that cannot fold."""
    binary = _tt_installed(tmp_path)
    (tmp_path / "data" / "tools" / "tt-bio" / "bin" / "jupyter").unlink()
    other = tmp_path / "data" / "tools" / "jupyter-core" / "bin"
    other.mkdir(parents=True)
    (other / "jupyter").write_text("#!/bin/sh\nexit 0\n")
    (binary.parent / "jupyter").symlink_to(other / "jupyter")
    assert _jupyter_beside(_tool_dirs(tmp_path), binary) is None


def test_the_structure_cell_shows_a_structure_and_nothing_else():
    """`py3Dmol.view.show()` publishes the widget and returns None, so
    `display(view.show())` drew the fold and then printed a bare "None" under it.
    Seen in the notebook, not in a test: nothing here renders a cell."""
    cells = starter_notebook([0])
    source = "".join(
        line for cell in cells["cells"] if cell["cell_type"] == "code"
        for line in cell["source"]
    )
    assert "view.show()" in source
    assert "display(view.show())" not in source
