# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""`tt host ...`: what tt-bio-adapter asks tt after it has started.

Hidden commands for a program. The contract is that the two questions always
answer with one JSON document and exit 0, with a failure as the document's
`error`, and that `notebook` starts JupyterLab the way `tt launch jupyter` does.
"""

import json

import pytest

from tenstorrent.cli import app

pytestmark = pytest.mark.fakes_only


def answer(result) -> dict:
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


def test_people_are_not_shown_it(runner):
    assert " host " not in runner.invoke(app, ["--help"]).output


# -- chips ----------------------------------------------------------------------------
def test_chips_says_what_is_there_and_what_is_held(runner, bio_chips, tt_bio_lease):
    bio_chips(4)
    tt_bio_lease(1)
    doc = answer(runner.invoke(app, ["host", "chips"]))
    assert doc["present"] == [0, 1, 2, 3]
    assert doc["leased"] == [1]
    assert set(doc) == {"present", "free", "leased", "problem", "runtime", "said"}


def test_a_box_with_no_chips_is_an_answer_too(runner):
    doc = answer(runner.invoke(app, ["host", "chips"]))
    assert doc["present"] == [] and doc["problem"] == "no_chips"


def test_chips_excludes_chips_held_by_a_bare_metal_thin_bundle(
    runner, bio_chips, thin_bundle, fake_bin, monkeypatch
):
    bio_chips(4)
    thin_bundle.serve()
    monkeypatch.setattr(
        "tenstorrent.tools.adapter.shutil.which",
        lambda name: str(fake_bin / "docker") if name == "docker" else None,
    )
    doc = answer(runner.invoke(app, ["host", "chips"]))
    assert doc["present"] == [0, 1, 2, 3]
    assert doc["free"] == [2, 3]


# -- tool -----------------------------------------------------------------------------
def test_tool_says_where_an_installed_tool_is(runner, tmp_path, monkeypatch):
    tt_bio = tmp_path / "tt-bio"
    tt_bio.write_text("#!/bin/sh\n")
    tt_bio.chmod(0o755)
    monkeypatch.setenv("TT_TOOL_BIN_TT_BIO", str(tt_bio))
    doc = answer(runner.invoke(app, ["host", "tool", "tt-bio"]))
    assert doc["path"] == str(tt_bio)
    assert doc["error"] is None
    assert doc["pinned"]


def test_a_missing_tool_is_the_documents_error_not_an_exit_status(runner, uv_bin):
    """The adapter raises it as its own error, in tt's words. Asking installs nothing."""
    doc = answer(runner.invoke(app, ["host", "tool", "tt-bio"]))
    assert doc["path"] is None
    assert "tt-bio" in doc["error"]["what"]
    assert not uv_bin.exists()


def test_ensure_installs_it_at_the_pin(runner, uv_bin):
    doc = answer(runner.invoke(app, ["host", "tool", "tt-bio", "--ensure"]))
    (install,) = [
        argv
        for argv in (json.loads(line) for line in uv_bin.read_text().splitlines())
        if argv[:2] == ["tool", "install"]
    ]
    assert install[2].startswith("tt-bio") and install[2].endswith(f"=={doc['pinned']}")


def test_an_install_that_fails_is_the_documents_error(runner, uv_bin, monkeypatch):
    monkeypatch.setenv("FAKE_UV_FAIL", "1")
    doc = answer(runner.invoke(app, ["host", "tool", "tt-bio", "--ensure"]))
    assert doc["path"] is None and doc["error"]["exit_code"]


def test_a_tool_tt_has_never_heard_of_is_an_error_in_the_document(runner):
    doc = answer(runner.invoke(app, ["host", "tool", "nonesuch"]))
    assert doc["path"] is None and doc["error"]["what"]


# -- notebook -------------------------------------------------------------------------
@pytest.fixture
def handed_over(monkeypatch, tmp_path):
    calls: list[tuple[list[str], dict]] = []

    def fake_execvpe(file, argv, env):
        calls.append((list(argv), dict(env)))
        raise SystemExit(0)

    monkeypatch.setattr("tenstorrent.tools.runner.os.execvpe", fake_execvpe)
    monkeypatch.setenv("JUPYTER_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    return calls


def test_notebook_starts_the_callers_jupyter_the_way_tt_launch_does(
    runner, handed_over, tmp_path, monkeypatch
):
    jupyter = tmp_path / "jupyter"
    jupyter.write_text("#!/bin/sh\nexit 0\n")
    jupyter.chmod(0o755)
    monkeypatch.setenv("TT_BIO_ADAPTER_HOST", "{}")
    monkeypatch.setenv("TT_BIO_LEASE_CARDS", "0,1")

    result = runner.invoke(
        app,
        ["host", "notebook", "--jupyter", str(jupyter), "--dir", str(tmp_path),
         "--notebook", "fold.ipynb", "--port", "8899", "--note", "Chips 0 and 1 are this notebook's."],
    )

    ((argv, env),) = handed_over
    assert argv[0] == str(jupyter)
    assert "8899" in " ".join(argv)
    said = " ".join(result.output.split())
    assert "Chips 0 and 1 are this notebook's." in said
    assert "http://localhost:8899/lab/tree/fold.ipynb?token=" in said
    assert "-L 8899:localhost:8899" in said  # no display: how to reach it from your own machine
    # What the caller set for the notebook is kept; what tt told the caller is not.
    assert env["TT_BIO_LEASE_CARDS"] == "0,1"
    assert "TT_BIO_ADAPTER_HOST" not in env
    assert env["PATH"].split(":")[0]  # tt and its tools lead the notebook's PATH
