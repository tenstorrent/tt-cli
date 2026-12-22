# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""`tt bio`: a command whose implementation is another package, tt-bio-adapter.

What tt-cli keeps is the list of commands (so `tt bio --help` answers on a box
with nothing installed), the first-use install of the adapter, and the hand-over.
These tests pin that down against a fake adapter that records how it was
started. What `tt bio` does and says is tested in tt-bio-adapter, against this app.
"""

import json

import pytest

from tenstorrent.cli import app
from tenstorrent.commands import bio
from tenstorrent.errors import ExitCode

pytestmark = pytest.mark.fakes_only


def started(log) -> list[dict]:
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text().splitlines()]


def flat(text: str) -> str:
    return " ".join(text.split())


# -- the part that needs nothing installed --------------------------------------------
def test_help_lists_every_command_with_nothing_installed(runner, uv_bin):
    result = runner.invoke(app, ["bio", "--help"])
    assert result.exit_code == 0, result.output
    for commands in bio.COMMANDS.values():
        for name, summary in commands.items():
            assert name in result.output
            assert flat(summary)[:40] in flat(result.output)
    assert not uv_bin.exists(), "listing the commands installed something"


def test_bare_tt_bio_is_the_same_page(runner, uv_bin):
    bare, asked = runner.invoke(app, ["bio"]), runner.invoke(app, ["bio", "--help"])
    assert bare.output.strip() == asked.output.strip()
    assert not uv_bin.exists()


def test_a_command_tt_bio_does_not_have_is_typers_own_error(runner, bio_adapter):
    result = runner.invoke(app, ["bio", "nonesuch"])
    assert result.exit_code == ExitCode.USAGE
    assert "No such command 'nonesuch'" in result.output
    assert started(bio_adapter) == []


# -- the hand-over --------------------------------------------------------------------
def test_everything_after_the_command_reaches_the_adapter_as_typed(runner, bio_adapter):
    result = runner.invoke(
        app, ["bio", "predict", "prot.yaml", "--model", "boltz2", "--json", "--", "--x", "-h"]
    )
    assert result.exit_code == 0, result.output
    (call,) = started(bio_adapter)
    assert call["argv"] == ["predict", "prot.yaml", "--model", "boltz2", "--json", "--", "--x", "-h"]


@pytest.mark.parametrize("name", [n for group in bio.COMMANDS.values() for n in group])
def test_every_listed_command_hands_over_under_its_own_name(runner, bio_adapter, name):
    result = runner.invoke(app, ["bio", name, "something"])
    assert result.exit_code == 0, result.output
    assert started(bio_adapter)[-1]["argv"] == [name, "something"]


def test_tts_global_flags_go_in_front_of_the_command(runner, bio_adapter):
    runner.invoke(app, ["--json", "--offline", "--no-color", "bio", "status"])
    (call,) = started(bio_adapter)
    assert call["argv"] == ["--json", "--no-color", "--offline", "status"]


def test_the_adapter_is_told_what_tt_knows(runner, bio_adapter, bio_chips, tmp_path, monkeypatch):
    bio_chips(4)
    tt_bio = tmp_path / "tt-bio"
    tt_bio.write_text("#!/bin/sh\n")
    tt_bio.chmod(0o755)
    monkeypatch.setenv("TT_TOOL_BIN_TT_BIO", str(tt_bio))

    runner.invoke(app, ["bio", "status"])

    (call,) = started(bio_adapter)
    host = call["host"]
    assert host["version"] == 1
    assert host["tt"][-2:] == ["-m", "tenstorrent"]
    assert host["offline"] is False
    assert host["chips"]["present"] == [0, 1, 2, 3]
    assert host["chips"]["leased"] == []
    assert host["tool"]["name"] == "tt-bio"
    assert host["tool"]["path"] == str(tt_bio)
    assert host["tool"]["pinned"] and host["tool"]["error"] is None
    assert call["result"], "the adapter was given nowhere to leave a failure's reason"


def test_a_tt_bio_that_is_not_installed_is_a_fact_not_a_failure(runner, bio_adapter):
    """`tt bio status` and `tt bio example` work before the 7 GB install. tt says
    tt-bio is absent, in the words of its own error, and the adapter decides."""
    result = runner.invoke(app, ["bio", "status"])
    assert result.exit_code == 0, result.output
    tool = started(bio_adapter)[0]["host"]["tool"]
    assert tool["path"] is None
    assert "tt-bio" in tool["error"]["what"]


def test_a_held_chip_is_in_what_the_adapter_is_told(runner, bio_adapter, bio_chips, tt_bio_lease):
    bio_chips(4)
    tt_bio_lease(2)
    runner.invoke(app, ["bio", "status"])
    assert started(bio_adapter)[0]["host"]["chips"]["leased"] == [2]


# -- how it ends ----------------------------------------------------------------------
def test_the_adapters_exit_status_is_tts(runner, bio_adapter, monkeypatch):
    monkeypatch.setenv("FAKE_TT_BIO_ADAPTER_EXIT", "5")
    result = runner.invoke(app, ["bio", "predict", "prot.yaml"])
    assert result.exit_code == 5


def test_a_failure_the_adapter_explained_is_not_explained_again(runner, bio_adapter, monkeypatch):
    """The adapter prints the error panel. tt only carries its exit code, and its
    reason for the usage statistics, so nothing more is drawn."""
    monkeypatch.setenv("FAKE_TT_BIO_ADAPTER_EXIT", str(int(ExitCode.TOOL_FAILED)))
    monkeypatch.setenv("FAKE_TT_BIO_ADAPTER_REASON", "bio.device.in_use")
    result = runner.invoke(app, ["bio", "predict", "prot.yaml"])
    assert result.exit_code == ExitCode.TOOL_FAILED
    assert "error" not in result.output


def test_the_reason_comes_back_for_the_usage_statistics(isolated_dirs, bio_adapter, monkeypatch):
    from tenstorrent.context import AppContext
    from tenstorrent.tools import adapter

    monkeypatch.setenv("FAKE_TT_BIO_ADAPTER_EXIT", "5")
    monkeypatch.setenv("FAKE_TT_BIO_ADAPTER_REASON", "bio.device.in_use")
    assert adapter.run(AppContext.create(), adapter.BIO, ["predict"]) == (5, "bio.device.in_use")
    with pytest.raises(Exception) as raised:
        adapter.hand_over(AppContext.create(), adapter.BIO, ["predict"])
    assert raised.value.reason == "bio.device.in_use" and raised.value.shown


# -- questions ------------------------------------------------------------------------
@pytest.mark.parametrize(
    "argv", [["predict", "--help"], ["predict", "-h"], ["run"], ["run", "msa", "--help"]]
)
def test_a_question_is_answered_by_the_adapter_too(runner, bio_adapter, argv):
    """tt-bio's own help, with tt's notes on it, is the adapter's to print."""
    result = runner.invoke(app, ["bio", *argv])
    assert result.exit_code == 0, result.output
    assert started(bio_adapter)[-1]["argv"] == argv


# -- the first `tt bio` on a machine --------------------------------------------------
def test_the_first_use_installs_the_adapter_and_tt_beside_it(runner, uv_bin):
    """With tt itself as a library in the adapter's environment, so that what it
    prints is this tt's output code and not another release's."""
    result = runner.invoke(app, ["bio", "status"])
    assert result.exit_code == 0, result.output
    installs = [
        argv
        for argv in (json.loads(line) for line in uv_bin.read_text().splitlines())
        if argv[:2] == ["tool", "install"]
    ]
    assert len(installs) == 1, installs
    (argv,) = installs
    assert any(arg.startswith("tt-bio-adapter") for arg in argv)
    from tenstorrent.tools.installers import host_requirement

    # This checkout when tt runs from one, `tenstorrent==<version>` when released.
    assert argv[argv.index("--with") + 1] == host_requirement()
    assert not any("tt-bio" in arg and "tt-bio-adapter" not in arg for arg in argv), (
        "tt-bio itself (gigabytes) must not be installed by a command that may not need it"
    )


def test_offline_the_install_is_asked_not_to_touch_the_network(runner, uv_bin):
    """uv installs from its cache or says it cannot; tt does not guess which."""
    runner.invoke(app, ["--offline", "bio", "status"])
    (argv,) = [
        argv
        for argv in (json.loads(line) for line in uv_bin.read_text().splitlines())
        if argv[:2] == ["tool", "install"]
    ]
    assert "--offline" in argv


def test_a_dash_dash_is_not_lost_on_the_way(runner, bio_adapter):
    """The adapter parses what it is given again. Without the `--`, an option meant
    for tt-bio would be read there as tt's."""
    runner.invoke(app, ["bio", "predict", "prot.yaml", "--", "--json"])
    assert started(bio_adapter)[0]["argv"] == ["predict", "prot.yaml", "--", "--json"]
