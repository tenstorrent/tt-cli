# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""`tt bio ... --help`: tt-bio's real options, what tt adds, and where to start."""

from __future__ import annotations

import json
import os
import re

import pytest

from tenstorrent.cli import app
from tenstorrent.commands.bio import _FORWARDED
from tenstorrent.config.paths import get_paths
from tenstorrent.errors import ExitCode
from tenstorrent.tools.state import ToolState


@pytest.fixture(autouse=True)
def _handoff(bio_handoff):
    """autouse so no test in this file can reach a real os.execvpe."""
    return bio_handoff


@pytest.fixture
def no_tt_bio(bio_docker, monkeypatch, tmp_path):
    """A machine tt-bio is not on. An install attempt fails the test outright: a
    question must never fetch several gigabytes, and a failed install raises the same
    TOOL_MISSING as a missing one, which an empty PATH alone would hide."""
    from tenstorrent.tools.registry import ToolRegistry

    def refuse(self, *args, **kwargs):
        raise AssertionError("asking for help must install nothing")

    monkeypatch.setattr(ToolRegistry, "install", refuse)
    monkeypatch.setattr(ToolRegistry, "ensure", refuse)
    monkeypatch.setenv("PATH", str(tmp_path / "empty-path"))


@pytest.fixture
def old_tt_bio(isolated_dirs, bio_docker, fake_bin, monkeypatch, tmp_path):
    """tt-bio 0.37.0 as tt itself installed it, before tt's pin moved on: the state
    the first `tt bio ... --help` after a tt upgrade finds."""
    log = tmp_path / "tt-bio-argv.jsonl"
    monkeypatch.setenv("FAKE_TT_BIO_LOG", str(log))
    ToolState(get_paths()).record("tt-bio", version="0.37.0", path=fake_bin / "tt-bio")
    return log


@pytest.fixture
def telemetry_events(monkeypatch):
    """Opt in and collect emitted events in memory (as tests/cli/test_agent_cmd.py does)."""
    from tenstorrent.config.store import ConfigStore
    from tenstorrent.telemetry.session import TelemetrySession

    monkeypatch.setenv("TT_TELEMETRY_FLUSH_MODE", "sync")
    monkeypatch.delenv("TT_TELEMETRY_DISABLED", raising=False)
    ConfigStore(get_paths()).set("telemetry.enabled", True)
    events: list[dict] = []
    monkeypatch.setattr(TelemetrySession, "_transport", staticmethod(lambda config: events.extend))
    return events


def _flat(text: str) -> str:
    return " ".join(text.replace("│", " ").split())


def _added(runner, *argv: str) -> str:
    """tt's own part of a command's help, as one line."""
    return _flat(runner.invoke(app, ["bio", *argv, "--help"]).output).split("Added by tt:")[1]


def _asked(log) -> list[str]:
    """What the fake tt-bio was last run with."""
    return json.loads(log.read_text().splitlines()[-1])["argv"]


# -- a forwarded command's help is tt-bio's ----------------------------------------------
def test_help_lists_tt_bios_options_for_the_command(runner, bio_bin, bio_handoff, bio_docker):
    """The stub this replaces listed no options at all, so `--model` and `--out_dir`
    could only be found with `tt bio predict -- --help`."""
    result = runner.invoke(app, ["bio", "predict", "--help"])
    assert result.exit_code == 0
    assert "--model" in result.output and "--out_dir" in result.output
    assert "Options:" in result.output
    assert "argv" not in bio_handoff, "help is answered by tt, not handed the terminal"


@pytest.mark.fakes_only
def test_the_help_is_spelled_the_way_the_user_typed_it(runner, bio_bin, bio_docker):
    result = runner.invoke(app, ["bio", "predict", "--help"])
    assert result.output.startswith("Usage: tt bio predict [OPTIONS] DATA")
    flat = _flat(result.output)
    assert "with `tt bio preflight`" in flat
    assert "`tt bio run train` wrote" in flat, "a command tt does not name goes through run"
    assert "Unlike `tt bio embed`" in flat, "a mention click wrapped is respelled too"
    assert "tt-bio predict" not in result.output


@pytest.mark.parametrize("command", sorted(_FORWARDED))
def test_every_forwarded_command_shows_its_own_help(runner, bio_bin, bio_docker, command):
    result = runner.invoke(app, ["bio", command, "--help"])
    assert result.exit_code == 0
    assert result.output.startswith(f"Usage: tt bio {command} [OPTIONS]")
    assert "Options:" in result.output


@pytest.mark.fakes_only
@pytest.mark.parametrize("argv", [["-h"], ["prot.yaml", "--help"], ["--model", "boltz2", "-h"]])
def test_help_is_help_wherever_and_however_it_is_asked(runner, bio_bin, bio_docker, argv):
    result = runner.invoke(app, ["bio", "predict", *argv])
    assert result.exit_code == 0
    assert result.output.startswith("Usage: tt bio predict")
    # tt-bio only knows `--help`; `-h` is tt's habit and is translated on the way.
    asked = _asked(bio_bin)
    assert asked[0] == "predict" and "--help" in asked and "-h" not in asked


def test_help_needs_no_free_chip(runner, bio_bin, bio_docker, bio_chips, bio_container_on):
    """A question is not a run: with every chip busy, help must still answer."""
    bio_chips(2)
    bio_docker(bio_container_on(0), bio_container_on(1))
    result = runner.invoke(app, ["bio", "predict", "--help"])
    assert result.exit_code == 0
    assert "Options:" in result.output


@pytest.mark.parametrize(
    "argv",
    [
        ["weights", "--download", "--help"],
        ["preflight", "boltz2", "--download", "-h"],
        ["predict", "prot.yaml", "--help"],
    ],
)
def test_help_fetches_no_compiler_even_where_the_command_would(
    runner, bio_env, bio_docker, bio_chips, monkeypatch, tmp_path, argv
):
    """In an environment tt would set a compiler up in, with the words on the line
    that make the command fetch one: a question still fetches nothing."""
    from tenstorrent.backends.bio import compiler

    env = bio_env()
    monkeypatch.setenv(compiler.ARCHIVE_ENV, str(env.archive))
    bio_chips(4)

    result = runner.invoke(app, ["bio", *argv])

    assert result.exit_code == 0
    assert result.output.startswith(f"Usage: tt bio {argv[0]}")
    assert not (tmp_path / "data" / "compilers").exists()
    assert not env.link.is_symlink()


def test_help_is_not_counted_as_a_use_of_the_command(
    runner, bio_bin, bio_docker, telemetry_events
):
    """Typer's own `--help` records nothing, and a forwarded one is the same question.
    A run is still counted, which is what shows the fixture collects at all."""
    assert runner.invoke(app, ["bio", "predict", "--help"]).exit_code == 0
    assert runner.invoke(app, ["bio", "run", "evaluate", "--help"]).exit_code == 0
    assert runner.invoke(app, ["bio", "run", "--help"]).exit_code == 0
    assert telemetry_events == []

    assert runner.invoke(app, ["bio", "weights"]).exit_code == 0
    assert len(telemetry_events) == 1


# -- as wide as the terminal -------------------------------------------------------------
@pytest.mark.fakes_only
def test_tt_bio_is_told_how_wide_the_terminal_is(runner, bio_bin, bio_docker, monkeypatch):
    """tt-bio writes its help to a pipe here, so left to itself it lays the page out
    for 80 columns whatever the terminal is. The usual case is a terminal that is not
    80 wide and a `COLUMNS` nobody exported, so the width has to be measured and
    passed on."""
    monkeypatch.delenv("COLUMNS", raising=False)
    monkeypatch.setattr(
        "tenstorrent.commands.bio.shutil.get_terminal_size",
        lambda *args, **kwargs: os.terminal_size((60, 24)),
    )

    result = runner.invoke(app, ["bio", "embed", "--help"])

    assert json.loads(bio_bin.read_text().splitlines()[-1])["columns"] == "60"
    assert "(terminal: 60 columns)" in result.output
    added = result.output.split("Added by tt:\n")[1].splitlines()
    assert added and max(len(line) for line in added) <= 58


def test_what_is_there_to_be_copied_is_not_broken_across_lines(
    runner, bio_bin, bio_docker, monkeypatch
):
    for columns in ("52", "60", "71", "80", "120"):
        monkeypatch.setenv("COLUMNS", columns)
        for argv in (["predict"], ["embed"], ["affinity"], ["run", "train"]):
            output = runner.invoke(app, ["bio", *argv, "--help"]).output
            added = output.split("Added by tt:\n")[1]
            for line in added.splitlines():
                assert line.count("`") % 2 == 0, f"{columns} columns: {line!r}"


# -- what tt adds ------------------------------------------------------------------------
def test_predict_help_says_what_tt_does_with_chips_and_directories(runner, bio_bin, bio_docker):
    added = _added(runner, "predict")
    assert "every chip nothing else is using" in added
    assert "directory" in added and "one process per chip" in added
    assert "`--devices 0,1` picks the chips yourself; tt stops the run if one of" in added
    assert "`tt bio status`" in added


def test_tts_notes_come_last_so_they_are_what_is_left_on_screen(runner, bio_bin, bio_docker):
    output = runner.invoke(app, ["bio", "predict", "--help"]).output
    assert output.index("Added by tt:") > output.index("Show this message and exit.")


@pytest.mark.parametrize("command", ["embed", "saprot"])
def test_a_one_card_command_is_not_described_as_spreading(runner, bio_bin, bio_docker, command):
    added = _added(runner, command)
    assert "runs on one chip" in added
    assert "directory" not in added and "spreads" not in added


@pytest.mark.parametrize("command", ["affinity", "dock"])
def test_a_command_that_spreads_its_jobs_says_so(runner, bio_bin, bio_docker, command):
    added = _added(runner, command)
    assert "tt-bio spreads its jobs across them" in added
    assert "`--devices 0,1` picks the chips yourself" in added


def test_a_command_with_no_chip_option_is_not_offered_one(runner, bio_bin, bio_docker):
    added = _added(runner, "run", "warmup")
    assert "tt limits this run to the chips nothing else is using" in added
    assert "does not start it while every chip is held" in added
    assert "--devices" not in added


def test_a_controller_is_told_its_own_flag(runner, bio_bin, bio_docker):
    added = _added(runner, "controller")
    assert "`--device_ids 0,1`" in added and "--devices" not in added


def test_design_help_says_which_models_get_one_chip(runner, bio_bin, bio_docker):
    added = _added(runner, "design")
    assert "spreads the designs across them" in added
    assert (
        "With `--model pxdesign` or `--model rfd4` a single design is one process on one chip"
    ) in added


def test_training_help_explains_a_count_and_the_id_form(runner, bio_bin, bio_docker):
    """`--chips` is the one chip option where a number is not an id, and tt changes
    what a count means on a box with a busy chip. Reached through `run`."""
    output = runner.invoke(app, ["bio", "run", "train", "--help"]).output
    added = _flat(output).split("Added by tt:")[1]
    assert "`--chips 2` is a count" in added
    assert "tt names free chips for the run instead" in added
    assert "a trailing comma (`--chips 2,`)" in added
    note = output.split("Added by tt:\n")[1]
    assert "tt-\n" not in note, "tt does not break the tool's name across lines"


def test_preflight_help_mentions_the_compiler_tt_keeps(runner, bio_bin, bio_docker):
    added = _added(runner, "preflight")
    assert "compiler" in added and "`--download`" in added


def test_weights_help_says_what_download_also_fetches(runner, bio_bin, bio_docker):
    """`tt bio weights --download` puts the compiler in place too, which tt-bio's own
    help cannot know."""
    added = _added(runner, "weights")
    assert "With `--download`, tt also puts the compiler" in added
    assert "`tt bio install-deps`" in added


@pytest.mark.parametrize("command", ["score", "msa"])
def test_a_command_tt_adds_nothing_to_gets_no_note(runner, bio_bin, bio_docker, command):
    assert "Added by tt" not in runner.invoke(app, ["bio", command, "--help"]).output


# -- tt-bio's expert page ----------------------------------------------------------------
@pytest.mark.fakes_only
def test_the_page_training_help_points_to_is_help_as_well(runner, bio_bin, bio_handoff, bio_docker):
    """`tt bio run train --help` ends "...: --help-all". Following it has to give the
    same kind of page, not start a run."""
    result = runner.invoke(app, ["bio", "run", "train", "--help-all"])

    assert result.exit_code == 0
    assert result.output.startswith("Usage: tt bio run train [OPTIONS]")
    assert "The expert page: every option." in result.output
    assert "tt bio run train --model openfold3 --lora-rank 8" in result.output
    assert "Added by tt:" in result.output
    assert _asked(bio_bin) == ["train", "--help-all"], "passed on as tt-bio spells it"
    assert "argv" not in bio_handoff


def test_the_expert_page_installs_nothing_either(runner, no_tt_bio, tmp_path):
    result = runner.invoke(app, ["bio", "run", "train", "--help-all"])

    assert result.exit_code == 0
    assert "tt-bio is not installed yet" in _flat(result.output)
    assert not (tmp_path / "data" / "tools").exists()


# -- BoltzGen's own CLI, reached as `gen` ------------------------------------------------
@pytest.mark.fakes_only
def test_gen_help_is_spelled_as_the_command_that_reaches_it(runner, bio_bin, bio_docker):
    """`tt-bio gen` is BoltzGen's argparse CLI: it calls itself `boltzgen`, and says on
    stderr that it is deprecated, which a capture of stdout alone would lose."""
    result = runner.invoke(app, ["bio", "run", "gen", "--help"])

    assert result.exit_code == 0
    lines = result.output.splitlines()
    assert lines[0].startswith("Deprecation warning: `tt bio run gen` is deprecated")
    assert "Use `tt bio design --model boltzgen` instead" in lines[0]
    assert "usage: tt bio run gen [-h] [-v] {run,configure" in result.output
    assert "boltzgen [" not in result.output
    assert "nanobind" not in result.output
    assert "Added by tt" not in result.output, "the page of steps is not a run"


@pytest.mark.fakes_only
def test_the_usage_block_of_a_gen_step_still_lines_up(runner, bio_bin, bio_docker):
    """argparse lines the rest of the usage block up under the program's name, so the
    lines under a respelled one have to move with it."""
    output = runner.invoke(app, ["bio", "run", "gen", "run", "--help"]).output
    usage = output[output.index("usage:") :].splitlines()

    assert usage[0] == "usage: tt bio run gen run [-h] [--device_ids DEVICE_IDS]"
    assert usage[1] == (
        " " * len("usage: tt bio run gen run ") + "[--num_designs NUM_DESIGNS] design_spec"
    )


@pytest.mark.fakes_only
@pytest.mark.parametrize(
    ("step", "says", "not_said"),
    [
        ("run", "Without `--device_ids`, tt passes the chips nothing else is using", None),
        ("execute", "tt limits this run to the chips nothing else is using", "--device_ids"),
    ],
)
def test_a_gen_step_that_opens_a_card_says_what_tt_does(
    runner, bio_bin, bio_docker, step, says, not_said
):
    output = runner.invoke(app, ["bio", "run", "gen", step, "--help"]).output
    added = _flat(output).split("Added by tt:")[1]
    assert says in added
    assert not_said is None or not_said not in added


@pytest.mark.fakes_only
@pytest.mark.parametrize("step", ["configure", "download", "check", "merge"])
def test_a_gen_step_that_opens_no_card_gets_no_note(runner, bio_bin, bio_docker, step):
    result = runner.invoke(app, ["bio", "run", "gen", step, "--help"])
    assert result.exit_code == 0
    assert "Added by tt" not in result.output


# -- before tt-bio is installed ----------------------------------------------------------
def test_help_before_the_install_says_so_and_installs_nothing(runner, no_tt_bio, tmp_path):
    """Help must not cost a multi-gigabyte install."""
    result = runner.invoke(app, ["bio", "predict", "--help"])
    assert result.exit_code == 0
    assert result.output.startswith("Usage: tt bio predict [OPTIONS]")
    flat = _flat(result.output)
    assert "Fold a structure, or a directory of them across every free chip." in flat
    assert "tt-bio is not installed yet" in flat
    assert "`tt bio install-deps` installs it without running anything (about 7 GB on disk;" in flat
    assert "`tt bio notebook` and the first run of a model install it too" in flat
    assert "Added by tt:" in flat and "one process per chip" in flat
    assert not (tmp_path / "data" / "tools").exists()


def test_the_pages_a_new_user_reads_agree_on_how_to_get_tt_bio(runner, no_tt_bio):
    """`tt bio --help`, a command's help and `install-deps --help` are read in that
    order by someone without tt-bio, and each used to say something different."""
    group = _flat(runner.invoke(app, ["bio", "--help"]).output)
    command = _flat(runner.invoke(app, ["bio", "predict", "--help"]).output)
    install = _flat(runner.invoke(app, ["bio", "install-deps", "--help"]).output)

    assert "so they can be listed once tt-bio is installed" in group
    assert "New here? Run tt bio notebook. It installs tt-bio" in group
    assert "`tt bio install-deps` installs it" in command and "`tt bio notebook`" in command
    assert "Installs tt-bio first if it is not on this machine yet" in install
    assert "7 GB" in command and "7 GB" in install


def test_help_before_the_install_for_a_command_reached_through_run(runner, no_tt_bio):
    result = runner.invoke(app, ["bio", "run", "evaluate", "--help"])
    assert result.exit_code == 0
    assert result.output.startswith("Usage: tt bio run evaluate [OPTIONS]")
    assert "not installed yet" in _flat(result.output)


def test_no_usage_line_is_made_up_for_a_command_tt_has_never_heard_of(runner, no_tt_bio):
    result = runner.invoke(app, ["bio", "run", "frobnicate", "--help"])

    assert result.exit_code == ExitCode.USAGE
    flat = _flat(result.output)
    assert "tt knows no tt-bio command named `frobnicate`." in flat
    assert "tt-bio is not installed yet, so it cannot be asked" in flat
    assert "Usage: tt bio run frobnicate" not in result.output


# -- a tt-bio older than the one the next run installs -----------------------------------
@pytest.mark.fakes_only
def test_help_from_a_tt_bio_behind_the_pin_says_whose_options_these_are(runner, old_tt_bio):
    """After a tt upgrade moves the pin, the installed tt-bio answers until a run
    replaces it. Its options are real, and they are the old version's."""
    result = runner.invoke(app, ["bio", "predict", "--help"])

    assert result.exit_code == 0
    assert result.output.startswith("Usage: tt bio predict [OPTIONS]")
    added = _flat(result.output).split("Added by tt:")[1]
    assert "This is the help of tt-bio 0.37.0, the version installed." in added
    assert "The next run installs tt-bio 0.49.0, whose options may differ" in added
    assert "`tt bio install-deps` installs it now" in added
    assert "one process per chip" in added, "tt's own note is still there"


@pytest.mark.fakes_only
def test_a_command_tt_adds_nothing_to_still_says_when_its_help_is_an_old_versions(
    runner, old_tt_bio
):
    added = _added(runner, "score")
    assert "This is the help of tt-bio 0.37.0" in added


@pytest.mark.fakes_only
def test_a_command_the_old_tt_bio_lacks_is_not_called_no_such_command(
    runner, old_tt_bio, monkeypatch
):
    """`tt bio --help` lists `dock`, and running it would install the tt-bio that has
    it. "No such command" from the old one would contradict both."""
    monkeypatch.setenv("FAKE_TT_BIO_LACKS", "dock")

    result = runner.invoke(app, ["--json", "bio", "dock", "--help"])

    assert result.exit_code == ExitCode.TOOL_MISSING
    error = json.loads(result.stdout)["error"]
    assert error["what"] == "tt-bio 0.37.0, the version installed, has no `dock` command."
    assert "The next run installs tt-bio 0.49.0" in error["why"]
    assert "`tt bio install-deps` installs it now" in error["next_step"]
    assert error["reason"] == "bio.help.behind_pin"
    assert error["details"]["installed"] == "0.37.0" and error["details"]["pinned"] == "0.49.0"


@pytest.mark.fakes_only
def test_a_typo_is_not_offered_the_next_version(runner, old_tt_bio):
    """"The next run installs a tt-bio that has it" is true only of a command the
    pinned version is known to have. A typo is a typo in every version, and a 7 GB
    install does not fix one."""
    result = runner.invoke(app, ["--json", "bio", "run", "frobnicate", "--help"])

    assert result.exit_code == ExitCode.USAGE
    error = json.loads(result.stdout)["error"]
    assert error["reason"] == "bio.help.unavailable"
    assert error["next_step"] == "`tt bio run --help` lists tt-bio's commands."
    assert "install" not in error["next_step"]


@pytest.mark.fakes_only
def test_the_run_listing_also_says_when_it_is_an_old_versions(runner, old_tt_bio):
    """The commands behind `tt bio run` are the installed tt-bio's as well."""
    output = runner.invoke(app, ["bio", "run", "--help"]).output

    assert "tt-bio's other commands" in output
    assert "This is the help of tt-bio 0.37.0, the version installed." in _flat(output)


@pytest.mark.fakes_only
def test_a_tt_bio_at_the_pin_says_nothing_about_versions(
    runner, isolated_dirs, bio_docker, fake_bin
):
    ToolState(get_paths()).record("tt-bio", version="0.49.0", path=fake_bin / "tt-bio")

    output = runner.invoke(app, ["bio", "predict", "--help"]).output

    assert "Usage: tt bio predict" in output
    assert "the version installed" not in output


# -- when tt-bio does not answer with help -----------------------------------------------
def test_help_for_a_command_tt_bio_does_not_have_is_a_usage_error(runner, bio_bin, bio_docker):
    result = runner.invoke(app, ["bio", "run", "frobnicate", "--help"])
    assert result.exit_code == ExitCode.USAGE
    flat = _flat(result.output)
    assert "No such command 'frobnicate'" in flat
    assert "`tt bio run --help` lists tt-bio's commands." in flat
    assert "Traceback" not in result.output


# -- the page, and nothing but the page --------------------------------------------------
@pytest.mark.fakes_only
def test_a_recalled_command_line_with_help_added_still_gets_the_page(
    runner, bio_bin, bio_docker
):
    """A line someone recalled and added `--help` to carries arguments tt-bio would
    refuse. tt asks for the page alone, so this is answered and not a usage error."""
    result = runner.invoke(app, ["bio", "embed", "seqs.fasta", "--chips", "2", "--help"])

    assert result.exit_code == 0
    assert "Usage: tt bio embed" in result.output
    assert _asked(bio_bin) == ["embed", "--help"]


@pytest.mark.fakes_only
def test_help_where_an_options_value_goes_is_a_question_not_a_run(
    runner, bio_bin, bio_docker, bio_chips
):
    """`--out_dir --help` is a directory named `--help` to click, so a forwarded line
    would fold: no chip check, no grant, and the output hidden behind the spinner."""
    result = runner.invoke(app, ["bio", "predict", "prot.yaml", "--out_dir", "--help"])

    assert result.exit_code == 0
    assert "Usage: tt bio predict" in result.output
    runs = [json.loads(line) for line in bio_bin.read_text().splitlines()]
    assert [run["argv"] for run in runs] == [["predict", "--help"]]
    assert runs[0]["lease_cards"] is None


@pytest.mark.fakes_only
@pytest.mark.parametrize(
    ("argv", "asked"),
    [
        (["predict", "-h"], ["predict", "--help"]),
        (["run", "train", "--help-all"], ["train", "--help-all"]),
        (["run", "gen", "run", "--help"], ["gen", "run", "--help"]),
        (["run", "gen", "run", "--device_ids", "2", "-h"], ["gen", "run", "--help"]),
    ],
)
def test_tt_bio_is_asked_for_the_named_page_and_a_help_flag(
    runner, bio_bin, bio_docker, argv, asked
):
    """A step of a group names its page, so it is passed on. Nothing else is."""
    result = runner.invoke(app, ["bio", *argv])

    assert result.exit_code == 0
    assert _asked(bio_bin) == asked


def test_a_tool_directory_that_cannot_be_read_is_not_called_not_installed(
    runner, bio_docker, monkeypatch, tmp_path
):
    """"tt-bio is not installed yet; run `tt bio install-deps`" is an answer that
    only helps when it is true. A manifest tt cannot read breaks the install too, so
    the real error is the useful one — and it is what `tt bio status` already says."""
    monkeypatch.setenv("TT_MANIFEST_PATH", str(tmp_path / "gone.toml"))

    for argv in (["bio", "predict", "--help"], ["bio", "run", "--help"]):
        result = runner.invoke(app, ["--json", *argv])

        assert result.exit_code == ExitCode.CONFIG, argv
        error = json.loads(result.stdout)["error"]
        assert "TT_MANIFEST_PATH" in error["what"]
        assert "install-deps" not in json.dumps(error)


@pytest.mark.fakes_only
def test_the_reason_is_the_error_line_in_tts_spelling(runner, bio_bin, bio_docker, monkeypatch):
    """What tt-bio said is why this failed, so it is quoted — in a spelling the
    reader can type, and taking its error line rather than whatever it printed
    last."""
    monkeypatch.setenv("FAKE_TT_BIO_HELP", "advise")

    result = runner.invoke(app, ["--json", "bio", "predict", "--help"])

    error = json.loads(result.stdout)["error"]
    assert error["why"] == (
        "Error: no weights for boltz2; run tt bio preflight boltz2 --download first."
    )


@pytest.mark.fakes_only
def test_a_page_from_a_run_that_failed_is_not_listed(runner, bio_bin, bio_docker, monkeypatch):
    """A tt-bio that wrote a page and then died has not answered the question: half a
    list of commands would be worse than none."""
    monkeypatch.setenv("FAKE_TT_BIO_HELP", "half")

    result = runner.invoke(app, ["bio", "run", "--help"])

    assert result.exit_code == 0
    assert "tt-bio did not answer, so its commands are not listed here." in _flat(result.output)
    assert "tt-bio's other commands" not in result.output


@pytest.mark.fakes_only
def test_the_reason_is_tt_bios_own_line_not_the_leak_report_after_it(runner, bio_bin, bio_docker):
    """Every real tt-bio command that imported ttnn ends stderr with nanobind's leak
    report, whose last line is a URL."""
    result = runner.invoke(app, ["--json", "bio", "run", "gen", "design", "--help"])

    assert result.exit_code == ExitCode.USAGE
    error = json.loads(result.stdout)["error"]
    assert error["why"].startswith(
        "boltzgen: error: argument command: invalid choice: 'design'"
    )
    assert "nanobind" not in json.dumps(error)
    assert error["next_step"] == "`tt bio run gen --help` on its own lists the command's options."


@pytest.mark.fakes_only
def test_a_tt_bio_that_cannot_start_is_a_failed_tool_not_a_usage_error(
    runner, bio_bin, bio_docker, monkeypatch
):
    monkeypatch.setenv("FAKE_TT_BIO_HELP", "broken")

    result = runner.invoke(app, ["--json", "bio", "predict", "--help"])

    assert result.exit_code == ExitCode.TOOL_FAILED
    error = json.loads(result.stdout)["error"]
    assert error["what"] == "tt-bio did not answer when asked for the help of `predict`."
    assert error["why"] == "ImportError: libtt_metal.so: cannot open shared object file"
    assert "`tt bio status`" in error["next_step"]
    assert error["reason"] == "bio.help.failed"


@pytest.mark.fakes_only
def test_a_tt_bio_that_prints_nothing_is_not_an_empty_page(
    runner, bio_bin, bio_docker, monkeypatch
):
    monkeypatch.setenv("FAKE_TT_BIO_HELP", "empty")

    result = runner.invoke(app, ["bio", "predict", "--help"])

    assert result.exit_code == ExitCode.TOOL_FAILED
    assert "It printed nothing." in _flat(result.output)
    assert "Added by tt" not in result.output


# -- the escape hatch --------------------------------------------------------------------
@pytest.mark.fakes_only
def test_run_forwards_help_to_the_command_it_names(runner, bio_bin, bio_docker):
    """README has long shown `tt bio run evaluate --help`; it printed run's own help."""
    result = runner.invoke(app, ["bio", "run", "evaluate", "--help"])
    assert result.exit_code == 0
    assert result.output.startswith("Usage: tt bio run evaluate [OPTIONS]")
    assert "Score existing designs" in result.output


@pytest.mark.fakes_only
@pytest.mark.parametrize("argv", [["--help"], ["-h"], [], ["--"]])
def test_run_help_explains_run_and_lists_what_is_behind_it(runner, bio_bin, bio_docker, argv):
    """Typed with nothing after it, `run` is a question as well. (`tt bio run --` used
    to end in a Python error.)"""
    result = runner.invoke(app, ["bio", "run", *argv])
    assert result.exit_code == 0
    flat = _flat(result.output)
    assert "Usage: tt bio run COMMAND [ARGS]..." in flat
    assert "Run a tt-bio command that `tt bio` does not have by name." in flat
    assert "tt-bio's other commands, each run as `tt bio run <command>`" in flat
    assert "evaluate Score existing designs" in flat
    assert "worker Run a worker for a controller." in flat


@pytest.mark.fakes_only
def test_run_help_lists_only_what_tt_bio_does_not_have_by_name(runner, bio_bin, bio_docker):
    """`tt bio run predict` is the long way round, and tt-bio's line for
    `install-deps` describes its sudo installer, which is not what runs here."""
    output = runner.invoke(app, ["bio", "run", "--help"]).output
    listing = output.split("tt-bio's other commands")[1]
    rows = {line.split()[0] for line in listing.splitlines()[1:] if line.strip()}

    assert rows == {"evaluate", "json", "msa-server", "prep", "train", "warmup", "worker"}


def test_run_help_without_tt_bio_says_why_nothing_is_listed(runner, no_tt_bio):
    result = runner.invoke(app, ["bio", "run", "--help"])
    assert result.exit_code == 0
    flat = _flat(result.output)
    assert "Run a tt-bio command that `tt bio` does not have by name." in flat
    assert "tt-bio is not installed yet, so its commands cannot be listed here." in flat
    assert "tt-bio's other commands" not in result.output


@pytest.mark.fakes_only
def test_run_help_says_so_when_tt_bio_does_not_answer(runner, bio_bin, bio_docker, monkeypatch):
    monkeypatch.setenv("FAKE_TT_BIO_HELP", "broken")
    result = runner.invoke(app, ["bio", "run", "--help"])
    assert result.exit_code == 0
    assert "tt-bio did not answer, so its commands are not listed here." in _flat(result.output)


def test_run_install_deps_help_is_the_help_of_what_runs(runner, bio_bin, bio_docker):
    """`tt bio run install-deps` runs tt's own command, not tt-bio's sudo installer, so
    its help has to be tt's as well."""
    result = runner.invoke(app, ["bio", "run", "install-deps", "--help"])
    assert result.exit_code == 0
    flat = _flat(result.output)
    assert "Usage: tt bio install-deps [OPTIONS]" in flat
    assert "--force" in flat and "No sudo" in flat


# -- tt bio --help -----------------------------------------------------------------------
def _row(output: str, name: str) -> int:
    """Where the command's own row is in a Typer help page, or -1."""
    found = re.search(rf"^│ {re.escape(name)}\s", output, re.MULTILINE)
    return found.start() if found else -1


def test_bio_help_leads_with_where_to_start(runner):
    result = runner.invoke(app, ["bio", "--help"])
    assert result.exit_code == 0
    flat = _flat(result.output)
    assert "New here? Run tt bio notebook." in flat
    assert result.output.index("Start here") < result.output.index("Run a model")
    assert 0 < _row(result.output, "notebook") < _row(result.output, "predict")


def test_bio_help_says_a_directory_folds_across_the_free_chips(runner):
    flat = _flat(runner.invoke(app, ["bio", "--help"]).output)
    assert "give tt bio predict a directory" in flat
    assert "spread across all the chips nothing else is using" in flat
    assert "tt bio <command> --help lists a command's options." in flat


def test_bio_help_still_lists_every_subcommand(runner):
    """By its row in the listing: the names also occur in the prose above it."""
    output = runner.invoke(app, ["bio", "--help"]).output
    for name in (*_FORWARDED, "run", "notebook", "status", "install-deps"):
        assert _row(output, name) > 0, name


def test_a_command_that_runs_no_model_is_not_listed_as_one(runner):
    output = runner.invoke(app, ["bio", "--help"]).output
    models, machine, more = (output.index(t) for t in ("Run a model", "This machine", "More"))
    assert models < _row(output, "saprot") < machine
    assert more < _row(output, "score")


def test_the_top_level_listing_keeps_one_line_for_bio(runner):
    output = runner.invoke(app, ["--help"]).output
    assert "Protein folding, binder design, docking, affinity and embeddings" in _flat(output)
    assert "New here?" not in output
