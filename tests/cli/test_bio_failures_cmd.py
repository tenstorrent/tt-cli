# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""`tt bio` when the run does not work: what the user is told, and the exit status.

Most of these run the fake tt-bio for real, as a child of tt, printing what a real
tt-bio 0.49.0 printed on a QuietBox 2 (tests/fakes/data/tt-bio/).
"""

from __future__ import annotations

import json
import signal
from pathlib import Path

import pytest

from tenstorrent.backends.bio import compiler
from tenstorrent.backends.bio.session import Outcome
from tenstorrent.cli import app
from tenstorrent.commands.bio import EXEC_ENV, GRANT_ENV
from tenstorrent.errors import ExitCode

pytestmark = pytest.mark.fakes_only

SAID = Path(__file__).parents[1] / "fakes" / "data" / "tt-bio"


@pytest.fixture
def tt_bio_says(monkeypatch):
    """says(name, exit=1): the fake tt-bio prints that capture and exits with that status."""

    def says(name: str, exit: int = 1) -> None:
        monkeypatch.setenv("FAKE_TT_BIO_SAYS", str(SAID / name))
        monkeypatch.setenv("FAKE_TT_BIO_EXIT", str(exit))

    return says


def flat(text: str) -> str:
    """Output with the error box's borders and line breaks taken out."""
    return " ".join(text.replace("│", " ").split())


def the_log(tmp_path: Path) -> str:
    logs = sorted((tmp_path / "data" / "logs").glob("*tt-bio.log"))
    assert len(logs) == 1, logs
    return logs[0].read_text()


# -- a run that fails ---------------------------------------------------------------------
def test_the_wrong_compiler_is_four_lines_not_eighty(
    runner, bio_env, bio_docker, bio_chips, tt_bio_says, monkeypatch, tmp_path
):
    """The failure the first fold on a stock QuietBox 2 used to end in."""
    env = bio_env()
    monkeypatch.setenv(compiler.ARCHIVE_ENV, str(env.archive))
    bio_chips(4)
    tt_bio_says("compiler-mismatch.txt")

    result = runner.invoke(app, ["bio", "predict", "prot.yaml"])

    assert result.exit_code == ExitCode.TOOL_FAILED
    said = flat(result.output)
    assert (
        "tt-bio's kernels did not build: they were compiled with SFPI 7.71.0, and tt-bio "
        "needs SFPI 7.35.3."
    ) in said
    assert "`tt bio install-deps` puts the compiler tt-bio needs in place." in said
    assert "Full output:" in said
    # None of the eighty lines.
    assert "Traceback" not in result.output
    assert "libtt_metal.so" not in result.output
    assert "every local worker exited" not in result.output
    # They are in the log, under the command line that was run.
    log = the_log(tmp_path)
    assert log.startswith(f"$ {env.binary} predict prot.yaml --devices 0,1,2,3")
    assert "lto1: internal compiler error" in log
    assert log.count("Traceback (most recent call last):") == 2


def test_the_error_is_there_for_a_script_too(
    runner, bio_bin, bio_docker, bio_chips, tt_bio_says, tmp_path
):
    bio_chips(4)
    tt_bio_says("contended.txt", exit=75)

    result = runner.invoke(app, ["--json", "bio", "predict", "prot.yaml"])

    assert result.exit_code == ExitCode.TOOL_FAILED
    error = json.loads(result.stdout)["error"]
    assert error["reason"] == "bio.device.in_use"
    assert error["what"] == "A chip this run was given is held by another tt-bio run."
    assert error["why"].startswith("physical card 0 on quietbox is in use by pid:")
    assert error["details"]["returncode"] == 75  # tt-bio's own status is not lost
    assert error["details"]["command"] == "predict"
    assert Path(error["details"]["log_path"]).read_text() == the_log(tmp_path)


def test_a_failed_download_ends_with_the_command_that_fetches_the_weights(
    runner, bio_bin, bio_docker, bio_chips, tt_bio_says
):
    bio_chips(4)
    tt_bio_says("weights-unreachable.txt")

    result = runner.invoke(app, ["bio", "predict", "prot.yaml", "--model", "boltz2"])

    assert result.exit_code == ExitCode.TOOL_FAILED
    said = flat(result.output)
    assert "The boltz2-conf weights could not be downloaded." in said
    assert "`tt bio preflight boltz2 --download` fetches them without starting a run." in said
    # What tt-bio printed before the traceback is still there...
    assert "Downloading .boltz2_conf.ckpt.part from moritztng/boltz-2" in result.output
    # ...and its own advice, which names a `tt-bio` the user cannot type, is not.
    assert "tt-bio preflight" not in result.output


def test_a_chip_that_never_opened_is_not_reported_as_just_an_error(
    runner, bio_bin, bio_docker, bio_chips, tt_bio_says, tmp_path
):
    """What a fold on a chip a served model holds ends in, ten minutes later."""
    bio_chips(4)
    tt_bio_says("open-stuck.txt")

    result = runner.invoke(app, ["bio", "predict", "prot.yaml"])

    assert result.exit_code == ExitCode.TOOL_FAILED
    said = flat(result.output)
    assert "tt-bio waited 10 minutes for a chip to open, then gave up." in said
    assert "Something else is using the chip, or it has stopped answering." in said
    # Docker answers and no container holds a chip: what is left is to look.
    assert "`tt model ps` shows what is being served" in said
    assert "`tt device reset` brings it back" in said
    assert "Traceback" not in result.output
    assert "Timeout (0:10:00)!" not in result.output
    assert "every local worker exited" not in result.output
    assert "Timeout (0:10:00)!" in the_log(tmp_path)


def test_a_chip_that_never_opened_points_at_docker_when_tt_could_not_ask_it(
    runner, bio_bin, bio_docker, bio_chips, tt_bio_says, monkeypatch
):
    """The way a run gets onto a held chip: tt could not see who holds which. It said
    so before the run, and says what to do about it after."""
    bio_chips(4)
    monkeypatch.setenv("FAKE_DOCKER_DAEMON", "denied")
    tt_bio_says("open-stuck.txt")

    result = runner.invoke(app, ["--json", "bio", "predict", "prot.yaml"])

    assert result.exit_code == ExitCode.TOOL_FAILED
    error = json.loads(result.stdout)["error"]
    assert error["reason"] == "bio.run.device_stuck"
    assert error["details"]["waited_seconds"] == 600
    # Not what a collision looks like: this run has just been through one.
    assert error["next_step"] == (
        "tt cannot see which chips a served model holds, so `tt bio` does not keep a run "
        "off them. Add yourself to the `docker` group (`sudo usermod -aG docker $USER`), "
        "then log out and in again."
    )
    assert "warning: tt cannot see which chips a served model holds" in flat(result.stderr)


def test_a_model_served_while_the_run_was_starting_is_named_once_it_can_be_seen(
    runner, bio_bin, bio_docker, bio_chips, bio_container_on, monkeypatch
):
    """tt's check and tt-bio's open are seconds apart, and a model can be served in
    between. The run that lost that race is told what has the chip now."""
    bio_chips(4)
    stuck = Outcome(returncode=1, text=(SAID / "open-stuck.txt").read_text(), hidden=True)
    handed = {}

    def run(argv, *, env=None, **options):
        handed.update(env or {})
        bio_docker(bio_container_on(0))  # served after tt looked
        return stuck

    monkeypatch.setattr("tenstorrent.backends.bio.session.run", run)

    result = runner.invoke(app, ["bio", "predict", "prot.yaml"])

    assert handed[GRANT_ENV] == "0,1,2,3"  # nothing held it when tt looked
    assert result.exit_code == ExitCode.TOOL_FAILED
    said = flat(result.output)
    assert "tt-bio waited 10 minutes for a chip to open, then gave up." in said
    assert (
        "Chip 0 is in use by a running container now. Run it again: tt keeps a run off a "
        "chip it can see is held. `tt model ps` shows what is running."
    ) in said


def test_a_traceback_tt_cannot_place_is_its_last_line_and_the_log(
    runner, bio_bin, bio_docker, bio_chips, tt_bio_says, tmp_path
):
    bio_chips(4)
    tt_bio_says("no-such-device.txt")

    result = runner.invoke(app, ["bio", "predict", "prot.yaml"])

    assert result.exit_code == ExitCode.TOOL_FAILED
    said = flat(result.output)
    assert "tt-bio stopped with an error." in said
    assert "ValueError: Requested Tenstorrent device id(s) [7] not available" in said
    assert "Traceback" not in result.output
    assert "Traceback (most recent call last):" in the_log(tmp_path)


def test_verbose_shows_the_traceback_as_well(
    runner, bio_bin, bio_docker, bio_chips, tt_bio_says
):
    bio_chips(4)
    tt_bio_says("no-such-device.txt")

    result = runner.invoke(app, ["-v", "bio", "predict", "prot.yaml"])

    assert result.exit_code == ExitCode.TOOL_FAILED
    assert "Traceback (most recent call last):" in result.output
    assert "tt-bio stopped with an error." in flat(result.output)


def test_an_error_tt_bio_explained_keeps_its_words_and_its_exit_status(
    runner, bio_bin, bio_docker, bio_chips
):
    """A usage error is two lines that already say what to do. tt adds no box around
    it, and the status stays the one a script written against tt-bio expects."""
    bio_chips(4)

    result = runner.invoke(app, ["bio", "run", "warmup", "--devices", "0"])

    assert result.exit_code == 2
    assert "Error: No such option: --devices" in result.output
    assert "error [" not in result.output
    # The hint under it is a command the user has.
    assert "Try 'tt bio run warmup --help' for help." in result.output


def test_a_hint_in_a_run_that_works_is_respelled_too(
    runner, bio_bin, bio_docker, bio_chips, monkeypatch, tmp_path
):
    hint = tmp_path / "hint.txt"
    hint.write_text(
        "The kernel cache is cold; `tt-bio warmup` makes the next fold faster, and "
        "`tt-bio msa --download` the one after.\n"
    )
    monkeypatch.setenv("FAKE_TT_BIO_SAYS", str(hint))
    bio_chips(4)

    result = runner.invoke(app, ["bio", "predict", "prot.yaml"])

    assert result.exit_code == 0
    # One command tt has by name, one it reaches through `tt bio run`.
    assert "`tt bio run warmup` makes the next fold faster" in result.output
    assert "`tt bio msa --download` the one after." in result.output
    assert not list((tmp_path / "data" / "logs").glob("*tt-bio.log"))  # nothing to keep


# -- how the run is started, and how its ending is passed on ---------------------------------
def test_tt_stays_on_as_the_parent_and_keeps_tracebacks_for_the_log(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, fake_bin, tmp_path
):
    bio_chips(4)

    result = runner.invoke(app, ["bio", "predict", "prot.yaml"])

    assert result.exit_code == 0
    assert "exec" not in bio_handoff
    assert bio_handoff["argv"][:3] == [str(fake_bin / "tt-bio"), "predict", "prot.yaml"]
    options = bio_handoff["options"]
    assert options["show_tracebacks"] is False
    assert options["log_dir"] == tmp_path / "data" / "logs"
    assert {"predict", "preflight", "weights", "install-deps"} <= set(options["named"])


def test_verbose_asks_for_tracebacks_on_screen(runner, bio_bin, bio_handoff, bio_docker, bio_chips):
    bio_chips(4)

    runner.invoke(app, ["--verbose", "bio", "predict", "prot.yaml"])

    assert bio_handoff["options"]["show_tracebacks"] is True


def test_the_terminal_can_still_be_handed_to_tt_bio_outright(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, monkeypatch
):
    """The way out if the relay itself is ever the problem."""
    monkeypatch.setenv(EXEC_ENV, "1")
    bio_chips(4)

    result = runner.invoke(app, ["bio", "predict", "prot.yaml"])

    assert result.exit_code == 0
    assert bio_handoff["exec"] is True
    assert bio_handoff["argv"][1:] == ["predict", "prot.yaml", "--devices", "0,1,2,3"]
    assert bio_handoff["env"][GRANT_ENV] == "0,1,2,3"
    assert "options" not in bio_handoff  # no child process was started


def test_ctrl_c_is_an_interrupt_not_an_error(runner, bio_bin, bio_handoff, bio_docker, bio_chips):
    bio_chips(4)
    bio_handoff["outcome"] = Outcome(
        returncode=-signal.SIGINT,
        text="Traceback (most recent call last):\nKeyboardInterrupt\n",
        stopped_by=signal.SIGINT,
    )

    result = runner.invoke(app, ["bio", "predict", "prot.yaml"])

    assert result.exit_code == ExitCode.INTERRUPTED
    assert "error [" not in result.output


def test_a_tt_bio_that_was_killed_is_said_as_that(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips
):
    bio_chips(4)
    bio_handoff["outcome"] = Outcome(returncode=-signal.SIGKILL, text="folding prot\n")

    result = runner.invoke(app, ["bio", "predict", "prot.yaml"])

    assert result.exit_code == ExitCode.TOOL_FAILED
    said = flat(result.output)
    assert "tt-bio was killed (SIGKILL)." in said
    assert "out-of-memory killer" in said


@pytest.mark.parametrize("returncode", [1, 2])
def test_a_failure_with_nothing_to_explain_passes_tt_bios_status_on(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, returncode
):
    """tt-bio exits 1 when every target failed and 2 when some did, having said
    which in its own summary. That is its to report, and the status goes with it."""
    bio_chips(4)
    bio_handoff["outcome"] = Outcome(
        returncode=returncode, text="Done: 3 ok, 1 failed\n", reported=True
    )

    result = runner.invoke(app, ["bio", "predict", "targets/"])

    assert result.exit_code == returncode
    assert "error [" not in result.output


def test_a_run_that_said_how_it_went_is_not_spoken_for(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips
):
    """One target of four left a traceback and tt-bio carried on, folded the rest
    and printed its summary. tt has nothing better to say about a run that
    finished, whatever is in the text."""
    bio_chips(4)
    bio_handoff["outcome"] = Outcome(
        returncode=2,
        text=(
            "Traceback (most recent call last):\n"
            "tt_bio.device_lease.DeviceInUseError: physical card 2 is in use\n"
            "\n1 failed:\n  prot3: device open failed\n"
            "\nDone: 3 ok, 1 failed \u2014 out/results.json\n"
        ),
        reported=True,
    )

    result = runner.invoke(app, ["bio", "predict", "targets/"])

    assert result.exit_code == 2
    assert "error [" not in result.output
    assert "held by another tt-bio run" not in flat(result.output)


def test_the_login_command_for_a_refused_download_is_one_this_user_has(
    runner, bio_env, bio_handoff, bio_docker, bio_chips, monkeypatch
):
    """`hf` is installed beside tt-bio, in an environment that is not on PATH."""
    env = bio_env()
    monkeypatch.setenv(compiler.ARCHIVE_ENV, str(env.archive))
    hf = env.venv / "bin" / "hf"
    hf.write_text("#!/bin/sh\n")
    bio_chips(4)
    bio_handoff["outcome"] = Outcome(
        returncode=1, text=(SAID / "weights-refused.txt").read_text(), hidden=True
    )

    result = runner.invoke(app, ["--json", "bio", "predict", "prot.yaml"])

    error = json.loads(result.stdout)["error"]
    assert error["reason"] == "bio.run.weights_refused"
    assert f"`{hf} auth login`" in error["next_step"]
