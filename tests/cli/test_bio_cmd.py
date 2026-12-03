# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""`tt bio` — forwarding, and the chip grant that is the whole point of the wrapper."""

from __future__ import annotations

import json
import os
import re
import runpy
import shlex
import subprocess
import sys

import pytest

from tenstorrent.cli import app
from tenstorrent.commands.bio import _CHIP_FLAG, _RFD4_LOCAL_ONLY, GRANT_ENV
from tenstorrent.errors import ExitCode


@pytest.fixture(autouse=True)
def _handoff(bio_handoff):
    """autouse so no test in this file can reach a real os.execvpe."""
    return bio_handoff


# -- forwarding -----------------------------------------------------------------------
def test_unknown_flags_reach_tt_bio(runner, bio_bin, bio_handoff, bio_docker, fake_bin):
    """A tt-bio option tt has never heard of must still arrive, verbatim and in order."""
    result = runner.invoke(
        app, ["bio", "predict", "prot.yaml", "--model", "boltz2", "--affinity_mw_correction"]
    )
    assert result.exit_code == 0
    argv = bio_handoff["argv"]
    assert argv[0] == str(fake_bin / "tt-bio")
    assert argv[1] == "predict"
    assert argv[2:6] == ["prot.yaml", "--model", "boltz2", "--affinity_mw_correction"]


def test_run_forwards_an_unlisted_subcommand(runner, bio_bin, bio_handoff, bio_docker, fake_bin):
    """`tt bio run` is the escape hatch for commands this tt release does not name."""
    result = runner.invoke(app, ["bio", "run", "evaluate", "--metrics_tags", "design"])
    assert result.exit_code == 0
    assert bio_handoff["argv"][1:] == ["evaluate", "--metrics_tags", "design"]


def test_run_without_a_command_shows_help(runner, bio_bin, bio_docker):
    """The repo's contract for an arg-requiring command: help, exit 0, like -h."""
    result = runner.invoke(app, ["bio", "run"])
    assert result.exit_code == 0
    assert "Usage" in result.output


# -- the chip grant -------------------------------------------------------------------
def test_free_chips_are_granted_and_passed(
    runner, bio_bin, bio_handoff, bio_docker, monkeypatch, tmp_path, bio_chips):
    """With nothing running, a fold is granted every chip — as a flag and as the env
    grant tt-bio enforces at its own device open."""
    bio_chips(4)
    result = runner.invoke(app, ["bio", "predict", "prot.yaml"])
    assert result.exit_code == 0
    assert bio_handoff["argv"][-2:] == ["--devices", "0,1,2,3"]
    assert bio_handoff["env"][GRANT_ENV] == "0,1,2,3"


def test_a_chip_held_by_a_served_model_is_withheld(
    runner, bio_bin, bio_handoff, bio_docker, monkeypatch, tmp_path, bio_chips, bio_container_on):
    """The case tt exists for: tt-bio's lease cannot see a container, so tt must."""
    bio_chips(4)
    bio_docker(bio_container_on(2))
    result = runner.invoke(app, ["bio", "predict", "prot.yaml"])
    assert result.exit_code == 0
    assert bio_handoff["argv"][-2:] == ["--devices", "0,1,3"]
    assert bio_handoff["env"][GRANT_ENV] == "0,1,3"


def test_a_chip_another_tt_bio_run_holds_is_withheld(
    runner, bio_bin, bio_handoff, bio_docker, monkeypatch, tmp_path, tt_bio_lease, bio_chips, bio_container_on):
    """tt-bio's own lease counts too, so a second run is not granted a card the first
    one is folding on (it would only block behind it at the device open)."""
    bio_chips(4)
    bio_docker(bio_container_on(0))
    tt_bio_lease(1)
    result = runner.invoke(app, ["bio", "predict", "prot.yaml"])
    assert result.exit_code == 0
    assert bio_handoff["env"][GRANT_ENV] == "2,3"


def test_every_chip_busy_stops_the_run_with_the_way_out(
    runner, bio_bin, bio_docker, monkeypatch, tmp_path, bio_chips, bio_container_on):
    bio_chips(2)
    bio_docker(bio_container_on(0), bio_container_on(1))
    result = runner.invoke(app, ["bio", "predict", "prot.yaml"])
    assert result.exit_code == ExitCode.TOOL_FAILED
    assert "tt model ps" in result.output


def test_asking_for_a_busy_chip_is_refused_by_name(
    runner, bio_bin, bio_docker, monkeypatch, tmp_path, bio_chips, bio_container_on):
    """An explicit --devices is checked, not obeyed: the collision is the point."""
    bio_chips(4)
    bio_docker(bio_container_on(2))
    result = runner.invoke(app, ["bio", "predict", "prot.yaml", "--devices", "1,2"])
    assert result.exit_code == ExitCode.TOOL_FAILED
    said = _plain(result.output)
    assert "Chip 2 is in use by a running container." in said
    assert "`tt model stop <model>` frees its chips." in said


@pytest.mark.parametrize("spelling", (["--devices", "0,1"], ["--devices=0,1"], ["--device_ids", "0,1"]))
def test_an_explicit_free_choice_is_honoured_and_not_widened(
    runner, bio_bin, bio_handoff, bio_docker, monkeypatch, tmp_path, spelling, bio_chips):
    """Both `--flag value` and `--flag=value` are read, and the grant never exceeds
    what the user asked for."""
    bio_chips(4)
    result = runner.invoke(app, ["bio", "predict", "prot.yaml", *spelling])
    assert result.exit_code == 0
    assert bio_handoff["env"][GRANT_ENV] == "0,1"
    assert bio_handoff["argv"][1:] == ["predict", "prot.yaml", *spelling]


# -- how each command is told its chips (tt-bio 0.49.0) ----------------------------------
def _plain(output: str) -> str:
    """Output with panel borders and line folding removed, to compare wording."""
    return " ".join(re.sub(r"[\u2500-\u257f]", " ", output).split())


def _tt_bio(fake_bin, argv: list[str], **env: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(fake_bin / "tt-bio"), *argv[1:]],
        capture_output=True,
        text=True,
        env={**os.environ, **env},
    )


def _accepted_by_tt_bio(fake_bin, argv: list[str]) -> subprocess.CompletedProcess:
    """Run the fake on the argv tt built. The fake keeps the real CLI's rules a wrapper
    trips on: an option the command does not have, a chip list for a one-card model
    and a `--chips` value it cannot read are usage errors (exit 2)."""
    return _tt_bio(fake_bin, argv)


def _chips_tt_bio_would_open(fake_bin, argv: list[str]) -> list[int] | None:
    """The chips the options in `argv` name, by the real CLI's rules (last one counts,
    a bare `--chips` number is the first N)."""
    done = _tt_bio(fake_bin, argv, FAKE_TT_BIO_PLAN="1")
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)["chips"]


def _hinted_option(output: str) -> list[str]:
    """The chip option an error tells the user to re-run with."""
    found = re.search(r"(?:re-run on (?:a free chip|free chips)|free chips?): `([^`]+)`",
                      _plain(output))
    assert found, _plain(output)
    return shlex.split(found[1])


def test_the_fake_describes_the_pinned_tt_bio(runner, bio_bin, bio_docker, fake_bin):
    """The fake's rules are a copy of one tt-bio release. A pin bump that leaves the
    copy behind fails here, which is the prompt to read the rules against the new
    release; nothing checks the rules themselves."""
    pinned = json.loads(runner.invoke(app, ["bio", "status", "--json"]).output)["tool"][
        "pinned_version"
    ]
    assert _tt_bio(fake_bin, ["tt-bio", "--version"]).stdout.split()[-1] == pinned


def test_the_fake_knows_every_command_tt_passes_chips_to(fake_bin):
    """The fake says nothing about a command missing from its table, so a command
    added to tt's table alone would pass every check here without being checked."""
    fake = runpy.run_path(str(fake_bin / "tt-bio"))
    assert set(_CHIP_FLAG) == set(fake["CHIP_OPTIONS"])
    for command, flag in _CHIP_FLAG.items():
        assert flag is None or flag in fake["CHIP_OPTIONS"][command]
    assert _RFD4_LOCAL_ONLY == fake["RFD4_LOCAL_ONLY"]


@pytest.mark.parametrize(
    ("argv", "flag"),
    [
        (["predict", "targets/"], "--devices"),
        (["design", "binder.yaml"], "--devices"),
        (["design", "binder.yaml", "--model", "rfd4", "--num_designs", "8"], "--devices"),
        (["affinity", "ligands/"], "--devices"),
        (["dock", "receptor.pdb", "--ligand", "CCO"], "--devices"),
        (["controller"], "--device_ids"),
    ],
)
def test_a_command_that_spreads_over_cards_gets_them_in_its_own_spelling(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, bio_container_on, fake_bin, argv, flag
):
    """`--devices` is not universal: the controller only has `--device_ids`, and click
    rejects an option a command does not define."""
    bio_chips(4)
    bio_docker(bio_container_on(2))
    result = runner.invoke(app, ["bio", *argv])
    assert result.exit_code == 0
    assert bio_handoff["argv"][1:] == [*argv, flag, "0,1,3"]
    assert bio_handoff["env"][GRANT_ENV] == "0,1,3"
    assert "Chips for this run: 0,1,3 — chip 2 is in use." in result.output
    assert _accepted_by_tt_bio(fake_bin, bio_handoff["argv"]).returncode == 0


def test_worker_reaches_tt_bio_through_run_with_the_right_spelling(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, fake_bin
):
    bio_chips(2)
    result = runner.invoke(app, ["bio", "run", "worker", "--connect", "http://127.0.0.1:8765"])
    assert result.exit_code == 0
    assert bio_handoff["argv"][-2:] == ["--device_ids", "0,1"]
    assert _accepted_by_tt_bio(fake_bin, bio_handoff["argv"]).returncode == 0


@pytest.mark.parametrize("command", ["embed", "saprot"])
def test_a_one_card_command_gets_the_grant_and_no_flag(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, bio_container_on, fake_bin, command
):
    """embed and saprot run on one card unless told otherwise, and say why. tt keeps
    that: the grant holds the run off the held chip, and tt-bio picks a card inside it."""
    bio_chips(4)
    bio_docker(bio_container_on(0))
    result = runner.invoke(app, ["bio", command, "proteins.fasta"])
    assert result.exit_code == 0
    assert bio_handoff["env"][GRANT_ENV] == "1,2,3"
    assert "--devices" not in bio_handoff["argv"]
    assert "Running on one of chips 1,2,3 — chip 0 is in use." in result.output
    assert _accepted_by_tt_bio(fake_bin, bio_handoff["argv"]).returncode == 0


def test_a_command_with_no_chip_option_is_never_handed_one(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, fake_bin
):
    """`tt-bio warmup --devices 0,1` is a usage error upstream; the grant is enough."""
    bio_chips(2)
    result = runner.invoke(app, ["bio", "run", "warmup"])
    assert result.exit_code == 0
    assert bio_handoff["argv"][1:] == ["warmup"]
    assert bio_handoff["env"][GRANT_ENV] == "0,1"


def test_a_chip_option_typed_for_a_command_without_one_is_left_to_tt_bio(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, bio_container_on, fake_bin
):
    """tt reads no chips from an option the command does not have. The grant still
    holds, and tt-bio's "No such option" is the message to read."""
    bio_chips(4)
    bio_docker(bio_container_on(2))
    result = runner.invoke(app, ["bio", "run", "warmup", "--devices", "2"])
    assert result.exit_code == 0
    assert bio_handoff["argv"][1:] == ["warmup", "--devices", "2"]
    assert bio_handoff["env"][GRANT_ENV] == "0,1,3"
    assert "No such option: --devices" in _accepted_by_tt_bio(fake_bin, bio_handoff["argv"]).stderr


def test_the_fake_refuses_a_chip_option_the_command_does_not_have(fake_bin):
    """Guards the guard: the helper above only means something if the fake says no."""
    refused = _accepted_by_tt_bio(fake_bin, ["tt-bio", "controller", "--devices", "0,1"])
    assert refused.returncode == 2
    assert "No such option: --devices" in refused.stderr


# -- design models that are one process on one card ------------------------------------
@pytest.mark.parametrize(
    "options",
    [
        ["--model", "pxdesign"],
        ["--model=rfd4"],
        ["--model", "rfd4", "--num_designs", "1"],
        ["--model", "rfd4", "--num_designs", "8", "--lora", "adapters/"],
        ["--model", "rfd4", "--num_designs", "8", "--inverse_folding"],
        ["--model", "rfd4", "--num_designs", "8", "--save_trajectory_every=10"],
        ["--model", "boltzgen", "--model", "pxdesign"],
    ],
)
def test_a_design_model_that_runs_on_one_card_gets_one_chip(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, bio_container_on, fake_bin, options
):
    """pxdesign and rfd4 are one process on one card: handed the free list, tt-bio
    stops with "runs on one card per process", which is what `tt bio design --model
    rfd4` did on every box with two free chips."""
    bio_chips(4)
    bio_docker(bio_container_on(0))
    result = runner.invoke(app, ["bio", "design", "binder.yaml", *options])
    assert result.exit_code == 0
    assert bio_handoff["argv"][-2:] == ["--devices", "1"]
    assert bio_handoff["env"][GRANT_ENV] == "1"
    assert "Running on chip 1 — chip 0 is in use." in result.output
    assert _accepted_by_tt_bio(fake_bin, bio_handoff["argv"]).returncode == 0


@pytest.mark.parametrize(
    "options",
    [
        ["--model", "pxdesign", "--num_designs", "8"],
        ["--model", "rfd4", "--num_designs=4", "--save_trajectory_every", "0"],
        ["--num_designs", "1"],
        ["--model", "pxdesign", "--model", "rfd3"],
    ],
)
def test_a_design_run_tt_bio_spreads_itself_gets_every_free_chip(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, bio_container_on, fake_bin, options
):
    """Several designs go one worker per card, and boltzgen and rfd3 take the list."""
    bio_chips(4)
    bio_docker(bio_container_on(0))
    result = runner.invoke(app, ["bio", "design", "binder.yaml", *options])
    assert result.exit_code == 0
    assert bio_handoff["argv"][-2:] == ["--devices", "1,2,3"]
    assert bio_handoff["env"][GRANT_ENV] == "1,2,3"
    assert _accepted_by_tt_bio(fake_bin, bio_handoff["argv"]).returncode == 0


@pytest.mark.parametrize("option", sorted(_RFD4_LOCAL_ONLY))
def test_every_rfd4_option_only_a_local_process_honours_keeps_the_run_on_one_chip(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, fake_bin, option
):
    """tt and the fake each carry a copy of this set. Running every member through both
    is what catches a name mistyped in one of them."""
    bio_chips(4)
    result = runner.invoke(
        app, ["bio", "design", "binder.yaml", "--model", "rfd4", "--num_designs", "8", option, "x"]
    )
    assert result.exit_code == 0
    assert bio_handoff["argv"][-2:] == ["--devices", "0"]
    assert _accepted_by_tt_bio(fake_bin, bio_handoff["argv"]).returncode == 0
    listed = [*bio_handoff["argv"][:-1], "0,1"]
    assert _accepted_by_tt_bio(fake_bin, listed).returncode == 2


def test_the_fake_refuses_a_chip_list_for_a_one_card_model(fake_bin):
    """Guards the guard, at the level of values: this is the refusal the real CLI makes."""
    argv = ["tt-bio", "design", "binder.yaml", "--model", "rfd4", "--devices", "0,1"]
    refused = _accepted_by_tt_bio(fake_bin, argv)
    assert refused.returncode == 2
    assert "--model rfd4 runs on one card per process" in refused.stderr
    several = [*argv, "--num_designs", "4"]
    assert _accepted_by_tt_bio(fake_bin, several).returncode == 0
    assert _accepted_by_tt_bio(fake_bin, [*several, "--tsr_k", "2"]).returncode == 2


# -- a count of chips ------------------------------------------------------------------
def test_a_count_is_not_read_as_a_chip_id(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, bio_container_on
):
    """`--num_devices 2` asks for two chips, not for chip 2. tt names the two, because
    tt-bio would take the first two on the box whether or not something holds them."""
    bio_chips(4)
    bio_docker(bio_container_on(0))
    result = runner.invoke(app, ["bio", "predict", "targets/", "--num_devices", "2"])
    assert result.exit_code == 0
    assert bio_handoff["argv"][-2:] == ["--devices", "1,2"]
    assert bio_handoff["env"][GRANT_ENV] == "1,2"
    assert "Chips for this run: 1,2 — chip 0 is in use." in result.output


@pytest.mark.parametrize("command", [["controller"], ["run", "worker", "--connect", "http://x"]])
def test_a_count_for_a_controller_or_worker_is_named_in_its_spelling(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, bio_container_on, fake_bin, command
):
    bio_chips(4)
    bio_docker(bio_container_on(0))
    result = runner.invoke(app, ["bio", *command, "--num_devices", "2"])
    assert result.exit_code == 0
    assert bio_handoff["argv"][-2:] == ["--device_ids", "1,2"]
    assert bio_handoff["env"][GRANT_ENV] == "1,2"
    assert _accepted_by_tt_bio(fake_bin, bio_handoff["argv"]).returncode == 0


def test_a_count_above_what_is_free_takes_what_is_free_and_says_so(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, bio_container_on
):
    bio_chips(4)
    bio_docker(bio_container_on(0), bio_container_on(1))
    result = runner.invoke(app, ["bio", "predict", "targets/", "--num_devices=4"])
    assert result.exit_code == 0
    assert bio_handoff["argv"][-2:] == ["--devices", "2,3"]
    assert bio_handoff["env"][GRANT_ENV] == "2,3"
    assert "2 of the 4 asked for; chips 0,1 are in use." in result.output


def test_a_count_above_what_the_machine_has_is_not_blamed_on_other_runs(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips
):
    bio_chips(4)
    result = runner.invoke(app, ["bio", "predict", "targets/", "--num_devices", "8"])
    assert result.exit_code == 0
    assert bio_handoff["env"][GRANT_ENV] == "0,1,2,3"
    assert "this machine has 4, not the 8 asked for." in result.output
    assert "in use" not in result.output


def test_zero_devices_means_all_of_them(runner, bio_bin, bio_handoff, bio_docker, bio_chips):
    """tt-bio's own default spelling: `--num_devices 0` is every chip."""
    bio_chips(3)
    result = runner.invoke(app, ["bio", "predict", "targets/", "--num_devices", "0"])
    assert result.exit_code == 0
    assert bio_handoff["argv"][-2:] == ["--devices", "0,1,2"]
    assert bio_handoff["env"][GRANT_ENV] == "0,1,2"


@pytest.mark.parametrize(
    ("chosen", "free", "count", "said"),
    [
        ([0, 1, 2, 3], [0, 1, 2, 3], None, "Chips for this run: 0,1,2,3."),
        ([3], [3], None, "Running on chip 3 — chips 0,1,2 are in use."),
        ([0, 1], [0, 1, 2, 3], 2, "Chips for this run: 0,1."),
        (
            [1, 2, 3],
            [1, 2, 3],
            8,
            "Chips for this run: 1,2,3 — 3 of the 8 asked for; this machine has 4 and "
            "chip 0 is in use.",
        ),
    ],
)
def test_the_note_says_which_chips_and_why_not_the_others(chosen, free, count, said):
    from tenstorrent.commands.bio import _chips_note

    assert _chips_note(chosen, free, [0, 1, 2, 3], count=count) == said


@pytest.mark.parametrize(
    ("free", "said"),
    [
        ([0, 1, 2, 3], "Chips for this notebook: 0,1,2,3."),
        ([1, 2, 3], "Chips for this notebook: 1,2,3 — chip 0 is in use."),
        ([3], "Chip for this notebook: 3 — chips 0,1,2 are in use."),
    ],
)
def test_the_note_for_a_session_names_the_notebook(free, said):
    """A notebook is granted chips for as long as it is open, not for one run."""
    from tenstorrent.commands.bio import _chips_note

    assert _chips_note(free, free, [0, 1, 2, 3], session=True) == said


# -- a repeated option: click acts on the last one ---------------------------------------
def test_the_last_of_a_repeated_chip_option_is_the_one_checked(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, bio_container_on
):
    bio_chips(4)
    bio_docker(bio_container_on(0))
    result = runner.invoke(app, ["bio", "predict", "x.yaml", "--devices", "0", "--devices=2"])
    assert result.exit_code == 0
    assert bio_handoff["env"][GRANT_ENV] == "2"
    refused = runner.invoke(app, ["bio", "predict", "x.yaml", "--devices", "2", "--devices", "0"])
    assert refused.exit_code == ExitCode.TOOL_FAILED


# -- training: `--chips` is a count or a list of ids -------------------------------------
def test_training_chips_named_by_id_are_checked_like_devices(
    runner, bio_bin, bio_docker, bio_chips, bio_container_on
):
    """`tt-bio train --chips 0,2` names chips; the way out is spelled `--chips` too."""
    bio_chips(4)
    bio_docker(bio_container_on(2))
    result = runner.invoke(
        app, ["bio", "run", "train", "data/", "--model", "rfd4", "--chips", "0,2"]
    )
    assert result.exit_code == ExitCode.TOOL_FAILED
    assert "Chip 2 is in use by a running container." in _plain(result.output)
    # Two chips were asked for, so two are offered: chip 0, which is free, and one more.
    assert _hinted_option(result.output) == ["--chips", "0,1"]


def test_one_training_chip_named_by_id_is_an_id(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, bio_container_on, fake_bin
):
    """`--chips 2,` is chip 2. Without the comma it would be two chips."""
    bio_chips(4)
    bio_docker(bio_container_on(0))
    argv = ["run", "train", "data/", "--model", "rfd4", "--chips", "2,"]
    result = runner.invoke(app, ["bio", *argv])
    assert result.exit_code == 0
    assert bio_handoff["argv"][1:] == argv[1:]
    assert bio_handoff["env"][GRANT_ENV] == "2"
    assert _chips_tt_bio_would_open(fake_bin, bio_handoff["argv"]) == [2]


@pytest.mark.parametrize(
    ("typed", "appended", "opened"),
    [
        (["--chips", "2"], ["--chips", "1,2"], [1, 2]),
        (["--chips=3"], ["--chips", "1,2,3"], [1, 2, 3]),
        ([], ["--chips", "1,"], [1]),
        (["--chips", "1"], ["--chips", "1,"], [1]),
    ],
)
def test_a_training_run_is_told_which_chips_when_one_is_held(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, bio_container_on, fake_bin,
    typed, appended, opened,
):
    """A count makes tt-bio take the first N chips on the box, and one chip means chip
    0, whatever is holding them. With chip 0 held tt has to name the chips, in the id
    form, after the user's own option so that it is the one click acts on."""
    bio_chips(4)
    bio_docker(bio_container_on(0))
    argv = ["run", "train", "data/", "--model", "rfd4", *typed]
    result = runner.invoke(app, ["bio", *argv])
    assert result.exit_code == 0
    assert bio_handoff["argv"][1:] == [*argv[1:], *appended]
    assert bio_handoff["env"][GRANT_ENV] == ",".join(map(str, opened))
    assert _chips_tt_bio_would_open(fake_bin, bio_handoff["argv"]) == opened
    assert "chip 0 is in use" in result.output


def test_the_fake_reads_a_bare_chip_count_as_the_first_chips(fake_bin):
    """Guards the guard: left as typed, `--chips 2` opens chips 0 and 1."""
    argv = ["tt-bio", "train", "data/", "--model", "rfd4", "--chips", "2"]
    assert _chips_tt_bio_would_open(fake_bin, argv) == [0, 1]
    assert _chips_tt_bio_would_open(fake_bin, argv[:-2]) == [0]
    assert _accepted_by_tt_bio(fake_bin, [*argv[:-1], "0"]).returncode == 2


def test_a_training_count_is_left_to_tt_bio_when_every_chip_is_free(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips
):
    """tt-bio's pick is safe then, and on a Galaxy it is the better one."""
    bio_chips(4)
    argv = ["run", "train", "data/", "--model", "rfd4", "--chips", "2"]
    result = runner.invoke(app, ["bio", *argv])
    assert result.exit_code == 0
    assert bio_handoff["argv"][1:] == argv[1:]
    assert bio_handoff["env"][GRANT_ENV] == "0,1,2,3"
    assert "Every chip is free" in result.output


def test_a_training_run_is_not_shrunk_to_the_chips_that_are_free(
    runner, bio_bin, bio_docker, bio_chips, bio_container_on
):
    bio_chips(4)
    bio_docker(bio_container_on(0), bio_container_on(1))
    result = runner.invoke(
        app, ["bio", "run", "train", "data/", "--model", "rfd4", "--chips", "4"]
    )
    assert result.exit_code == ExitCode.TOOL_FAILED
    said = _plain(result.output)
    assert "This training run asks for 4 chips and 2 are free: chips 0,1 are in use." in said
    assert "Or train on the free chips: `--chips 2,3`." in said


def test_a_training_count_above_what_the_machine_has_is_refused_by_name(
    runner, bio_bin, bio_docker, bio_chips
):
    bio_chips(4)
    result = runner.invoke(
        app, ["bio", "run", "train", "data/", "--model", "rfd4", "--chips", "8"]
    )
    assert result.exit_code == ExitCode.USAGE
    said = _plain(result.output)
    assert "asks for 8 chips and this machine has 4" in said
    assert "Re-run with `--chips 4` or fewer." in said


def test_a_training_count_above_the_machine_is_pointed_at_what_is_free(
    runner, bio_bin, bio_docker, bio_chips, bio_container_on
):
    """With a chip held, "`--chips 4` or fewer" names a count that is refused next."""
    bio_chips(4)
    bio_docker(bio_container_on(0))
    result = runner.invoke(
        app, ["bio", "run", "train", "data/", "--model", "rfd4", "--chips", "5"]
    )
    assert result.exit_code == ExitCode.USAGE
    said = _plain(result.output)
    assert "asks for 5 chips and this machine has 4" in said
    assert "3 are free now (chip 0 is in use). Re-run with `--chips 3` or fewer." in said


def test_a_training_run_with_one_chip_free_is_told_so_in_the_singular(
    runner, bio_bin, bio_docker, bio_chips, bio_container_on, fake_bin
):
    bio_chips(4)
    bio_docker(bio_container_on(0), bio_container_on(1), bio_container_on(2))
    argv = ["run", "train", "data/", "--model", "rfd4"]
    result = runner.invoke(app, ["bio", *argv, "--chips", "2"])
    assert result.exit_code == ExitCode.TOOL_FAILED
    said = _plain(result.output)
    assert "asks for 2 chips and 1 is free: chips 0,1,2 are in use." in said
    assert "Or train on the free chip: `--chips 3,`." in said
    assert _chips_tt_bio_would_open(fake_bin, ["tt-bio", *argv[1:], "--chips", "3,"]) == [3]


@pytest.mark.parametrize("value", ["0", "two", "²", "-1", ""])
def test_a_chip_count_tt_bio_will_refuse_is_forwarded_as_typed(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, bio_container_on, fake_bin, value
):
    """Its message about `--chips` is the one to read, so tt adds nothing. The grant
    stays on all the same: it costs nothing when tt-bio refuses the value."""
    bio_chips(4)
    bio_docker(bio_container_on(0))
    argv = ["run", "train", "data/", "--model", "rfd4", "--chips", value]
    result = runner.invoke(app, ["bio", *argv])
    assert result.exit_code == 0
    assert bio_handoff["argv"][1:] == argv[1:]
    assert bio_handoff["env"][GRANT_ENV] == "1,2,3"
    assert _accepted_by_tt_bio(fake_bin, bio_handoff["argv"]).returncode == 2


def test_a_signed_chip_count_is_the_count_tt_bio_reads(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, bio_container_on, fake_bin
):
    """`--chips +2` is two chips to tt-bio, which reads the value with `int()`. Left as
    typed it is chips 0 and 1, and chip 0 is held."""
    bio_chips(4)
    bio_docker(bio_container_on(0))
    argv = ["run", "train", "data/", "--model", "rfd4", "--chips", "+2"]
    result = runner.invoke(app, ["bio", *argv])
    assert result.exit_code == 0
    assert bio_handoff["argv"][1:] == [*argv[1:], "--chips", "1,2"]
    assert bio_handoff["env"][GRANT_ENV] == "1,2"
    assert _chips_tt_bio_would_open(fake_bin, bio_handoff["argv"]) == [1, 2]
    assert _chips_tt_bio_would_open(fake_bin, ["tt-bio", *argv[1:]]) == [0, 1]


def test_a_signed_chip_id_is_the_chip_tt_bio_reads(
    runner, bio_bin, bio_docker, bio_chips, bio_container_on
):
    bio_chips(4)
    bio_docker(bio_container_on(0))
    for argv in (
        ["run", "train", "data/", "--model", "rfd4", "--chips", "+0,1"],
        ["predict", "x.yaml", "--devices", "+0"],
    ):
        result = runner.invoke(app, ["bio", *argv])
        assert result.exit_code == ExitCode.TOOL_FAILED, argv
        assert "Chip 0 is in use by a running container." in _plain(result.output)


# -- training on a Galaxy mesh ---------------------------------------------------------
def test_a_mesh_training_run_is_not_started_while_a_chip_is_held(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, bio_container_on
):
    """`--mesh` opens the whole mesh and takes no lease, so there is nothing tt can
    pass that keeps it off chip 3. It used to be handed `--chips 0,`, which tt-bio
    refuses: "--mesh 1x4 requires 4 chips, got 1 from --chips"."""
    bio_chips(4)
    bio_docker(bio_container_on(3))
    result = runner.invoke(
        app, ["bio", "run", "train", "data/", "--model", "rfd4", "--mesh", "1x4"]
    )
    assert result.exit_code == ExitCode.TOOL_FAILED
    said = _plain(result.output)
    assert (
        "This training run is a mesh run, which opens every chip, and chip 3 is in use "
        "by a running container." in said
    )
    assert "--no-resident" not in said
    assert "argv" not in bio_handoff


def test_a_mesh_training_run_is_forwarded_as_typed_when_every_chip_is_free(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, fake_bin
):
    bio_chips(4)
    argv = ["run", "train", "data/", "--model", "rfd4", "--mesh", "1x4"]
    result = runner.invoke(app, ["bio", *argv])
    assert result.exit_code == 0
    assert bio_handoff["argv"][1:] == argv[1:]
    assert bio_handoff["env"][GRANT_ENV] == "0,1,2,3"
    assert _chips_tt_bio_would_open(fake_bin, bio_handoff["argv"]) == [0, 1, 2, 3]


def test_the_fake_refuses_a_chip_list_that_is_not_the_size_of_the_mesh(fake_bin):
    """Guards the guard: this is what tt's own `--chips` ran into."""
    argv = ["tt-bio", "train", "data/", "--model", "rfd4", "--mesh", "1x4", "--chips", "0,"]
    refused = _accepted_by_tt_bio(fake_bin, argv)
    assert refused.returncode == 2
    assert "--mesh 1x4 requires 4 chips, got 1 from --chips" in refused.stderr


@pytest.mark.parametrize(
    ("typed", "is_mesh"),
    [
        (["--chips", "8"], True),
        (["--chips", "0,1,2,3"], True),
        (["--chips", "2"], False),
        (["--chips", "8", "--no-resident"], False),
        (["--chips", "8", "--optimizer", "adamw"], False),
    ],
)
def test_on_a_galaxy_a_run_tt_bio_makes_a_mesh_run_is_not_started_either(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, bio_container_on, typed, is_mesh
):
    """On a 32-chip Blackhole box tt-bio runs an rfd4 training of 4, 8, 16 or 32 chips
    as a mesh without being asked. Written from its source: no Galaxy ran this."""
    bio_chips(32)
    bio_docker(bio_container_on(9))
    result = runner.invoke(app, ["bio", "run", "train", "data/", "--model", "rfd4", *typed])
    if not is_mesh:
        assert result.exit_code == 0
        assert "9" not in bio_handoff["env"][GRANT_ENV].split(",")
        return
    assert result.exit_code == ExitCode.TOOL_FAILED
    said = _plain(result.output)
    assert "is a mesh run, which opens every chip, and chip 9 is in use" in said
    assert "With `--no-resident` or `--optimizer adamw` tt-bio trains one process per chip" in said


def test_a_training_run_of_another_model_is_not_taken_for_a_mesh_run(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, bio_container_on
):
    bio_chips(32)
    bio_docker(bio_container_on(9))
    result = runner.invoke(
        app, ["bio", "run", "train", "data/", "--model", "openfold3", "--chips", "8"]
    )
    assert result.exit_code == 0
    assert bio_handoff["argv"][-2:] == ["--chips", "0,1,2,3,4,5,6,7"]


# -- the way out is spelled the way the command spells it --------------------------------
def test_the_hint_for_a_busy_chip_uses_the_commands_own_option(
    runner, bio_bin, bio_docker, bio_chips, bio_container_on
):
    bio_chips(4)
    bio_docker(bio_container_on(2))
    controller = runner.invoke(app, ["bio", "controller", "--device_ids", "1,2"])
    assert controller.exit_code == ExitCode.TOOL_FAILED
    assert "Or re-run on free chips: `--device_ids 0,1`." in _plain(controller.output)
    predict = runner.invoke(app, ["bio", "predict", "x.yaml", "--devices", "1,2"])
    assert "Or re-run on free chips: `--devices 0,1`." in _plain(predict.output)


@pytest.mark.parametrize(
    ("argv", "hint"),
    [
        # As many chips as were asked for, keeping the ones that are free.
        (["predict", "x.yaml", "--devices", "3,2"], ["--devices", "0,3"]),
        (["predict", "x.yaml", "--devices", "2"], ["--devices", "0"]),
        # One card is one card: a list here would turn the embed into a fan-out.
        (["embed", "proteins.fasta", "--devices", "2"], ["--devices", "0"]),
        (["saprot", "proteins.fasta", "--devices=2"], ["--devices", "0"]),
        # A one-card design is refused a list, whatever it was given.
        (["design", "binder.yaml", "--model", "rfd4", "--devices", "2"], ["--devices", "0"]),
        (["design", "binder.yaml", "--model", "pxdesign", "--devices", "1,2"], ["--devices", "1"]),
        (["controller", "--device_ids", "2,3"], ["--device_ids", "0,3"]),
        (["run", "gen", "run", "spec.yaml", "--device_ids", "2"], ["--device_ids", "0"]),
        (["run", "gen", "execute", "out/", "--device_ids", "2"], ["--device_ids", "0"]),
        # More chips is a different training run too.
        (["run", "train", "d/", "--model", "rfd4", "--chips", "2,3"], ["--chips", "0,3"]),
        (["run", "train", "d/", "--model", "rfd4", "--chips", "2,"], ["--chips", "0,"]),
    ],
)
def test_the_hint_for_a_busy_chip_is_the_same_run_on_free_chips(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, bio_container_on, fake_bin, argv, hint
):
    """The hint is run, not only read: tt-bio has to accept it, tt has to grant exactly
    those chips, and none of them may be the held one."""
    bio_chips(4)
    bio_docker(bio_container_on(2))
    refused = runner.invoke(app, ["bio", *argv])
    assert refused.exit_code == ExitCode.TOOL_FAILED
    assert _hinted_option(refused.output) == hint

    flag = hint[0]
    typed = [a for a in argv if not a.startswith(f"{flag}=")]
    if flag in typed:
        del typed[typed.index(flag) : typed.index(flag) + 2]
    again = runner.invoke(app, ["bio", *typed, *hint])
    assert again.exit_code == 0
    assert bio_handoff["env"][GRANT_ENV] == hint[1].rstrip(",")
    assert _accepted_by_tt_bio(fake_bin, bio_handoff["argv"]).returncode == 0


def test_one_free_training_chip_is_hinted_in_the_id_form(
    runner, bio_bin, bio_docker, bio_chips, bio_container_on
):
    bio_chips(2)
    bio_docker(bio_container_on(0))
    result = runner.invoke(
        app, ["bio", "run", "train", "data/", "--model", "rfd4", "--chips", "0,1"]
    )
    assert result.exit_code == ExitCode.TOOL_FAILED
    said = _plain(result.output)
    assert "This training run asks for 2 chips and 1 is free: chip 0 is in use." in said
    assert _hinted_option(result.output) == ["--chips", "1,"]


# -- who has the chip ------------------------------------------------------------------
def test_a_chip_another_tt_bio_run_holds_is_not_blamed_on_a_container(
    runner, bio_bin, bio_docker, bio_chips, tt_bio_lease
):
    """`tt model stop` frees nothing a tt-bio run holds, and such a run does queue."""
    bio_chips(4)
    tt_bio_lease(2)
    result = runner.invoke(app, ["bio", "predict", "x.yaml", "--devices", "2"])
    assert result.exit_code == ExitCode.TOOL_FAILED
    said = _plain(result.output)
    assert "Chip 2 is in use by another tt-bio run." in said
    assert "A tt-bio run frees its chips when it ends; `tt bio status` shows" in said
    assert "tt model stop" not in said
    assert "container" not in said
    assert _hinted_option(result.output) == ["--devices", "0"]


def test_chips_held_both_ways_are_each_put_down_to_their_holder(
    runner, bio_bin, bio_docker, bio_chips, bio_container_on, tt_bio_lease
):
    bio_chips(2)
    bio_docker(bio_container_on(0))
    tt_bio_lease(1)
    result = runner.invoke(app, ["bio", "predict", "x.yaml"])
    assert result.exit_code == ExitCode.TOOL_FAILED
    said = _plain(result.output)
    assert (
        "Chips 0,1 are in use: chip 0 by a running container, chip 1 by another tt-bio run."
        in said
    )
    assert "`tt model stop <model>` frees its chips." in said
    assert "A tt-bio run frees its chips when it ends" in said
    assert "re-run on" not in said


# -- a chip the machine does not have -------------------------------------------------
@pytest.mark.parametrize(
    ("argv", "said"),
    [
        (["predict", "x.yaml", "--devices", "7"], "There is no chip 7 on this machine"),
        (["predict", "x.yaml", "--devices", "4,7,0"], "There are no chips 4,7 on this machine"),
        (["predict", "x.yaml", "--devices", "-1"], "There is no chip -1 on this machine"),
        (["run", "train", "d/", "--model", "rfd4", "--chips", "0,7"], "There is no chip 7"),
    ],
)
def test_a_chip_that_is_not_there_is_not_reported_as_in_use(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, argv, said
):
    """Nothing holds chip 7 on a four-chip box, and no `tt model stop` will free it."""
    bio_chips(4)
    result = runner.invoke(app, ["bio", *argv])
    assert result.exit_code == ExitCode.USAGE
    text = _plain(result.output)
    assert said in text
    assert "it has chips 0,1,2,3." in text
    assert "in use" not in text
    assert "argv" not in bio_handoff


# -- a chip value tt-bio does not take as a choice of chips ------------------------------
@pytest.mark.parametrize(
    ("argv", "appended"),
    [
        (["predict", "x.yaml", "--devices", ""], ["--devices", "1,2,3"]),
        (["predict", "x.yaml", "--devices="], ["--devices", "1,2,3"]),
        (["predict", "x.yaml", "--devices", "0", "--device_ids", ""], ["--devices", "1,2,3"]),
        (["design", "binder.yaml", "--devices", ""], ["--devices", "1,2,3"]),
        (["design", "binder.yaml", "--model", "rfd4", "--devices="], ["--devices", "1"]),
        (["affinity", "ligands/", "--devices", ""], ["--devices", "1,2,3"]),
        (["dock", "receptor.pdb", "--ligand", "CCO", "--devices", ""], ["--devices", "1,2,3"]),
        (["controller", "--device_ids", ""], ["--device_ids", "1,2,3"]),
        (["run", "worker", "--connect", "http://x", "--device_ids="], ["--device_ids", "1,2,3"]),
        (["run", "gen", "run", "spec.yaml", "--device_ids", ""], ["--device_ids", "1,2,3"]),
        (["embed", "proteins.fasta", "--devices", ""], []),
        (["saprot", "proteins.fasta", "--devices="], []),
        (["run", "gen", "execute", "out/", "--device_ids", ""], []),
    ],
)
def test_an_empty_chip_value_is_not_a_choice_of_chips(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, bio_container_on, fake_bin,
    argv, appended,
):
    """`--devices "$CHIPS"` with the variable unset. tt-bio tests the value for truth
    and takes every card from 0 up, so forwarded with no grant this opened chip 0
    under the served model. tt names the chips as if the option were not there."""
    bio_chips(4)
    bio_docker(bio_container_on(0))
    result = runner.invoke(app, ["bio", *argv])
    assert result.exit_code == 0
    typed = argv[1:] if argv[0] == "run" else argv
    assert bio_handoff["argv"][1:] == [*typed, *appended]
    assert bio_handoff["env"][GRANT_ENV] == (appended[1] if appended else "1,2,3")
    assert _accepted_by_tt_bio(fake_bin, bio_handoff["argv"]).returncode == 0
    if appended:
        named = [int(chip) for chip in appended[1].split(",")]
        assert _chips_tt_bio_would_open(fake_bin, bio_handoff["argv"]) == named


@pytest.mark.parametrize(
    "argv",
    [
        ["predict", "x.yaml", "--devices", "first"],
        ["predict", "x.yaml", "--devices", "²"],
        ["predict", "x.yaml", "--devices", " "],
        ["predict", "x.yaml", "--num_devices", "²"],
        ["design", "binder.yaml", "--model", "rfd4", "--num_designs", "²"],
        ["run", "gen", "execute", "out/", "--device_ids", "0000:01:00.0"],
        ["run", "train", "data/", "--model", "rfd4", "--chips", ","],
    ],
)
def test_a_chip_value_tt_cannot_read_is_forwarded_with_the_grant_still_on(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, bio_container_on, argv
):
    """tt-bio refuses most of these by name. It does not refuse all of them (BoltzGen's
    `execute` hands a PCI address to ttnn), and then the grant is what keeps the open
    off the held chip."""
    bio_chips(4)
    bio_docker(bio_container_on(0))
    result = runner.invoke(app, ["bio", *argv])
    assert result.exit_code == 0
    typed = argv[1:] if argv[0] == "run" else argv
    assert bio_handoff["argv"][1 : 1 + len(typed)] == typed
    assert set(bio_handoff["env"][GRANT_ENV].split(",")) <= {"1", "2", "3"}


def test_a_chip_value_tt_cannot_read_does_not_get_past_a_full_box(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, bio_container_on
):
    bio_chips(1)
    bio_docker(bio_container_on(0))
    result = runner.invoke(app, ["bio", "predict", "x.yaml", "--devices", "first"])
    assert result.exit_code == ExitCode.TOOL_FAILED
    assert "Chip 0 is in use by a running container." in _plain(result.output)
    assert "argv" not in bio_handoff


# -- the deprecated `gen` alias: BoltzGen's own CLI ---------------------------------------
def test_gen_is_told_its_chips_the_way_boltzgen_spells_them(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, bio_container_on, fake_bin
):
    """`gen run` opens every card by default. It was the one device command outside
    the table, so it ran with no grant at all."""
    bio_chips(4)
    bio_docker(bio_container_on(0))
    result = runner.invoke(app, ["bio", "run", "gen", "run", "spec.yaml", "--output", "out"])
    assert result.exit_code == 0
    assert bio_handoff["argv"][-2:] == ["--device_ids", "1,2,3"]
    assert bio_handoff["env"][GRANT_ENV] == "1,2,3"
    assert _accepted_by_tt_bio(fake_bin, bio_handoff["argv"]).returncode == 0


def test_gen_execute_is_one_pipeline_on_one_chip_and_gets_the_grant_alone(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, bio_container_on, fake_bin
):
    """`execute` computes on one chip. Handed `--device_ids 1,2,3` it makes all three
    visible to ttnn and leases all three for the length of the run, so every other
    `tt bio` run on the box is refused meanwhile."""
    bio_chips(4)
    bio_docker(bio_container_on(0))
    result = runner.invoke(app, ["bio", "run", "gen", "execute", "out/"])
    assert result.exit_code == 0
    assert bio_handoff["argv"][1:] == ["gen", "execute", "out/"]
    assert bio_handoff["env"][GRANT_ENV] == "1,2,3"
    assert "Running on one of chips 1,2,3 — chip 0 is in use." in result.output
    assert _chips_tt_bio_would_open(fake_bin, bio_handoff["argv"]) is None


def test_gen_execute_keeps_a_chip_the_user_named(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, bio_container_on, fake_bin
):
    bio_chips(4)
    bio_docker(bio_container_on(0))
    argv = ["gen", "execute", "out/", "--device_ids", "2"]
    result = runner.invoke(app, ["bio", "run", *argv])
    assert result.exit_code == 0
    assert bio_handoff["argv"][1:] == argv
    assert bio_handoff["env"][GRANT_ENV] == "2"
    assert _chips_tt_bio_would_open(fake_bin, bio_handoff["argv"]) == [2]


def test_the_fake_knows_execute_has_no_device_count(fake_bin):
    """Guards the guard: `--devices` is `run`'s, and argparse refuses it on `execute`."""
    count = ["--devices", "2"]
    execute = _accepted_by_tt_bio(fake_bin, ["tt-bio", "gen", "execute", "out/", *count])
    assert execute.returncode == 2
    assert _accepted_by_tt_bio(fake_bin, ["tt-bio", "gen", "run", "s.yaml", *count]).returncode == 0


@pytest.mark.parametrize("spelling", ["--device_id", "--device_i", "--device_"])
def test_gen_reads_a_chip_option_cut_short_the_way_argparse_does(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, bio_container_on, fake_bin, spelling
):
    """BoltzGen's CLI takes `--device_id 2` for `--device_ids 2`. Unseen by tt, it was
    replaced by tt's own list, which argparse then acted on as the later one."""
    bio_chips(4)
    bio_docker(bio_container_on(0))
    argv = ["gen", "run", "spec.yaml", spelling, "2"]
    result = runner.invoke(app, ["bio", "run", *argv])
    assert result.exit_code == 0
    assert bio_handoff["argv"][1:] == argv
    assert bio_handoff["env"][GRANT_ENV] == "2"
    assert _accepted_by_tt_bio(fake_bin, bio_handoff["argv"]).returncode == 0
    assert _chips_tt_bio_would_open(fake_bin, bio_handoff["argv"]) == [2]


def test_gen_reads_devices_as_a_count(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, bio_container_on, fake_bin
):
    bio_chips(4)
    bio_docker(bio_container_on(0))
    result = runner.invoke(app, ["bio", "run", "gen", "run", "spec.yaml", "--devices", "2"])
    assert result.exit_code == 0
    assert bio_handoff["argv"][-2:] == ["--device_ids", "1,2"]
    assert bio_handoff["env"][GRANT_ENV] == "1,2"
    assert _chips_tt_bio_would_open(fake_bin, bio_handoff["argv"]) == [1, 2]


# -- runs that open no card -----------------------------------------------------------
@pytest.mark.parametrize(
    "spelling", (["--controller", "http://c:8765"], ["--controller=http://c:8765"])
)
@pytest.mark.parametrize(
    "command",
    [
        ["predict", "targets/"],
        ["design", "binder.yaml"],
        ["design", "binder.yaml", "--model", "rfd4"],
        ["dock", "receptor.pdb", "--ligand", "CCO"],
        ["embed", "proteins.fasta"],
        ["saprot", "proteins.fasta"],
        ["run", "gen", "run", "spec.yaml"],
    ],
)
def test_work_sent_to_a_controller_needs_no_free_chip(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, tt_bio_lease, command, spelling
):
    """A controller is a tt-bio run holding every chip. Submitting to it must not be
    refused because of the very leases it holds."""
    bio_chips(2)
    tt_bio_lease(0)
    tt_bio_lease(1)
    result = runner.invoke(app, ["bio", *command, *spelling])
    assert result.exit_code == 0
    typed = command[1:] if command[0] == "run" else command
    assert bio_handoff["argv"][1:] == [*typed, *spelling]
    assert GRANT_ENV not in bio_handoff["env"]


def test_gen_execute_opens_a_card_whatever_controller_it_is_given(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, bio_container_on
):
    """BoltzGen's `execute` accepts `--controller` and never reads it."""
    bio_chips(2)
    argv = ["gen", "execute", "out/", "--controller", "http://c:8765"]
    bio_docker(bio_container_on(0))
    granted = runner.invoke(app, ["bio", "run", *argv])
    assert granted.exit_code == 0
    assert bio_handoff["env"][GRANT_ENV] == "1"
    bio_docker(bio_container_on(0), bio_container_on(1))
    refused = runner.invoke(app, ["bio", "run", *argv])
    assert refused.exit_code == ExitCode.TOOL_FAILED


@pytest.mark.parametrize("spelling", (["--controller", ""], ["--controller="]))
def test_an_empty_controller_url_is_a_local_run_and_is_granted(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, bio_container_on, spelling
):
    """`--controller "$URL"` with the variable unset. tt-bio tests the value for truth
    and runs locally, so the guard has to stay on."""
    bio_chips(4)
    bio_docker(bio_container_on(0))
    result = runner.invoke(app, ["bio", "predict", "targets/", *spelling])
    assert result.exit_code == 0
    assert bio_handoff["argv"][-2:] == ["--devices", "1,2,3"]
    assert bio_handoff["env"][GRANT_ENV] == "1,2,3"


@pytest.mark.parametrize(
    "argv",
    [
        ["predict", "prot.yaml", "--accelerator", "cpu"],
        ["predict", "prot.yaml", "--accelerator", "gpu"],
        ["predict", "prot.yaml", "--accelerator", "tenstorrent", "--accelerator=cpu"],
        ["affinity", "ligands/", "--accelerator=cpu"],
        ["controller", "--no-local-workers"],
        ["dock", "receptor.pdb", "--ligand", "CCO", "--no_model"],
        ["run", "train", "data/", "--model", "rfd4", "--dry-run"],
        ["run", "train", "--help-all"],
        ["run", "train", "--show-recipe"],
        ["run", "train", "--show-recipe=default"],
        ["run", "train", "--list-objectives"],
        ["run", "gen", "download"],
        ["run", "gen", "configure", "spec.yaml", "--output", "out/"],
        ["run", "gen", "check", "spec.yaml"],
        ["run", "gen", "merge", "a/", "b/", "--output", "out/"],
        ["run", "gen"],
    ],
)
def test_a_run_that_opens_no_card_is_not_held_up_by_busy_chips(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, bio_container_on, argv
):
    bio_chips(1)
    bio_docker(bio_container_on(0))
    result = runner.invoke(app, ["bio", *argv])
    assert result.exit_code == 0
    assert bio_handoff["argv"][1:] == (argv[1:] if argv[0] == "run" else argv)
    assert GRANT_ENV not in bio_handoff["env"]


@pytest.mark.parametrize(
    "argv",
    [
        ["predict", "prot.yaml", "--accelerator", "tenstorrent"],
        ["predict", "prot.yaml", "--accelerator", "cpu", "--accelerator", "tenstorrent"],
        ["dock", "receptor.pdb", "--ligand", "CCO"],
        ["run", "train", "data/", "--model", "rfd4"],
        ["run", "gen", "run", "spec.yaml"],
        ["run", "gen", "execute", "out/"],
    ],
)
def test_a_run_that_does_open_a_card_is_still_stopped_by_busy_chips(
    runner, bio_bin, bio_docker, bio_chips, bio_container_on, argv
):
    """The other side of the list above: these spellings are close to ones that open
    no card, and each of them opens one."""
    bio_chips(1)
    bio_docker(bio_container_on(0))
    result = runner.invoke(app, ["bio", *argv])
    assert result.exit_code == ExitCode.TOOL_FAILED
    assert "Chip 0 is in use by a running container." in _plain(result.output)


def test_a_device_free_command_is_not_given_a_grant(
    runner, bio_bin, bio_handoff, bio_docker, monkeypatch, tmp_path, bio_chips, bio_container_on):
    """`weights` never opens a card, so it must not be constrained to one."""
    bio_chips(4)
    bio_docker(bio_container_on(0), bio_container_on(1), bio_container_on(2), bio_container_on(3))
    result = runner.invoke(app, ["bio", "weights", "--download"])
    assert result.exit_code == 0
    assert GRANT_ENV not in bio_handoff["env"]
    assert "--devices" not in bio_handoff["argv"]


def test_no_chips_present_leaves_tt_bio_unconstrained(
    runner, bio_bin, bio_handoff, bio_docker, monkeypatch, tmp_path, bio_chips):
    """A device-free host is not an error here: tt-bio still runs its CPU paths."""
    bio_chips(0)
    result = runner.invoke(app, ["bio", "predict", "prot.yaml"])
    assert result.exit_code == 0
    assert GRANT_ENV not in bio_handoff["env"]


def test_an_unreadable_runtime_grants_nothing_rather_than_everything(
    runner, bio_bin, bio_handoff, bio_no_runtime, monkeypatch, tmp_path, bio_chips):
    """With no container runtime tt cannot know who holds what, so it must not
    pretend: the run is forwarded unconstrained instead of handed every chip."""
    bio_chips(4)
    result = runner.invoke(app, ["bio", "predict", "prot.yaml"])
    assert result.exit_code == 0
    assert GRANT_ENV not in bio_handoff["env"]
    assert "--devices" not in bio_handoff["argv"]


# -- status ---------------------------------------------------------------------------
def test_status_json_reports_free_and_held(
    runner, bio_bin, bio_docker, monkeypatch, tmp_path, bio_chips, bio_container_on):
    bio_chips(4)
    bio_docker(bio_container_on(3))
    result = runner.invoke(app, ["bio", "status", "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["chips"]["free"] == [0, 1, 2]
    assert payload["chips"]["held"] == [3]
    assert payload["tool"]["installed"] is True


def test_status_counts_a_live_tt_bio_lease_as_held(
    runner, bio_bin, bio_docker, monkeypatch, tmp_path, tt_bio_lease, bio_chips):
    bio_chips(4)
    tt_bio_lease(2)
    payload = json.loads(runner.invoke(app, ["bio", "status", "--json"]).output)
    assert payload["chips"]["held"] == [2]
    assert payload["chips"]["free"] == [0, 1, 3]


def test_bio_is_listed_in_help(runner):
    assert " bio " in runner.invoke(app, ["--help"]).output
