# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""backends/bio/failures.py: a failed tt-bio run, said in a few lines.

The texts under tests/fakes/data/tt-bio/ are what tt-bio 0.49.0 printed for each
failure on a QuietBox 2; the README there says how each was made, and which one
was not captured. Recognition is by that text, so these tests are the record of
what the recogniser was checked against.
"""

from __future__ import annotations

import signal
from pathlib import Path

import pytest

from tenstorrent.backends.bio import failures
from tenstorrent.backends.bio.compiler import State
from tenstorrent.backends.bio.session import Outcome
from tenstorrent.errors import ExitCode

SAID = Path(__file__).parents[1] / "fakes" / "data" / "tt-bio"
NAMED = frozenset({"predict", "preflight", "weights", "install-deps"})
LOG = Path("/home/user/.local/share/tenstorrent/logs/20261203-041842-tt-bio.log")

TRACEBACK = (
    "Traceback (most recent call last):\n"
    '  File "/opt/tt-bio/main.py", line 10, in <module>\n'
    "    sys.exit(cli())\n"
    "             ^^^^^\n"
)


def said(name: str) -> str:
    return (SAID / name).read_text()


def explain(
    text: str,
    *,
    command: str = "predict",
    returncode: int = 1,
    args: tuple[str, ...] = ("prot.yaml",),
    reported: bool = False,
    log_path: Path | None = LOG,
    **more,
):
    outcome = Outcome(
        returncode=returncode,
        text=text,
        hidden=True,
        log_path=log_path,
        reported=reported,
    )
    return failures.explain(command, list(args), outcome, named=NAMED, **more)


def needs(required: str, found: str):
    return lambda: State("system", required=required, version=found)


# -- the failures with a known cause ----------------------------------------------------
def test_the_wrong_compiler_is_named_with_both_versions_and_the_fix():
    err = explain(said("compiler-mismatch.txt"), compiler=needs("7.35.3", "7.71.0"))

    assert err.what == (
        "tt-bio's kernels did not build: they were compiled with SFPI 7.71.0, and tt-bio "
        "needs SFPI 7.35.3."
    )
    assert err.why.startswith("brisc build failed. Log: lto1: internal compiler error")
    assert "`tt bio install-deps`" in err.next_step
    assert "no sudo" in err.next_step
    assert err.reason == "bio.run.compiler"
    assert err.exit_code == ExitCode.TOOL_FAILED


def test_a_build_that_fails_with_the_right_compiler_is_not_blamed_on_its_version():
    err = explain(said("compiler-mismatch.txt"), compiler=needs("7.71.0", "7.71.0"))

    assert err.what == "tt-bio's kernels did not build."
    assert "`tt bio install-deps --force`" in err.next_step
    assert "`tt report issue`" in err.next_step


@pytest.mark.parametrize("compiler", [None, lambda: 1 / 0, lambda: State("unknown")])
def test_a_build_failure_is_explained_even_when_tt_cannot_read_the_compiler(compiler):
    err = explain(said("compiler-mismatch.txt"), compiler=compiler)

    assert err.what == "tt-bio's kernels did not build."
    assert err.reason == "bio.run.compiler"


def test_a_chip_another_run_took_first_is_said_as_that():
    err = explain(said("contended.txt"), returncode=failures.CONTENDED)

    assert err.what == "A chip this run was given is held by another tt-bio run."
    assert err.why == (
        "physical card 0 on quietbox is in use by pid:1016555 (pid 1016555); waited 3s."
    )
    assert err.next_step.startswith("Nothing ran.")
    assert "`tt bio status`" in err.next_step
    # The same reason tt gives when it sees the chip is busy before starting.
    assert err.reason == "bio.device.in_use"


def test_tt_bios_exit_status_for_contention_is_enough():
    """75 is the status tt-bio reserves for "another process has the card, nothing ran"."""
    err = explain("", returncode=failures.CONTENDED)

    assert err.reason == "bio.device.in_use"
    assert err.why is None


def test_weights_that_would_not_download_point_at_the_command_that_fetches_them():
    err = explain(said("weights-unreachable.txt"))

    assert err.what == "The boltz2-conf weights could not be downloaded."
    assert err.why == (
        "Not one byte arrived, so this is the network on this machine, not a corrupt file."
    )
    # The model is the one tt-bio's own advice names, not the artifact that failed.
    assert err.next_step.startswith("`tt bio preflight boltz2 --download` fetches them")
    assert "Files that already arrived are kept" in err.next_step
    assert err.reason == "bio.run.weights"


def test_a_download_hugging_face_refused_is_a_login_problem_not_a_network_one():
    err = explain(said("weights-refused.txt"), hf="/home/user/tools/tt-bio/bin/hf")

    assert err.what == "Hugging Face refused the download of the boltz2 weights."
    assert err.why.startswith("Access to model moritztng/boltz-2 is restricted")
    # A command this user can run: tt-bio's own `hf` is not on their PATH.
    assert "`/home/user/tools/tt-bio/bin/hf auth login`" in err.next_step
    assert "HF_TOKEN" in err.next_step
    assert err.next_step.endswith("Then `tt bio preflight boltz2 --download`.")
    assert err.reason == "bio.run.weights_refused"


def test_a_download_that_fails_inside_the_hub_client_names_the_model_asked_for():
    """Weights tt-bio fetches through the hub client, before any worker starts, fail
    with no tt-bio message around them: a network error with `huggingface_hub` in the
    traceback and nothing else to go on."""
    text = (
        TRACEBACK
        + '  File "/opt/tt-bio/lib/python3.12/site-packages/huggingface_hub/file_download.py",'
        " line 1010, in hf_hub_download\n"
        "    return _download(...)\n"
        "httpx.ReadTimeout: The read operation timed out\n"
    )

    err = explain(text, args=("prot.yaml", "--model", "esmfold2-fast"))

    assert err.what == "The esmfold2-fast weights could not be downloaded."
    assert err.why == "httpx.ReadTimeout: The read operation timed out"
    assert "`tt bio preflight esmfold2-fast --download`" in err.next_step


@pytest.mark.parametrize(
    ("args", "model"),
    [
        (("x.yaml", "--model=boltz2"), "boltz2"),
        (("x.yaml", "--model", "esmfold2"), "esmfold2"),
        # Nothing names it, so it is what `tt bio predict` folds with by default.
        (("x.yaml",), "boltz2"),
    ],
)
def test_the_model_to_fetch_is_the_one_the_user_named(args, model):
    text = TRACEBACK + "huggingface_hub.errors.LocalEntryNotFoundError: no connection\n"

    err = explain(text, args=args)

    assert f"`tt bio preflight {model} --download`" in err.next_step


def test_advice_for_a_command_tt_does_not_know_the_default_of_names_no_model():
    """A command tt-bio grew since. `<model>` in a line meant to be pasted is a
    redirection, and `tt bio preflight --download` with no model is every model
    there is, so the user is sent to the list instead."""
    text = TRACEBACK + "huggingface_hub.errors.LocalEntryNotFoundError: no connection\n"

    err = explain(text, command="fold-everything", args=("x.yaml",))

    assert err.what == "The weights could not be downloaded."
    assert "<model>" not in err.next_step
    assert err.next_step.startswith("`tt bio preflight` says what each model is missing")
    assert "`--download` after a model's name fetches it" in err.next_step
    assert "Files that already arrived are kept" in err.next_step


def test_the_weights_advice_does_not_send_anyone_to_a_log_that_was_not_written():
    err = explain(said("weights-unreachable.txt"), log_path=None)

    assert err.next_step.endswith("shows which hosts this machine can reach.")
    assert "log" not in err.next_step


def test_a_refusal_with_no_model_to_name_still_says_how_to_log_in():
    text = TRACEBACK + "huggingface_hub.errors.GatedRepoError: 403 Client Error\n"

    err = explain(text, command="fold-everything", args=("x.yaml",), hf="/opt/tt-bio/bin/hf")

    assert err.what == "Hugging Face refused the download of the weights."
    assert "`/opt/tt-bio/bin/hf auth login`" in err.next_step
    assert err.next_step.endswith("Then run it again.")
    assert "<model>" not in err.next_step


def test_a_chip_that_would_not_open_says_which_and_what_to_look_at():
    # The line a worker signs is tt-bio's (worker.py); the error under it is made up.
    text = (
        "tt-bio worker quietbox:tt2: device open failed\n"
        + TRACEBACK
        + "RuntimeError: TT_FATAL @ /project/tt_metal/impl/device/device.cpp:120: false\n"
        "info:\n"
        "Chip 2 did not answer after reset\n"
        "backtrace:\n --- /opt/lib/libtt_metal.so(+0x817b1f)\n\n"
        + TRACEBACK
        + "RuntimeError: every local worker exited before the run finished (SpawnProcess-1 "
        "exit 1); no job can be served.\n"
    )

    err = explain(text)

    assert err.what == "tt-bio could not open chip 2."
    assert err.why == "Chip 2 did not answer after reset"
    assert "`tt device status`" in err.next_step
    assert err.reason == "bio.run.device_open"


def test_a_chip_that_never_opened_is_said_as_the_wait_it_was():
    """A fold on a chip a served model holds: ten minutes at 0%, then tt-bio's watchdog
    ends the worker. All that is left of it is a stack dump under the report that the
    workers are gone, which on its own reads as nothing in particular."""
    err = explain(said("open-stuck.txt"))

    assert err.what == "tt-bio waited 10 minutes for a chip to open, then gave up."
    assert err.why.startswith("Something else is using the chip, or it has stopped answering.")
    assert "`tt model ps`" in err.next_step
    assert "`tt device reset`" in err.next_step
    assert err.reason == "bio.run.device_stuck"
    assert err.exit_code == ExitCode.TOOL_FAILED
    assert err.details["waited_seconds"] == 600
    assert err.details["returncode"] == 1


def test_what_tt_can_see_holding_the_chips_is_the_next_step_for_one_that_never_opened():
    seen = "Chip 0 is in use by a running container now. Run it again."

    err = explain(said("open-stuck.txt"), holders=lambda: seen)

    assert err.next_step == seen


@pytest.mark.parametrize("holders", [None, lambda: None, lambda: 1 / 0])
def test_a_chip_that_never_opened_is_explained_when_tt_sees_nothing_holding_it(holders):
    err = explain(said("open-stuck.txt"), holders=holders)

    assert err.reason == "bio.run.device_stuck"
    assert "`tt device status`" in err.next_step


@pytest.mark.parametrize(
    ("waited", "words"),
    [("0:10:00", "10 minutes"), ("0:01:00", "1 minute"), ("0:00:30", "30 seconds"),
     ("1:00:00", "60 minutes"), ("0:01:30", "90 seconds")],
)
def test_the_wait_is_said_as_long_as_it_was(waited, words):
    text = said("open-stuck.txt").replace("Timeout (0:10:00)!", f"Timeout ({waited})!")

    assert explain(text).what == f"tt-bio waited {words} for a chip to open, then gave up."


def test_a_watchdog_that_fired_somewhere_else_is_not_called_a_chip():
    """tt-bio arms the same watchdog around other calls. Only a stack that is in the
    open is a chip that would not open."""
    text = (
        said("open-stuck.txt")
        .replace(" in _open_device_locked", " in _somewhere")
        .replace(" in _open_and_init_device", " in _else")
        .replace(" in get_device", " in _entirely")
    )

    err = explain(text)

    assert err.reason == "bio.run.failed"
    assert err.what == "tt-bio stopped with an error."


# -- everything else ----------------------------------------------------------------------
def test_any_other_traceback_is_its_last_error_and_the_log():
    err = explain(said("no-such-device.txt"))

    assert err.what == "tt-bio stopped with an error."
    assert err.why.startswith("ValueError: Requested Tenstorrent device id(s) [7] not available")
    assert "`tt -v bio ...`" in err.next_step
    assert err.reason == "bio.run.failed"
    assert err.details == {
        "tool": "tt-bio",
        "command": "predict",
        "returncode": 1,
        "log_path": str(LOG),
    }


def test_the_cause_is_the_first_error_not_the_report_that_the_workers_are_gone():
    text = (
        TRACEBACK
        + "KeyError: 'sequence'\n\n"
        + TRACEBACK
        + "RuntimeError: every local worker exited before the run finished\n"
    )

    assert explain(text).why == "KeyError: 'sequence'"


def test_what_tt_bio_suggests_is_respelled_in_the_explanation_too():
    text = TRACEBACK + "RuntimeError: no MSA database; run `tt-bio msa --download` first\n"

    assert explain(text).why == (
        "RuntimeError: no MSA database; run `tt bio run msa --download` first"
    )


def test_a_very_long_cause_is_cut():
    text = TRACEBACK + "ValueError: " + "sequence " * 200 + "\n"

    why = explain(text).why

    assert 390 < len(why) <= 400
    assert why.endswith("…")


@pytest.mark.parametrize(
    ("number", "what", "hint"),
    [
        (signal.SIGKILL, "tt-bio was killed (SIGKILL).", "out-of-memory"),
        (signal.SIGSEGV, "tt-bio was stopped by SIGSEGV.", None),
    ],
)
def test_a_run_a_signal_ended_says_which(number, what, hint):
    err = explain("folding prot\n", returncode=-number)

    assert err.what == what
    assert hint is None or hint in err.why
    assert err.reason == "bio.run.signal"


def test_advice_never_sends_the_user_to_a_log_that_was_not_written():
    """tt could not open one (a read-only home, a full disk). Pointing at a file
    nobody can open is worse than not mentioning one."""
    signalled = explain("folding prot\n", returncode=-signal.SIGSEGV, log_path=None)
    built = explain(
        said("compiler-mismatch.txt"),
        compiler=needs("7.35.3", "7.35.3"),
        log_path=None,
    )
    died = explain(TRACEBACK + "RuntimeError: nothing worked\n", log_path=None)

    for err in (signalled, built, died):
        assert "The log has" not in err.next_step, err.next_step
        assert "attach the log" not in err.next_step, err.next_step
        assert "log_path" not in err.details
    assert died.next_step.startswith("tt could not write a log, so what it took off")


# -- when tt adds nothing -------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "returncode"),
    [
        ("Usage: tt-bio predict [OPTIONS] DATA\n\nError: Missing argument 'DATA'.\n", 2),
        ("Done: 3 ok, 1 failed — out/results.json\n", 1),  # tt-bio said which target and why
        ("", 3),
    ],
)
def test_a_failure_tt_bio_explained_itself_is_left_to_tt_bio(text, returncode):
    assert explain(text, returncode=returncode) is None


def test_a_run_that_worked_is_not_explained():
    assert explain(TRACEBACK + "ValueError: one target failed\n", returncode=0) is None


def test_a_run_the_user_stopped_is_not_explained():
    outcome = Outcome(returncode=-signal.SIGINT, text=TRACEBACK + "KeyboardInterrupt\n",
                      stopped_by=signal.SIGINT)

    assert failures.explain("predict", [], outcome, named=NAMED) is None


# -- what tt-bio said for itself ----------------------------------------------------------
def test_a_run_that_reported_itself_is_not_explained():
    """`Done: 3 ok, 1 failed` and a traceback from the target that failed. tt-bio
    has given the better account, and its own exit status goes with it."""
    text = "Traceback (most recent call last):\nValueError: no\n\nDone: 3 ok, 1 failed\n"

    assert explain(text, returncode=2, args=("targets/",), reported=True) is None


def test_a_chip_outside_the_grant_is_not_called_someone_elses():
    """Exit 75 and `DeviceInUseError` again, for the opposite reason: nobody else
    holds the card, the run asked for one it was not given. Running it again does
    exactly the same thing, so it is not what tt suggests."""
    refusal = (
        "tt_bio.device_lease.DeviceInUseError: physical card 3 on quietbox is outside "
        "this job's card grant TT_BIO_LEASE_CARDS=0,1,2. Refusing to open it. "
        "(Held grant, not advice: unset TT_BIO_LEASE_CARDS for an unbounded run.)"
    )
    error = explain(
        f"Traceback (most recent call last):\n{refusal}\n",
        returncode=failures.CONTENDED,
        args=("--devices", "3"),
    )

    assert error.what == "tt-bio tried to open a chip this run was not given."
    assert error.reason == "bio.device.outside_grant"
    assert "outside this job's card grant" in error.why
    assert "Run it again" not in error.next_step
    assert "`tt bio status` shows which are free now." in error.next_step


def test_the_error_of_a_chained_traceback_is_the_one_that_ended_the_run():
    """Python prints a chain as several tracebacks with a sentence between them.
    The first is what was caught; the last is what the run died of."""
    text = (
        "Traceback (most recent call last):\n"
        '  File "/opt/tt-bio/main.py", line 3, in <module>\n'
        "KeyError: 'esmfold3'\n"
        "\n"
        "During handling of the above exception, another exception occurred:\n"
        "\n"
        "Traceback (most recent call last):\n"
        '  File "/opt/tt-bio/main.py", line 7, in <module>\n'
        "ValueError: unknown model 'esmfold3'; known: boltz2, openfold3\n"
    )
    error = explain(text)

    assert error.why == "ValueError: unknown model 'esmfold3'; known: boltz2, openfold3"


def test_the_two_tracebacks_of_a_dead_worker_still_report_the_workers_own_error():
    """Not a chain: the worker's traceback and then the launcher's, with no sentence
    between them. The first is the cause, as before."""
    text = (
        "Traceback (most recent call last):\n"
        "ValueError: Requested Tenstorrent device id(s) [7] not available\n"
        "Traceback (most recent call last):\n"
        "RuntimeError: every local worker exited before the run finished\n"
    )
    error = explain(text)

    assert error.why == "ValueError: Requested Tenstorrent device id(s) [7] not available"


def test_a_worker_cut_short_mid_import_is_not_called_the_cause():
    """A run that comes apart takes its half-started workers with it, and each one
    leaves a traceback of the interpreter's own bootstrap ending in a bare
    `KeyboardInterrupt`. Those are printed first, so reading in order picks one --
    and "KeyboardInterrupt" tells the user they stopped the run themselves, which is
    the one thing that did not happen."""
    error = explain(said("controller-unreachable.txt"))

    assert error.why == "urllib.error.URLError: <urlopen error [Errno 111] Connection refused>"


def test_a_run_with_nothing_but_an_interrupt_in_it_still_says_that():
    """The skip is for choosing between errors. With no other error to choose, the
    one there is beats saying nothing -- and a run the user really interrupted never
    reaches here, because the signal is read from the exit status first."""
    text = TRACEBACK + "KeyboardInterrupt\n"

    assert explain(text).why == "KeyboardInterrupt"


def test_with_no_log_the_next_step_does_not_send_anyone_to_one():
    error = explain("Traceback (most recent call last):\nValueError: no\n", log_path=None)

    assert "The log has" not in error.next_step
    assert "`tt -v bio ...` shows it on screen as it happens." in error.next_step
    assert "log_path" not in error.details
