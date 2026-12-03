# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""backends/bio/screen.py: what of tt-bio's output reaches the terminal.

The texts under tests/fakes/data/tt-bio/ are what tt-bio 0.49.0 printed on a
QuietBox 2 (paths, user and host name replaced).
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from tenstorrent.backends.bio.screen import HOLD_SECONDS, MARKER, TAIL_BYTES, Screen, plain

SAID = Path(__file__).parents[1] / "fakes" / "data" / "tt-bio"
NAMED = frozenset({"predict", "preflight", "weights", "install-deps"})

TRACEBACK = (
    b"Traceback (most recent call last):\n"
    b'  File "/opt/tt-bio/main.py", line 10, in <module>\n'
    b"    sys.exit(cli())\n"
    b"ValueError: no such thing\n"
)


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def screen(**options) -> Screen:
    return Screen(NAMED, **options)


def run(chunks: list[bytes], *, failed: bool, **options) -> tuple[bytes, Screen]:
    """Everything a run's output puts on the terminal, start to finish."""
    scr = screen(**options)
    shown = b"".join(scr.feed(chunk) for chunk in chunks)
    return shown + scr.finish(failed=failed), scr


def cut(data: bytes, at: int) -> list[bytes]:
    return [data[:at], data[at:]]


# -- most of it passes through ---------------------------------------------------------
def test_tt_bios_display_is_relayed_byte_for_byte():
    frame = (
        b"\r\x1b[2K\x1b[1A\x1b[2K  \x1b[1;36mtt-bio\x1b[0m\x1b[1;35m  esmfold2-fast\x1b[0m"
        b"  1 worker  0/1 (0%)  00:00:02\n\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\n"
    )
    shown, scr = run([frame, frame], failed=False)

    assert shown == frame + frame
    assert not scr.hid


def test_a_command_line_tt_bio_suggests_is_one_the_user_can_type():
    shown, _ = run([b"Missing weights. Run `tt-bio preflight boltz2 --download`.\n"], failed=True)

    assert shown == b"Missing weights. Run `tt bio preflight boltz2 --download`.\n"


@pytest.mark.parametrize(
    "said",
    [
        b"first run `tt-bio preflight boltz2 --download`, then fold\n",
        b"a checkpoint `tt-bio train` wrote\n",
        b"Try 'tt-bio predict --help' for help.\n",
    ],
)
def test_a_command_line_cut_in_two_by_a_read_is_still_respelled(said):
    whole, _ = run([said], failed=False)
    assert b"tt bio" in whole

    for at in range(1, len(said)):
        shown, _ = run(cut(said, at), failed=False)
        assert shown == whole, f"cut at {at}: {said[:at]!r} | {said[at:]!r}"


@pytest.mark.parametrize(
    "said",
    [
        # What makes these command lines is before the words, and a read can end
        # anywhere between the two.
        b"What to do:\n  1. tt-bio preflight boltz2\n     says which hosts\n",
        b"Run: tt-bio msa --db all --path /data\n",
        b"  add workers:   tt-bio worker --connect http://quietbox:8000\n",
        b"0/1 (0%)\r\x1b[2K  tt-bio predict x.yaml\n",
        # And what makes these prose is, too.
        b"Each tt-bio worker holds one chip.\n",
        b"note: uvx tt-bio predict x.yaml also works\n",
        b"a tt-bio design YAML or a tt-bio json job\n",
    ],
)
def test_whether_it_is_a_command_line_does_not_depend_on_where_the_reads_fall(said):
    whole, _ = run([said], failed=False)

    for at in range(1, len(said)):
        shown, _ = run(cut(said, at), failed=False)
        assert shown == whole, f"cut at {at}: {said[:at]!r} | {said[at:]!r}"
    for first in range(1, len(said) - 1, 3):
        for second in range(first + 1, len(said), 5):
            chunks = [said[:first], said[first:second], said[second:]]
            shown, _ = run(chunks, failed=False)
            assert shown == whole, f"cuts at {first}, {second}"


def test_prose_stays_prose_and_a_command_line_is_respelled_in_the_same_output():
    said = b"Each tt-bio worker holds one chip.\n  1. tt-bio preflight boltz2\n"

    shown, _ = run([said[:20], said[20:45], said[45:]], failed=False)

    assert shown == b"Each tt-bio worker holds one chip.\n  1. tt bio preflight boltz2\n"


def test_a_line_longer_than_what_is_remembered_is_not_taken_for_the_start_of_one():
    """Only the end of a long line is kept. What is left of it must not look like
    indentation at the start of a line, which would make any mention a command."""
    scr = screen()
    shown = scr.feed(b"x" * 100 + b" " * 400)
    shown += scr.feed(b"tt-bio predict x.yaml\n")
    shown += scr.finish(failed=False)

    assert shown.endswith(b" tt-bio predict x.yaml\n")


def test_the_start_of_a_word_is_held_only_until_the_output_pauses():
    scr = screen()

    assert scr.feed(b"reading the input") == b"reading the inpu"
    assert scr.waiting
    assert scr.idle() == b"t"
    assert not scr.waiting


def test_a_prompt_that_ends_without_a_newline_is_shown():
    """`Delete 3 files? [y/N]: ` must not sit in a buffer while tt-bio waits for an answer."""
    scr = screen()

    shown = scr.feed(b"Delete 3 files? [y/N]: ") + scr.idle()

    assert shown == b"Delete 3 files? [y/N]: "


# -- a traceback waits --------------------------------------------------------------------
def test_a_watchdogs_stack_dump_is_hidden_with_the_traceback_above_it():
    """A chip that never opens: tt-bio prints its own traceback and then the stack of
    the worker its watchdog ended. Both are after the marker, so both wait."""
    said = (SAID / "open-stuck.txt").read_bytes()
    before = said[: said.index(MARKER)]

    shown, scr = run([said], failed=True)

    assert shown == before
    assert b"0/1 (0%)  00:10:02" in shown
    assert scr.hid
    assert "Timeout (0:10:00)!" in scr.text


def test_a_traceback_the_run_died_of_stays_off_the_screen():
    said = (SAID / "compiler-mismatch.txt").read_bytes()
    assert said.count(MARKER) == 2  # the worker's, and the one from the process that noticed

    shown, scr = run([said], failed=True)

    assert shown == b""
    assert scr.hid
    # It is not lost: this is what goes to the log and to the explanation.
    assert "lto1: internal compiler error" in scr.text
    assert "every local worker exited" in scr.text


def test_what_tt_bio_said_before_the_traceback_is_shown():
    said = (SAID / "weights-unreachable.txt").read_bytes()
    before = said[: said.index(MARKER)]
    assert b"Downloading" in before

    shown, scr = run([said], failed=True)

    assert shown == before
    assert scr.hid


@pytest.mark.parametrize(
    "name", ["compiler-mismatch.txt", "weights-unreachable.txt", "open-stuck.txt"]
)
def test_where_the_reads_fall_does_not_change_what_is_shown(name):
    said = (SAID / name).read_bytes()
    whole, _ = run([said], failed=True)
    dice = random.Random(name)

    for _ in range(40):
        cuts = sorted(dice.sample(range(1, len(said)), 6))
        chunks = [said[a:b] for a, b in zip([0, *cuts], [*cuts, len(said)], strict=True)]
        shown, scr = run(chunks, failed=True)
        assert shown == whole, f"cuts at {cuts}"
        assert scr.hid


def test_a_traceback_cut_anywhere_by_a_read_is_still_held():
    said = b"folding prot\n" + TRACEBACK

    for at in range(1, len(said)):
        shown, scr = run(cut(said, at), failed=True)
        assert shown == b"folding prot\n", f"cut at {at}"
        assert scr.hid


def test_a_worker_signs_its_traceback_and_the_signature_goes_with_it():
    said = b"  0/1 (0%)\ntt-bio worker quietbox:tt0: device open failed\n" + TRACEBACK

    shown, scr = run([said], failed=True)

    assert shown == b"  0/1 (0%)\n"
    assert "tt-bio worker quietbox:tt0: device open failed" in scr.text


def test_a_signature_and_its_traceback_cut_apart_by_a_read_still_go_together():
    said = b"  0/1 (0%)\ntt-bio worker quietbox:tt0: device open failed\n" + TRACEBACK

    for at in range(1, len(said)):
        shown, _ = run(cut(said, at), failed=True)
        assert shown == b"  0/1 (0%)\n", f"cut at {at}"


def test_a_workers_line_with_no_traceback_after_it_is_shown_when_the_output_pauses():
    scr = screen()

    said = b"tt-bio worker quietbox:tt0 was stopped by SIGTERM while running job prot\n"

    assert scr.feed(said) == b""
    assert scr.idle() == said


def test_a_line_that_only_mentions_a_worker_is_not_taken_for_its_signature():
    said = b"tt-bio worker pool: 4 started\nfolding\n" + TRACEBACK

    shown, _ = run([said], failed=True)

    assert shown == b"tt-bio worker pool: 4 started\nfolding\n"


def test_a_run_that_ends_well_shows_the_traceback_it_printed():
    """tt hides a traceback only when it has something better to say in its place."""
    said = b"warning: one target failed\n" + TRACEBACK + b"Done: 3 ok, 1 failed\n"

    shown, scr = run([said], failed=False)

    assert shown == said
    assert not scr.hid


def test_a_traceback_the_run_survived_is_shown_after_a_wait():
    clock = Clock()
    scr = screen(clock=clock)

    assert scr.feed(b"folding\n" + TRACEBACK) == b"folding\n"
    assert scr.waiting
    clock.now += HOLD_SECONDS - 0.1
    assert scr.idle() == b""  # not yet: a run that dies of it does so within a second or so
    assert scr.feed(b"worker restarted\n") == b""

    clock.now += 0.2
    assert scr.idle() == TRACEBACK + b"worker restarted\n"
    assert not scr.waiting
    assert scr.feed(b"folding again\n") == b"folding again\n"
    assert scr.finish(failed=True) == b""
    assert not scr.hid  # nothing was kept from the user


def test_a_second_traceback_is_held_like_the_first():
    clock = Clock()
    scr = screen(clock=clock)
    scr.feed(TRACEBACK)
    clock.now += HOLD_SECONDS
    assert scr.idle() == TRACEBACK

    assert scr.feed(b"again\n" + TRACEBACK) == b"again\n"
    assert scr.finish(failed=True) == b""
    assert scr.hid


def test_with_verbose_nothing_is_held():
    """`tt -v bio ...`: the traceback is on screen as it is written."""
    said = b"folding\n" + TRACEBACK

    shown, scr = run([said], failed=True, hold=False)

    assert shown == said
    assert not scr.hid


def test_verbose_still_respells_and_leaves_a_workers_signature_alone():
    said = b"tt-bio worker quietbox:tt0: device open failed\nrun `tt-bio preflight x`\n"

    shown, _ = run([said], failed=True, hold=False)

    assert shown == b"tt-bio worker quietbox:tt0: device open failed\nrun `tt bio preflight x`\n"


def test_held_text_is_respelled_when_it_is_shown_after_all():
    said = TRACEBACK + b"hint: tt-bio preflight boltz2\n"

    shown, _ = run([said], failed=False)

    assert shown == TRACEBACK + b"hint: tt bio preflight boltz2\n"


# -- the text kept for the log ----------------------------------------------------------
def test_the_log_text_is_what_a_person_would_have_read():
    drawn = (
        b"\x1b[?25l\x1b[1;36mtt-bio\x1b[0m  0/1 (0%)\r\x1b[2Ktt-bio  1/1 (100%)\r\n"
        b"\x1b]0;window title\x07done\r\n"
    )

    assert plain(drawn) == "tt-bio  1/1 (100%)\ndone\n"


def test_the_log_text_survives_half_a_character():
    assert plain("naïve".encode()[:3]) == "na�"


def test_the_text_is_tt_bios_own_spelling():
    """The log is evidence of what tt-bio printed, so nothing in it is respelled."""
    _, scr = run([b"run `tt-bio preflight boltz2`\n"], failed=True)

    assert scr.text == "run `tt-bio preflight boltz2`\n"


def test_only_the_end_of_a_very_long_run_is_kept():
    scr = screen()
    line = b"frame " + b"x" * 1017 + b"\n"
    for _ in range(TAIL_BYTES // len(line) + 10):
        scr.feed(line)
    scr.feed(b"the last line\n")

    assert scr.truncated
    assert len(scr.text) <= TAIL_BYTES
    assert scr.text.endswith("the last line\n")


def test_a_short_run_is_kept_whole():
    _, scr = run([b"one\n", b"two\n"], failed=False)

    assert not scr.truncated
    assert scr.text == "one\ntwo\n"


# -- several workers, and tt-bio's own report ---------------------------------------------
def test_workers_that_die_one_after_another_are_held_together():
    """tt-bio serialises every device open host-wide, so on four chips the workers
    fail seconds apart rather than at once. Each new traceback starts the wait
    again, or the first tracebacks are shown and only the last is hidden."""
    clock = Clock()
    scr = screen(clock=clock)

    shown = scr.feed(b"folding 4 targets\n" + TRACEBACK)
    for _ in range(3):
        clock.now += HOLD_SECONDS - 1.0  # the gap between two opens giving up
        shown += scr.idle()
        shown += scr.feed(TRACEBACK)

    assert shown == b"folding 4 targets\n"
    assert scr.finish(failed=True) == b""
    assert scr.hid


def test_a_run_that_reports_itself_is_left_to_say_how_it_went():
    """One target of four failed. tt-bio printed the traceback and then its own
    summary: holding that back would hide the result of a run that finished."""
    summary = (
        b"\n1 failed:\n  prot3: device open failed\n"
        b"\nDone: 3 ok, 1 failed \xe2\x80\x94 out/results.json\n"
    )
    clock = Clock()
    scr = screen(clock=clock)

    shown = scr.feed(b"folding\n" + TRACEBACK)
    shown += scr.feed(summary)

    assert shown == b"folding\n" + TRACEBACK + summary
    assert scr.reported
    assert scr.finish(failed=True) == b""
    assert not scr.hid


def test_a_report_in_the_same_read_as_the_traceback_counts_too():
    """A fold that fails fast writes the traceback and the summary in quick
    succession, and one read can carry both."""
    both = b"folding\n" + TRACEBACK + b"\n1 failed:\n  prot3: device open failed\n"
    shown, scr = run([both], failed=True)

    assert scr.reported
    assert shown == both
    assert not scr.hid


def test_a_run_that_died_never_reported_itself():
    shown, scr = run([b"folding\n" + TRACEBACK], failed=True)

    assert not scr.reported
    assert scr.hid
    assert shown == b"folding\n"


def test_a_report_that_arrives_before_any_traceback_counts_too():
    """`Done: 0 ok, 4 failed` and then a traceback from a worker on its way out."""
    done = b"Done: 0 ok, 4 failed \xe2\x80\x94 out/results.json\n"
    shown, scr = run([done, TRACEBACK], failed=True)

    assert scr.reported
    assert shown == done


def test_the_word_done_in_running_text_is_not_a_report():
    shown, scr = run([b"Downloading weights\nNot done: still fetching\n"], failed=False)

    assert not scr.reported
    assert shown == b"Downloading weights\nNot done: still fetching\n"


def test_a_signature_split_across_reads_is_not_respelled_with_verbose_either():
    """With `tt -v` nothing is held, but a worker's line is still not a command
    line: `tt-bio worker quietbox:tt0: device open failed` must survive a read
    boundary anywhere in it."""
    said = b"tt-bio worker quietbox:tt0: device open failed\n"
    for at in range(1, len(said)):
        shown, _ = run(cut(said, at), failed=True, hold=False)
        assert shown == said, at
