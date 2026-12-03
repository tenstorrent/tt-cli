# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""backends/bio/wording.py: tt-bio's command lines, respelled so a tt user can run them."""

from __future__ import annotations

import pytest

from tenstorrent.backends.bio.wording import (
    UPSTREAM_COMMANDS,
    as_tt,
    as_tt_bytes,
    is_command_line,
    unfinished,
)

NAMED = frozenset({"predict", "preflight", "embed", "weights", "install-deps"})


@pytest.mark.parametrize(
    ("said", "respelled"),
    [
        # A command tt has by name.
        ("Usage: tt-bio predict [OPTIONS] DATA", "Usage: tt bio predict [OPTIONS] DATA"),
        (
            "run `tt-bio preflight boltz2 --download` first",
            "run `tt bio preflight boltz2 --download` first",
        ),
        ("to fetch (tt-bio weights --download)", "to fetch (tt bio weights --download)"),
        ("tt-bio install-deps", "tt bio install-deps"),
        # A tt-bio command tt does not name goes through the escape hatch.
        ("a checkpoint `tt-bio train` wrote", "a checkpoint `tt bio run train` wrote"),
        ("see `tt-bio msa-server`", "see `tt bio run msa-server`"),
        # click wraps help wherever the column ends; the wrap is kept.
        (
            "unlike `tt-bio\n                                  embed`, the default",
            "unlike `tt bio\n                                  embed`, the default",
        ),
        # ... even in the middle of a command's name.
        (
            "from a `tt-bio msa-\n                                  server`",
            "from a `tt bio run msa-\n                                  server`",
        ),
        ("first run tt-bio install-\n  deps", "first run tt bio install-\n  deps"),
        # A longer command is not mistaken for the shorter one it starts with.
        ("tt-bio msa --db x", "tt bio run msa --db x"),
        # Several in one text.
        ("tt-bio predict x && tt-bio train y", "tt bio predict x && tt bio run train y"),
    ],
)
def test_a_tt_bio_command_line_becomes_the_tt_bio_one(said, respelled):
    assert as_tt(said, NAMED) == respelled


@pytest.mark.parametrize(
    "said",
    [
        "tt-bio is installed on first use",  # prose, not a command
        "tt-bio's kernels",
        "tt-bio --version",  # an option, not a command: there is no `tt bio --version`
        "tt-bio MSA server URL",  # capitalised: not a command name
        "https://github.com/moritztng/tt-bio predict",  # a repository
        "/home/u/.local/share/tenstorrent/bin/tt-bio predict x.yaml",  # a path that already works
        "pip install tt-bio",
        "tt-bio frobnicate",  # not a command tt-bio has
        "tt-bio predictor",  # nor is a word that starts with one
        "tt-bio msa-thing",
    ],
)
def test_anything_else_is_left_as_tt_bio_said_it(said):
    assert as_tt(said, NAMED) == said


# -- a command line, not every place the two words meet ---------------------------------
@pytest.mark.parametrize(
    ("said", "respelled"),
    [
        # On a line of its own: an example in a help page, a step in a list, a prompt.
        ("      tt-bio train --model openfold3", "      tt bio run train --model openfold3"),
        ("  1. tt-bio preflight boltz2\n     says", "  1. tt bio preflight boltz2\n     says"),
        ("$ tt-bio predict x.yaml", "$ tt bio predict x.yaml"),
        ("  - tt-bio weights --download", "  - tt bio weights --download"),
        # After a label.
        ("Run: tt-bio msa --db all --path X", "Run: tt bio run msa --db all --path X"),
        ("  add workers:   tt-bio worker --port 1", "  add workers:   tt bio run worker --port 1"),
        ("Rerun with: tt-bio msa --install", "Rerun with: tt bio run msa --install"),
        # In quotes of any kind.
        ("Try 'tt-bio predict --help' for help.", "Try 'tt bio predict --help' for help."),
        ('use "tt-bio embed x.fasta"', 'use "tt bio embed x.fasta"'),
        # After the word that says to run it.
        ("then run tt-bio preflight boltz2", "then run tt bio preflight boltz2"),
        ("Try tt-bio weights first", "Try tt bio weights first"),
    ],
)
def test_text_sets_a_command_line_off_and_that_is_what_is_respelled(said, respelled):
    assert as_tt(said, NAMED) == respelled


@pytest.mark.parametrize(
    "said",
    [
        # A command's name used as a word.
        "Each tt-bio worker holds one chip.",
        "a tt-bio design YAML or a tt-bio json job",
        "The tt-bio predict display repaints twice a second.",
        # Another way of starting tt-bio, which `tt bio` is not a drop-in for.
        "uvx tt-bio predict x.yaml",
        "sudo tt-bio install-deps",
        "  $ uv run tt-bio embed x.fasta",
        # A blank line ends the paragraph: what follows is not this line's command.
        # A blank line ends the paragraph, whatever set the line before it off.
        "Usage: tt-bio\n\npredict writes there too",
    ],
)
def test_a_mention_in_running_prose_is_not_a_command_line(said):
    assert as_tt(said, NAMED) == said


@pytest.mark.parametrize(
    ("said", "respelled"),
    [
        # click breaks a line after any hyphen, `tt-bio`'s own included. It does that
        # below 80 columns on the real pages (`predict`, `design`, `controller` ...).
        (
            "a checkpoint `tt-\n                     bio train` wrote",
            "a checkpoint `tt\n                     bio run train` wrote",
        ),
        (
            "Submit to a running `tt-\n    bio controller` at URL",
            "Submit to a running `tt\n    bio run controller` at URL",
        ),
        ("  tt-\n  bio preflight boltz2", "  tt\n  bio preflight boltz2"),
    ],
)
def test_the_name_itself_can_be_broken_across_lines(said, respelled):
    assert as_tt(said, NAMED) == respelled


def test_a_broken_name_in_a_sentence_is_still_a_sentence():
    said = "Each tt-\n  bio worker holds one chip."
    assert as_tt(said, NAMED) == said


@pytest.mark.parametrize(
    ("said", "respelled"),
    [
        # A command line that starts inside a styled run: the colour is between the
        # lead and the command, where a look-behind would read it as a word.
        (
            "Run: \x1b[1;36mtt-bio predict x.yaml\x1b[0m",
            "Run: \x1b[1;36mtt bio predict x.yaml\x1b[0m",
        ),
        ("\x1b[2m  tt-bio weights\x1b[0m", "\x1b[2m  tt bio weights\x1b[0m"),
    ],
)
def test_colour_in_front_of_a_command_is_kept_and_does_not_hide_it(said, respelled):
    assert as_tt(said, NAMED) == respelled


def test_colour_does_not_turn_a_sentence_into_a_command():
    said = "Each \x1b[1mtt-bio predict\x1b[0m run holds a chip."
    assert as_tt(said, NAMED) == said


@pytest.mark.parametrize(
    ("said", "respelled"),
    [
        # What tt-bio prints when it refuses a command line. The reader is being told
        # to run something, and `tt-bio --help` is not something they can run.
        ("Try 'tt-bio --help' for help.", "Try 'tt bio --help' for help."),
        (
            "Usage: tt-bio [OPTIONS] COMMAND [ARGS]...",
            "Usage: tt bio [OPTIONS] COMMAND [ARGS]...",
        ),
        ("run `tt-bio train --help-all`", "run `tt bio run train --help-all`"),
    ],
)
def test_the_help_tt_bio_points_at_is_the_one_a_tt_user_can_ask_for(said, respelled):
    assert as_tt(said, NAMED) == respelled
    assert as_tt_bytes(said.encode(), NAMED) == respelled.encode()


def test_text_that_arrives_in_pieces_is_read_with_the_start_of_its_line():
    """`before` is the line so far, for a caller that has already shown it."""
    piece = "tt-bio preflight boltz2 --download"

    assert as_tt(piece, NAMED, before="Run: ") == "tt bio preflight boltz2 --download"
    assert as_tt(piece, NAMED, before="  2. ") == "tt bio preflight boltz2 --download"
    assert as_tt(piece, NAMED, before="Each ") == piece
    # Only the first line is the continuation of something.
    assert as_tt(f"x\n{piece}", NAMED, before="Each ") == "x\ntt bio preflight boltz2 --download"


@pytest.mark.parametrize(
    ("lead", "is_one"),
    [
        ("", True),
        ("    ", True),
        ("  12) ", True),
        ("Usage: ", True),
        ("to fetch (", True),
        ("first `", True),
        ("\x1b[1mRun:\x1b[0m \x1b[36m", True),  # colour is not context
        ("a && ", True),
        ("Each ", False),
        ("sudo ", False),
        ("overrun ", False),  # "run" inside a word is not the word
        ("3 files", False),
        # A live display repaints a line from a carriage return, which starts it again.
        ("  0/1 (0%)\r\x1b[2K  ", True),
        ("  0/1 (0%)\rEach ", False),
    ],
)
def test_what_comes_before_decides(lead, is_one):
    assert is_command_line(lead) is is_one


# -- lines that only look like a command -------------------------------------------------
@pytest.mark.parametrize(
    "said",
    [
        # What a worker prints on its way out (tt-bio 0.49.0, worker.py). The word
        # after `worker` is the worker's label, not an argument.
        "tt-bio worker quietbox:tt0: device open failed",
        "tt-bio worker quietbox:tt0: uncaught error, exiting",
        "tt-bio worker quietbox:tt2 was stopped by SIGTERM while running job prot",
    ],
)
def test_a_line_a_worker_signs_is_not_a_command_line(said):
    assert as_tt(said, NAMED) == said
    assert as_tt_bytes(said.encode(), NAMED) == said.encode()


@pytest.mark.parametrize(
    ("said", "respelled"),
    [
        (
            "start workers against it with `tt-bio worker --connect http://quietbox:8000`.",
            "start workers against it with `tt bio run worker --connect http://quietbox:8000`.",
        ),
        ("Usage: tt-bio worker [OPTIONS]", "Usage: tt bio run worker [OPTIONS]"),
        ("workers of a `tt-bio worker` pool", "workers of a `tt bio run worker` pool"),
    ],
)
def test_the_worker_command_is_still_respelled(said, respelled):
    assert as_tt(said, NAMED) == respelled
    assert as_tt_bytes(said.encode(), NAMED) == respelled.encode()


# -- output that is still bytes ----------------------------------------------------------
@pytest.mark.parametrize(
    "said",
    [
        "Usage: tt-bio predict [OPTIONS] DATA",
        "a checkpoint `tt-bio train` wrote, or `tt-bio msa-server`",
        "unlike `tt-bio\n                                  embed`, the default",
        "tt-bio is installed; /opt/bin/tt-bio predict x; caf\u00e9 tt-bio weights",
        "Each tt-bio worker holds one chip.\n  1. tt-bio preflight boltz2\nuvx tt-bio predict x",
        "na\u00efve: tt-bio embed x.fasta",
    ],
)
def test_bytes_are_respelled_exactly_as_text_is(said):
    assert as_tt_bytes(said.encode(), NAMED) == as_tt(said, NAMED).encode()


def test_bytes_that_are_not_text_are_left_alone():
    """Output is relayed as it comes: half a character at the edge of a read, or a
    binary progress glyph, must come out as it went in."""
    half = "tt-bio predict \u2588".encode()[:-1]

    assert as_tt_bytes(half, NAMED) == b"tt bio predict \xe2\x96"
    assert as_tt_bytes(b"\xff\xfe tt-bio is here \x00", NAMED) == b"\xff\xfe tt-bio is here \x00"


def test_bytes_that_arrive_in_pieces_are_read_with_the_start_of_their_line():
    piece = b"tt-bio preflight boltz2"

    assert as_tt_bytes(piece, NAMED, before=b"Run: ") == b"tt bio preflight boltz2"
    assert as_tt_bytes(piece, NAMED, before=b"  1. ") == b"tt bio preflight boltz2"
    assert as_tt_bytes(piece, NAMED, before=b"Each ") == piece
    assert as_tt_bytes(piece, NAMED, before=b"\xe2\x96 Each ") == piece  # half a glyph before it


@pytest.mark.parametrize(
    ("end", "held"),
    [
        (b"folding t", 1),
        (b"then run tt-b", 4),
        (b"then run tt-bio", 6),
        (b"then run tt-bio pref", 11),
        (b"then run tt-bio\n     pre", 15),
        (b"then run tt-bio preflight", 16),  # `preflight-all`, for all tt knows
        (b"then run tt-bio preflight ", 0),  # the command is complete
        (b"a `tt-bio msa-", 11),  # click breaks a name after its hyphen...
        (b"a `tt-bio msa-\n      ser", 21),  # ...and the rest is on the next line
        (b"belongs to tt-bio\n\n", 0),  # a blank line: no command follows
        (b"nothing to see\n", 0),
        (b"", 0),
    ],
)
def test_the_start_of_a_command_line_at_the_end_of_a_read_is_measured(end, held):
    assert unfinished(end) == held


def test_looking_for_an_unfinished_command_line_does_not_scan_the_whole_read():
    """A megabyte of display frames is checked at its end, not rescanned."""
    assert unfinished(b"tt-bio " + b"x" * 1_000_000) == 0
    assert unfinished(b"x" * 1_000_000 + b" tt-bio pre") == 10


def test_a_command_line_wrapped_as_deep_as_click_indents_is_still_found():
    said = b"Unlike `tt-bio\n" + b" " * 34 + b"emb"
    assert unfinished(said) == len(said) - len(b"Unlike `")


def test_every_named_command_is_a_tt_bio_command():
    """`tt bio <name>` forwards to `tt-bio <name>`, so a name tt-bio lacks is a typo."""
    # The app first: a command module cannot be the first import (it imports the app,
    # which registers the commands), so this test must not depend on running after
    # one that already did.
    from tenstorrent.cli import app  # noqa: F401
    from tenstorrent.commands.bio import _NAMED

    assert _NAMED <= UPSTREAM_COMMANDS
