# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""backends/bio/wording.py: tt-bio's command lines, respelled so a tt user can run them."""

from __future__ import annotations

import pytest

from tenstorrent.backends.bio.wording import UPSTREAM_COMMANDS, as_tt, is_command_line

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
        "tt-bio --version",  # an option, not a command
        "Try 'tt-bio --help' for help.",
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
    ],
)
def test_what_comes_before_decides(lead, is_one):
    assert is_command_line(lead) is is_one


def test_every_named_command_is_a_tt_bio_command():
    """`tt bio <name>` forwards to `tt-bio <name>`, so a name tt-bio lacks is a typo."""
    # The app first: a command module cannot be the first import (it imports the app,
    # which registers the commands), so this test must not depend on running after
    # one that already did.
    from tenstorrent.cli import app  # noqa: F401
    from tenstorrent.commands.bio import _NAMED

    assert _NAMED <= UPSTREAM_COMMANDS
